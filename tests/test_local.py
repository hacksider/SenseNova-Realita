import pytest
import torch
from safetensors.torch import save_file

from sensenova_realita import local
from sensenova_realita.config import InferenceConfig
from sensenova_realita.data import build_batch, load_manifests
from sensenova_realita.distributed import runtime
from sensenova_realita.models import trt_attention
from sensenova_realita.models.fp8 import FP8Weights, _offload
from sensenova_realita.models.transformer import sdpa


def test_windows_sample():
    config = InferenceConfig.load("configs/windows.yaml")
    assert config.sp_size == 1
    assert config.model.backend.startswith("fp8")
    (item,) = load_manifests(config.input.manifests)
    batch = build_batch(item, config.input)
    assert batch["video_shape"].tolist() == [[22, 320, 576]]


def test_local_runtime_skips_collectives(monkeypatch):
    monkeypatch.setattr(runtime, "RUNTIME", runtime.DistributedRuntime())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    with pytest.raises(ValueError, match="sp_size"):
        runtime.initialize(4, local=True)
    state = runtime.initialize(1, local=True)
    assert state.initialized and state.is_main and not state.sequence_parallel
    assert state.device == torch.device("cuda:0") and state.mesh is None


def test_fp8_row_scales_and_offload(tmp_path):
    layer = torch.nn.Linear(2, 2, device="meta")
    path = tmp_path / "weights.safetensors"
    weight = torch.tensor([[1, -1], [2, 0]], dtype=torch.float8_e4m3fn)
    save_file(
        {
            "weight": weight,
            "bias": torch.ones(2),
            "weight_scale": torch.tensor([[2.0], [0.5]]),
        },
        path,
    )
    _offload(layer, torch.device("cpu"), path)
    for _ in range(2):
        output = layer(torch.tensor([[3.0, 1.0]]))
        torch.testing.assert_close(output, torch.tensor([[5.0, 4.0]]))
        assert layer.weight.is_meta


def test_missing_scales(tmp_path):
    path = tmp_path / "weights.safetensors"
    save_file({"weight": torch.zeros(2, 2, dtype=torch.float8_e4m3fn)}, path)
    with pytest.raises(ValueError, match="scales"):
        FP8Weights(torch.nn.Linear(2, 2, bias=False), "cpu", path)


def test_cache_reuses_compressed_weights_without_rescaling(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (32 << 30, 32 << 30))
    path = tmp_path / "weights.safetensors"
    save_file(
        {
            "weight": torch.tensor([[2.0]], dtype=torch.float8_e4m3fn),
            "weight_scale": torch.tensor([[3.0]]),
        },
        path,
    )
    weights = FP8Weights(torch.nn.Linear(1, 1, bias=False), "cpu", path, cache=True)
    assert weights["weight"].item() == 6
    weights.files.clear()
    assert weights["weight"].item() == 6
    assert weights.cache["weight"].dtype == torch.float8_e4m3fn


def test_attention_with_longer_cached_prefix(monkeypatch):
    q, k, v = [torch.randn(1, n, 2, 4) for n in (3, 7, 7)]
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / 2
    expected = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v)
    torch.testing.assert_close(sdpa(q, k, v), expected)

    class BrokenEngine:
        max_length = 4096
        calls = 0

        def __call__(self, *args):
            BrokenEngine.calls += 1
            raise RuntimeError("engine failed")

    monkeypatch.setattr(trt_attention, "TensorRTAttention", BrokenEngine)
    attention = trt_attention.optional_attention(sdpa)
    for _ in range(2):
        torch.testing.assert_close(attention(q, k, v), expected)
    assert BrokenEngine.calls == 1


def test_download_only_missing_files(tmp_path, monkeypatch):
    calls = []

    def fetch(repo, *, allow_patterns, local_dir, **kwargs):
        calls.append((repo, allow_patterns))
        for name in allow_patterns:
            (local_dir / name).write_bytes(b"ok")

    base = {"vision": 2}
    fp8 = {"dit": 2, "video": 2}
    monkeypatch.setattr(local, "BASE_FILES", base)
    monkeypatch.setattr(local, "FP8_FILES", fp8)
    monkeypatch.setattr(local, "CHECKPOINTS", [("base", "a", base), ("fp8", "b", fp8)])
    monkeypatch.setattr(local, "snapshot_download", fetch)
    (tmp_path / "vision").write_bytes(b"ok")
    (tmp_path / "dit").write_bytes(b"x")
    local.prepare_weights(tmp_path, check_only=True)
    assert not calls
    local.prepare_weights(tmp_path, check_only=False)
    local.prepare_weights(tmp_path, check_only=False)
    assert calls == [("fp8", ["dit", "video"])]
