"""Windows single-GPU entry point for run.bat."""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from sensenova_realita.config import InferenceConfig
from sensenova_realita.data import build_batch, load_manifests
from sensenova_realita.infer import run
from sensenova_realita.models.fp8 import VISION_SHARD
from sensenova_realita.models.transformer import sdpa

BASE = "lightx2v/SenseNova-Realita-V1.0"
FP8 = BASE + "-FP8"
# Only the last base text shard contains the vision weights. Never fetch
# the full-size text or video transformer alongside their FP8 counterparts.
BASE_FILES = {
    "audio_vae/config.json": 2271,
    "audio_vae/diffusion_pytorch_model.safetensors": 605429340,
    "text_encoder/config.json": 1474,
    VISION_SHARD: 3270697008,
    "transformer_realita/config.json": 546,
    "vae/config.json": 2011,
    "processor/chat_template.json": 5499,
    "processor/preprocessor_config.json": 390,
    "processor/video_preprocessor_config.json": 385,
    **{
        f"{folder}/{name}": size
        for folder in ("processor", "tokenizer")
        for name, size in (
            ("merges.txt", 1671839),
            ("tokenizer.json", 7032403),
            ("tokenizer_config.json", 11003),
            ("vocab.json", 2776833),
        )
    },
}
FP8_FILES = {
    "realita_dit_fp8.safetensors": 33994761328,
    "realita_text_encoder_fp8.safetensors": 25950720672,
    "realita_video_vae_fp8.safetensors": 3150876176,
}
CHECKPOINTS = (
    (BASE, "c29c8bb3e19ba5621907dfdd804e76b2bf7b819f", BASE_FILES),
    (FP8, "6c0af490d88369c89b195d3439b808a0121e83da", FP8_FILES),
)


def missing_files(root, files):
    return {
        name: size
        for name, size in files.items()
        if not (root / name).is_file() or (root / name).stat().st_size != size
    }


def prepare_weights(root: Path, check_only: bool):
    missing = missing_files(root, BASE_FILES | FP8_FILES)
    if not missing:
        print(f"FP8 checkpoint ready in {root}")
        return
    size = sum(missing.values())
    print(f"Missing {len(missing)} checkpoint files ({size / 1e9:.2f} GB).")
    if check_only:
        print("Run without --check to download the missing files.")
        return
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < size:
        raise RuntimeError(
            f"Free at least {size / 1e9:.2f} GB on {root.resolve().anchor}"
        )
    for repo, revision, files in CHECKPOINTS:
        names = sorted(files.keys() & missing.keys())
        if names:
            print(f"Downloading {repo} to {root}...")
            snapshot_download(
                repo,
                revision=revision,
                local_dir=root,
                allow_patterns=names,
                max_workers=2,
            )
    if remaining := missing_files(root, BASE_FILES | FP8_FILES):
        raise RuntimeError(f"Incomplete checkpoint files: {', '.join(remaining)}")


def check_gpu(tensorrt):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "A CUDA GPU with BF16 support and a compatible NVIDIA driver is required."
        )
    print(
        f"{torch.cuda.get_device_name()} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}"
    )
    q, k, v = [
        torch.randn(1, n, 56, 128, device="cuda", dtype=torch.bfloat16)
        for n in (32, 64, 64)
    ]
    expected = sdpa(q, k, v)
    if not torch.isfinite(expected).all():
        raise RuntimeError("CUDA attention check failed")
    print("PyTorch attention passed.")
    if tensorrt:
        from sensenova_realita.models.trt_attention import TensorRTAttention

        result = TensorRTAttention()(q, k, v)
        torch.testing.assert_close(result, expected, atol=0.015, rtol=0.02)
        print("TensorRT attention passed.")


def main():
    parser = argparse.ArgumentParser(
        description="Run SenseNova-Realita on one NVIDIA GPU"
    )
    parser.add_argument(
        "source", nargs="?", type=Path, help="input JSON or portrait for --voice"
    )
    parser.add_argument(
        "--voice", action="store_true", help="stream microphone audio into RefA2V"
    )
    parser.add_argument("--device", type=int, help="microphone index")
    parser.add_argument(
        "--list-devices", action="store_true", help="list microphone indices"
    )
    parser.add_argument(
        "--seconds", type=int, default=3, help="microphone duration in seconds (1-60)"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="test without downloading weights or generating",
    )
    parser.add_argument(
        "--pytorch", action="store_true", help="skip TensorRT attention"
    )
    args = parser.parse_args()
    config = InferenceConfig.load("configs/windows.yaml")
    if args.list_devices:
        from sensenova_realita.voice import list_inputs

        list_inputs()
        return
    if not 1 <= args.seconds <= 60:
        parser.error("--seconds must be between 1 and 60")
    if args.source and not args.voice:
        config.input.manifests = [args.source]
    if args.pytorch:
        config.model.backend = "fp8"
    check_gpu(args.check and config.model.backend == "fp8-tensorrt")
    root = Path(config.model.repo_path)
    # Catch bad paths before a large download. Once installed, inference
    # itself reads the manifest and decodes each input exactly once.
    if args.voice:
        from sensenova_realita.voice import (
            DEFAULT_IMAGE,
            Microphone,
            render_voice,
            voice_batch,
        )

        mic = Microphone(args.device, args.seconds)
        batch = voice_batch(config, args.source or DEFAULT_IMAGE, args.seconds)
        print(
            f"Microphone: {mic.name} | {args.seconds}s | Local MP4, delayed rendering"
        )
    elif args.check or missing_files(root, BASE_FILES | FP8_FILES):
        items = load_manifests(config.input.manifests)
        for item in items:
            build_batch(item, config.input)
        print(f"Validated {len(items)} input(s).")
    prepare_weights(root, args.check)
    if args.check:
        return
    config.output_dir /= datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.voice:
        render_voice(config, batch, mic, args.seconds)
        return
    run(config)
    print(f"Videos saved in {config.output_dir.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        raise SystemExit(
            "GPU memory ran out. Close other GPU workloads or lower the input resolution."
        ) from None
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
