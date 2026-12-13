from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from sensenova_realita.config import InferenceConfig

pytest.importorskip("sounddevice")
from sensenova_realita import voice


@pytest.fixture
def mic(monkeypatch):
    monkeypatch.setattr(
        voice.sd,
        "query_devices",
        lambda *args: {"name": "Test", "hostapi": 0, "index": 0},
    )
    monkeypatch.setattr(
        voice.sd, "query_hostapis", lambda device: {"name": "Windows WASAPI"}
    )
    monkeypatch.setattr(voice.sd, "check_input_settings", lambda **kwargs: None)
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    stream = MagicMock()
    monkeypatch.setattr(voice.sd, "InputStream", stream)
    microphone = voice.Microphone(0, 1)
    yield microphone, stream
    microphone.close()


def test_capture_is_lazy_and_preserves_audio_across_chunks(mic):
    microphone, stream = mic
    samples = np.linspace(-1, 1, voice.RATE, dtype=np.float32)
    device = stream.return_value.__enter__.return_value
    device.read.side_effect = [
        (part[:, None], False) for part in np.split(samples, microphone.blocks)
    ]
    stream.assert_not_called()
    first = microphone.read(23200)
    second = microphone.read(10200)
    assert torch.equal(
        torch.cat([first, second])[: voice.RATE], torch.from_numpy(samples)
    )
    assert not second[-1400:].any()
    assert not microphone.read(1600).any()
    stream.return_value.__exit__.assert_called_once()


def test_capture_stops_on_overflow(mic):
    microphone, stream = mic
    stream.return_value.__enter__.return_value.read.return_value = (None, True)
    with pytest.raises(RuntimeError, match="overflow"):
        microphone.read(100)
    stream.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("seconds", [1, 3, 8, 60])
def test_voice_plan_covers_the_entire_take(seconds):
    config = InferenceConfig.load("configs/windows.yaml")
    batch = voice.voice_batch(config, voice.DEFAULT_IMAGE, seconds)
    frames = batch["video_shape"][0, 0].item()
    assert frames % 17 == 5
    assert seconds * 24 <= frames < seconds * 24 + 17
    assert batch["task"] == ["RefA2V"]
    assert batch["audio_array"].shape == (1, 1, seconds * voice.RATE)
