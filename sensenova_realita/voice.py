"""Feed a bounded microphone stream into the local RefA2V pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread

import sounddevice as sd
import torch
from PIL import Image, ImageOps

from sensenova_realita.data import (
    FPS,
    H3Task,
    ManifestItem,
    _audio_target_frames,
    build_batch,
)
from sensenova_realita.distributed.runtime import initialize
from sensenova_realita.infer import _save_result
from sensenova_realita.pipeline import SenseNovaRealitaPipeline
from sensenova_realita.scheduler import RenoiseScheduler

RATE = 32000
BLOCK = RATE // 20
DEFAULT_IMAGE = Path("examples/02_refa2v/reference.jpg")


def list_inputs():
    for device in sd.query_devices():
        if device["max_input_channels"]:
            host = sd.query_hostapis(device["hostapi"])["name"]
            print(f"{device['index']:3}  {device['name']} ({host})")


class Microphone:
    """Capture independently of GPU speed. Start on the first audio request."""

    def __init__(self, device, seconds):
        self.seconds = seconds
        self.blocks = seconds * RATE // BLOCK
        self.queue = Queue(maxsize=self.blocks + 1)
        self.pending = torch.empty(0)
        self.stopping = Event()
        self.finished = False
        self.worker = None
        try:
            info = sd.query_devices(device, "input")
            self.name = info["name"].strip()
            self.settings = dict(
                device=info["index"], channels=1, samplerate=RATE, dtype="float32"
            )
            if sd.query_hostapis(info["hostapi"])["name"] == "Windows WASAPI":
                self.settings["extra_settings"] = sd.WasapiSettings(auto_convert=True)
            sd.check_input_settings(**self.settings)
        except (sd.PortAudioError, ValueError) as error:
            raise ValueError(
                f"Microphone unavailable ({error}). Run stream-voice.bat --list-devices "
                "and choose an input with --device."
            ) from error

    def _capture(self):
        # Close the device as soon as the take ends, even if the GPU still
        # has minutes of queued work. Never wait for inference while reading.
        try:
            with sd.InputStream(**self.settings, blocksize=BLOCK) as stream:
                print("Speak now. Press Ctrl+C to cancel.")
                for index in range(self.blocks):
                    if self.stopping.is_set():
                        return
                    data, overflow = stream.read(BLOCK)
                    if overflow:
                        raise RuntimeError(
                            "Microphone overflow. Try another input device."
                        )
                    self.queue.put_nowait(data[:, 0].copy())
                    if (index + 1) * BLOCK % RATE == 0:
                        print(
                            f"Captured {(index + 1) * BLOCK // RATE}/{self.seconds} seconds"
                        )
        except Exception as error:
            self.queue.put_nowait(error)
        else:
            print("Microphone off. Rendering video...")
            self.queue.put_nowait(None)

    def read(self, samples):
        if self.worker is None:
            input(
                f"Ready. Press Enter to stream {self.seconds} seconds from {self.name}..."
            )
            self.worker = Thread(target=self._capture, daemon=True)
            self.worker.start()
        # The last video chunk can extend past the capture. Pad only that tail.
        output = torch.zeros(samples)
        offset = 0
        while offset < samples and not self.finished:
            if not self.pending.numel():
                try:
                    block = self.queue.get(timeout=5)
                except Empty as error:
                    raise RuntimeError(
                        "No microphone data received. Check Windows input settings."
                    ) from error
                if isinstance(block, Exception):
                    raise RuntimeError(
                        f"Microphone stream interrupted ({block})"
                    ) from block
                if block is None:
                    self.finished = True
                    break
                self.pending = torch.from_numpy(block)
            count = min(samples - offset, self.pending.numel())
            output[offset : offset + count] = self.pending[:count]
            self.pending = self.pending[count:]
            offset += count
        return output

    def close(self):
        self.stopping.set()
        if self.worker is not None:
            self.worker.join(timeout=2)


def voice_batch(config, image, seconds):
    with Image.open(image) as source:
        width, height = ImageOps.exif_transpose(source).size
    frames = _audio_target_frames(seconds * RATE, RATE)
    item = ManifestItem(
        value={
            "sample_id": "voice",
            "task": H3Task.refa2v,
            "reference_image": str(image.resolve()),
            "width": 576 if width > height else 320,
            "height": 576 if height > width else 320,
            "global_text": "<Picture 1> shows <Subject 1> speaking to the camera. "
            "Preserve their appearance, framing, lighting and background.",
            "segments": [
                {
                    "end_frame": frames - 1,
                    "motion_text": "[Shot 1] Static shot. <Subject 1> speaks in sync with "
                    "the incoming audio, blinking naturally with subtle head movement.",
                }
            ],
        },
        source=image,
        index=0,
    )
    # The model plans all chunks up front. Fill each audio slice just before
    # the causal encoder needs it, once the prompt and image are ready.
    return build_batch(item, config.input, driving_audio=torch.zeros(1, seconds * RATE))


def render_voice(config, batch, mic, seconds):
    initialize(config.sp_size, local=True)
    logging.basicConfig(level=config.log_level)
    print("Preparing the avatar. The microphone is off until you press Enter.")
    pipeline = SenseNovaRealitaPipeline.from_pretrained(
        config.model.repo_path, config=config
    )
    prepared = pipeline.preprocess(batch)
    scheduler = RenoiseScheduler(
        video_shift=config.video_flow_shift, audio_shift=config.audio_flow_shift
    )
    try:
        video, audio = pipeline.generate(
            prepared, scheduler, config.seed, read_audio=mic.read
        )
    finally:
        mic.close()
    path = _save_result(
        config.output_dir,
        sample_id="voice",
        video=video,
        audio=audio,
        audio_sample_rate=RATE,
        output_frames=seconds * FPS,
    )
    print(f"Saved {path}")
