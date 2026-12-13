from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
from PIL import Image

from sensenova_realita.config import InputConfig
from sensenova_realita.models.reference_image import prepare_reference_image

FPS = 24
FRAMES_PER_CHUNK = 17
TAIL_FRAMES = 5


class H3Task(StrEnum):
    ref2va = "Ref2VA"
    refa2v = "RefA2V"
    refa2va = "RefA2VA"


@dataclass(frozen=True)
class ManifestItem:
    value: dict[str, Any]
    source: Path
    index: int

    @property
    def location(self) -> str:
        return f"item {self.index} in {self.source}"


def load_manifests(paths: list[Path]) -> list[ManifestItem]:
    items: list[ManifestItem] = []
    for path in paths:
        manifest_path = path.expanduser().resolve()
        with manifest_path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, list):
            raise ValueError(f"manifest must be a JSON list: {manifest_path}")
        for index, value in enumerate(payload):
            if not isinstance(value, dict):
                raise ValueError(f"item {index} must be an object: {manifest_path}")
            items.append(ManifestItem(value, manifest_path, index))
    if not items:
        raise ValueError("input manifests contain no samples")
    return items


def _resolve_path(item: ManifestItem, value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{item.location} requires nonempty '{field}'")
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (item.source.parent / path).resolve()


def _read_text(item: ManifestItem, value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{item.location} requires nonempty '{field}'")
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = item.source.parent / candidate
    try:
        is_file = candidate.is_file()
    except OSError:
        is_file = False
    text = candidate.read_text(encoding="utf-8") if is_file else value
    text = text.strip()
    if not text:
        raise ValueError(f"{item.location} has empty '{field}'")
    return text


def _reference_paths(item: ManifestItem) -> list[Path]:
    references = item.value.get("reference_image")
    if isinstance(references, str):
        references = [references]
    if not isinstance(references, list) or len(references) != 1:
        raise ValueError(f"{item.location} requires exactly one reference_image path")
    return [_resolve_path(item, path, "reference_image") for path in references]


def build_segment_schedule(
    segment_ends: list[int], source_fps: float
) -> tuple[list[int], list[int], int]:
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("source fps must be finite and positive")
    if not segment_ends:
        raise ValueError("segments must not be empty")
    segment_frames: list[int] = []
    segment_starts: list[int] = []
    chunk_count = 0
    previous_end = -1
    for index, end in enumerate(segment_ends):
        if type(end) is not int or end <= previous_end:
            raise ValueError(
                f"segment {index} end_frame must be an integer greater than "
                f"{previous_end}"
            )
        start = previous_end + 1
        available = math.floor((end - start + 1) * FPS / source_fps)
        tail = TAIL_FRAMES if index == len(segment_ends) - 1 else 0
        chunks = (available - tail) // FRAMES_PER_CHUNK
        if chunks < 1:
            raise ValueError(
                f"segment {index} provides {available} frames at {FPS} fps; "
                f"at least {FRAMES_PER_CHUNK + tail} are required"
            )
        segment_starts.append(chunk_count)
        chunk_count += chunks
        segment_frames.append(chunks * FRAMES_PER_CHUNK + tail)
        previous_end = end
    return (
        segment_frames,
        segment_starts,
        chunk_count * FRAMES_PER_CHUNK + TAIL_FRAMES,
    )


def _load_audio(path: Path, sample_rate: int) -> torch.Tensor:
    # Windows has no matching torchaudio wheel for cu132. Let PyAV's
    # resampler handle both sample format and sample rate there.
    converter = av.AudioResampler(
        format="fltp", rate=sample_rate if sys.platform == "win32" else 0
    )
    chunks = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f"no audio stream: {path}")
        for frame in container.decode(audio=0):
            chunks.extend(output.to_ndarray() for output in converter.resample(frame))
        chunks.extend(output.to_ndarray() for output in converter.resample(None))
    if not chunks:
        raise ValueError(f"no audio samples: {path}")

    audio = torch.from_numpy(np.concatenate(chunks, axis=1))
    if audio.numel() == 0 or not torch.isfinite(audio).all():
        raise ValueError(f"invalid audio: {path}")
    if converter.rate != sample_rate:
        from torchaudio.functional import resample

        audio = resample(audio, converter.rate, sample_rate)
    return audio


def _audio_target_frames(num_samples: int, sample_rate: int) -> int:
    audio_frames = (num_samples * FPS + sample_rate - 1) // sample_rate
    chunks = max(
        1,
        (audio_frames - TAIL_FRAMES + FRAMES_PER_CHUNK - 1) // FRAMES_PER_CHUNK,
    )
    return chunks * FRAMES_PER_CHUNK + TAIL_FRAMES


def _task(value: dict[str, Any], item: ManifestItem) -> H3Task:
    raw = value.get("task")
    if not isinstance(raw, str):
        raise ValueError(f"{item.location} requires nonempty 'task'")
    try:
        task = H3Task(raw)
    except ValueError as error:
        raise ValueError(f"{item.location} has unsupported task {raw!r}") from error
    return task


def _segments(value: dict[str, Any], item: ManifestItem) -> list[dict[str, Any]]:
    segments = value.get("segments")
    if (
        not isinstance(segments, list)
        or not segments
        or any(not isinstance(segment, dict) for segment in segments)
    ):
        raise ValueError(f"{item.location} requires nonempty 'segments'")

    item_fields = ("task", "global_text")
    for index, segment in enumerate(segments):
        misplaced = [field for field in item_fields if field in segment]
        if misplaced:
            fields = ", ".join(repr(field) for field in misplaced)
            raise ValueError(
                f"{item.location} segments[{index}] contains item-level "
                f"field(s): {fields}"
            )
        if "start_frame" in segment:
            raise ValueError(
                f"{item.location} segments[{index}] must not define "
                "'start_frame'; it is derived from the previous segment"
            )
    return segments


def build_batch(
    item: ManifestItem,
    config: InputConfig,
    *,
    driving_audio: torch.Tensor | None = None,
) -> dict[str, Any]:
    value = item.value
    height, width = value.get("height"), value.get("width")
    if type(height) is not int or type(width) is not int:
        raise ValueError(f"{item.location} requires integer height/width")
    if height <= 0 or width <= 0 or height % 32 or width % 32:
        raise ValueError(
            f"{item.location} canvas must be positive and 32-aligned, "
            f"got {height}x{width}"
        )

    segments = _segments(value, item)
    task = _task(value, item)
    source_fps = float(value.get("fps", FPS))
    _, segment_starts, target_frames = build_segment_schedule(
        [segment.get("end_frame") for segment in segments],
        source_fps,
    )
    global_prompt = _read_text(item, value.get("global_text"), "global_text")
    motion_prompts = [
        _read_text(item, segment.get("motion_text"), "motion_text")
        for segment in segments
    ]

    if driving_audio is not None and task != H3Task.refa2v:
        raise ValueError("driving audio requires RefA2V")
    target_audio = driving_audio
    reference_audio = None
    if task == H3Task.refa2v:
        if target_audio is None:
            target_audio = _load_audio(
                _resolve_path(item, value.get("audio_path"), "audio_path"),
                config.audio_sample_rate,
            )
        target_frames = min(
            target_frames,
            _audio_target_frames(target_audio.shape[-1], config.audio_sample_rate),
        )
    elif task == H3Task.refa2va:
        reference_audio = _load_audio(
            _resolve_path(
                item,
                value.get("ref_audio_path"),
                "ref_audio_path",
            ),
            config.audio_sample_rate,
        )

    target_chunks = (target_frames - TAIL_FRAMES) // FRAMES_PER_CHUNK
    active = [start < target_chunks for start in segment_starts]
    segment_starts = [start for start, keep in zip(segment_starts, active) if keep]
    motion_prompts = [text for text, keep in zip(motion_prompts, active) if keep]
    if not segment_starts or segment_starts[0] != 0:
        raise ValueError(f"{item.location} has no motion prompt for generated chunks")

    references = []
    reference_paths = _reference_paths(item)
    for path in reference_paths:
        with Image.open(path) as image:
            prepared = prepare_reference_image(image, width, height)
            pixels = torch.from_numpy(np.asarray(prepared, dtype=np.uint8).copy())
        references.append(pixels.permute(2, 0, 1).contiguous())

    sample_id = value.get("sample_id", reference_paths[0].stem)
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError(f"{item.location} has invalid sample_id")
    batch: dict[str, Any] = {
        "prompt": [global_prompt],
        "video_shape": torch.tensor([[target_frames, height, width]]),
        "reference_image": [image.unsqueeze(0) for image in references],
        "video_name": [sample_id],
        "task": [task.value],
        "motion_prompts": motion_prompts,
        "motion_segment_starts": torch.tensor(segment_starts, dtype=torch.long),
    }
    if target_audio is not None:
        batch["audio_array"] = target_audio.unsqueeze(0)
    if reference_audio is not None:
        batch["ref_audio_array"] = reference_audio.unsqueeze(0)
    return batch
