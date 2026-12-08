import math
import re
import subprocess
from pathlib import Path

from .media import MediaToolError, require_binary
from .schemas import SourceAudioPolicy, TimelineClip, Transcript


def map_dialogue_to_timeline(
    clips: list[TimelineClip],
    transcript: Transcript | None,
    *,
    padding_seconds: float = 0.08,
) -> list[tuple[float, float]]:
    """Map source transcript intervals into the assembled timeline coordinate system."""
    if transcript is None or not transcript.has_speech:
        return []
    ranges: list[tuple[float, float]] = []
    cursor = 0.0
    for clip in sorted(clips, key=lambda item: item.order):
        if clip.source_audio_policy == SourceAudioPolicy.MUTE_SOURCE_AUDIO:
            cursor += clip.duration_seconds
            continue
        for segment in transcript.segments:
            if (
                clip.source_audio_policy == SourceAudioPolicy.PRESERVE_SELECTED_DIALOGUE
                and segment.id not in clip.selected_dialogue_segment_ids
            ):
                continue
            overlap_start = max(clip.source_start_seconds, segment.start_seconds)
            overlap_end = min(clip.source_end_seconds, segment.end_seconds)
            if overlap_end <= overlap_start:
                continue
            start = max(cursor, cursor + overlap_start - clip.source_start_seconds - padding_seconds)
            end = min(
                cursor + clip.duration_seconds,
                cursor + overlap_end - clip.source_start_seconds + padding_seconds,
            )
            if end > start:
                ranges.append((round(start, 3), round(end, 3)))
        cursor += clip.duration_seconds
    if not ranges:
        return []
    merged: list[tuple[float, float]] = [ranges[0]]
    for start, end in sorted(ranges[1:]):
        previous_start, previous_end = merged[-1]
        if start <= previous_end + 0.05:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def selected_dialogue_ranges_for_clip(
    clip: TimelineClip,
    transcript: Transcript | None,
) -> list[tuple[float, float]]:
    if (
        transcript is None
        or not transcript.has_speech
        or clip.source_audio_policy != SourceAudioPolicy.PRESERVE_SELECTED_DIALOGUE
    ):
        return []
    selected = set(clip.selected_dialogue_segment_ids)
    return [
        (
            round(max(0, segment.start_seconds - clip.source_start_seconds), 3),
            round(min(clip.duration_seconds, segment.end_seconds - clip.source_start_seconds), 3),
        )
        for segment in transcript.segments
        if segment.id in selected
        and segment.start_seconds >= clip.source_start_seconds - 0.05
        and segment.end_seconds <= clip.source_end_seconds + 0.05
    ]


def source_audio_volume_filter(
    policy: SourceAudioPolicy,
    selected_ranges: list[tuple[float, float]],
) -> str | None:
    if policy == SourceAudioPolicy.PRESERVE_DIALOGUE:
        return None
    if policy == SourceAudioPolicy.MUTE_SOURCE_AUDIO or not selected_ranges:
        return "volume=0"
    predicates = "+".join(
        f"between(t\\,{start:.3f}\\,{end:.3f})" for start, end in selected_ranges
    )
    return f"volume=if(gt({predicates}\\,0)\\,1\\,0):eval=frame"


def music_volume_filter(
    normal_volume: float,
    ducked_volume: float,
    dialogue_ranges: list[tuple[float, float]],
) -> str:
    if not dialogue_ranges:
        return f"volume={normal_volume:.3f}"
    predicates = "+".join(
        f"between(t\\,{start:.3f}\\,{end:.3f})" for start, end in dialogue_ranges
    )
    expression = (
        f"if(gt({predicates}\\,0)\\,{ducked_volume:.3f}\\,{normal_volume:.3f})"
    )
    return f"volume={expression}:eval=frame"


def measure_integrated_loudness(path: Path, ffmpeg_binary: str) -> float | None:
    binary = require_binary(ffmpeg_binary)
    command = [
        binary,
        "-hide_banner",
        "-nostats",
        "-i",
        str(path),
        "-filter_complex",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    if result.returncode != 0:
        raise MediaToolError(f"Could not measure output loudness: {result.stderr.strip()[-1200:]}")
    matches = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s+LUFS", result.stderr)
    if not matches:
        return None
    value = float(matches[-1])
    return round(value, 2) if math.isfinite(value) else None
