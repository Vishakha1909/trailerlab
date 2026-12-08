import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .schemas import MediaMetadata, MediaStream


class MediaToolError(RuntimeError):
    pass


def require_binary(binary: str) -> str:
    resolved = shutil.which(binary)
    if resolved:
        return resolved
    candidate = Path(binary)
    if candidate.is_file():
        return str(candidate.resolve())
    raise MediaToolError(
        f"Required media tool '{binary}' was not found. Install FFmpeg or set "
        "FFMPEG_BINARY and FFPROBE_BINARY in .env."
    )


def _parse_rate(value: str | None) -> float | None:
    if not value or value == "0/0":
        return None
    numerator, denominator = value.split("/", maxsplit=1)
    denominator_value = float(denominator)
    return float(numerator) / denominator_value if denominator_value else None


def parse_probe(payload: dict[str, Any], file_size: int) -> MediaMetadata:
    raw_streams = payload.get("streams", [])
    video_stream = next((stream for stream in raw_streams if stream.get("codec_type") == "video"), None)
    if not video_stream:
        raise MediaToolError("The uploaded file does not contain a video stream.")

    raw_duration = payload.get("format", {}).get("duration") or video_stream.get("duration")
    try:
        duration = float(raw_duration)
    except (TypeError, ValueError) as exc:
        raise MediaToolError("FFprobe did not return a valid video duration.") from exc

    streams = [
        MediaStream(
            index=int(stream.get("index", index)),
            codec_type=str(stream.get("codec_type", "unknown")),
            codec_name=stream.get("codec_name"),
            width=stream.get("width"),
            height=stream.get("height"),
            sample_rate=int(stream["sample_rate"]) if stream.get("sample_rate") else None,
        )
        for index, stream in enumerate(raw_streams)
    ]
    return MediaMetadata(
        duration_seconds=duration,
        size_bytes=file_size,
        format_name=payload.get("format", {}).get("format_name"),
        width=int(video_stream["width"]),
        height=int(video_stream["height"]),
        fps=_parse_rate(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")),
        has_audio=any(stream.codec_type == "audio" for stream in streams),
        streams=streams,
    )


def probe_media(path: Path, ffprobe_binary: str) -> MediaMetadata:
    binary = require_binary(ffprobe_binary)
    command = [
        binary,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    if result.returncode != 0:
        detail = result.stderr.strip() or "Unknown FFprobe error"
        raise MediaToolError(f"Could not inspect media: {detail}")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaToolError("FFprobe returned invalid JSON.") from exc
    return parse_probe(payload, path.stat().st_size)

