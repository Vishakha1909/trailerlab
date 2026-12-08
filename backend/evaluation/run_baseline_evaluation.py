"""Generate a reproducible synthetic fixture and evaluate both deterministic baselines."""

import json
import os
import subprocess
import tempfile
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.baselines import build_baseline
from app.media import probe_media, require_binary
from app.music_analysis import analyze_music
from app.renderer import render_timeline
from app.schemas import AspectRatio, BaselineRequest, BaselineStrategy
from app.validation import cut_to_beat_error, validate_timeline
from app.video_analysis import analyze_video


def generate_video(path: Path, ffmpeg: str) -> None:
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=0x15102b:s=640x360:r=24:d=3",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=640x360:r=24:d=3",
        "-f",
        "lavfi",
        "-i",
        "smptebars=s=640x360:r=24:d=3",
        "-f",
        "lavfi",
        "-i",
        "color=c=0x7a1832:s=640x360:r=24:d=3",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=330:sample_rate=48000:duration=12",
        "-filter_complex",
        "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v]",
        "-map",
        "[v]",
        "-map",
        "4:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def generate_click_track(path: Path, duration: float = 12, bpm: float = 120) -> None:
    sample_rate = 22050
    samples = np.zeros(round(sample_rate * duration), dtype=np.float32)
    spacing = round(sample_rate * 60 / bpm)
    click = np.hanning(500).astype(np.float32) * 0.85
    for offset in range(0, samples.size, spacing):
        end = min(samples.size, offset + click.size)
        samples[offset:end] += click[: end - offset]
    pcm = np.clip(samples * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm.tobytes())


def main() -> None:
    ffmpeg = require_binary(os.getenv("FFMPEG_BINARY", "ffmpeg"))
    ffprobe = os.getenv("FFPROBE_BINARY", "ffprobe")
    result_path = Path(__file__).with_name("baseline_results.json")
    with tempfile.TemporaryDirectory(prefix="trailerlab-eval-") as temporary:
        workdir = Path(temporary)
        source = workdir / "four-shot-source.mp4"
        soundtrack = workdir / "120bpm-click-track.wav"
        frames = workdir / "frames"
        generate_video(source, ffmpeg)
        generate_click_track(soundtrack)
        metadata = probe_media(source, ffprobe)
        video_analysis = analyze_video("evaluation-source", source, metadata.duration_seconds, frames, ffmpeg)
        music_analysis = analyze_music(soundtrack)
        records: list[dict[str, object]] = []
        for strategy in (BaselineStrategy.A, BaselineStrategy.B):
            request = BaselineRequest(
                asset_id="evaluation-source",
                target_duration_seconds=8,
                strategy=strategy,
                soundtrack_id="evaluation-music" if strategy == BaselineStrategy.B else None,
                min_clip_duration_seconds=1,
                max_clip_duration_seconds=3,
            )
            edl = build_baseline(request, video_analysis, music_analysis if strategy == BaselineStrategy.B else None)
            validation, violations = validate_timeline(edl.clips, metadata.duration_seconds, edl.actual_duration_seconds)
            output = workdir / f"{strategy.value}.mp4"
            started = time.perf_counter()
            render_timeline(
                source,
                output,
                edl.clips,
                AspectRatio.LANDSCAPE,
                source_has_audio=True,
                preserve_source_audio=True,
                ffmpeg_binary=ffmpeg,
                soundtrack=soundtrack,
            )
            output_metadata = probe_media(output, ffprobe)
            records.append(
                {
                    "strategy": strategy.value,
                    "render_success": output.is_file() and output.stat().st_size > 0,
                    "detected_shots": video_analysis.shot_count,
                    "clip_count": len(edl.clips),
                    "target_duration_seconds": edl.target_duration_seconds,
                    "planned_duration_seconds": edl.actual_duration_seconds,
                    "output_duration_seconds": output_metadata.duration_seconds,
                    "output_duration_error_seconds": round(abs(output_metadata.duration_seconds - edl.actual_duration_seconds), 4),
                    "timeline_constraint_violations": violations,
                    "timeline_valid": validation.passed,
                    "cut_to_beat_alignment_error_seconds": cut_to_beat_error(edl.clips, music_analysis.beat_timestamps),
                    "processing_latency_seconds": round(time.perf_counter() - started, 4),
                    "output_dimensions": [output_metadata.width, output_metadata.height],
                    "output_has_audio": output_metadata.has_audio,
                }
            )
        result = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "fixture": {
                "description": "12-second synthetic H.264/AAC source with four hard-cut visual sections and a 120 BPM WAV click track",
                "source_duration_seconds": metadata.duration_seconds,
                "soundtrack_duration_seconds": music_analysis.duration_seconds,
                "detected_tempo_bpm": music_analysis.tempo_bpm,
                "detected_beats": len(music_analysis.beat_timestamps),
            },
            "results": records,
        }
        result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

