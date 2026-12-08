import os
import subprocess
from pathlib import Path

import pytest

from app.media import probe_media, require_binary
from app.renderer import render_clip
from app.schemas import AspectRatio


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_MEDIA_INTEGRATION") != "1",
    reason="Set RUN_MEDIA_INTEGRATION=1 to run the real FFmpeg pipeline test.",
)


def test_real_probe_render_and_verify_pipeline(tmp_path: Path) -> None:
    ffmpeg = require_binary(os.getenv("FFMPEG_BINARY", "ffmpeg"))
    ffprobe = os.getenv("FFPROBE_BINARY", "ffprobe")
    source = tmp_path / "synthetic-source.mp4"
    output = tmp_path / "rendered-portrait.mp4"

    generated = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=24:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(source),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert generated.returncode == 0, generated.stderr

    source_metadata = probe_media(source, ffprobe)
    assert source_metadata.has_audio is True
    assert source_metadata.duration_seconds == pytest.approx(4, abs=0.1)

    render_clip(source, output, 0.5, 2.0, AspectRatio.PORTRAIT, True, ffmpeg)
    output_metadata = probe_media(output, ffprobe)

    assert output_metadata.duration_seconds == pytest.approx(2.0, abs=0.25)
    assert (output_metadata.width, output_metadata.height) == (720, 1280)
    assert output_metadata.has_audio is True
