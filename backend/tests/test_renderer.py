from pathlib import Path
from unittest.mock import Mock, patch

from app.renderer import render_clip
from app.schemas import AspectRatio


def test_render_builds_portrait_command(tmp_path: Path) -> None:
    source = tmp_path / "input.mp4"
    output = tmp_path / "output.mp4"
    source.write_bytes(b"source")

    def fake_run(command: list[str], **_: object) -> Mock:
        output.write_bytes(b"rendered")
        return Mock(returncode=0, stderr="")

    with patch("app.renderer.require_binary", return_value="ffmpeg"), patch("app.renderer.subprocess.run", side_effect=fake_run) as run:
        command = render_clip(source, output, 2, 5, AspectRatio.PORTRAIT, True, "ffmpeg")

    assert "scale=720:1280" in command[command.index("-vf") + 1]
    assert "0:a:0?" in command
    run.assert_called_once()

