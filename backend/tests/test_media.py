import pytest

from app.media import MediaToolError, parse_probe


def test_parse_probe_extracts_video_and_audio_metadata() -> None:
    payload = {
        "format": {"duration": "12.5", "format_name": "mov,mp4"},
        "streams": [
            {"index": 0, "codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080, "avg_frame_rate": "30000/1001"},
            {"index": 1, "codec_type": "audio", "codec_name": "aac", "sample_rate": "48000"},
        ],
    }
    metadata = parse_probe(payload, 4096)
    assert metadata.duration_seconds == 12.5
    assert metadata.width == 1920
    assert metadata.height == 1080
    assert metadata.has_audio is True
    assert metadata.fps == pytest.approx(29.97, rel=1e-3)


def test_parse_probe_rejects_audio_only_media() -> None:
    with pytest.raises(MediaToolError, match="video stream"):
        parse_probe({"format": {"duration": "4"}, "streams": [{"codec_type": "audio"}]}, 100)

