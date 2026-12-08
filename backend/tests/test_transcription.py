import pytest

from app.providers import ProviderError
from app.transcription import parse_transcription_response


def test_transcription_parser_marks_dialogue_boundaries() -> None:
    transcript = parse_transcription_response(
        "asset",
        {
            "language": "english",
            "text": "Wait for me. I am coming",
            "segments": [
                {"start": 0, "end": 1.2, "text": "Wait for me.", "avg_logprob": -0.1},
                {"start": 1.25, "end": 2.5, "text": "I am coming", "avg_logprob": -0.2},
            ],
            "usage": {"type": "duration", "seconds": 3},
        },
        "test",
        "test-model",
        0.4,
    )
    assert transcript.has_speech is True
    assert transcript.segments[0].cut_safe_after is True
    assert transcript.segments[1].sentence_complete is False
    assert transcript.usage_seconds == 3


def test_transcription_parser_rejects_invalid_provider_timestamps() -> None:
    with pytest.raises(ProviderError, match="invalid timestamp"):
        parse_transcription_response(
            "asset",
            {"segments": [{"start": 2, "end": 1, "text": "broken"}]},
            "test",
            "test-model",
            0,
        )


def test_transcription_parser_handles_no_speech() -> None:
    transcript = parse_transcription_response(
        "asset",
        {"language": "english", "text": "", "segments": []},
        "test",
        "test-model",
        0.1,
    )
    assert transcript.has_speech is False
    assert transcript.segments == []

