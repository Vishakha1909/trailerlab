import json

import pytest

from app.config import Settings
from app.providers import InvalidProviderOutput, MissingProviderKey, OpenAICompatibleProvider
from app.schemas import ShotFrameSample, ShotSegment
from app.transcription import OpenAICompatibleTranscriber


def test_missing_model_api_key_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings(_env_file=None, model_api_key=None)
    with pytest.raises(MissingProviderKey, match="MODEL_API_KEY"):
        OpenAICompatibleProvider(settings)


def test_missing_transcription_api_key_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings(_env_file=None, transcription_api_key=None)
    with pytest.raises(MissingProviderKey, match="TRANSCRIPTION_API_KEY"):
        OpenAICompatibleTranscriber(settings)


def test_public_studio_cannot_use_configured_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-fallback-key")
    settings = Settings(
        _env_file=None, hosted_inference_enabled=False,
        model_api_key="test-model-key", transcription_api_key="test-transcription-key",
    )
    assert settings.resolved_model_api_key is None
    assert settings.resolved_transcription_api_key is None
    for provider in (OpenAICompatibleProvider, OpenAICompatibleTranscriber):
        with pytest.raises(MissingProviderKey, match="disabled"):
            provider(settings)


def test_invalid_vision_output_is_rejected(tmp_path) -> None:
    settings = Settings(_env_file=None, model_api_key="test")
    provider = OpenAICompatibleProvider(settings, model="vision-test")
    provider._post = lambda *_: (  # type: ignore[method-assign]
        {"id": "resp", "output_text": '{"setting": 42}', "usage": {}},
        0.01,
    )
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"not-decoded-by-mocked-provider")
    shot = ShotSegment(
        id="shot",
        index=0,
        start_seconds=0,
        end_seconds=2,
        duration_seconds=2,
        representative_time_seconds=1,
        frame_url="/frame.jpg",
        brightness=0.5,
        motion_intensity=0.2,
    )
    with pytest.raises(InvalidProviderOutput, match="invalid structured output"):
        provider.analyze_shot(frame, shot)


def test_vision_receives_timestamped_frames_in_order(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = OpenAICompatibleProvider(Settings(_env_file=None, model_api_key="test"))
    for name in ("early.jpg", "middle.jpg", "late.jpg"):
        (tmp_path / name).write_bytes(b"fixture-no-hosted-call")
    shot = ShotSegment(
        id="shot", index=0, start_seconds=0, end_seconds=3, duration_seconds=3,
        representative_time_seconds=1.5, frame_url="/middle.jpg", brightness=.3, motion_intensity=.2,
        additional_frames=[ShotFrameSample(time_seconds=2.6, frame_url="/late.jpg"),
                           ShotFrameSample(time_seconds=.4, frame_url="/early.jpg")],
    )

    def inspect_request(_, payload):
        content = payload["input"][0]["content"]
        assert [item["text"] for item in content if item["type"] == "input_text"][1:] == [
            "Source frame at 0.400s.", "Source frame at 1.500s.", "Source frame at 2.600s.",
        ]
        assert sum(item["type"] == "input_image" for item in content) == 3
        return {"output_text": json.dumps({
            "visible_entities": [], "setting": "room", "observable_actions": [], "visual_mood": [],
            "intensity": .2, "narrative_functions": [], "confidence": .8, "uncertainty": None,
        })}, .01

    monkeypatch.setattr(provider, "_post", inspect_request)
    assert provider.analyze_shot(tmp_path / "middle.jpg", shot)[0].shot_id == shot.id

