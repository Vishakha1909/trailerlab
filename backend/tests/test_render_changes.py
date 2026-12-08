import hashlib
import json
import os

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import main
from app.config import Settings, get_settings
from app.database import Repository, utcnow
from app.media import probe_media
from app.providers import FunctionCall, MissingProviderKey, ModelTurn
from app.schemas import (
    CreateVersionRequest, CreativeBrief, MediaAsset, ModelUsage, MultiTrackTimeline, RenderChangeRequest,
    SemanticVideoAnalysis, ShotObservation, ShotSegment, TimelineClip, TimelineRenderRequest, TitleCard, VideoAnalysis,
)
from app.transcription import empty_transcript
from evaluation.run_baseline_evaluation import generate_video


def test_change_feedback_rejects_blank_and_trims_text():
    with pytest.raises(ValidationError):
        RenderChangeRequest(feedback="   ")
    assert RenderChangeRequest(feedback="  Replace the opening.  ").feedback == "Replace the opening."


class RenderChangeFixture:
    provider_name = "fixture_provider"
    model = "fixture_change_planner"

    def __init__(self, replacement_start=6):
        self.replacement_start = replacement_start
        self.turn = 0

    def planner_turn(self, **kwargs):
        self.turn += 1
        if self.turn == 1:
            assert "Preserve all clips" in kwargs["instructions"]
            tools = {
                "get_revision_context": {},
                "get_creative_brief": {},
                "get_shot_observations": {"shot_ids": [], "minimum_intensity": 0, "limit": 20},
                "search_transcript": {"query": "", "start_seconds": None, "end_seconds": None, "limit": 10},
            }
            calls = [FunctionCall(tool, tool, json.dumps(args)) for tool, args in tools.items()]
        else:
            context = json.loads(kwargs["tool_outputs"][0]["output"])
            assert context["user_feedback"] == "Replace the opening with the color bars."
            assert context["only_edit_clip_number"] == 1
            assert context["prior_clips"][1]["source_start_seconds"] == 3
            assert context["prior_multi_track_timeline"]["title_cards"][0]["font_size"] == 85
            starts = [self.replacement_start, 9]
            clips = [{
                "shot_id": str(start // 3), "source_start_seconds": start, "source_end_seconds": start + 2,
                "source_audio_policy": "mute_source_audio", "selected_dialogue_segment_ids": [],
                "narrative_purpose": "Select a supported test shot.", "selection_evidence": [str(start // 3)],
            } for start in starts]
            calls = [FunctionCall("submit", "submit_edit_plan", json.dumps({
                "overall_strategy": "Show the color bars in the opening.", "clips": clips,
            }))]
        return ModelTurn(
            response_id=f"fixture-{self.turn}", function_calls=calls, output_text="",
            usage=ModelUsage(), latency_seconds=0,
        )


@pytest.mark.skipif(os.getenv("RUN_MEDIA_INTEGRATION") != "1", reason="Requires real FFmpeg rendering")
def test_request_changes_from_valid_render_and_keep_rest(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path, _env_file=None)
    settings.ensure_directories()
    repository = Repository(settings.database_path)
    repository.initialize()
    source = settings.upload_dir / "source.mp4"
    generate_video(source, settings.ffmpeg_binary)
    now = utcnow()
    repository.add_asset(MediaAsset(
        id="asset", original_name=source.name, media_url="/media/uploads/source.mp4",
        metadata=probe_media(source, settings.ffprobe_binary), created_at=now,
    ), source)
    ranges = [(0, 3), (3, 6), (6, 9), (9, 12)]
    shots = [ShotSegment(
        id=str(index), index=index, start_seconds=start, end_seconds=end, duration_seconds=end - start,
        representative_time_seconds=start + 1, frame_url="/frame.jpg", brightness=0.4, motion_intensity=0.1,
    ) for index, (start, end) in enumerate(ranges)]
    repository.save_video_analysis(VideoAnalysis(
        asset_id="asset", detector="fixture", shots=shots, shot_count=len(shots),
        processing_latency_seconds=0, created_at=now,
    ))
    repository.save_semantic_analysis(SemanticVideoAnalysis(
        asset_id="asset", provider="fixture_provider", model="fixture_vision",
        observations=[ShotObservation(
            shot_id=shot.id, start_seconds=shot.start_seconds, end_seconds=shot.end_seconds,
            frame_url=shot.frame_url, setting="Synthetic test pattern", intensity=0.3, confidence=1,
        ) for shot in shots], processing_latency_seconds=0, usage=ModelUsage(), created_at=now,
    ))
    repository.save_transcript(empty_transcript("asset"))
    clips = [TimelineClip(
        source_asset_id="asset", source_start_seconds=start, source_end_seconds=start + 2,
        order=index, shot_id=str(index), source_audio_policy="mute_source_audio",
    ) for index, start in enumerate((0, 3))]
    timeline = MultiTrackTimeline(video_track=clips, title_cards=[
        TitleCard(id="title", text="Fixture", start_seconds=3.4, end_seconds=4, font_size=85, placement="closing"),
    ])
    original_render = main.create_timeline_render(TimelineRenderRequest(
        asset_id="asset", multi_track_timeline=timeline, normalize_loudness=False,
        dialogue_preference="music_only",
    ), settings, repository)
    assert original_render.validation.passed
    original = main.create_version(CreateVersionRequest(
        project_id="project", asset_id="asset", name="Original", render=original_render,
        creative_brief=CreativeBrief(duration_seconds=4, dialogue_preference="music_only"),
    ), settings, repository)
    original_path = settings.output_dir / original_render.output_url.split("/")[-1]
    original_hash = hashlib.sha256(original_path.read_bytes()).hexdigest()
    monkeypatch.setitem(main.app.dependency_overrides, get_settings, lambda: settings)
    monkeypatch.setitem(main.app.dependency_overrides, main.get_repository, lambda: repository)
    monkeypatch.setattr(main, "OpenAICompatibleProvider", lambda *args, **kwargs: RenderChangeFixture())
    client = TestClient(main.app)
    endpoint = f"/api/versions/{original.id}/request-changes"
    payload = {"feedback": "Replace the opening with the color bars.", "clip_index": 0}
    response = client.post(endpoint, json=payload)
    assert response.status_code == 201, response.text
    child = repository.get_version(response.json()["id"])
    assert child.parent_version_id == original.id
    assert child.requested_change == payload["feedback"]
    assert child.render.validation.passed
    assert child.evidence.render_id == child.render.id
    assert child.render.timeline[0].source_start_seconds == 6
    assert child.render.timeline[1] == original_render.timeline[1]
    assert child.render.multi_track_timeline.title_cards == timeline.title_cards
    assert child.render.output_metadata.duration_seconds == pytest.approx(original_render.output_metadata.duration_seconds, abs=0.05)
    revised_path = settings.output_dir / child.render.output_url.split("/")[-1]
    assert revised_path.is_file()
    assert hashlib.sha256(revised_path.read_bytes()).hexdigest() != original_hash
    assert hashlib.sha256(original_path.read_bytes()).hexdigest() == original_hash
    comparison = client.post("/api/comparisons", json={"version_ids": [original.id, child.id]})
    assert comparison.status_code == 200
    assert all(row["duration_seconds"] is not None for row in comparison.json()["rows"])

    monkeypatch.setattr(main, "OpenAICompatibleProvider", lambda *args, **kwargs: RenderChangeFixture(replacement_start=0))
    unchanged = client.post(endpoint, json=payload)
    assert unchanged.status_code == 422
    assert "did not replace" in unchanged.json()["detail"]

    def missing_key(*_args, **_kwargs):
        raise MissingProviderKey("Fixture key missing")

    monkeypatch.setattr(main, "OpenAICompatibleProvider", missing_key)
    assert client.post(endpoint, json=payload).status_code == 503
    assert len(repository.list_versions("project")) == 2
    assert repository.get_version(original.id) == original
