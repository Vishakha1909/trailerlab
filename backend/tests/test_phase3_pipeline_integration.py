import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.agent_tools import AgentEvidenceContext
from app.media import probe_media, require_binary
from app.music_analysis import analyze_music
from app.planner import run_agent_planner, run_agent_revision_loop
from app.providers import FunctionCall, ModelTurn
from app.renderer import render_timeline
from app.schemas import (
    AgentPlanRequest,
    AspectRatio,
    CreativeBrief,
    ModelUsage,
    SemanticVideoAnalysis,
    ShotObservation,
    ValidationCheck,
    ValidationReport,
)
from app.transcription import empty_transcript
from app.video_analysis import analyze_video
from evaluation.run_baseline_evaluation import generate_click_track, generate_video


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_MEDIA_INTEGRATION") != "1",
    reason="Set RUN_MEDIA_INTEGRATION=1 to run the real Phase 3 rendering pipeline.",
)


class FixturePlannerProvider:
    """Explicit test fixture only; production never substitutes this for hosted inference."""

    provider_name = "fixture_provider"
    model = "fixture_planner"

    def __init__(self, shot_ids: list[str]):
        self.shot_ids = shot_ids
        self.turn = 0

    def planner_turn(self, **_: object) -> ModelTurn:
        self.turn += 1
        if self.turn == 1:
            calls = [
                FunctionCall("brief", "get_creative_brief", "{}"),
                FunctionCall("shots", "get_shot_observations", '{"shot_ids":[],"minimum_intensity":0,"limit":20}'),
                FunctionCall("speech", "search_transcript", '{"query":"","start_seconds":null,"end_seconds":null,"limit":12}'),
                FunctionCall("music", "get_music_features", '{"start_seconds":0,"end_seconds":8}'),
            ]
        else:
            clips = []
            durations = [3, 3, 2]
            starts = [0, 3, 6]
            for index, duration in enumerate(durations):
                clips.append(
                    {
                        "shot_id": self.shot_ids[index],
                        "source_start_seconds": starts[index],
                        "source_end_seconds": starts[index] + duration,
                        "narrative_purpose": ["Establish the space.", "Increase visible activity.", "Finish on graphic contrast."][index],
                        "selection_evidence": [f"fixture observation for {self.shot_ids[index]}"],
                        "source_audio_policy": "preserve_dialogue",
                        "selected_dialogue_segment_ids": [],
                    }
                )
            calls = [
                FunctionCall(
                    "submit",
                    "submit_edit_plan",
                    json.dumps({"overall_strategy": "Build from a quiet establishing image toward stronger visible contrast.", "clips": clips}),
                )
            ]
        return ModelTurn(
            response_id=f"fixture-{self.turn}",
            function_calls=calls,
            output_text="",
            usage=ModelUsage(input_tokens=20, output_tokens=10, total_tokens=30),
            latency_seconds=0.01,
        )


class FixtureRevisionProvider(FixturePlannerProvider):
    def planner_turn(self, **_: object) -> ModelTurn:
        self.turn += 1
        if self.turn == 1:
            calls = [
                FunctionCall("revision", "get_revision_context", "{}"),
                FunctionCall("brief-r", "get_creative_brief", "{}"),
                FunctionCall("shots-r", "get_shot_observations", '{"shot_ids":[],"minimum_intensity":0,"limit":20}'),
                FunctionCall("speech-r", "search_transcript", '{"query":"","start_seconds":null,"end_seconds":null,"limit":12}'),
                FunctionCall("music-r", "get_music_features", '{"start_seconds":0,"end_seconds":8}'),
            ]
        else:
            clips = [
                {
                    "shot_id": self.shot_ids[index],
                    "source_start_seconds": start,
                    "source_end_seconds": start + duration,
                    "narrative_purpose": purpose,
                    "selection_evidence": [f"fixture observation for {self.shot_ids[index]}"],
                    "source_audio_policy": "preserve_dialogue",
                    "selected_dialogue_segment_ids": [],
                }
                for index, (start, duration, purpose) in enumerate([
                    (0, 3, "Establish the space."),
                    (3, 3, "Increase visible activity."),
                    (6, 2, "Finish on graphic contrast."),
                ])
            ]
            calls = [FunctionCall("submit-r", "submit_edit_plan", json.dumps({
                "overall_strategy": "Correct the failed plan while preserving its visible escalation.",
                "clips": clips,
            }))]
        return ModelTurn(
            response_id=f"fixture-revision-{self.turn}", function_calls=calls, output_text="",
            usage=ModelUsage(input_tokens=20, output_tokens=10, total_tokens=30), latency_seconds=0.01,
        )


def test_agent_plan_renders_through_real_ffmpeg_pipeline(tmp_path: Path) -> None:
    ffmpeg = require_binary(os.getenv("FFMPEG_BINARY", "ffmpeg"))
    ffprobe = os.getenv("FFPROBE_BINARY", "ffprobe")
    source = tmp_path / "source.mp4"
    soundtrack = tmp_path / "music.wav"
    output = tmp_path / "agent-trailer.mp4"
    generate_video(source, ffmpeg)
    generate_click_track(soundtrack)
    metadata = probe_media(source, ffprobe)
    structural = analyze_video("asset", source, metadata.duration_seconds, tmp_path / "frames", ffmpeg)
    music = analyze_music(soundtrack)
    now = datetime.now(timezone.utc)
    semantic = SemanticVideoAnalysis(
        asset_id="asset",
        provider="fixture_provider",
        model="fixture_vision",
        observations=[
            ShotObservation(
                shot_id=shot.id,
                start_seconds=shot.start_seconds,
                end_seconds=shot.end_seconds,
                frame_url=shot.frame_url,
                visible_entities=["geometric video pattern"],
                setting="synthetic test frame",
                observable_actions=["pattern changes"],
                visual_mood=["graphic"],
                intensity=min(1, 0.2 + shot.index * 0.2),
                narrative_functions=["setup" if shot.index == 0 else "escalation"],
                confidence=1,
            )
            for shot in structural.shots
        ],
        processing_latency_seconds=0,
        usage=ModelUsage(),
        created_at=now,
    )
    brief = CreativeBrief(duration_seconds=8, genre="graphic suspense")
    context = AgentEvidenceContext(
        brief=brief,
        structural=structural,
        semantic=semantic,
        transcript=empty_transcript("asset"),
        music=music,
    )
    plan = run_agent_planner(
        AgentPlanRequest(asset_id="asset", creative_brief=brief, soundtrack_id="music"),
        context,
        FixturePlannerProvider([shot.id for shot in structural.shots]),
    )
    assert plan.status == "valid"
    assert len(plan.tool_trace) == 5

    invalid = plan.model_copy(update={
        "id": "invalid-fixture-plan",
        "status": "invalid",
        "validation": ValidationReport(passed=False, checks=[ValidationCheck(
            name="fixture_failure", passed=False, expected="corrected timeline", actual="fixture failure",
        )]),
    })
    revisions = run_agent_revision_loop(
        AgentPlanRequest(asset_id="asset", creative_brief=brief, soundtrack_id="music"),
        context,
        FixtureRevisionProvider([shot.id for shot in structural.shots]),
        invalid,
        user_feedback="Preserve the escalation and correct the failure.",
        max_attempts=2,
    )
    plan = revisions[-1]
    assert plan.status == "valid"
    assert plan.parent_plan_id == invalid.id
    assert plan.tool_trace[0].tool_name == "get_revision_context"

    render_timeline(
        source,
        output,
        plan.clips,
        AspectRatio.LANDSCAPE,
        source_has_audio=True,
        preserve_source_audio=True,
        ffmpeg_binary=ffmpeg,
        soundtrack=soundtrack,
    )
    rendered = probe_media(output, ffprobe)
    assert rendered.duration_seconds == pytest.approx(8, abs=0.25)
    assert (rendered.width, rendered.height) == (1280, 720)
    assert rendered.has_audio is True
