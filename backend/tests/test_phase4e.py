import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.comparison import compare_versions, comparison_csv, comparison_json
from app.critic import run_render_critic
from app.database import Repository
from app.providers import FunctionCall, ModelTurn, ProviderError
from app.render_evidence import extract_render_evidence
from app.review_loop import run_bounded_post_render_review
from app.schemas import (
    AgentPlanResult, AgentTimelineClip, PostRenderReviewRequest,
    ComparisonRequest, CreativeBrief, CritiqueDecision, EvaluationMetrics,
    MediaAsset, MediaMetadata, ModelUsage, OutputShotEvidence, RenderCritique,
    RenderEvidence, RenderFrameEvidence, RenderResult, TimelineClip, TraceEvent,
    TrailerVariationPreset, TrailerVersion, ValidationReport,
)


NOW = datetime.now(timezone.utc)


def render_result(identifier: str = "render", *, valid: bool = True) -> RenderResult:
    return RenderResult(
        id=identifier, asset_id="asset", status="complete" if valid else "failed",
        output_url=f"/media/outputs/{identifier}.mp4",
        timeline=[TimelineClip(source_asset_id="asset", source_start_seconds=0, source_end_seconds=3, order=0, shot_id="shot-1")],
        validation=ValidationReport(passed=valid, checks=[]), trace=[], created_at=NOW,
        metrics=EvaluationMetrics(
            render_success=valid, output_duration_error_seconds=0,
            timeline_constraint_violations=0 if valid else 1, processing_latency_seconds=1,
        ),
    )


def evidence(render_id: str = "render") -> RenderEvidence:
    return RenderEvidence(
        id=f"evidence-{render_id}", render_id=render_id, duration_seconds=3,
        width=1280, height=720, aspect_ratio=1.7778, has_audio=True,
        integrated_loudness_lufs=-16, peak_audio_db=-1,
        sampled_frames=[RenderFrameEvidence(timestamp_seconds=0.5, frame_url="/frame.jpg", brightness=0.5)],
        output_shots=[OutputShotEvidence(start_seconds=0, end_seconds=3, duration_seconds=3, frame_url="/shot.jpg")],
        shot_count=1, mean_shot_duration_seconds=3, unique_source_shots=1,
        repeated_source_clips=0, source_diversity_ratio=1, black_frame_count=0,
        frozen_frame_count=0, unintended_black_frame_count=0,
        unintended_frozen_frame_count=0, dialogue_segments_retained=0,
        subtitle_cue_count=0, subtitle_timing_violations=0, source_mappings=[],
        processing_latency_seconds=0.1, created_at=NOW,
    )


class CriticProvider:
    provider_name = "fixture_critic"
    model = "fixture"

    def __init__(self, decision: str = "accept"):
        self.turn = 0
        self.decision = decision

    def planner_turn(self, **_):
        self.turn += 1
        if self.turn == 1:
            calls = [
                FunctionCall("m", "inspect_render_measurements", "{}"),
                FunctionCall("v", "inspect_visual_samples", "{}"),
                FunctionCall("s", "inspect_source_mappings", "{}"),
                FunctionCall("b", "inspect_creative_brief", "{}"),
            ]
        else:
            calls = [FunctionCall("submit", "submit_render_critique", json.dumps({
                "decision": self.decision,
                "summary": "The trailer is technically valid and the opening is measurable.",
                "observations": [{
                    "category": "opening_hook", "observation": "Opening uses one sustained shot.",
                    "evidence_refs": ["shot:0", "frame:0"], "severity": "minor",
                    "suggested_revision": "Keep it concise or add variety if evidence permits."
                }],
                "category_scores": {"opening_hook": 7},
            }))]
        return ModelTurn(
            response_id=f"turn-{self.turn}", function_calls=calls, output_text="",
            usage=ModelUsage(input_tokens=10, output_tokens=5, total_tokens=15), latency_seconds=0.01,
        )


def critique_for(render_id: str, decision: CritiqueDecision) -> RenderCritique:
    provider = CriticProvider(decision.value)
    return run_render_critic(evidence(render_id), CreativeBrief(), provider)


def version(identifier: str = "v1", *, valid: bool = True, reference: bool = False) -> TrailerVersion:
    return TrailerVersion(
        id=identifier, project_id="project", asset_id="asset", name=identifier,
        preset=TrailerVariationPreset.CINEMATIC, render=render_result(f"render-{identifier}", valid=valid),
        evidence=evidence(f"render-{identifier}"), is_reference=reference,
        created_at=NOW, updated_at=NOW,
    )


def test_structured_critic_uses_render_evidence_and_accepts() -> None:
    result = run_render_critic(evidence(), CreativeBrief(), CriticProvider())
    assert result.decision == CritiqueDecision.ACCEPT
    assert result.usage.total_tokens == 30
    assert len(result.tool_trace) == 4


def test_critic_rejects_provider_failure() -> None:
    class Failed(CriticProvider):
        def planner_turn(self, **_):
            raise ProviderError("fixture failure")
    with pytest.raises(ProviderError, match="fixture failure"):
        run_render_critic(evidence(), CreativeBrief(), Failed())


def test_critic_receives_rendered_contact_sheet_as_image(tmp_path):
    sheet = tmp_path / "contact-sheet.jpg"
    sheet.write_bytes(b"fixture image bytes")

    class ImageCheckingProvider(CriticProvider):
        def planner_turn(self, **kwargs):
            if self.turn == 1:
                messages = kwargs["tool_outputs"]
                images = [
                    item for message in messages for item in message.get("content", [])
                    if item["type"] == "input_image"
                ]
                assert len(images) == 1
                assert images[0]["image_url"].startswith("data:image/jpeg;base64,")
            return super().planner_turn(**kwargs)

    result = run_render_critic(evidence(), CreativeBrief(), ImageCheckingProvider(), contact_sheet=sheet)
    assert result.decision == CritiqueDecision.ACCEPT


def test_bounded_revision_accepts_valid_candidate() -> None:
    initial = version()
    calls = []
    def critic(item, _):
        decision = CritiqueDecision.REVISE if item.id == "v1" else CritiqueDecision.ACCEPT
        return critique_for(item.render.id, decision)
    def revise(_, __, attempt):
        calls.append(attempt)
        return version("v2")
    best, history = run_bounded_post_render_review(initial, lambda item: evidence(item.render.id), critic, revise)
    assert best.id == "v2"
    assert len(history) == 2
    assert calls == [1]


def test_invalid_revision_is_rejected_and_previous_render_is_preserved() -> None:
    initial = version()
    best, history = run_bounded_post_render_review(
        initial, lambda item: evidence(item.render.id),
        lambda item, _: critique_for(item.render.id, CritiqueDecision.REVISE),
        lambda *_: version("invalid", valid=False),
    )
    assert best.id == "v1"
    assert len(history) == 1
    assert "preserved" in history[0].selection_rationale.lower()


def test_version_persistence_and_cached_evidence_reuse(tmp_path: Path) -> None:
    repository = Repository(tmp_path / "db.sqlite")
    repository.initialize()
    saved = version()
    repository.save_version(saved)
    repository.save_render_evidence(saved.evidence)
    assert repository.get_version(saved.id) == saved
    assert repository.list_versions("project") == [saved]
    assert repository.get_render_evidence(saved.render.id) == saved.evidence


def test_reference_isolation_and_comparison_exports_do_not_invent_metrics() -> None:
    agent = version("agent")
    reference = version("reference", reference=True)
    request = ComparisonRequest(version_ids=[agent.id, reference.id])
    result = compare_versions([agent, reference], request)
    assert result.rows[0].unique_source_shots == 1
    assert result.rows[1].kind == "official_reference"
    assert result.rows[1].unique_source_shots is None
    assert "official_reference" in comparison_json(result)
    assert "version_id,name,kind" in comparison_csv(result)


@pytest.mark.parametrize("valid_revision", [True, False])
def test_review_endpoint_preserves_original_and_uses_cached_analysis(tmp_path, monkeypatch, valid_revision):
    from app import main
    from app.config import Settings

    repository = Repository(tmp_path / "db.sqlite")
    repository.initialize()
    settings = Settings(data_dir=tmp_path)
    original = version()
    plan = AgentPlanResult(
        id="plan", asset_id="asset", provider="fixture_planner", model="fixture", status="valid",
        creative_brief=CreativeBrief(), overall_strategy="Fixture strategy",
        clips=[AgentTimelineClip(
            source_asset_id="asset", source_start_seconds=0, source_end_seconds=3,
            narrative_purpose="Opening", selection_evidence=["shot-1"],
        )],
        validation=ValidationReport(passed=True, checks=[]), tool_trace=[],
        usage=ModelUsage(), processing_latency_seconds=0, created_at=NOW,
    )
    original = original.model_copy(update={"plan": plan, "creative_brief": plan.creative_brief})
    repository.save_version(original)
    for test_version in (original, version("revision")):
        repository.save_render_evidence(test_version.evidence)
    monkeypatch.setattr(repository, "get_video_analysis", lambda _: "cached structural")
    monkeypatch.setattr(repository, "get_semantic_analysis", lambda _: "cached semantic")
    calls = []

    def provider(*_, **__):
        fixture = CriticProvider("revise" if not calls else "accept")
        calls.append(fixture)
        return fixture

    def revise(request, context, *_, **__):
        assert context.structural == "cached structural"
        assert context.semantic == "cached semantic"
        assert context.post_render_critique.decision == CritiqueDecision.REVISE
        assert context.post_render_evidence.render_id == original.render.id
        return [plan.model_copy(update={
            "id": "revision", "validation": ValidationReport(passed=valid_revision, checks=[]),
        })]

    monkeypatch.setattr(main, "OpenAICompatibleProvider", provider)
    monkeypatch.setattr(main, "run_agent_revision_loop", revise)
    monkeypatch.setattr(main, "create_timeline_render", lambda *_, **__: version("revision").render)
    selected = main.autonomous_post_render_review(original.id, PostRenderReviewRequest(), settings, repository)
    versions = repository.list_versions(original.project_id)
    assert repository.get_version(original.id).render == original.render
    assert len(versions) == (2 if valid_revision else 1)
    assert (selected.parent_version_id == original.id) == valid_revision
    assert selected.render.validation.passed
    assert len(calls) == (3 if valid_revision else 2)


def test_reference_version_cannot_reach_critic(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from app import main
    from app.config import Settings

    repository = Repository(tmp_path / "db.sqlite")
    repository.initialize()
    reference = version("reference", reference=True)
    repository.save_version(reference)
    monkeypatch.setattr(main, "OpenAICompatibleProvider", lambda *_, **__: pytest.fail("Reference reached provider"))
    with pytest.raises(HTTPException, match="comparison-only"):
        main.critique_version(reference.id, Settings(data_dir=tmp_path), repository)


@pytest.mark.skipif(
    os.environ.get("RUN_MEDIA_INTEGRATION") != "1",
    reason="Set RUN_MEDIA_INTEGRATION=1 for actual rendered-output evidence extraction.",
)
def test_real_rendered_output_evidence_extraction(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    assert ffmpeg and ffprobe
    output = tmp_path / "render.mp4"
    subprocess.run([
        ffmpeg, "-hide_banner", "-y", "-f", "lavfi", "-i",
        "testsrc2=size=320x180:rate=30:duration=3", "-f", "lavfi", "-i",
        "sine=frequency=220:sample_rate=48000:duration=3", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(output),
    ], check=True, capture_output=True)
    found = extract_render_evidence(
        render_result(), output, tmp_path / "frames", ffmpeg, ffprobe, sample_count=5
    )
    assert found.duration_seconds == pytest.approx(3, abs=0.2)
    assert found.has_audio
    assert found.shot_count >= 1
    assert len(found.sampled_frames) == 5
    assert found.contact_sheet_url is not None
    assert found.integrated_loudness_lufs is not None
    sheet = tmp_path / "frames" / "render-render" / "contact-sheet.jpg"
    assert sheet.stat().st_size > 0
    review = run_render_critic(found, CreativeBrief(), CriticProvider(), contact_sheet=sheet)
    assert review.render_id == found.render_id
    assert review.decision == CritiqueDecision.ACCEPT
