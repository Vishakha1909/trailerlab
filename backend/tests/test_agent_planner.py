import json
from datetime import datetime, timezone

import pytest

from app.agent_tools import AgentEvidenceContext, execute_evidence_tool, parse_tool_arguments
from app.planner import run_agent_planner, run_agent_revision_loop
from app.providers import FunctionCall, InvalidProviderOutput, ModelTurn, ProviderError
from app.schemas import (
    AgentPlanRequest,
    CreativeBrief,
    ModelUsage,
    QualityWarning,
    SemanticVideoAnalysis,
    ShotObservation,
    ShotSegment,
    Transcript,
    TranscriptSegment,
    VideoAnalysis,
)


class ScriptedProvider:
    provider_name = "scripted"
    model = "scripted-model"

    def __init__(self, invalid_range: bool = False):
        self.turn = 0
        self.invalid_range = invalid_range

    def planner_turn(self, **_: object) -> ModelTurn:
        self.turn += 1
        if self.turn == 1:
            calls = [
                FunctionCall("brief", "get_creative_brief", "{}"),
                FunctionCall("shots", "get_shot_observations", '{"shot_ids":[],"minimum_intensity":0,"limit":20}'),
                FunctionCall("transcript", "search_transcript", '{"query":"","start_seconds":null,"end_seconds":null,"limit":12}'),
            ]
        else:
            end = 5 if self.invalid_range else 2
            payload = {
                "overall_strategy": "Establish the setting, then increase visual energy.",
                "clips": [
                    {
                        "shot_id": "shot-1",
                        "source_start_seconds": 0,
                        "source_end_seconds": end,
                        "narrative_purpose": "Establish the visible environment.",
                        "selection_evidence": ["shot-1 setting observation"],
                        "source_audio_policy": "preserve_dialogue",
                        "selected_dialogue_segment_ids": [],
                    },
                    {
                        "shot_id": "shot-2",
                        "source_start_seconds": 2,
                        "source_end_seconds": 4,
                        "narrative_purpose": "Close with increased visible activity.",
                        "selection_evidence": ["shot-2 intensity observation"],
                        "source_audio_policy": "preserve_dialogue",
                        "selected_dialogue_segment_ids": [],
                    },
                ],
            }
            calls = [FunctionCall("submit", "submit_edit_plan", json.dumps(payload))]
        return ModelTurn(
            response_id=f"response-{self.turn}",
            function_calls=calls,
            output_text="",
            usage=ModelUsage(input_tokens=10, output_tokens=5, total_tokens=15),
            latency_seconds=0.01,
        )


class FailingProvider(ScriptedProvider):
    def planner_turn(self, **_: object) -> ModelTurn:
        raise ProviderError("provider unavailable")


class RevisionProvider(ScriptedProvider):
    def planner_turn(self, **_: object) -> ModelTurn:
        self.turn += 1
        if self.turn == 1:
            calls = [
                FunctionCall("revision", "get_revision_context", "{}"),
                FunctionCall("brief", "get_creative_brief", "{}"),
                FunctionCall("shots", "get_shot_observations", '{"shot_ids":[],"minimum_intensity":0,"limit":20}'),
                FunctionCall("transcript", "search_transcript", '{"query":"","start_seconds":null,"end_seconds":null,"limit":12}'),
            ]
        else:
            payload = {
                "overall_strategy": "Correct the invalid source range while preserving the visual build.",
                "clips": [
                    {
                        "shot_id": "shot-1", "source_start_seconds": 0, "source_end_seconds": 2,
                        "narrative_purpose": "Establish the visible environment.",
                        "selection_evidence": ["shot-1 setting observation"],
                        "source_audio_policy": "preserve_dialogue",
                        "selected_dialogue_segment_ids": [],
                    },
                    {
                        "shot_id": "shot-2", "source_start_seconds": 2, "source_end_seconds": 4,
                        "narrative_purpose": "Close with increased visible activity.",
                        "selection_evidence": ["shot-2 intensity observation"],
                        "source_audio_policy": "preserve_dialogue",
                        "selected_dialogue_segment_ids": [],
                    },
                ],
            }
            calls = [FunctionCall("submit-revision", "submit_edit_plan", json.dumps(payload))]
        return ModelTurn(
            response_id=f"revision-{self.turn}", function_calls=calls, output_text="",
            usage=ModelUsage(input_tokens=8, output_tokens=4, total_tokens=12), latency_seconds=0.01,
        )


class DialogueCorrectionProvider(ScriptedProvider):
    def planner_turn(self, **_: object) -> ModelTurn:
        self.turn += 1
        if self.turn == 1:
            calls = [
                FunctionCall("brief", "get_creative_brief", "{}"),
                FunctionCall("shots", "get_shot_observations", '{"shot_ids":[],"minimum_intensity":0,"limit":20}'),
                FunctionCall("transcript", "search_transcript", '{"query":"","start_seconds":null,"end_seconds":null,"limit":12}'),
            ]
        else:
            retain_dialogue = self.turn >= 3
            payload = {
                "overall_strategy": "Use varied imagery and retain one complete important dialogue line.",
                "clips": [
                    {
                        "shot_id": "shot-1",
                        "source_start_seconds": 0,
                        "source_end_seconds": 2,
                        "narrative_purpose": "Open with a complete spoken setup.",
                        "selection_evidence": ["shot-1", "dialogue-1"],
                        "source_audio_policy": "preserve_selected_dialogue" if retain_dialogue else "mute_source_audio",
                        "selected_dialogue_segment_ids": ["dialogue-1"] if retain_dialogue else [],
                    },
                    {
                        "shot_id": "shot-2",
                        "source_start_seconds": 2,
                        "source_end_seconds": 4,
                        "narrative_purpose": "Close with increased visual activity.",
                        "selection_evidence": ["shot-2"],
                        "source_audio_policy": "mute_source_audio",
                        "selected_dialogue_segment_ids": [],
                    },
                ],
            }
            calls = [FunctionCall(f"submit-{self.turn}", "submit_edit_plan", json.dumps(payload))]
        return ModelTurn(
            response_id=f"dialogue-{self.turn}", function_calls=calls, output_text="",
            usage=ModelUsage(input_tokens=8, output_tokens=4, total_tokens=12), latency_seconds=0.01,
        )


class MultiTrackProvider(ScriptedProvider):
    def planner_turn(self, **_: object) -> ModelTurn:
        self.turn += 1
        if self.turn == 1:
            calls = [
                FunctionCall("brief", "get_creative_brief", "{}"),
                FunctionCall("shots", "get_shot_observations", '{"shot_ids":[],"minimum_intensity":0,"limit":20}'),
                FunctionCall("transcript", "search_transcript", '{"query":"","start_seconds":null,"end_seconds":null,"limit":12}'),
            ]
        else:
            payload = {
                "overall_strategy": "Use a cross-dissolve and let the complete spoken setup lead the second visual.",
                "clips": [
                    {
                        "shot_id": "shot-1", "source_start_seconds": 0, "source_end_seconds": 2,
                        "narrative_purpose": "Establish the environment.", "selection_evidence": ["shot-1"],
                        "source_audio_policy": "mute_source_audio", "selected_dialogue_segment_ids": [],
                        "transition_to_next": {"kind": "cross_dissolve", "duration_seconds": 0.5},
                    },
                    {
                        "shot_id": "shot-2", "source_start_seconds": 2, "source_end_seconds": 4,
                        "narrative_purpose": "Raise visual intensity.", "selection_evidence": ["shot-2"],
                        "source_audio_policy": "mute_source_audio", "selected_dialogue_segment_ids": [],
                        "transition_to_next": {"kind": "hard_cut", "duration_seconds": 0},
                    },
                ],
                "dialogue_track": [
                    {
                        "id": "dialogue-j", "transcript_segment_id": "dialogue-1",
                        "source_start_seconds": 0.3, "source_end_seconds": 1.7,
                        "timeline_start_seconds": 0.05, "linked_visual_clip_order": 1,
                        "edit_kind": "j_cut", "fade_in_seconds": 0.04,
                        "fade_out_seconds": 0.08, "gain": 1,
                    }
                ],
                "soundtrack_track": None,
            }
            calls = [FunctionCall("submit-multitrack", "submit_edit_plan", json.dumps(payload))]
        return ModelTurn(
            response_id=f"multitrack-{self.turn}", function_calls=calls, output_text="",
            usage=ModelUsage(input_tokens=10, output_tokens=8, total_tokens=18), latency_seconds=0.01,
        )


def context() -> AgentEvidenceContext:
    now = datetime.now(timezone.utc)
    shots = [
        ShotSegment(id="shot-1", index=0, start_seconds=0, end_seconds=2, duration_seconds=2, representative_time_seconds=1, frame_url="/1.jpg", brightness=0.4, motion_intensity=0.1),
        ShotSegment(id="shot-2", index=1, start_seconds=2, end_seconds=4, duration_seconds=2, representative_time_seconds=3, frame_url="/2.jpg", brightness=0.6, motion_intensity=0.8),
    ]
    structural = VideoAnalysis(asset_id="asset", detector="fixture", shot_count=2, shots=shots, processing_latency_seconds=0, created_at=now)
    semantic = SemanticVideoAnalysis(
        asset_id="asset",
        provider="fixture",
        model="fixture",
        observations=[
            ShotObservation(shot_id=shot.id, start_seconds=shot.start_seconds, end_seconds=shot.end_seconds, frame_url=shot.frame_url, visible_entities=["person"], setting="visible room", observable_actions=["walking"], visual_mood=["tense"], intensity=0.3 + index * 0.5, narrative_functions=["setup" if index == 0 else "climax"], confidence=0.9)
            for index, shot in enumerate(shots)
        ],
        processing_latency_seconds=0,
        usage=ModelUsage(),
        created_at=now,
    )
    transcript = Transcript(asset_id="asset", language="en", provider="fixture", model="fixture", full_text="", has_speech=False, segments=[], processing_latency_seconds=0, created_at=now)
    return AgentEvidenceContext(brief=CreativeBrief(duration_seconds=4), structural=structural, semantic=semantic, transcript=transcript, music=None)


def dialogue_context() -> AgentEvidenceContext:
    evidence = context()
    now = datetime.now(timezone.utc)
    evidence.transcript = Transcript(
        asset_id="asset",
        language="en",
        provider="fixture",
        model="fixture",
        full_text="This place changes everything.",
        has_speech=True,
        segments=[
            TranscriptSegment(
                id="dialogue-1",
                start_seconds=0.3,
                end_seconds=1.7,
                text="This place changes everything.",
                sentence_complete=True,
                cut_safe_after=True,
            )
        ],
        processing_latency_seconds=0,
        created_at=now,
    )
    return evidence


def test_tool_call_validation_rejects_unknown_and_malformed_calls() -> None:
    with pytest.raises(InvalidProviderOutput, match="unknown tool"):
        parse_tool_arguments("delete_video", "{}")
    with pytest.raises(InvalidProviderOutput, match="Invalid arguments"):
        parse_tool_arguments("search_transcript", "not-json")


def test_shot_search_applies_source_window_before_limit() -> None:
    name = "get_shot_observations"
    arguments = parse_tool_arguments(
        name,
        '{"shot_ids":[],"minimum_intensity":0,"limit":1,"start_seconds":2,"end_seconds":3}',
    )
    result = execute_evidence_tool(name, arguments, context())
    assert [shot["shot_id"] for shot in result["observations"]] == ["shot-2"]

    with pytest.raises(InvalidProviderOutput, match="End time must follow start time"):
        parse_tool_arguments(
            name,
            '{"shot_ids":[],"minimum_intensity":0,"limit":1,"start_seconds":3,"end_seconds":2}',
        )


def test_agent_planner_uses_tools_and_returns_valid_edl() -> None:
    request = AgentPlanRequest(asset_id="asset", creative_brief=context().brief)
    result = run_agent_planner(request, context(), ScriptedProvider())
    assert result.status == "valid"
    assert len(result.clips) == 2
    assert [call.tool_name for call in result.tool_trace] == [
        "get_creative_brief",
        "get_shot_observations",
        "search_transcript",
        "submit_edit_plan",
    ]
    assert result.usage.total_tokens == 30


def test_agent_generated_edl_is_independently_invalidated() -> None:
    request = AgentPlanRequest(asset_id="asset", creative_brief=context().brief)
    result = run_agent_planner(request, context(), ScriptedProvider(invalid_range=True))
    assert result.status == "invalid"
    assert any(not check.passed for check in result.validation.checks)


def test_rejected_dialogue_plan_can_be_corrected_inside_bounded_tool_loop() -> None:
    evidence = dialogue_context()
    request = AgentPlanRequest(asset_id="asset", creative_brief=evidence.brief)
    result = run_agent_planner(request, evidence, DialogueCorrectionProvider())

    assert result.status == "valid"
    submissions = [call for call in result.tool_trace if call.tool_name == "submit_edit_plan"]
    assert [call.status for call in submissions] == ["rejected", "complete"]
    assert "1 deterministic failures" in submissions[0].output_summary
    assert result.clips[0].selected_dialogue_segment_ids == ["dialogue-1"]


def test_zero_duration_fade_is_rejected_and_corrected_inside_tool_loop() -> None:
    class FadeCorrectionProvider(ScriptedProvider):
        def planner_turn(self, **kwargs: object) -> ModelTurn:
            turn = super().planner_turn(**kwargs)
            if self.turn == 2:
                call = turn.function_calls[0]
                payload = json.loads(call.arguments)
                payload["clips"][1]["transition_to_next"] = {
                    "kind": "fade_to_black", "duration_seconds": 0,
                }
                turn.function_calls[0] = FunctionCall(call.call_id, call.name, json.dumps(payload))
            if self.turn == 3:
                outputs = kwargs["tool_outputs"]
                assert isinstance(outputs, list)
                rejection = json.loads(outputs[0]["output"])
                assert rejection["accepted"] is False
                assert "Visual fades and dissolves require a positive duration" in rejection["error"]
            return turn

    evidence = context()
    request = AgentPlanRequest(asset_id="asset", creative_brief=evidence.brief)
    result = run_agent_planner(request, evidence, FadeCorrectionProvider(), max_steps=3)

    assert result.status == "valid"
    submissions = [call for call in result.tool_trace if call.tool_name == "submit_edit_plan"]
    assert [call.status for call in submissions] == ["rejected", "complete"]


def test_agent_can_submit_evidence_grounded_j_cut_and_visual_transition() -> None:
    evidence = dialogue_context()
    evidence.brief = CreativeBrief(duration_seconds=3.5)
    request = AgentPlanRequest(asset_id="asset", creative_brief=evidence.brief)
    result = run_agent_planner(request, evidence, MultiTrackProvider())

    assert result.status == "valid"
    assert result.multi_track_timeline is not None
    assert result.multi_track_timeline.video_track[0].transition_to_next.kind == "cross_dissolve"
    assert result.multi_track_timeline.dialogue_track[0].edit_kind == "j_cut"


def test_provider_failure_is_not_replaced_with_a_baseline() -> None:
    request = AgentPlanRequest(asset_id="asset", creative_brief=context().brief)
    with pytest.raises(ProviderError, match="provider unavailable"):
        run_agent_planner(request, context(), FailingProvider())


def test_invalid_plan_is_revised_with_structured_validation_context() -> None:
    evidence = context()
    request = AgentPlanRequest(asset_id="asset", creative_brief=evidence.brief)
    invalid = run_agent_planner(request, evidence, ScriptedProvider(invalid_range=True))
    invalid.validation.warnings.append(QualityWarning(
        name="low_source_footage_diversity",
        message="Too little source diversity.",
        actual="1 unique source",
        suggestion="Use another valid shot when feasible.",
    ))
    attempts = run_agent_revision_loop(
        request,
        evidence,
        RevisionProvider(),
        invalid,
        user_feedback="Keep the crescendo but fix every failed check.",
        max_attempts=2,
    )
    assert len(attempts) == 1
    revised = attempts[0]
    assert revised.status == "valid"
    assert revised.parent_plan_id == invalid.id
    assert revised.revision_number == 1
    assert revised.revision_feedback.startswith("Keep the crescendo")
    assert revised.tool_trace[0].tool_name == "get_revision_context"
    assert "1 quality warnings" in revised.tool_trace[0].output_summary

