import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .providers import InvalidProviderOutput
from .shot_sampling import sample_shots_by_time
from .validation import near_duplicate_shots
from .schemas import (
    AgentPlanResult,
    CreativeBrief,
    DialogueEditKind,
    MusicAnalysis,
    RenderCritique,
    RenderEvidence,
    SemanticVideoAnalysis,
    SourceAccent,
    SourceAudioPolicy,
    TextPosition,
    TitleCardPlacement,
    VisualTransition,
    Transcript,
    VideoAnalysis,
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EmptyArgs(StrictModel):
    pass


class TranscriptSearchArgs(StrictModel):
    query: str = Field(max_length=120)
    start_seconds: float | None = Field(ge=0)
    end_seconds: float | None = Field(ge=0)
    limit: int = Field(ge=1, le=30)


class ShotSearchArgs(StrictModel):
    shot_ids: list[str] = Field(max_length=30)
    minimum_intensity: float = Field(ge=0, le=1)
    limit: int = Field(ge=1, le=40)
    start_seconds: float | None = Field(default=None, ge=0)
    end_seconds: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def ordered_window(self) -> "ShotSearchArgs":
        if self.start_seconds is not None and self.end_seconds is not None:
            if self.end_seconds <= self.start_seconds:
                raise ValueError("End time must follow start time.")
        return self


class MusicFeatureArgs(StrictModel):
    start_seconds: float = Field(ge=0)
    end_seconds: float | None = Field(ge=0)


class ProposedClip(StrictModel):
    shot_id: str
    source_start_seconds: float = Field(ge=0)
    source_end_seconds: float = Field(gt=0)
    narrative_purpose: str = Field(min_length=3, max_length=500)
    selection_evidence: list[str] = Field(min_length=1, max_length=12)
    music_cue_id: str | None = None
    source_audio_policy: SourceAudioPolicy
    selected_dialogue_segment_ids: list[str] = Field(max_length=20)
    transition_to_next: VisualTransition = Field(default_factory=VisualTransition)

    @model_validator(mode="after")
    def valid_range(self) -> "ProposedClip":
        if self.source_end_seconds <= self.source_start_seconds:
            raise ValueError("Clip end must follow its start.")
        return self


class ProposedDialogueTrackClip(StrictModel):
    id: str
    transcript_segment_id: str
    source_start_seconds: float = Field(ge=0)
    source_end_seconds: float = Field(gt=0)
    timeline_start_seconds: float = Field(ge=0)
    linked_visual_clip_order: int | None = Field(default=None, ge=0)
    edit_kind: DialogueEditKind = DialogueEditKind.SYNCHRONOUS
    fade_in_seconds: float = Field(default=0.04, ge=0, le=3)
    fade_out_seconds: float = Field(default=0.08, ge=0, le=3)
    gain: float = Field(default=1, ge=0, le=2)

    @model_validator(mode="after")
    def valid_dialogue_range(self) -> "ProposedDialogueTrackClip":
        if self.source_end_seconds <= self.source_start_seconds:
            raise ValueError("Dialogue source end must follow source start.")
        return self


class ProposedSoundtrackTrack(StrictModel):
    timeline_start_seconds: float = Field(default=0, ge=0)
    timeline_end_seconds: float | None = Field(default=None, gt=0)
    volume: float = Field(default=0.35, ge=0, le=1)
    ducked_volume: float = Field(default=0.12, ge=0, le=1)
    fade_in_seconds: float = Field(default=0.5, ge=0, le=5)
    fade_out_seconds: float = Field(default=0.8, ge=0, le=5)
    loop: bool = True


class ProposedTitleCard(StrictModel):
    id: str
    text: str = Field(min_length=1, max_length=240)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    placement: TitleCardPlacement
    position: TextPosition = TextPosition.CENTER
    fade_in_seconds: float = Field(default=0.25, ge=0, le=2)
    fade_out_seconds: float = Field(default=0.25, ge=0, le=2)
    evidence_refs: list[str] = Field(min_length=1, max_length=12)


class ProposedTextOverlay(StrictModel):
    id: str
    text: str = Field(min_length=1, max_length=240)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    position: TextPosition = TextPosition.BOTTOM
    fade_in_seconds: float = Field(default=0.15, ge=0, le=2)
    fade_out_seconds: float = Field(default=0.15, ge=0, le=2)
    evidence_refs: list[str] = Field(min_length=1, max_length=12)


class SubmitPlanArgs(StrictModel):
    overall_strategy: str = Field(min_length=10, max_length=1200)
    clips: list[ProposedClip] = Field(min_length=1, max_length=40)
    dialogue_track: list[ProposedDialogueTrackClip] = Field(default_factory=list, max_length=40)
    source_accents: list[SourceAccent] = Field(default_factory=list, max_length=4)
    soundtrack_track: ProposedSoundtrackTrack | None = None
    title_cards: list[ProposedTitleCard] = Field(default_factory=list, max_length=20)
    text_overlays: list[ProposedTextOverlay] = Field(default_factory=list, max_length=40)


class RevisionContextArgs(StrictModel):
    pass


TOOL_MODELS: dict[str, type[BaseModel]] = {
    "get_creative_brief": EmptyArgs,
    "search_transcript": TranscriptSearchArgs,
    "get_shot_observations": ShotSearchArgs,
    "get_music_features": MusicFeatureArgs,
    "submit_edit_plan": SubmitPlanArgs,
    "get_revision_context": RevisionContextArgs,
}


TOOL_DESCRIPTIONS = {
    "get_creative_brief": "Retrieve the complete validated creative brief and editing constraints.",
    "search_transcript": "Retrieve timestamped dialogue segments, stable segment IDs, complete-boundary metadata, creative-brief dialogue preference, and available per-clip source-audio policies. Use an empty query to inspect all dialogue.",
    "get_shot_observations": "Retrieve timestamped VLM shot observations and structural visual features. Set start_seconds and end_seconds to look up shots overlapping a source-time window. Query different windows to reach footage beyond the first page.",
    "get_music_features": "Retrieve soundtrack build, break, and impact cues plus beats, onsets, and energy in source-score time. A selected cue ID can anchor a key visual cut.",
    "submit_edit_plan": "Submit the final evidence-grounded multi-track trailer plan, including visual transitions, complete dialogue, J/L-cut relationships, soundtrack fades, and optional evidence-cited title cards or overlays. Never invent dialogue or unsupported narrative claims.",
    "get_revision_context": "Retrieve the prior edit plan, its deterministic validation failures, and optional user feedback.",
}


def _strict_schema(model: type[BaseModel]) -> dict[str, object]:
    schema = model.model_json_schema()
    schema.pop("title", None)
    return schema


def planner_tool_definitions(revision: bool = False) -> list[dict[str, object]]:
    names = [
        "get_creative_brief", "search_transcript", "get_shot_observations",
        "get_music_features", "submit_edit_plan",
    ]
    if revision:
        names.insert(1, "get_revision_context")
    return [
        {
            "type": "function",
            "name": name,
            "description": TOOL_DESCRIPTIONS[name],
            "strict": False,
            "parameters": _strict_schema(model),
        }
        for name in names
        for model in [TOOL_MODELS[name]]
    ]


@dataclass
class AgentEvidenceContext:
    brief: CreativeBrief
    structural: VideoAnalysis
    semantic: SemanticVideoAnalysis
    transcript: Transcript | None
    music: MusicAnalysis | None
    source_has_audio: bool = False
    previous_plan: AgentPlanResult | None = None
    revision_feedback: str = ""
    post_render_critique: RenderCritique | None = None
    post_render_evidence: RenderEvidence | None = None
    requested_render_change: bool = False
    requested_clip_index: int | None = None


def parse_tool_arguments(name: str, raw_arguments: str) -> BaseModel:
    model = TOOL_MODELS.get(name)
    if model is None:
        raise InvalidProviderOutput(f"Planner requested unknown tool '{name}'.")
    try:
        payload = json.loads(raw_arguments)
        if not isinstance(payload, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        return model.model_validate(payload)
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        raise InvalidProviderOutput(f"Invalid arguments for tool '{name}': {exc}") from exc


def execute_evidence_tool(name: str, arguments: BaseModel, context: AgentEvidenceContext) -> dict[str, Any]:
    if name == "get_creative_brief":
        return {**context.brief.model_dump(mode="json"), "source_has_audio": context.source_has_audio}
    if name == "get_revision_context":
        if context.previous_plan is None:
            raise InvalidProviderOutput("Revision context was requested without a prior plan.")
        return {
            "prior_plan_id": context.previous_plan.id,
            "prior_strategy": context.previous_plan.overall_strategy,
            "prior_clips": [clip.model_dump(mode="json") for clip in context.previous_plan.clips],
            "prior_multi_track_timeline": (
                context.previous_plan.multi_track_timeline.model_dump(mode="json")
                if context.previous_plan.multi_track_timeline is not None
                else None
            ),
            "failed_checks": [
                check.model_dump(mode="json")
                for check in context.previous_plan.validation.checks
                if not check.passed
            ],
            "quality_warnings": [
                warning.model_dump(mode="json")
                for warning in context.previous_plan.validation.warnings
            ],
            "user_feedback": context.revision_feedback,
            **({
                "user_requested_render_change": True,
                "only_edit_clip_number": (
                    context.requested_clip_index + 1 if context.requested_clip_index is not None else None
                ),
            } if context.requested_render_change else {}),
            "post_render_critique": (
                context.post_render_critique.model_dump(
                    mode="json", exclude={"category_scores", "tool_trace", "usage"}
                )
                if context.post_render_critique else None
            ),
            "post_render_measurements": (
                context.post_render_evidence.model_dump(mode="json", exclude={"sampled_frames"})
                if context.post_render_evidence else None
            ),
        }
    if name == "search_transcript":
        assert isinstance(arguments, TranscriptSearchArgs)
        has_speech = bool(context.transcript and context.transcript.has_speech)
        retention_requirement = {
            "preference": context.brief.dialogue_preference.value,
            "must_preserve_complete_segment": (
                has_speech
                and context.brief.dialogue_preference.value == "preserve_important_dialogue"
            ),
            "instructions": (
                "Retain at least one complete returned segment. A retaining clip must fully contain the "
                "segment timestamps and use preserve_dialogue, or use preserve_selected_dialogue with "
                "that segment ID. Other clips may explicitly mute source audio."
                if has_speech and context.brief.dialogue_preference.value == "preserve_important_dialogue"
                else "Every clip must explicitly mute source audio."
                if context.brief.dialogue_preference.value == "music_only"
                else "Dialogue may be selectively retained, but every retained segment must be complete."
            ),
        }
        if context.transcript is None or not context.transcript.has_speech:
            return {
                "has_speech": False,
                "language": "en",
                "segments": [],
                "dialogue_preference": context.brief.dialogue_preference.value,
                "source_audio_policy_options": [policy.value for policy in SourceAudioPolicy],
                "retention_requirement": retention_requirement,
            }
        query = arguments.query.casefold().strip()
        segments = []
        for segment in context.transcript.segments:
            if arguments.start_seconds is not None and segment.end_seconds < arguments.start_seconds:
                continue
            if arguments.end_seconds is not None and segment.start_seconds > arguments.end_seconds:
                continue
            searchable = f"{segment.text} {segment.translated_text or ''}".casefold()
            if query and query not in searchable:
                continue
            segments.append(segment.model_dump(mode="json"))
            if len(segments) >= arguments.limit:
                break
        return {
            "has_speech": context.transcript.has_speech,
            "language": context.transcript.language,
            "segments": segments,
            "dialogue_preference": context.brief.dialogue_preference.value,
            "source_audio_policy_options": [policy.value for policy in SourceAudioPolicy],
            "retention_requirement": retention_requirement,
        }
    if name == "get_shot_observations":
        assert isinstance(arguments, ShotSearchArgs)
        requested = set(arguments.shot_ids)
        structural_by_id = {shot.id: shot for shot in context.structural.shots}
        similar_shots = near_duplicate_shots(context.structural)
        matched = []
        for observation in context.semantic.observations:
            if requested and observation.shot_id not in requested:
                continue
            if arguments.start_seconds is not None and observation.end_seconds <= arguments.start_seconds:
                continue
            if arguments.end_seconds is not None and observation.start_seconds >= arguments.end_seconds:
                continue
            if observation.intensity < arguments.minimum_intensity:
                continue
            matched.append(observation)
        matched.sort(key=lambda observation: observation.start_seconds)
        selected = sample_shots_by_time(
            matched, arguments.limit, lambda observation: (observation.start_seconds + observation.end_seconds) / 2,
        )
        observations = []
        for observation in selected:
            shot = structural_by_id.get(observation.shot_id)
            observations.append(
                {
                    **observation.model_dump(mode="json"),
                    "brightness": shot.brightness if shot else None,
                    "motion_intensity": shot.motion_intensity if shot else None,
                    "additional_frame_times": [sample.time_seconds for sample in shot.additional_frames] if shot else [],
                    "visually_similar_shot_ids": similar_shots.get(observation.shot_id, [])[:8],
                }
            )
        return {
            "shot_count": len(context.semantic.observations),
            "matched_shot_count": len(matched),
            "observations": observations,
        }
    if name == "get_music_features":
        assert isinstance(arguments, MusicFeatureArgs)
        if context.music is None:
            return {"available": False}
        end = arguments.end_seconds if arguments.end_seconds is not None else context.music.duration_seconds
        return {
            "available": True,
            "duration_seconds": context.music.duration_seconds,
            "tempo_bpm": context.music.tempo_bpm,
            "is_silent": context.music.is_silent,
            "music_cues": [
                cue.model_dump(mode="json") for cue in context.music.music_cues
                if arguments.start_seconds <= cue.time_seconds <= end
            ],
            "beats": [value for value in context.music.beat_timestamps if arguments.start_seconds <= value <= end],
            "onsets": [value for value in context.music.onset_timestamps if arguments.start_seconds <= value <= end],
            "rms_energy": [
                point.model_dump(mode="json")
                for point in context.music.rms_energy
                if arguments.start_seconds <= point.time_seconds <= end
            ][:: max(1, len(context.music.rms_energy) // 100)],
        }
    if name == "submit_edit_plan":
        assert isinstance(arguments, SubmitPlanArgs)
        return arguments.model_dump(mode="json")
    raise InvalidProviderOutput(f"Planner requested unknown tool '{name}'.")

