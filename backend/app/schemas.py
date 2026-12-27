from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator


class AspectRatio(StrEnum):
    LANDSCAPE = "16:9"
    PORTRAIT = "9:16"
    SQUARE = "1:1"


class ExportPreset(StrEnum):
    CUSTOM = "custom"
    CINEMATIC_TRAILER = "cinematic_trailer"
    VERTICAL_TEASER = "vertical_teaser"
    SQUARE_PROMO = "square_promo"


class FramingMode(StrEnum):
    FIT = "fit"
    FILL = "fill"


class CropAnchor(StrEnum):
    CENTER = "center"
    TOP = "top"
    BOTTOM = "bottom"
    LEFT = "left"
    RIGHT = "right"


class SubtitleMode(StrEnum):
    NONE = "none"
    ORIGINAL = "original"
    ENGLISH = "english"
    BILINGUAL = "bilingual"


class TextPosition(StrEnum):
    TOP = "top"
    CENTER = "center"
    BOTTOM = "bottom"


class TitleCardPlacement(StrEnum):
    OPENING = "opening"
    INTERMEDIATE = "intermediate"
    CLOSING = "closing"


class PlanSource(StrEnum):
    BASELINE_A = "baseline_a"
    BASELINE_B = "baseline_b"
    AGENT = "agent"


class AudioMixMode(StrEnum):
    FIXED = "fixed"
    DIALOGUE_DUCKING = "dialogue_ducking"


class SourceAudioPolicy(StrEnum):
    PRESERVE_DIALOGUE = "preserve_dialogue"
    MUTE_SOURCE_AUDIO = "mute_source_audio"
    PRESERVE_SELECTED_DIALOGUE = "preserve_selected_dialogue"


class DialoguePreference(StrEnum):
    PRESERVE_IMPORTANT_DIALOGUE = "preserve_important_dialogue"
    SELECTIVE_DIALOGUE = "selective_dialogue"
    MUSIC_ONLY = "music_only"


class VisualTransitionKind(StrEnum):
    HARD_CUT = "hard_cut"
    CROSS_DISSOLVE = "cross_dissolve"
    FADE_TO_BLACK = "fade_to_black"
    FADE_FROM_BLACK = "fade_from_black"


class DialogueEditKind(StrEnum):
    SYNCHRONOUS = "synchronous"
    J_CUT = "j_cut"
    L_CUT = "l_cut"
    OVERLAY = "overlay"


class JobKind(StrEnum):
    VIDEO_ANALYSIS = "video_analysis"
    EVIDENCE_ANALYSIS = "evidence_analysis"
    TIMELINE_RENDER = "timeline_render"


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"


class BackgroundJob(BaseModel):
    id: str
    kind: JobKind
    state: JobState
    progress: float = Field(ge=0, le=1)
    stage: str
    message: str
    asset_id: str
    result: dict[str, object] | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class VideoAnalysisJobRequest(BaseModel):
    asset_id: str
    force: bool = False


class EvidenceAnalysisJobRequest(BaseModel):
    asset_id: str
    force: bool = False
    language: str = Field(default="auto", min_length=2, max_length=16)
    translate_to_english: bool = True


class MediaStream(BaseModel):
    index: int
    codec_type: str
    codec_name: str | None = None
    width: int | None = None
    height: int | None = None
    sample_rate: int | None = None


class MediaMetadata(BaseModel):
    duration_seconds: float = Field(gt=0)
    size_bytes: int = Field(ge=0)
    format_name: str | None = None
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float | None = Field(default=None, gt=0)
    has_audio: bool
    streams: list[MediaStream]


class MediaAsset(BaseModel):
    id: str
    original_name: str
    media_url: str
    metadata: MediaMetadata
    created_at: datetime


class ShotFrameSample(BaseModel):
    time_seconds: float = Field(ge=0)
    frame_url: str


class ShotSegment(BaseModel):
    id: str
    index: int = Field(ge=0)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    duration_seconds: float = Field(gt=0)
    representative_time_seconds: float = Field(ge=0)
    frame_url: str
    brightness: float = Field(ge=0, le=1)
    motion_intensity: float = Field(ge=0, le=1)
    additional_frames: list[ShotFrameSample] = Field(default_factory=list, max_length=2)
    appearance_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{16}$")

    @model_validator(mode="after")
    def valid_range(self) -> "ShotSegment":
        if self.end_seconds <= self.start_seconds:
            raise ValueError("Shot end must follow its start.")
        return self


class VideoAnalysis(BaseModel):
    asset_id: str
    detector: str
    shot_count: int = Field(ge=1)
    shots: list[ShotSegment]
    processing_latency_seconds: float = Field(ge=0)
    created_at: datetime


class TranscriptSegment(BaseModel):
    id: str
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    text: str = Field(min_length=1)
    translated_text: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    sentence_complete: bool
    cut_safe_after: bool

    @model_validator(mode="after")
    def valid_timestamp_range(self) -> "TranscriptSegment":
        if self.end_seconds <= self.start_seconds:
            raise ValueError("Transcript segment end must follow its start.")
        return self


class Transcript(BaseModel):
    asset_id: str
    language: str
    requested_language: str = "auto"
    translated_language: str | None = None
    provider: str
    model: str
    full_text: str
    translated_full_text: str | None = None
    has_speech: bool
    segments: list[TranscriptSegment]
    processing_latency_seconds: float = Field(ge=0)
    usage_seconds: float | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    created_at: datetime


class ShotObservation(BaseModel):
    shot_id: str
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    frame_url: str
    visible_entities: list[str] = Field(default_factory=list, max_length=20)
    setting: str
    observable_actions: list[str] = Field(default_factory=list, max_length=12)
    visual_mood: list[str] = Field(default_factory=list, max_length=10)
    intensity: float = Field(ge=0, le=1)
    narrative_functions: list[str] = Field(default_factory=list, max_length=8)
    confidence: float = Field(ge=0, le=1)
    uncertainty: str | None = None

    @model_validator(mode="after")
    def valid_observation_range(self) -> "ShotObservation":
        if self.end_seconds <= self.start_seconds:
            raise ValueError("Observation end must follow its start.")
        return self


class ModelUsage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)


class SemanticVideoAnalysis(BaseModel):
    asset_id: str
    provider: str
    model: str
    observations: list[ShotObservation]
    processing_latency_seconds: float = Field(ge=0)
    usage: ModelUsage
    created_at: datetime


class FeaturePoint(BaseModel):
    time_seconds: float = Field(ge=0)
    value: float


class MusicCue(BaseModel):
    id: str
    kind: Literal["build", "break", "impact"]
    time_seconds: float = Field(ge=0)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(ge=0)
    change_db: float


class MusicAnalysis(BaseModel):
    duration_seconds: float = Field(gt=0)
    tempo_bpm: float = Field(ge=0)
    beat_timestamps: list[float]
    onset_timestamps: list[float]
    waveform: list[FeaturePoint]
    rms_energy: list[FeaturePoint]
    processing_latency_seconds: float = Field(ge=0)
    is_silent: bool = False
    music_cues: list[MusicCue] = Field(default_factory=list)


class MusicAsset(BaseModel):
    id: str
    original_name: str
    media_url: str
    analysis: MusicAnalysis
    created_at: datetime


class RenderRequest(BaseModel):
    asset_id: str
    start_seconds: float = Field(default=0, ge=0)
    duration_seconds: float = Field(default=10, ge=1, le=60)
    aspect_ratio: AspectRatio = AspectRatio.LANDSCAPE


class TimelineClip(BaseModel):
    source_asset_id: str
    source_start_seconds: float = Field(ge=0)
    source_end_seconds: float = Field(gt=0)
    order: int = Field(default=0, ge=0)
    shot_id: str | None = None
    music_cue_id: str | None = None
    label: str | None = None
    source_audio_policy: SourceAudioPolicy = SourceAudioPolicy.PRESERVE_DIALOGUE
    selected_dialogue_segment_ids: list[str] = Field(default_factory=list, max_length=20)
    transition_to_next: "VisualTransition" = Field(default_factory=lambda: VisualTransition())

    @model_validator(mode="after")
    def end_must_follow_start(self) -> "TimelineClip":
        if self.source_end_seconds <= self.source_start_seconds:
            raise ValueError("source_end_seconds must be after source_start_seconds")
        if (
            self.source_audio_policy != SourceAudioPolicy.PRESERVE_SELECTED_DIALOGUE
            and self.selected_dialogue_segment_ids
        ):
            raise ValueError("Selected dialogue IDs require preserve_selected_dialogue audio policy.")
        return self

    @property
    def duration_seconds(self) -> float:
        return self.source_end_seconds - self.source_start_seconds


class VisualTransition(BaseModel):
    kind: VisualTransitionKind = VisualTransitionKind.HARD_CUT
    duration_seconds: float = Field(default=0, ge=0, le=3)

    @model_validator(mode="after")
    def valid_duration(self) -> "VisualTransition":
        if self.kind == VisualTransitionKind.HARD_CUT and self.duration_seconds != 0:
            raise ValueError("Hard cuts must have zero transition duration.")
        if self.kind != VisualTransitionKind.HARD_CUT and self.duration_seconds <= 0:
            raise ValueError("Visual fades and dissolves require a positive duration.")
        return self


class DialogueTrackClip(BaseModel):
    id: str
    source_asset_id: str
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
    def valid_dialogue_clip(self) -> "DialogueTrackClip":
        if self.source_end_seconds <= self.source_start_seconds:
            raise ValueError("Dialogue source end must follow source start.")
        if self.fade_in_seconds + self.fade_out_seconds > self.duration_seconds + 0.01:
            raise ValueError("Dialogue fades cannot exceed the dialogue duration.")
        return self

    @property
    def duration_seconds(self) -> float:
        return self.source_end_seconds - self.source_start_seconds

    @property
    def timeline_end_seconds(self) -> float:
        return self.timeline_start_seconds + self.duration_seconds


class SoundtrackTrack(BaseModel):
    soundtrack_id: str
    timeline_start_seconds: float = Field(default=0, ge=0)
    timeline_end_seconds: float | None = Field(default=None, gt=0)
    volume: float = Field(default=0.35, ge=0, le=1)
    ducked_volume: float = Field(default=0.12, ge=0, le=1)
    fade_in_seconds: float = Field(default=0.5, ge=0, le=5)
    fade_out_seconds: float = Field(default=0.8, ge=0, le=5)
    loop: bool = True

    @model_validator(mode="after")
    def valid_soundtrack_track(self) -> "SoundtrackTrack":
        if self.timeline_end_seconds is not None and self.timeline_end_seconds <= self.timeline_start_seconds:
            raise ValueError("Soundtrack end must follow its timeline start.")
        if self.ducked_volume > self.volume:
            raise ValueError("Ducked soundtrack volume cannot exceed normal volume.")
        return self


class ExtensionTrack(BaseModel):
    """Reserved envelope for track kinds not yet promoted to typed fields."""

    kind: str = Field(min_length=2, max_length=40)
    enabled: bool = True
    items: list[dict[str, object]] = Field(default_factory=list, max_length=200)


class SubtitleCue(BaseModel):
    id: str
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    original_text: str = Field(min_length=1, max_length=500)
    translated_text: str | None = Field(default=None, max_length=500)
    transcript_segment_id: str | None = None

    @model_validator(mode="after")
    def valid_subtitle_range(self) -> "SubtitleCue":
        if self.end_seconds <= self.start_seconds:
            raise ValueError("Subtitle end must follow its start.")
        return self


class SubtitleTrack(BaseModel):
    mode: SubtitleMode = SubtitleMode.NONE
    cues: list[SubtitleCue] = Field(default_factory=list, max_length=200)
    burn_in: bool = False
    position: TextPosition = TextPosition.BOTTOM
    font_family: str = Field(default="Segoe UI", min_length=1, max_length=80)
    font_size: int = Field(default=42, ge=16, le=96)
    text_color: str = Field(default="#FFFFFF", pattern=r"^#[0-9A-Fa-f]{6}$")
    outline_color: str = Field(default="#000000", pattern=r"^#[0-9A-Fa-f]{6}$")


class TitleCard(BaseModel):
    id: str
    text: str = Field(min_length=1, max_length=240)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    placement: TitleCardPlacement = TitleCardPlacement.INTERMEDIATE
    position: TextPosition = TextPosition.CENTER
    font_family: str = Field(default="Segoe UI", min_length=1, max_length=80)
    font_size: int = Field(default=64, ge=20, le=140)
    text_color: str = Field(default="#FFFFFF", pattern=r"^#[0-9A-Fa-f]{6}$")
    background_color: str = Field(default="#000000", pattern=r"^#[0-9A-Fa-f]{6}$")
    fade_in_seconds: float = Field(default=0.25, ge=0, le=2)
    fade_out_seconds: float = Field(default=0.25, ge=0, le=2)
    evidence_refs: list[str] = Field(default_factory=list, max_length=12)
    user_supplied: bool = True

    @model_validator(mode="after")
    def valid_title_card(self) -> "TitleCard":
        if self.end_seconds <= self.start_seconds:
            raise ValueError("Title-card end must follow its start.")
        if self.fade_in_seconds + self.fade_out_seconds > self.end_seconds - self.start_seconds + 0.01:
            raise ValueError("Title-card fades cannot exceed its duration.")
        if not self.user_supplied and not self.evidence_refs:
            raise ValueError("Agent-generated title cards require evidence references.")
        return self


class TextOverlay(BaseModel):
    id: str
    text: str = Field(min_length=1, max_length=240)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    position: TextPosition = TextPosition.BOTTOM
    font_family: str = Field(default="Segoe UI", min_length=1, max_length=80)
    font_size: int = Field(default=38, ge=14, le=110)
    text_color: str = Field(default="#FFFFFF", pattern=r"^#[0-9A-Fa-f]{6}$")
    fade_in_seconds: float = Field(default=0.15, ge=0, le=2)
    fade_out_seconds: float = Field(default=0.15, ge=0, le=2)
    evidence_refs: list[str] = Field(default_factory=list, max_length=12)
    user_supplied: bool = True

    @model_validator(mode="after")
    def valid_text_overlay(self) -> "TextOverlay":
        if self.end_seconds <= self.start_seconds:
            raise ValueError("Overlay end must follow its start.")
        if self.fade_in_seconds + self.fade_out_seconds > self.end_seconds - self.start_seconds + 0.01:
            raise ValueError("Overlay fades cannot exceed its duration.")
        if not self.user_supplied and not self.evidence_refs:
            raise ValueError("Agent-generated overlays require evidence references.")
        return self


class SourceAccent(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    shot_id: str = Field(min_length=1)
    source_start_seconds: float = Field(ge=0)
    source_end_seconds: float = Field(gt=0)
    timeline_start_seconds: float = Field(ge=0)
    gain: float = Field(default=0.25, gt=0, le=0.5)
    fade_in_seconds: float = Field(default=0.04, ge=0, le=0.5)
    fade_out_seconds: float = Field(default=0.08, ge=0, le=0.5)

    @property
    def duration_seconds(self) -> float:
        return self.source_end_seconds - self.source_start_seconds

    @property
    def timeline_end_seconds(self) -> float:
        return self.timeline_start_seconds + self.duration_seconds

    @model_validator(mode="after")
    def valid_trim(self) -> "SourceAccent":
        if not 0.15 <= round(self.duration_seconds, 6) <= 2:
            raise ValueError("An audio accent must last between 0.15 and 2 seconds.")
        if self.fade_in_seconds + self.fade_out_seconds > self.duration_seconds:
            raise ValueError("Audio accent fades must fit inside the accent.")
        return self


class MultiTrackTimeline(BaseModel):
    schema_version: int = Field(default=2, ge=2)
    video_track: list[TimelineClip] = Field(min_length=1, max_length=40)
    dialogue_track: list[DialogueTrackClip] = Field(default_factory=list, max_length=40)
    source_accents: list[SourceAccent] = Field(default_factory=list, max_length=4)
    soundtrack_track: SoundtrackTrack | None = None
    subtitle_track: SubtitleTrack | None = None
    title_cards: list[TitleCard] = Field(default_factory=list, max_length=20)
    text_overlays: list[TextOverlay] = Field(default_factory=list, max_length=40)
    extension_tracks: list[ExtensionTrack] = Field(default_factory=list, max_length=12)


class BaselineStrategy(StrEnum):
    A = "baseline_a"
    B = "baseline_b"


class NarrativePacing(StrEnum):
    SLOW_BUILD = "slow_build"
    STEADY = "steady"
    FAST = "fast"
    CRESCENDO = "crescendo"


class MusicSyncPreference(StrEnum):
    NONE = "none"
    SUBTLE = "subtle"
    STRONG = "strong"


class TimeRange(BaseModel):
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    reason: str | None = None

    @model_validator(mode="after")
    def valid_range(self) -> "TimeRange":
        if self.end_seconds <= self.start_seconds:
            raise ValueError("Excluded range end must follow its start.")
        return self


class CreativeBrief(BaseModel):
    duration_seconds: float = Field(default=15, ge=2, le=60)
    genre: str = Field(default="cinematic", min_length=2, max_length=60)
    desired_mood: list[str] = Field(default_factory=list, max_length=10)
    narrative_pacing: NarrativePacing = NarrativePacing.CRESCENDO
    important_themes: list[str] = Field(default_factory=list, max_length=10)
    important_visual_elements: list[str] = Field(default_factory=list, max_length=12)
    excluded_ranges: list[TimeRange] = Field(default_factory=list, max_length=20)
    music_sync_preference: MusicSyncPreference = MusicSyncPreference.SUBTLE
    dialogue_preference: DialoguePreference = DialoguePreference.PRESERVE_IMPORTANT_DIALOGUE
    aspect_ratio: AspectRatio = AspectRatio.LANDSCAPE
    subtitle_mode: SubtitleMode = SubtitleMode.NONE
    allow_title_cards: bool = True
    avoid_spoilers: bool = True
    use_each_shot_once: bool = False
    allow_source_accents: bool = False
    additional_instructions: str = Field(default="", max_length=1200)
    min_clip_duration_seconds: float = Field(default=0.8, ge=0.5, le=8)
    max_clip_duration_seconds: float = Field(default=5, ge=1, le=15)

    @model_validator(mode="after")
    def valid_clip_bounds(self) -> "CreativeBrief":
        if self.max_clip_duration_seconds < self.min_clip_duration_seconds:
            raise ValueError("Maximum clip duration must be at least the minimum.")
        return self


class BaselineRequest(BaseModel):
    asset_id: str
    target_duration_seconds: float = Field(default=15, ge=2, le=60)
    strategy: BaselineStrategy = BaselineStrategy.A
    soundtrack_id: str | None = None
    min_clip_duration_seconds: float = Field(default=1, ge=0.5, le=10)
    max_clip_duration_seconds: float = Field(default=5, ge=1, le=15)

    @model_validator(mode="after")
    def valid_clip_bounds(self) -> "BaselineRequest":
        if self.max_clip_duration_seconds < self.min_clip_duration_seconds:
            raise ValueError("Maximum clip duration must be at least the minimum.")
        if self.strategy == BaselineStrategy.B and not self.soundtrack_id:
            raise ValueError("Baseline B requires a soundtrack.")
        return self


class EditDecisionList(BaseModel):
    id: str
    asset_id: str
    strategy: BaselineStrategy
    target_duration_seconds: float
    actual_duration_seconds: float
    soundtrack_id: str | None = None
    clips: list[TimelineClip]
    multi_track_timeline: MultiTrackTimeline | None = None
    created_at: datetime


class RequiredClosingClip(BaseModel):
    source_asset_id: str = Field(min_length=1)
    source_start_seconds: float = Field(ge=0)
    source_end_seconds: float = Field(gt=0)

    @model_validator(mode="after")
    def valid_duration(self) -> "RequiredClosingClip":
        if not 0.5 <= self.source_end_seconds - self.source_start_seconds <= 15:
            raise ValueError("The closing source clip must last between 0.5 and 15 seconds.")
        return self


class PictureLock(BaseModel):
    render_id: str = Field(min_length=1)
    closing_clip: RequiredClosingClip | None = None


class TimelineRenderRequest(BaseModel):
    asset_id: str
    clips: list[TimelineClip] = Field(default_factory=list, max_length=40)
    multi_track_timeline: MultiTrackTimeline | None = None
    aspect_ratio: AspectRatio = AspectRatio.LANDSCAPE
    export_preset: ExportPreset = ExportPreset.CUSTOM
    framing_mode: FramingMode = FramingMode.FIT
    crop_anchor: CropAnchor = CropAnchor.CENTER
    soundtrack_id: str | None = None
    preserve_source_audio: bool = True
    soundtrack_volume: float = Field(default=0.35, ge=0, le=1)
    audio_mix_mode: AudioMixMode = AudioMixMode.DIALOGUE_DUCKING
    ducked_soundtrack_volume: float = Field(default=0.12, ge=0, le=1)
    normalize_loudness: bool = True
    target_loudness_lufs: float = Field(default=-16, ge=-24, le=-10)
    dialogue_preference: DialoguePreference | None = None
    strategy: PlanSource | None = None
    picture_lock: PictureLock | None = None
    use_each_shot_once: bool = False
    allow_source_accents: bool = False

    @model_validator(mode="after")
    def valid_audio_mix(self) -> "TimelineRenderRequest":
        if not self.clips and self.multi_track_timeline is None and self.picture_lock is None:
            raise ValueError("Provide legacy clips or a multi-track timeline.")
        if (
            self.audio_mix_mode == AudioMixMode.DIALOGUE_DUCKING
            and self.ducked_soundtrack_volume > self.soundtrack_volume
        ):
            raise ValueError("Ducked soundtrack volume cannot exceed its normal volume.")
        return self


class AgentTimelineClip(TimelineClip):
    narrative_purpose: str = Field(min_length=3, max_length=500)
    selection_evidence: list[str] = Field(min_length=1, max_length=12)


class AgentToolCall(BaseModel):
    sequence: int = Field(ge=1)
    call_id: str
    tool_name: str
    arguments: dict[str, object]
    status: str
    output_summary: str
    latency_seconds: float = Field(ge=0)


class AgentPlanRequest(BaseModel):
    asset_id: str
    creative_brief: CreativeBrief
    soundtrack_id: str | None = None


class AgentRevisionRequest(BaseModel):
    user_feedback: str = Field(default="", max_length=1200)
    max_attempts: int = Field(default=2, ge=1, le=3)


class AgentPlanResult(BaseModel):
    id: str
    asset_id: str
    source: PlanSource = PlanSource.AGENT
    provider: str
    model: str
    status: str
    creative_brief: CreativeBrief
    overall_strategy: str
    soundtrack_id: str | None = None
    clips: list[AgentTimelineClip]
    multi_track_timeline: MultiTrackTimeline | None = None
    validation: "ValidationReport"
    tool_trace: list[AgentToolCall]
    usage: ModelUsage
    processing_latency_seconds: float = Field(ge=0)
    parent_plan_id: str | None = None
    revision_number: int = Field(default=0, ge=0)
    revision_feedback: str = ""
    created_at: datetime


class ProviderStatus(BaseModel):
    picture_lock_available: bool = True
    hosted_inference_enabled: bool = True
    model_provider: str
    model_configured: bool
    vision_model: str
    planner_model: str
    critique_model: str | None = None
    transcription_provider: str
    transcription_configured: bool
    transcription_model: str


class EvaluationMetrics(BaseModel):
    render_success: bool
    output_duration_error_seconds: float = Field(ge=0)
    timeline_constraint_violations: int = Field(ge=0)
    cut_to_beat_alignment_error_seconds: float | None = Field(default=None, ge=0)
    processing_latency_seconds: float = Field(ge=0)
    integrated_loudness_lufs: float | None = None
    target_loudness_lufs: float | None = None
    loudness_target_error_lu: float | None = Field(default=None, ge=0)
    dialogue_ducking_ranges: int = Field(default=0, ge=0)


class ValidationCheck(BaseModel):
    name: str
    passed: bool
    expected: str
    actual: str


class QualityWarning(BaseModel):
    name: str
    message: str
    actual: str
    suggestion: str


class ValidationReport(BaseModel):
    passed: bool
    checks: list[ValidationCheck]
    warnings: list[QualityWarning] = Field(default_factory=list)


class TraceEvent(BaseModel):
    sequence: int
    stage: str
    status: str
    message: str
    created_at: datetime


class RenderResult(BaseModel):
    id: str
    asset_id: str
    status: str
    output_url: str | None = None
    subtitle_url: str | None = None
    timeline: list[TimelineClip]
    multi_track_timeline: MultiTrackTimeline | None = None
    output_metadata: MediaMetadata | None = None
    validation: ValidationReport
    trace: list[TraceEvent]
    created_at: datetime
    metrics: EvaluationMetrics | None = None
    render_settings: TimelineRenderRequest | None = None


class CritiqueSeverity(StrEnum):
    INFO = "info"
    MINOR = "minor"
    MAJOR = "major"
    CRITICAL = "critical"


class CritiqueDecision(StrEnum):
    ACCEPT = "accept"
    REVISE = "revise"


class TrailerVariationPreset(StrEnum):
    CINEMATIC = "cinematic_theatrical"
    ACTION = "action_teaser"
    EMOTIONAL = "emotional_character"
    SUSPENSE = "suspense_mystery"
    MUSIC_DRIVEN = "music_driven_promo"
    CUSTOM = "custom"


class RenderFrameEvidence(BaseModel):
    timestamp_seconds: float = Field(ge=0)
    frame_url: str
    brightness: float = Field(ge=0, le=1)
    frozen_from_previous: bool = False
    black_frame: bool = False
    intentional: bool = False


class OutputShotEvidence(BaseModel):
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    duration_seconds: float = Field(gt=0)
    frame_url: str


class RenderEvidence(BaseModel):
    id: str
    render_id: str
    duration_seconds: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    aspect_ratio: float = Field(gt=0)
    has_audio: bool
    integrated_loudness_lufs: float | None = None
    peak_audio_db: float | None = None
    sampled_frames: list[RenderFrameEvidence]
    contact_sheet_url: str | None = None
    output_shots: list[OutputShotEvidence]
    shot_count: int = Field(ge=1)
    mean_shot_duration_seconds: float = Field(gt=0)
    unique_source_shots: int | None = Field(default=None, ge=0)
    repeated_source_clips: int | None = Field(default=None, ge=0)
    source_diversity_ratio: float | None = Field(default=None, ge=0, le=1)
    black_frame_count: int = Field(ge=0)
    frozen_frame_count: int = Field(ge=0)
    unintended_black_frame_count: int = Field(ge=0)
    unintended_frozen_frame_count: int = Field(ge=0)
    dialogue_segments_retained: int | None = Field(default=None, ge=0)
    subtitle_cue_count: int = Field(ge=0)
    subtitle_timing_violations: int = Field(ge=0)
    beat_alignment_error_seconds: float | None = Field(default=None, ge=0)
    source_mappings: list[dict[str, object]] = Field(default_factory=list)
    processing_latency_seconds: float = Field(ge=0)
    created_at: datetime


class CritiqueObservation(BaseModel):
    category: str = Field(min_length=2, max_length=80)
    observation: str = Field(min_length=3, max_length=1000)
    evidence_refs: list[str] = Field(min_length=1, max_length=20)
    severity: CritiqueSeverity
    suggested_revision: str = Field(min_length=3, max_length=1000)


class RenderCritique(BaseModel):
    id: str
    render_id: str
    provider: str
    model: str
    decision: CritiqueDecision
    summary: str = Field(min_length=3, max_length=1600)
    observations: list[CritiqueObservation] = Field(min_length=1, max_length=30)
    category_scores: dict[str, float] = Field(default_factory=dict)
    usage: ModelUsage
    latency_seconds: float = Field(ge=0)
    tool_trace: list[AgentToolCall] = Field(default_factory=list)
    created_at: datetime


class TrailerVersion(BaseModel):
    id: str
    project_id: str
    asset_id: str
    name: str = Field(min_length=1, max_length=120)
    preset: TrailerVariationPreset = TrailerVariationPreset.CUSTOM
    creative_brief: CreativeBrief | None = None
    plan: AgentPlanResult | None = None
    render: RenderResult | None = None
    evidence: RenderEvidence | None = None
    critiques: list[RenderCritique] = Field(default_factory=list, max_length=3)
    parent_version_id: str | None = None
    revision_number: int = Field(default=0, ge=0)
    is_reference: bool = False
    reference_isolation: bool = True
    status: str = "draft"
    selection_rationale: str = ""
    requested_change: str | None = None
    created_at: datetime
    updated_at: datetime


class CreateVersionRequest(BaseModel):
    project_id: str
    asset_id: str
    name: str
    preset: TrailerVariationPreset = TrailerVariationPreset.CUSTOM
    creative_brief: CreativeBrief | None = None
    plan: AgentPlanResult | None = None
    render: RenderResult | None = None
    is_reference: bool = False


class PostRenderReviewRequest(BaseModel):
    max_revisions: int = Field(default=1, ge=0, le=2)


class RenderChangeRequest(BaseModel):
    feedback: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]
    clip_index: int | None = Field(default=None, ge=0, lt=40)


class ManualRatings(BaseModel):
    narrative_coherence: float | None = Field(default=None, ge=1, le=5)
    opening_hook: float | None = Field(default=None, ge=1, le=5)
    pacing: float | None = Field(default=None, ge=1, le=5)
    emotional_impact: float | None = Field(default=None, ge=1, le=5)
    spoiler_avoidance: float | None = Field(default=None, ge=1, le=5)
    cinematic_quality: float | None = Field(default=None, ge=1, le=5)


class ComparisonRequest(BaseModel):
    version_ids: list[str] = Field(min_length=1, max_length=10)
    manual_ratings: dict[str, ManualRatings] = Field(default_factory=dict)


class ComparisonRow(BaseModel):
    version_id: str
    name: str
    kind: str
    duration_seconds: float | None = None
    shot_count: int | None = None
    unique_source_shots: int | None = None
    repeated_source_clips: int | None = None
    source_diversity_ratio: float | None = None
    beat_alignment_error_seconds: float | None = None
    dialogue_segments_retained: int | None = None
    integrated_loudness_lufs: float | None = None
    constraint_violations: int | None = None
    rendering_latency_seconds: float | None = None
    model_tokens: int | None = None
    model_decision: CritiqueDecision | None = None
    human_ratings: ManualRatings | None = None


class ComparisonResult(BaseModel):
    rows: list[ComparisonRow]
    generated_at: datetime

