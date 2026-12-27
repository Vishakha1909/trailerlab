export interface MediaMetadata {
  duration_seconds: number
  size_bytes: number
  format_name: string | null
  width: number
  height: number
  fps: number | null
  has_audio: boolean
}

export interface MediaAsset {
  id: string
  original_name: string
  media_url: string
  metadata: MediaMetadata
  created_at: string
}

export type JobKind = 'video_analysis' | 'evidence_analysis' | 'timeline_render'
export type JobState = 'queued' | 'running' | 'complete' | 'failed'

export interface BackgroundJob<T = Record<string, unknown>> {
  id: string
  kind: JobKind
  state: JobState
  progress: number
  stage: string
  message: string
  asset_id: string
  result: T | null
  error: string | null
  created_at: string
  updated_at: string
}

export interface EvidenceAnalysisResult {
  transcript: Transcript
  semantic_analysis: SemanticVideoAnalysis
}

export interface ShotSegment {
  id: string
  index: number
  start_seconds: number
  end_seconds: number
  duration_seconds: number
  representative_time_seconds: number
  frame_url: string
  brightness: number
  motion_intensity: number
  additional_frames?: { time_seconds: number; frame_url: string }[]
}

export interface VideoAnalysis {
  asset_id: string
  detector: string
  shot_count: number
  shots: ShotSegment[]
  processing_latency_seconds: number
  created_at: string
}

export interface FeaturePoint {
  time_seconds: number
  value: number
}

export interface MusicCue {
  id: string
  kind: 'build' | 'break' | 'impact'
  time_seconds: number
  start_seconds: number
  end_seconds: number
  change_db: number
}

export interface MusicAsset {
  id: string
  original_name: string
  media_url: string
  analysis: {
    duration_seconds: number
    tempo_bpm: number
    beat_timestamps: number[]
    onset_timestamps: number[]
    waveform: FeaturePoint[]
    rms_energy: FeaturePoint[]
    music_cues?: MusicCue[]
    processing_latency_seconds: number
    is_silent: boolean
  }
  created_at: string
}

export interface TimelineClip {
  source_asset_id: string
  source_start_seconds: number
  source_end_seconds: number
  order: number
  shot_id: string | null
  music_cue_id?: string | null
  label: string | null
  narrative_purpose?: string
  selection_evidence?: string[]
  source_audio_policy: SourceAudioPolicy
  selected_dialogue_segment_ids: string[]
  transition_to_next: VisualTransition
}

export type BaselineStrategy = 'baseline_a' | 'baseline_b'
export type PlanSource = BaselineStrategy | 'agent'
export type AudioMixMode = 'fixed' | 'dialogue_ducking'
export type SourceAudioPolicy = 'preserve_dialogue' | 'mute_source_audio' | 'preserve_selected_dialogue'
export type DialoguePreference = 'preserve_important_dialogue' | 'selective_dialogue' | 'music_only'
export type VisualTransitionKind = 'hard_cut' | 'cross_dissolve' | 'fade_to_black' | 'fade_from_black'
export type DialogueEditKind = 'synchronous' | 'j_cut' | 'l_cut' | 'overlay'
export type SubtitleMode = 'none' | 'original' | 'english' | 'bilingual'
export type TextPosition = 'top' | 'center' | 'bottom'
export type ExportPreset = 'custom' | 'cinematic_trailer' | 'vertical_teaser' | 'square_promo'
export type FramingMode = 'fit' | 'fill'
export type CropAnchor = 'center' | 'top' | 'bottom' | 'left' | 'right'

export interface VisualTransition {
  kind: VisualTransitionKind
  duration_seconds: number
}

export interface DialogueTrackClip {
  id: string
  source_asset_id: string
  transcript_segment_id: string
  source_start_seconds: number
  source_end_seconds: number
  timeline_start_seconds: number
  linked_visual_clip_order: number | null
  edit_kind: DialogueEditKind
  fade_in_seconds: number
  fade_out_seconds: number
  gain: number
}

export interface SoundtrackTrack {
  soundtrack_id: string
  timeline_start_seconds: number
  timeline_end_seconds: number | null
  volume: number
  ducked_volume: number
  fade_in_seconds: number
  fade_out_seconds: number
  loop: boolean
}

export interface SubtitleCue {
  id: string
  start_seconds: number
  end_seconds: number
  original_text: string
  translated_text: string | null
  transcript_segment_id: string | null
}

export interface SubtitleTrack {
  mode: SubtitleMode
  cues: SubtitleCue[]
  burn_in: boolean
  position: TextPosition
  font_family: string
  font_size: number
  text_color: string
  outline_color: string
}

export interface TitleCard {
  id: string
  text: string
  start_seconds: number
  end_seconds: number
  placement: 'opening' | 'intermediate' | 'closing'
  position: TextPosition
  font_family: string
  font_size: number
  text_color: string
  background_color: string
  fade_in_seconds: number
  fade_out_seconds: number
  evidence_refs: string[]
  user_supplied: boolean
}

export interface TextOverlay {
  id: string
  text: string
  start_seconds: number
  end_seconds: number
  position: TextPosition
  font_family: string
  font_size: number
  text_color: string
  fade_in_seconds: number
  fade_out_seconds: number
  evidence_refs: string[]
  user_supplied: boolean
}

export interface SourceAccent {
  id: string
  shot_id: string
  source_start_seconds: number
  source_end_seconds: number
  timeline_start_seconds: number
  gain: number
  fade_in_seconds: number
  fade_out_seconds: number
}

export interface MultiTrackTimeline {
  schema_version: number
  video_track: TimelineClip[]
  dialogue_track: DialogueTrackClip[]
  source_accents?: SourceAccent[]
  soundtrack_track: SoundtrackTrack | null
  subtitle_track: SubtitleTrack | null
  title_cards: TitleCard[]
  text_overlays: TextOverlay[]
  extension_tracks: { kind: string; enabled: boolean; items: Record<string, unknown>[] }[]
}

export interface EditDecisionList {
  id: string
  asset_id: string
  strategy: BaselineStrategy
  target_duration_seconds: number
  actual_duration_seconds: number
  soundtrack_id: string | null
  clips: TimelineClip[]
  multi_track_timeline: MultiTrackTimeline | null
  created_at: string
}

export interface TranscriptSegment {
  id: string
  start_seconds: number
  end_seconds: number
  text: string
  translated_text: string | null
  confidence: number | null
  sentence_complete: boolean
  cut_safe_after: boolean
}

export interface Transcript {
  asset_id: string
  language: string
  requested_language: string
  translated_language: string | null
  provider: string
  model: string
  full_text: string
  translated_full_text: string | null
  has_speech: boolean
  segments: TranscriptSegment[]
  processing_latency_seconds: number
  usage_seconds: number | null
  estimated_cost_usd: number | null
  created_at: string
}

export interface ShotObservation {
  shot_id: string
  start_seconds: number
  end_seconds: number
  frame_url: string
  visible_entities: string[]
  setting: string
  observable_actions: string[]
  visual_mood: string[]
  intensity: number
  narrative_functions: string[]
  confidence: number
  uncertainty: string | null
}

export interface SemanticVideoAnalysis {
  asset_id: string
  provider: string
  model: string
  observations: ShotObservation[]
  processing_latency_seconds: number
  usage: {
    input_tokens: number
    output_tokens: number
    total_tokens: number
    estimated_cost_usd: number | null
  }
  created_at: string
}

export interface CreativeBrief {
  duration_seconds: number
  genre: string
  desired_mood: string[]
  narrative_pacing: 'slow_build' | 'steady' | 'fast' | 'crescendo'
  important_themes: string[]
  important_visual_elements: string[]
  excluded_ranges: { start_seconds: number; end_seconds: number; reason: string | null }[]
  music_sync_preference: 'none' | 'subtle' | 'strong'
  dialogue_preference: DialoguePreference
  aspect_ratio: string
  subtitle_mode: SubtitleMode
  allow_title_cards: boolean
  avoid_spoilers: boolean
  use_each_shot_once?: boolean
  allow_source_accents?: boolean
  additional_instructions: string
  min_clip_duration_seconds: number
  max_clip_duration_seconds: number
}

export interface AgentPlanResult {
  id: string
  asset_id: string
  source: 'agent'
  provider: string
  model: string
  status: string
  creative_brief: CreativeBrief
  overall_strategy: string
  soundtrack_id: string | null
  clips: TimelineClip[]
  multi_track_timeline: MultiTrackTimeline | null
  validation: { passed: boolean; checks: ValidationCheck[]; warnings: QualityWarning[] }
  tool_trace: {
    sequence: number
    call_id: string
    tool_name: string
    arguments: Record<string, unknown>
    status: string
    output_summary: string
    latency_seconds: number
  }[]
  usage: { input_tokens: number; output_tokens: number; total_tokens: number; estimated_cost_usd: number | null }
  processing_latency_seconds: number
  parent_plan_id: string | null
  revision_number: number
  revision_feedback: string
  created_at: string
}

export interface ProviderStatus {
  picture_lock_available?: boolean
  hosted_inference_enabled?: boolean
  model_provider: string
  model_configured: boolean
  vision_model: string
  planner_model: string
  critique_model?: string | null
  transcription_provider: string
  transcription_configured: boolean
  transcription_model: string
}

export interface ValidationCheck {
  name: string
  passed: boolean
  expected: string
  actual: string
}

export interface QualityWarning {
  name: string
  message: string
  actual: string
  suggestion: string
}

export interface TraceEvent {
  sequence: number
  stage: string
  status: string
  message: string
  created_at: string
}

export interface PictureLock {
  render_id: string
  closing_clip: {
    source_asset_id: string
    source_start_seconds: number
    source_end_seconds: number
  } | null
}

export interface RenderResult {
  id: string
  status: string
  output_url: string | null
  subtitle_url: string | null
  render_settings?: {
    picture_lock?: PictureLock | null
    use_each_shot_once?: boolean
    allow_source_accents?: boolean
    strategy: PlanSource | null
    aspect_ratio: string
    export_preset: ExportPreset
    framing_mode: FramingMode
    crop_anchor: CropAnchor
    audio_mix_mode: AudioMixMode
    normalize_loudness: boolean
    soundtrack_volume: number
    ducked_soundtrack_volume: number
  } | null
  validation: { passed: boolean; checks: ValidationCheck[]; warnings: QualityWarning[] }
  trace: TraceEvent[]
  output_metadata: MediaMetadata | null
  timeline: TimelineClip[]
  multi_track_timeline: MultiTrackTimeline | null
  metrics: {
    render_success: boolean
    output_duration_error_seconds: number
    timeline_constraint_violations: number
    cut_to_beat_alignment_error_seconds: number | null
    processing_latency_seconds: number
    integrated_loudness_lufs: number | null
    target_loudness_lufs: number | null
    loudness_target_error_lu: number | null
    dialogue_ducking_ranges: number
  } | null
}

export type CritiqueDecision = 'accept' | 'revise'

export interface RenderEvidence {
  id: string
  render_id: string
  duration_seconds: number
  width: number
  height: number
  aspect_ratio: number
  has_audio: boolean
  integrated_loudness_lufs: number | null
  peak_audio_db: number | null
  sampled_frames: { timestamp_seconds: number; frame_url: string; brightness: number; frozen_from_previous: boolean; black_frame: boolean; intentional: boolean }[]
  contact_sheet_url: string | null
  output_shots: { start_seconds: number; end_seconds: number; duration_seconds: number; frame_url: string }[]
  shot_count: number
  mean_shot_duration_seconds: number
  unique_source_shots: number | null
  repeated_source_clips: number | null
  source_diversity_ratio: number | null
  black_frame_count: number
  frozen_frame_count: number
  unintended_black_frame_count: number
  unintended_frozen_frame_count: number
  dialogue_segments_retained: number | null
  subtitle_cue_count: number
  subtitle_timing_violations: number
  beat_alignment_error_seconds: number | null
  source_mappings: Record<string, unknown>[]
  processing_latency_seconds: number
  created_at: string
}

export interface RenderCritique {
  id: string
  render_id: string
  provider: string
  model: string
  decision: CritiqueDecision
  summary: string
  observations: { category: string; observation: string; evidence_refs: string[]; severity: 'info' | 'minor' | 'major' | 'critical'; suggested_revision: string }[]
  category_scores: Record<string, number>
  usage: { input_tokens: number; output_tokens: number; total_tokens: number; estimated_cost_usd: number | null }
  latency_seconds: number
  tool_trace: AgentPlanResult['tool_trace']
  created_at: string
}

export type TrailerVariationPreset = 'cinematic_theatrical' | 'action_teaser' | 'emotional_character' | 'suspense_mystery' | 'music_driven_promo' | 'custom'

export interface TrailerVersion {
  id: string
  project_id: string
  asset_id: string
  name: string
  preset: TrailerVariationPreset
  creative_brief: CreativeBrief | null
  plan: AgentPlanResult | null
  render: RenderResult | null
  evidence: RenderEvidence | null
  critiques: RenderCritique[]
  parent_version_id: string | null
  revision_number: number
  is_reference: boolean
  reference_isolation: boolean
  status: string
  selection_rationale: string
  requested_change?: string | null
  created_at: string
  updated_at: string
}

export interface ComparisonRow {
  version_id: string
  name: string
  kind: string
  duration_seconds: number | null
  shot_count: number | null
  unique_source_shots: number | null
  repeated_source_clips: number | null
  source_diversity_ratio: number | null
  beat_alignment_error_seconds: number | null
  dialogue_segments_retained: number | null
  integrated_loudness_lufs: number | null
  constraint_violations: number | null
  rendering_latency_seconds: number | null
  model_tokens: number | null
  model_decision: CritiqueDecision | null
  human_ratings: Record<string, number | null> | null
}

export interface ComparisonResult { rows: ComparisonRow[]; generated_at: string }

