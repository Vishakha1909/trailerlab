import type {
  BaselineStrategy,
  BackgroundJob,
  AgentPlanResult,
  AudioMixMode,
  CreativeBrief,
  DialoguePreference,
  EditDecisionList,
  EvidenceAnalysisResult,
  ExportPreset,
  FramingMode,
  CropAnchor,
  MediaAsset,
  MultiTrackTimeline,
  MusicAsset,
  PictureLock,
  PlanSource,
  ProviderStatus,
  RenderResult,
  TimelineClip,
  Transcript,
  VideoAnalysis,
  SemanticVideoAnalysis,
  TrailerVariationPreset,
  TrailerVersion,
  ComparisonResult,
} from './types'

async function parseResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: 'Unexpected server error.' }))
    if (typeof body.detail === 'string') throw new Error(body.detail)
    const failedChecks = body.detail?.checks?.filter((check: { passed: boolean }) => !check.passed)
    if (failedChecks?.length) {
      throw new Error(failedChecks.map((check: { name: string; actual: string }) => `${check.name}: ${check.actual}`).join('; '))
    }
    throw new Error('Request failed.')
  }
  return response.json() as Promise<T>
}

export async function uploadVideo(file: File): Promise<MediaAsset> {
  const form = new FormData()
  form.append('video', file)
  return parseResponse<MediaAsset>(await fetch('/api/assets', { method: 'POST', body: form }))
}

export async function renderVideo(
  assetId: string,
  startSeconds: number,
  durationSeconds: number,
  aspectRatio: string,
): Promise<RenderResult> {
  return parseResponse<RenderResult>(
    await fetch('/api/renders', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        asset_id: assetId,
        start_seconds: startSeconds,
        duration_seconds: durationSeconds,
        aspect_ratio: aspectRatio,
      }),
    }),
  )
}

export async function analyzeVideo(assetId: string): Promise<VideoAnalysis> {
  return parseResponse<VideoAnalysis>(
    await fetch(`/api/assets/${assetId}/analysis`, { method: 'POST' }),
  )
}

export async function startVideoAnalysisJob(assetId: string): Promise<BackgroundJob<VideoAnalysis>> {
  return parseResponse<BackgroundJob<VideoAnalysis>>(
    await fetch('/api/jobs/video-analysis', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ asset_id: assetId, force: false }),
    }),
  )
}

export async function startEvidenceAnalysisJob(
  assetId: string,
  language = 'auto',
  translateToEnglish = true,
): Promise<BackgroundJob<EvidenceAnalysisResult>> {
  return parseResponse<BackgroundJob<EvidenceAnalysisResult>>(
    await fetch('/api/jobs/evidence-analysis', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ asset_id: assetId, force: false, language, translate_to_english: translateToEnglish }),
    }),
  )
}

export async function uploadMusic(file: File): Promise<MusicAsset> {
  const form = new FormData()
  form.append('soundtrack', file)
  return parseResponse<MusicAsset>(await fetch('/api/music', { method: 'POST', body: form }))
}

export async function createBaseline(
  assetId: string,
  targetDuration: number,
  strategy: BaselineStrategy,
  soundtrackId: string | null,
): Promise<EditDecisionList> {
  return parseResponse<EditDecisionList>(
    await fetch('/api/baselines', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        asset_id: assetId,
        target_duration_seconds: targetDuration,
        strategy,
        soundtrack_id: soundtrackId,
      }),
    }),
  )
}

export async function renderTimeline(
  assetId: string,
  clips: TimelineClip[],
  aspectRatio: string,
  soundtrackId: string | null,
  strategy: PlanSource,
  audioMixMode: AudioMixMode = 'dialogue_ducking',
  soundtrackVolume = 0.35,
  duckedSoundtrackVolume = 0.12,
  normalizeLoudness = true,
  targetLoudnessLufs = -16,
  dialoguePreference: DialoguePreference | null = null,
  multiTrackTimeline: MultiTrackTimeline | null = null,
  exportPreset: ExportPreset = 'custom',
  framingMode: FramingMode = 'fit',
  cropAnchor: CropAnchor = 'center',
): Promise<RenderResult> {
  return parseResponse<RenderResult>(
    await fetch('/api/timeline-renders', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        asset_id: assetId,
        clips,
        aspect_ratio: aspectRatio,
        soundtrack_id: soundtrackId,
        preserve_source_audio: true,
        soundtrack_volume: soundtrackVolume,
        audio_mix_mode: audioMixMode,
        ducked_soundtrack_volume: duckedSoundtrackVolume,
        normalize_loudness: normalizeLoudness,
        target_loudness_lufs: targetLoudnessLufs,
        dialogue_preference: dialoguePreference,
        multi_track_timeline: multiTrackTimeline,
        export_preset: exportPreset,
        framing_mode: framingMode,
        crop_anchor: cropAnchor,
        strategy,
      }),
    }),
  )
}

export async function startTimelineRenderJob(
  assetId: string,
  clips: TimelineClip[],
  aspectRatio: string,
  soundtrackId: string | null,
  strategy: PlanSource,
  audioMixMode: AudioMixMode = 'dialogue_ducking',
  soundtrackVolume = 0.35,
  duckedSoundtrackVolume = 0.12,
  normalizeLoudness = true,
  targetLoudnessLufs = -16,
  dialoguePreference: DialoguePreference | null = null,
  multiTrackTimeline: MultiTrackTimeline | null = null,
  exportPreset: ExportPreset = 'custom',
  framingMode: FramingMode = 'fit',
  cropAnchor: CropAnchor = 'center',
  pictureLock: PictureLock | null = null,
  editorialConstraints = { use_each_shot_once: false, allow_source_accents: false },
): Promise<BackgroundJob<RenderResult>> {
  return parseResponse<BackgroundJob<RenderResult>>(
    await fetch('/api/jobs/timeline-render', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        asset_id: assetId, clips, aspect_ratio: aspectRatio, soundtrack_id: soundtrackId,
        preserve_source_audio: true, soundtrack_volume: soundtrackVolume, strategy,
        audio_mix_mode: audioMixMode, ducked_soundtrack_volume: duckedSoundtrackVolume,
        normalize_loudness: normalizeLoudness, target_loudness_lufs: targetLoudnessLufs,
        dialogue_preference: dialoguePreference,
        multi_track_timeline: multiTrackTimeline,
        export_preset: exportPreset, framing_mode: framingMode, crop_anchor: cropAnchor,
        picture_lock: pictureLock,
        ...editorialConstraints,
      }),
    }),
  )
}

export async function getBackgroundJob<T>(jobId: string): Promise<BackgroundJob<T>> {
  return parseResponse<BackgroundJob<T>>(await fetch(`/api/jobs/${jobId}`))
}

export async function waitForBackgroundJob<T>(
  initial: BackgroundJob<T>,
  onUpdate: (job: BackgroundJob<T>) => void,
): Promise<T> {
  let job = initial
  onUpdate(job)
  while (job.state === 'queued' || job.state === 'running') {
    await new Promise((resolve) => window.setTimeout(resolve, 400))
    job = await getBackgroundJob<T>(job.id)
    onUpdate(job)
  }
  if (job.state === 'failed') throw new Error(job.error ?? 'Background job failed.')
  if (job.result == null) throw new Error('Background job completed without a result.')
  return job.result
}

export async function getProviderStatus(): Promise<ProviderStatus> {
  return parseResponse<ProviderStatus>(await fetch('/api/providers/status'))
}

export async function transcribeVideo(assetId: string): Promise<Transcript> {
  return parseResponse<Transcript>(
    await fetch(`/api/assets/${assetId}/transcript`, { method: 'POST' }),
  )
}

export async function analyzeSemantics(assetId: string): Promise<SemanticVideoAnalysis> {
  return parseResponse<SemanticVideoAnalysis>(
    await fetch(`/api/assets/${assetId}/semantic-analysis`, { method: 'POST' }),
  )
}

export async function createAgentPlan(
  assetId: string,
  creativeBrief: CreativeBrief,
  soundtrackId: string | null,
): Promise<AgentPlanResult> {
  return parseResponse<AgentPlanResult>(
    await fetch('/api/agent-plans', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        asset_id: assetId,
        creative_brief: creativeBrief,
        soundtrack_id: soundtrackId,
      }),
    }),
  )
}

export async function reviseAgentPlan(
  planId: string,
  userFeedback: string,
  maxAttempts = 2,
): Promise<AgentPlanResult> {
  return parseResponse<AgentPlanResult>(
    await fetch(`/api/agent-plans/${planId}/revise`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ user_feedback: userFeedback, max_attempts: maxAttempts }),
    }),
  )
}

export async function saveTrailerVersion(
  projectId: string,
  assetId: string,
  name: string,
  preset: TrailerVariationPreset,
  creativeBrief: CreativeBrief | null,
  plan: AgentPlanResult | null,
  render: RenderResult | null,
  isReference = false,
): Promise<TrailerVersion> {
  return parseResponse<TrailerVersion>(await fetch('/api/versions', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ project_id: projectId, asset_id: assetId, name, preset, creative_brief: creativeBrief, plan, render, is_reference: isReference }),
  }))
}

export async function getTrailerVersions(projectId: string): Promise<TrailerVersion[]> {
  return parseResponse<TrailerVersion[]>(await fetch(`/api/projects/${projectId}/versions`))
}

export async function resumeTrailerVersion(versionId: string) {
  return parseResponse<{
    asset: MediaAsset
    analysis: VideoAnalysis | null
    transcript: Transcript | null
    semantic: SemanticVideoAnalysis | null
    music: MusicAsset | null
    closing_source?: MediaAsset | null
  }>(await fetch(`/api/versions/${versionId}/workspace`))
}

export async function uploadReferenceVersion(projectId: string, file: File): Promise<TrailerVersion> {
  const form = new FormData()
  form.append('project_id', projectId); form.append('name', file.name); form.append('video', file)
  return parseResponse<TrailerVersion>(await fetch('/api/reference-versions', { method: 'POST', body: form }))
}

export async function critiqueTrailerVersion(versionId: string): Promise<TrailerVersion> {
  return parseResponse<TrailerVersion>(await fetch(`/api/versions/${versionId}/critique`, { method: 'POST' }))
}

export async function reviewTrailerVersion(versionId: string, maxRevisions = 1): Promise<TrailerVersion> {
  return parseResponse<TrailerVersion>(await fetch(`/api/versions/${versionId}/post-render-review`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ max_revisions: maxRevisions }),
  }))
}

export async function requestRenderChanges(versionId: string, feedback: string, clipIndex: number | null): Promise<TrailerVersion> {
  return parseResponse<TrailerVersion>(await fetch(`/api/versions/${versionId}/request-changes`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ feedback, clip_index: clipIndex }),
  }))
}

export async function compareTrailerVersions(versionIds: string[], manualRatings: Record<string, Record<string, number>> = {}): Promise<ComparisonResult> {
  return parseResponse<ComparisonResult>(await fetch('/api/comparisons', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ version_ids: versionIds, manual_ratings: manualRatings }),
  }))
}

export async function downloadComparison(versionIds: string[], format: 'json' | 'csv', manualRatings: Record<string, Record<string, number>> = {}): Promise<void> {
  const response = await fetch(`/api/comparisons/export?format=${format}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ version_ids: versionIds, manual_ratings: manualRatings }),
  })
  if (!response.ok) throw new Error('Comparison export failed.')
  const blob = await response.blob()
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url; anchor.download = `trailerlab-comparison.${format}`; anchor.click()
  URL.revokeObjectURL(url)
}

