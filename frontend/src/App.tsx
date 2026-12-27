import { useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowLeft, ArrowRight, Check, Clapperboard, Download, Film, LoaderCircle,
  BrainCircuit, Eye, MessageSquareText, Music, Scissors, Trash2, Upload, WandSparkles, X,
  GitCompareArrows, Plus, Save, Shuffle,
} from 'lucide-react'
import {
  createAgentPlan, createBaseline, getProviderStatus, reviseAgentPlan,
  startEvidenceAnalysisJob, startTimelineRenderJob, startVideoAnalysisJob,
  uploadMusic, uploadVideo, waitForBackgroundJob, saveTrailerVersion, getTrailerVersions,
  critiqueTrailerVersion, reviewTrailerVersion, requestRenderChanges, compareTrailerVersions, downloadComparison,
  uploadReferenceVersion,
  resumeTrailerVersion,
} from './api'
import type {
  AgentPlanResult, AudioMixMode, BackgroundJob, BaselineStrategy, CreativeBrief, DialoguePreference,
  DialogueEditKind, DialogueTrackClip, MediaAsset, MultiTrackTimeline, MusicAsset, PlanSource,
  SourceAudioPolicy, VisualTransitionKind, ProviderStatus, RenderResult, SemanticVideoAnalysis,
  TimelineClip, Transcript, VideoAnalysis, SubtitleMode, TitleCard, TextOverlay, ExportPreset,
  FramingMode, CropAnchor,
  PictureLock,
  SoundtrackTrack, SourceAccent,
  TrailerVariationPreset, TrailerVersion, ComparisonResult,
} from './types'
import { currentProjectId, projectUrl, readSavedProjects, rememberProject } from './projects'
import './styles.css'

type Phase = 'idle' | 'uploading' | 'analyzing' | 'understanding' | 'ready' | 'planning' | 'rendering' | 'complete' | 'error'

const formatTime = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`
const clipDuration = (clip: TimelineClip) => clip.source_end_seconds - clip.source_start_seconds

function Waveform({ music }: { music: MusicAsset }) {
  const duration = music.analysis.duration_seconds
  const points = music.analysis.waveform.map((point) => `${(point.time_seconds / duration) * 1000},${96 - point.value * 82}`).join(' ')
  const cues = music.analysis.music_cues ?? []
  const colors = { build: '#b5a4fb', break: '#81cff8', impact: '#ffc07f' }
  return <div className="waveform" aria-label="Soundtrack waveform and beat markers">
    <svg viewBox="0 0 1000 100" preserveAspectRatio="none">
      <polyline points={points} fill="none" stroke="#9b7aea" strokeWidth="2" />
      {music.analysis.beat_timestamps.map((beat) => <line key={beat} x1={(beat / duration) * 1000} x2={(beat / duration) * 1000} y1="0" y2="100" stroke="#5bd6a2" strokeWidth="1" opacity=".65" />)}
      {cues.map((cue) => <line key={cue.id} x1={(cue.time_seconds / duration) * 1000} x2={(cue.time_seconds / duration) * 1000} y1="0" y2="100" stroke={colors[cue.kind]} strokeWidth="3" />)}
    </svg>
    <div><span>{music.analysis.tempo_bpm.toFixed(1)} BPM</span><span>{music.analysis.beat_timestamps.length} beats</span><span>{formatTime(duration)}</span></div>
    {cues.length > 0 && <ul className="score-cues" aria-label="Detected score cues">{cues.map((cue) => <li key={cue.id} style={{ color: colors[cue.kind] }}>{cue.kind} · {cue.time_seconds.toFixed(1)}s</li>)}</ul>}
  </div>
}

export default function App() {
  const videoInput = useRef<HTMLInputElement>(null)
  const musicInput = useRef<HTMLInputElement>(null)
  const referenceInput = useRef<HTMLInputElement>(null)
  const blindDialog = useRef<HTMLDialogElement>(null)
  const closingInput = useRef<HTMLInputElement>(null)
  const [asset, setAsset] = useState<MediaAsset | null>(null)
  const [analysis, setAnalysis] = useState<VideoAnalysis | null>(null)
  const [semantic, setSemantic] = useState<SemanticVideoAnalysis | null>(null)
  const [transcript, setTranscript] = useState<Transcript | null>(null)
  const [music, setMusic] = useState<MusicAsset | null>(null)
  const [provider, setProvider] = useState<ProviderStatus | null>(null)
  const [agentPlan, setAgentPlan] = useState<AgentPlanResult | null>(null)
  const [clips, setClips] = useState<TimelineClip[]>([])
  const [dialogueTrack, setDialogueTrack] = useState<DialogueTrackClip[]>([])
  const [sourceAccents, setSourceAccents] = useState<SourceAccent[]>([])
  const [multiTrackEnabled, setMultiTrackEnabled] = useState(false)
  const [result, setResult] = useState<RenderResult | null>(null)
  const [lockedRenderId, setLockedRenderId] = useState<string | null>(null)
  const [replaceEnding, setReplaceEnding] = useState(false)
  const [closingSource, setClosingSource] = useState<MediaAsset | null>(null)
  const [closingStart, setClosingStart] = useState('')
  const [closingEnd, setClosingEnd] = useState('')
  const [uploadingClosing, setUploadingClosing] = useState(false)
  const [activeJob, setActiveJob] = useState<BackgroundJob<unknown> | null>(null)
  const [phase, setPhase] = useState<Phase>('idle')
  const [error, setError] = useState('')
  const [soundtrackError, setSoundtrackError] = useState('')
  const [uploadingSoundtrack, setUploadingSoundtrack] = useState(false)
  const [savingVersion, setSavingVersion] = useState(false)
  const [saveNotice, setSaveNotice] = useState<{ message: string; failed: boolean } | null>(null)
  const [targetDuration, setTargetDuration] = useState(15)
  const [ratio, setRatio] = useState('16:9')
  const [strategy, setStrategy] = useState<BaselineStrategy>('baseline_a')
  const [planSource, setPlanSource] = useState<PlanSource>('baseline_a')
  const [genre, setGenre] = useState('suspense')
  const [mood, setMood] = useState('tense, mysterious')
  const [pacing, setPacing] = useState<CreativeBrief['narrative_pacing']>('crescendo')
  const [themes, setThemes] = useState('')
  const [visualElements, setVisualElements] = useState('')
  const [excludedRanges, setExcludedRanges] = useState('')
  const [briefNotes, setBriefNotes] = useState('Start slowly, build tension, and avoid unsupported story claims.')
  const [revisionFeedback, setRevisionFeedback] = useState('Fix every failed validation check while preserving the intended pacing and evidence grounding.')
  const [avoidSpoilers, setAvoidSpoilers] = useState(true)
  const [useEachShotOnce, setUseEachShotOnce] = useState(false)
  const [allowSourceAccents, setAllowSourceAccents] = useState(false)
  const [musicSync, setMusicSync] = useState<CreativeBrief['music_sync_preference']>('subtle')
  const [dialoguePreference, setDialoguePreference] = useState<DialoguePreference>('preserve_important_dialogue')
  const [audioMixMode, setAudioMixMode] = useState<AudioMixMode>('dialogue_ducking')
  const [soundtrackVolume, setSoundtrackVolume] = useState(0.35)
  const [duckedSoundtrackVolume, setDuckedSoundtrackVolume] = useState(0.12)
  const [soundtrackFadeIn, setSoundtrackFadeIn] = useState(0.5)
  const [soundtrackFadeOut, setSoundtrackFadeOut] = useState(0.8)
  const [soundtrackPlacement, setSoundtrackPlacement] = useState<SoundtrackTrack | null>(null)
  const [normalizeLoudness, setNormalizeLoudness] = useState(true)
  const [transcriptionLanguage, setTranscriptionLanguage] = useState('auto')
  const [translateToEnglish, setTranslateToEnglish] = useState(true)
  const [subtitleMode, setSubtitleMode] = useState<SubtitleMode>('none')
  const [burnSubtitles, setBurnSubtitles] = useState(false)
  const [titleCards, setTitleCards] = useState<TitleCard[]>([])
  const [textOverlays, setTextOverlays] = useState<TextOverlay[]>([])
  const [exportPreset, setExportPreset] = useState<ExportPreset>('cinematic_trailer')
  const [framingMode, setFramingMode] = useState<FramingMode>('fit')
  const [cropAnchor, setCropAnchor] = useState<CropAnchor>('center')
  const [projectId] = useState(currentProjectId)
  const [savedProjects, setSavedProjects] = useState(readSavedProjects)
  const [versions, setVersions] = useState<TrailerVersion[]>([])
  const [versionName, setVersionName] = useState('Presentation trailer')
  const [variationPreset, setVariationPreset] = useState<TrailerVariationPreset>('cinematic_theatrical')
  const [selectedVersions, setSelectedVersions] = useState<string[]>([])
  const [comparison, setComparison] = useState<ComparisonResult | null>(null)
  const [blindVersions, setBlindVersions] = useState<TrailerVersion[]>([])
  const [blindChoice, setBlindChoice] = useState<'A' | 'B' | 'Tie' | null>(null)
  const [manualRatings, setManualRatings] = useState<Record<string, Record<string, number>>>({})
  const [revisionLimit, setRevisionLimit] = useState(1)
  const [changeRequest, setChangeRequest] = useState<{ versionId: string; pending: boolean; message: string } | null>(null)
  const timelineDuration = useMemo(() => clips.reduce((sum, clip, index) => sum + clipDuration(clip) - (index < clips.length - 1 && clip.transition_to_next?.kind === 'cross_dissolve' ? clip.transition_to_next.duration_seconds : 0), 0), [clips])
  const observations = useMemo(() => new Map(semantic?.observations.map((item) => [item.shot_id, item]) ?? []), [semantic])
  const blindCandidates = versions.filter((item) => selectedVersions.includes(item.id) && item.render?.output_url)

  useEffect(() => {
    window.history.replaceState(window.history.state, '', projectUrl(projectId))
    void getProviderStatus().then(setProvider).catch(() => setProvider(null))
    void getTrailerVersions(projectId).then(setVersions).catch(() => setVersions([]))
    const updateProjects = () => setSavedProjects(readSavedProjects())
    window.addEventListener('storage', updateProjects)
    return () => window.removeEventListener('storage', updateProjects)
  }, [projectId])

  async function handleVideo(file?: File) {
    if (!file) return
    setLockedRenderId(null); setReplaceEnding(false); setClosingSource(null)
    setSourceAccents([]); setSoundtrackPlacement(null)
    setError(''); setResult(null); setClips([]); setDialogueTrack([]); setMultiTrackEnabled(false); setAnalysis(null); setSemantic(null); setTranscript(null); setAgentPlan(null); setActiveJob(null); setPhase('uploading')
    try {
      const uploaded = await uploadVideo(file)
      setAsset(uploaded)
      setTargetDuration(Math.min(15, Math.max(2, Math.floor(uploaded.metadata.duration_seconds))))
      setPhase('analyzing')
      const queued = await startVideoAnalysisJob(uploaded.id)
      setAnalysis(await waitForBackgroundJob(queued, setActiveJob))
      setPhase('ready')
    } catch (reason) { setError(reason instanceof Error ? reason.message : 'Video processing failed.'); setPhase('error') }
  }

  async function handleMusic(file?: File) {
    if (!file) return
    setError(''); setSoundtrackError(''); setUploadingSoundtrack(true); setPhase('analyzing')
    try {
      setMusic(await uploadMusic(file))
      if (!lockedRenderId) setSoundtrackPlacement(null)
      setClips((current) => current.map((clip) => ({ ...clip, music_cue_id: null })))
      setPhase('ready')
    }
    catch (reason) { setSoundtrackError(reason instanceof Error ? reason.message : 'Soundtrack analysis failed.'); setPhase('error') }
    finally { setUploadingSoundtrack(false) }
  }

  async function handlePlan() {
    if (lockedRenderId) return
    if (!asset || !analysis) return
    setError(''); setResult(null); setPhase('planning')
    try {
      const edl = await createBaseline(asset.id, targetDuration, strategy, music?.id ?? null)
      setClips(edl.clips.map((clip) => ({
        ...clip,
        transition_to_next: clip.transition_to_next ?? { kind: 'hard_cut', duration_seconds: 0 },
        source_audio_policy: dialoguePreference === 'music_only' ? 'mute_source_audio' : clip.source_audio_policy,
        selected_dialogue_segment_ids: [],
      }))); setDialogueTrack([]); setSourceAccents([]); setSoundtrackPlacement(null); setMultiTrackEnabled(false); setPlanSource(strategy); setPhase('ready')
    } catch (reason) { setError(reason instanceof Error ? reason.message : 'Timeline generation failed.'); setPhase('error') }
  }

  async function handleRender() {
    if (!asset || clips.length === 0) return
    let pictureLock: PictureLock | null = null
    if (lockedRenderId) {
      const start = Number(closingStart)
      const end = Number(closingEnd)
      if (replaceEnding && (!closingStart.trim() || !closingEnd.trim() || !Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end - start < 0.5 || end - start > 15 || end > (closingSource ?? asset).metadata.duration_seconds)) {
        setError('Enter a closing range of 0.5–15 seconds within the selected source video.')
        return
      }
      pictureLock = {
        render_id: lockedRenderId,
        closing_clip: replaceEnding ? {
          source_asset_id: (closingSource ?? asset).id,
          source_start_seconds: start,
          source_end_seconds: end,
        } : null,
      }
    }
    setError(''); setResult(null); setPhase('rendering')
    try {
      const multiTrackTimeline: MultiTrackTimeline | null = multiTrackEnabled ? {
        schema_version: 2,
        video_track: clips,
        dialogue_track: dialogueTrack,
        source_accents: allowSourceAccents && dialoguePreference !== 'music_only' ? sourceAccents : [],
        soundtrack_track: music ? {
          soundtrack_id: music.id,
          timeline_start_seconds: soundtrackPlacement?.timeline_start_seconds ?? 0,
          timeline_end_seconds: soundtrackPlacement?.timeline_end_seconds == null ? timelineDuration : Math.min(soundtrackPlacement.timeline_end_seconds, timelineDuration),
          volume: soundtrackVolume, ducked_volume: duckedSoundtrackVolume,
          fade_in_seconds: Math.min(soundtrackFadeIn, timelineDuration / 2), fade_out_seconds: Math.min(soundtrackFadeOut, timelineDuration / 2),
          loop: soundtrackPlacement?.loop ?? true,
        } : null,
        subtitle_track: subtitleMode === 'none' ? null : {
          mode: subtitleMode, cues: [], burn_in: burnSubtitles, position: 'bottom',
          font_family: 'Segoe UI', font_size: 42, text_color: '#FFFFFF', outline_color: '#000000',
        },
        title_cards: titleCards,
        text_overlays: textOverlays,
        extension_tracks: [],
      } : null
      const queued = await startTimelineRenderJob(
        asset.id, clips, ratio, music?.id ?? null, planSource, audioMixMode,
        soundtrackVolume, duckedSoundtrackVolume, normalizeLoudness, -16, dialoguePreference,
        multiTrackTimeline,
        exportPreset, framingMode, cropAnchor, pictureLock,
        { use_each_shot_once: useEachShotOnce, allow_source_accents: allowSourceAccents && dialoguePreference !== 'music_only' },
      )
      const rendered = await waitForBackgroundJob(queued, setActiveJob)
      setResult(rendered)
      if (pictureLock) {
        setClips(rendered.timeline)
        setDialogueTrack(rendered.multi_track_timeline?.dialogue_track ?? [])
        setSourceAccents(rendered.multi_track_timeline?.source_accents ?? [])
        setTitleCards(rendered.multi_track_timeline?.title_cards ?? [])
        setTextOverlays(rendered.multi_track_timeline?.text_overlays ?? [])
      }
      setPhase('complete')
    }
    catch (reason) { setError(reason instanceof Error ? reason.message : 'Timeline render failed.'); setPhase('error') }
  }

  async function handleClosingSource(file?: File) {
    if (!file) return
    setError(''); setUploadingClosing(true)
    try { setClosingSource(await uploadVideo(file)) }
    catch (reason) { setError(reason instanceof Error ? reason.message : 'Closing source upload failed.') }
    finally { setUploadingClosing(false) }
  }

  async function handlePrepareEvidence() {
    if (!asset || !analysis) return
    setError(''); setPhase('understanding')
    try {
      const queued = await startEvidenceAnalysisJob(asset.id, transcriptionLanguage, translateToEnglish)
      const evidence = await waitForBackgroundJob(queued, setActiveJob)
      setTranscript(evidence.transcript); setSemantic(evidence.semantic_analysis); setPhase('ready')
    } catch (reason) { setError(reason instanceof Error ? reason.message : 'Hosted evidence analysis failed.'); setPhase('error') }
  }

  function list(value: string) { return value.split(',').map((item) => item.trim()).filter(Boolean) }
  function ranges(value: string) {
    return value.split(',').map((item) => item.trim()).filter(Boolean).map((item) => {
      const [start, end] = item.split('-').map(Number)
      if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) throw new Error(`Invalid excluded range: ${item}`)
      return { start_seconds: start, end_seconds: end, reason: 'User excluded' }
    })
  }

  function currentBrief(): CreativeBrief {
    const variationDirection: Record<TrailerVariationPreset, string> = {
      cinematic_theatrical: 'Build a cinematic three-part arc with restrained titles.',
      action_teaser: 'Open on motion and escalate rapidly with rhythmic cuts.',
      emotional_character: 'Build around expressive reactions and retained dialogue.',
      suspense_mystery: 'Build ambiguity and tension without revealing the payoff.',
      music_driven_promo: 'Favor a rhythmic progression, visual energy, and minimal dialogue where permitted.',
      custom: '',
    }
    return {
      duration_seconds: targetDuration, genre, desired_mood: list(mood), narrative_pacing: pacing,
      important_themes: list(themes), important_visual_elements: list(visualElements),
      excluded_ranges: ranges(excludedRanges), music_sync_preference: musicSync,
      dialogue_preference: dialoguePreference, aspect_ratio: ratio,
      subtitle_mode: subtitleMode, allow_title_cards: true, avoid_spoilers: avoidSpoilers,
      use_each_shot_once: useEachShotOnce,
      allow_source_accents: allowSourceAccents && dialoguePreference !== 'music_only',
      additional_instructions: [variationDirection[variationPreset], briefNotes].filter(Boolean).join(' ').slice(0, 1200),
      min_clip_duration_seconds: 0.8, max_clip_duration_seconds: 5,
    }
  }

  function loadAgentTimeline(planned: AgentPlanResult) {
    const timeline = planned.multi_track_timeline
    setClips(planned.clips)
    setDialogueTrack(timeline?.dialogue_track ?? [])
    setSourceAccents(timeline?.source_accents ?? [])
    setSoundtrackPlacement(timeline?.soundtrack_track ?? null)
    setTitleCards(timeline?.title_cards ?? [])
    setTextOverlays(timeline?.text_overlays ?? [])
    setSubtitleMode(timeline?.subtitle_track?.mode ?? 'none')
    setBurnSubtitles(timeline?.subtitle_track?.burn_in ?? false)
    setMultiTrackEnabled(timeline != null)
    if (timeline?.soundtrack_track) {
      setSoundtrackFadeIn(timeline.soundtrack_track.fade_in_seconds)
      setSoundtrackFadeOut(timeline.soundtrack_track.fade_out_seconds)
    }
    setPlanSource('agent')
  }

  async function handleAgentPlan() {
    if (lockedRenderId) return
    if (!asset || !semantic || !transcript) return
    setError(''); setResult(null); setPhase('planning')
    try {
      const brief = currentBrief()
      const planned = await createAgentPlan(asset.id, brief, music?.id ?? null)
      setAgentPlan(planned)
      if (planned.status === 'valid') loadAgentTimeline(planned)
      else setError('The agent plan was generated but failed deterministic validation. Review the failed checks below.')
      setPhase(planned.status === 'valid' ? 'ready' : 'error')
    } catch (reason) { setError(reason instanceof Error ? reason.message : 'Agent planning failed.'); setPhase('error') }
  }

  async function handleRevision() {
    if (lockedRenderId) return
    if (!agentPlan) return
    setError(''); setPhase('planning')
    try {
      const revised = await reviseAgentPlan(agentPlan.id, revisionFeedback, 2)
      setAgentPlan(revised)
      if (revised.status === 'valid') { loadAgentTimeline(revised); setPhase('ready') }
      else { setError('The bounded revision attempts completed, but deterministic validation still failed.'); setPhase('error') }
    } catch (reason) { setError(reason instanceof Error ? reason.message : 'Agent revision failed.'); setPhase('error') }
  }

  function normalize(next: TimelineClip[]) {
    const pictureChanged = next.length !== clips.length || next.some((clip, index) => {
      const before = clips[index]
      return clip.source_asset_id !== before.source_asset_id || clip.source_start_seconds !== before.source_start_seconds
        || clip.source_end_seconds !== before.source_end_seconds || clip.transition_to_next?.kind !== before.transition_to_next?.kind
        || clip.transition_to_next?.duration_seconds !== before.transition_to_next?.duration_seconds
    })
    setClips(next.map((clip, order) => ({
      ...clip, order, music_cue_id: pictureChanged ? null : clip.music_cue_id,
      transition_to_next: order === next.length - 1 ? { kind: 'hard_cut', duration_seconds: 0 } : clip.transition_to_next ?? { kind: 'hard_cut', duration_seconds: 0 },
    })))
  }
  function moveClip(index: number, direction: -1 | 1) {
    const target = index + direction
    if (target < 0 || target >= clips.length) return
    const next = [...clips]; [next[index], next[target]] = [next[target], next[index]]; normalize(next)
  }
  function updateClip(index: number, field: 'source_start_seconds' | 'source_end_seconds', value: number) {
    normalize(clips.map((clip, clipIndex) => clipIndex === index ? { ...clip, [field]: value } : clip))
  }
  function updateAudioPolicy(index: number, policy: SourceAudioPolicy) {
    normalize(clips.map((clip, clipIndex) => clipIndex === index ? {
      ...clip,
      source_audio_policy: policy,
      selected_dialogue_segment_ids: policy === 'preserve_selected_dialogue' ? clip.selected_dialogue_segment_ids : [],
    } : clip))
  }
  function updateSelectedDialogue(index: number, segmentIds: string[]) {
    normalize(clips.map((clip, clipIndex) => clipIndex === index ? { ...clip, selected_dialogue_segment_ids: segmentIds } : clip))
  }
  function updateTransition(index: number, kind: VisualTransitionKind, duration: number) {
    setMultiTrackEnabled(true)
    normalize(clips.map((clip, clipIndex) => clipIndex === index ? {
      ...clip,
      transition_to_next: { kind, duration_seconds: kind === 'hard_cut' ? 0 : duration },
      source_audio_policy: 'mute_source_audio',
      selected_dialogue_segment_ids: [],
    } : clip))
  }
  function updateDialogue(index: number, patch: Partial<DialogueTrackClip>) {
    setMultiTrackEnabled(true)
    setDialogueTrack(dialogueTrack.map((item, itemIndex) => itemIndex === index ? { ...item, ...patch } : item))
  }
  function addDialogueSegment(segmentId: string) {
    if (!asset || !transcript) return
    const segment = transcript.segments.find((item) => item.id === segmentId)
    if (!segment || dialogueTrack.some((item) => item.transcript_segment_id === segment.id)) return
    const linked = clips.find((clip) => segment.start_seconds >= clip.source_start_seconds - 0.05 && segment.end_seconds <= clip.source_end_seconds + 0.05)
    let timelineStart = 0
    for (const clip of clips) {
      if (clip.order === linked?.order) break
      timelineStart += clipDuration(clip) - (clip.transition_to_next.kind === 'cross_dissolve' ? clip.transition_to_next.duration_seconds : 0)
    }
    setDialogueTrack([...dialogueTrack, {
      id: `dialogue-${segment.id}-${dialogueTrack.length + 1}`,
      source_asset_id: asset.id,
      transcript_segment_id: segment.id,
      source_start_seconds: segment.start_seconds,
      source_end_seconds: segment.end_seconds,
      timeline_start_seconds: Math.max(0, timelineStart),
      linked_visual_clip_order: linked?.order ?? null,
      edit_kind: linked ? 'synchronous' : 'overlay',
      fade_in_seconds: 0.04,
      fade_out_seconds: 0.08,
      gain: 1,
    }])
    setMultiTrackEnabled(true)
    normalize(clips.map((clip) => ({ ...clip, source_audio_policy: 'mute_source_audio', selected_dialogue_segment_ids: [] })))
  }
  function addShot(shotIndex: number) {
    if (lockedRenderId) return
    if (!asset || !analysis) return
    const shot = analysis.shots[shotIndex]
    const duration = Math.min(5, shot.duration_seconds)
    normalize([...clips, { source_asset_id: asset.id, source_start_seconds: shot.start_seconds, source_end_seconds: shot.start_seconds + duration, order: clips.length, shot_id: shot.id, label: `Shot ${shot.index + 1}`, source_audio_policy: dialoguePreference === 'music_only' ? 'mute_source_audio' : 'preserve_dialogue', selected_dialogue_segment_ids: [], transition_to_next: { kind: 'hard_cut', duration_seconds: 0 } }])
  }
  function addTitleCard(placement: TitleCard['placement']) {
    const duration = Math.min(2, Math.max(0.5, timelineDuration))
    const start = placement === 'opening' ? 0 : placement === 'closing' ? Math.max(0, timelineDuration - duration) : Math.max(0, timelineDuration / 2 - duration / 2)
    setTitleCards([...titleCards, {
      id: `title-${Date.now()}`, text: placement === 'closing' ? 'COMING SOON' : 'YOUR TITLE',
      start_seconds: start, end_seconds: start + duration, placement, position: 'center',
      font_family: 'Segoe UI', font_size: 64, text_color: '#FFFFFF', background_color: '#000000',
      fade_in_seconds: 0.25, fade_out_seconds: 0.25, evidence_refs: [], user_supplied: true,
    }])
    setMultiTrackEnabled(true)
  }
  function addTextOverlay() {
    setTextOverlays([...textOverlays, {
      id: `overlay-${Date.now()}`, text: 'TEXT OVERLAY', start_seconds: 0,
      end_seconds: Math.min(2, timelineDuration), position: 'bottom', font_family: 'Segoe UI',
      font_size: 38, text_color: '#FFFFFF', fade_in_seconds: 0.15, fade_out_seconds: 0.15,
      evidence_refs: [], user_supplied: true,
    }])
    setMultiTrackEnabled(true)
  }
  async function refreshVersions() {
    setVersions(await getTrailerVersions(projectId))
  }
  async function handleSaveVersion() {
    if (!asset || !result || savingVersion) return
    setError(''); setSaveNotice(null); setSavingVersion(true)
    try {
      const saved = await saveTrailerVersion(
        projectId, asset.id, versionName, variationPreset,
        (planSource === 'agent' ? agentPlan?.creative_brief : null) ?? currentBrief(),
        planSource === 'agent' ? agentPlan : null, result,
      )
      setVersions((current) => [saved, ...current.filter((item) => item.id !== saved.id)])
      setSelectedVersions((current) => [...new Set([...current, saved.id])])
      setSaveNotice({ message: `Saved “${saved.name}”.`, failed: false })
      setSavedProjects(rememberProject(projectId, saved.name))
    } catch (reason) { setSaveNotice({ message: reason instanceof Error ? reason.message : 'Version save failed.', failed: true }) }
    finally { setSavingVersion(false) }
  }
  async function handleReference(file?: File) {
    if (!file) return
    setError(''); setPhase('analyzing')
    try {
      const saved = await uploadReferenceVersion(projectId, file)
      setSavedProjects(rememberProject(projectId, saved.name))
      await refreshVersions()
      setSelectedVersions((current) => [...new Set([...current, saved.id])])
      setPhase('ready')
    }
    catch (reason) { setError(reason instanceof Error ? reason.message : 'Reference analysis failed.'); setPhase('error') }
  }
  async function handleResume(item: TrailerVersion) {
    setError('')
    try {
      const workspace = await resumeTrailerVersion(item.id)
      setAsset(workspace.asset); setAnalysis(workspace.analysis); setTranscript(workspace.transcript)
      const lock = item.render?.render_settings?.picture_lock
      setLockedRenderId(lock?.render_id ?? null)
      setReplaceEnding(Boolean(lock?.closing_clip))
      setClosingSource(workspace.closing_source ?? null)
      setClosingStart(lock?.closing_clip ? String(lock.closing_clip.source_start_seconds) : '')
      setClosingEnd(lock?.closing_clip ? String(lock.closing_clip.source_end_seconds) : '')
      setSemantic(workspace.semantic); setMusic(workspace.music); setAgentPlan(item.plan)
      if (item.plan) loadAgentTimeline(item.plan)
      else setPlanSource(item.render?.render_settings?.strategy ?? 'baseline_a')
      if (item.render) {
        const timeline = item.render.multi_track_timeline
        setClips(item.render.timeline); setDialogueTrack(timeline?.dialogue_track ?? [])
        setSourceAccents(timeline?.source_accents ?? [])
        setSoundtrackPlacement(timeline?.soundtrack_track ?? null)
        setTitleCards(timeline?.title_cards ?? []); setTextOverlays(timeline?.text_overlays ?? [])
        setSubtitleMode(timeline?.subtitle_track?.mode ?? 'none'); setBurnSubtitles(timeline?.subtitle_track?.burn_in ?? false)
        setMultiTrackEnabled(Boolean(timeline))
        if (timeline?.soundtrack_track) {
          setSoundtrackFadeIn(timeline.soundtrack_track.fade_in_seconds)
          setSoundtrackFadeOut(timeline.soundtrack_track.fade_out_seconds)
        }
        const settings = item.render.render_settings
        if (settings) {
          setRatio(settings.aspect_ratio); setExportPreset(settings.export_preset)
          setFramingMode(settings.framing_mode); setCropAnchor(settings.crop_anchor)
          setAudioMixMode(settings.audio_mix_mode); setNormalizeLoudness(settings.normalize_loudness)
          setSoundtrackVolume(settings.soundtrack_volume); setDuckedSoundtrackVolume(settings.ducked_soundtrack_volume)
        }
      }
      const brief = item.creative_brief
      setUseEachShotOnce(item.render?.render_settings?.use_each_shot_once ?? brief?.use_each_shot_once ?? false)
      setAllowSourceAccents(item.render?.render_settings?.allow_source_accents ?? brief?.allow_source_accents ?? false)
      if (brief) {
        setGenre(brief.genre); setMood(brief.desired_mood.join(', ')); setPacing(brief.narrative_pacing)
        setThemes(brief.important_themes.join(', ')); setVisualElements(brief.important_visual_elements.join(', '))
        setExcludedRanges(brief.excluded_ranges.map((range) => `${range.start_seconds}-${range.end_seconds}`).join(', '))
        setMusicSync(brief.music_sync_preference); setDialoguePreference(brief.dialogue_preference)
        setTargetDuration(brief.duration_seconds); setAvoidSpoilers(brief.avoid_spoilers)
        setBriefNotes(brief.additional_instructions)
      }
      setVariationPreset(item.preset); setVersionName(item.name); setResult(item.render); setPhase('ready')
    } catch (reason) { setError(reason instanceof Error ? reason.message : 'Could not resume version.') }
  }
  async function handleCritique(versionId: string, revise = false) {
    setError(''); setPhase('understanding')
    try {
      const updated = revise ? await reviewTrailerVersion(versionId, revisionLimit) : await critiqueTrailerVersion(versionId)
      await refreshVersions(); setSelectedVersions((current) => [...new Set([...current, updated.id])]); setPhase('ready')
    } catch (reason) { setError(reason instanceof Error ? reason.message : 'Post-render review failed.'); setPhase('error') }
  }
  async function handleRenderChange(versionId: string, form: HTMLFormElement) {
    const data = new FormData(form)
    const feedback = String(data.get('feedback') ?? '').trim()
    const scope = String(data.get('clip') ?? '')
    if (!feedback) {
      setChangeRequest({ versionId, pending: false, message: 'Describe the change you want.' })
      return
    }
    setChangeRequest({ versionId, pending: true, message: 'Planning and rendering your change…' })
    try {
      const updated = await requestRenderChanges(versionId, feedback, scope === '' ? null : Number(scope))
      setVersions((current) => [...current, updated])
      setSelectedVersions([versionId, updated.id])
      setComparison(null)
      form.reset()
      setChangeRequest({ versionId, pending: false, message: 'Saved a new version and selected both versions for comparison.' })
    } catch (reason) {
      setChangeRequest({ versionId, pending: false, message: reason instanceof Error ? reason.message : 'Could not apply the requested change.' })
    }
  }
  async function handleCompare() {
    if (!selectedVersions.length) return
    setError('')
    try { setComparison(await compareTrailerVersions(selectedVersions, manualRatings)) }
    catch (reason) { setError(reason instanceof Error ? reason.message : 'Comparison failed.') }
  }
  function openBlindComparison() {
    if (selectedVersions.length !== 2 || blindCandidates.length !== 2) return
    const reverse = crypto.getRandomValues(new Uint8Array(1))[0] % 2 === 1
    setBlindChoice(null)
    setBlindVersions(reverse ? [...blindCandidates].reverse() : blindCandidates)
    blindDialog.current?.showModal()
  }
  async function handleComparisonDownload(format: 'json' | 'csv') {
    setError('')
    try { await downloadComparison(selectedVersions, format, manualRatings) }
    catch (reason) { setError(reason instanceof Error ? reason.message : 'Comparison export failed.') }
  }
  function rateVersion(versionId: string, metric: string, value: string) {
    setManualRatings((current) => {
      const ratings = { ...current[versionId] }
      if (value === '') delete ratings[metric]
      else ratings[metric] = Number(value)
      return { ...current, [versionId]: ratings }
    })
  }

  return <div className="app-shell">
    <header>
      <div className="brand"><span className="brand-mark"><Clapperboard size={20} /></span><span>TRAILER<span>LAB</span></span></div>
      <div className="project-tools">
        {savedProjects.length > 0 && <select aria-label="Open saved project" value={savedProjects.some((item) => item.id === projectId) ? projectId : ''} onChange={(event) => window.location.assign(projectUrl(event.target.value))}>
          <option value="" disabled>Open saved project</option>
          {savedProjects.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select>}
        <a className="download action action-accent" href={window.location.pathname} target="_blank" rel="noopener"><Plus size={15} aria-hidden="true" />New project</a>
        <div className="phase-pill"><i className={phase} /> {phase === 'idle' ? 'Ready' : phase}</div>
      </div>
    </header>
    <main>
      {activeJob && <section className={`job-progress ${activeJob.state}`} aria-live="polite"><div><strong>{activeJob.stage.replaceAll('_', ' ')}</strong><span>{activeJob.message}</span></div><output>{Math.round(activeJob.progress * 100)}%</output><progress max="1" value={activeJob.progress} /></section>}
      <section className="hero phase-two-hero"><div><p className="eyebrow">PHASE 04 · CINEMATIC FINISHING</p><h1>Understand the footage.<br /><em>Finish every format.</em></h1></div><p>Build multi-track trailers with multilingual dialogue, subtitles, titles, overlays, deterministic reframing, and validated platform exports.</p></section>

      <div className="studio-grid">
        <section className="panel source-panel">
          <div className="panel-title"><span><Film size={17} /> Source footage</span>{asset && <small>{formatTime(asset.metadata.duration_seconds)}</small>}</div>
          {!asset ? <button className="dropzone" onClick={() => videoInput.current?.click()} onDragOver={(event) => event.preventDefault()} onDrop={(event) => { event.preventDefault(); void handleVideo(event.dataTransfer.files[0]) }}>
            {phase === 'uploading' || phase === 'analyzing' ? <LoaderCircle className="spin" size={34} /> : <Upload size={34} />}<strong>{phase === 'uploading' ? 'Uploading footage…' : phase === 'analyzing' ? 'Detecting shots…' : 'Drop your footage here'}</strong><span>MP4, MOV or M4V · short footage recommended</span>
          </button> : <div className="source-preview"><video controls src={asset.media_url} /><div className="file-meta"><div><strong>{asset.original_name}</strong><span>{asset.metadata.width}×{asset.metadata.height} · {analysis?.shot_count ?? '…'} shots · {analysis?.processing_latency_seconds.toFixed(2) ?? '…'}s analysis</span></div><button className="icon-button" title="Replace video" onClick={() => videoInput.current?.click()}><Upload size={17} /></button></div></div>}
          <input ref={videoInput} hidden type="file" accept="video/mp4,video/quicktime,.m4v" onChange={(event) => void handleVideo(event.target.files?.[0])} />
        </section>

        <aside className="panel controls-panel phase-two-controls">
          <div className="panel-title"><span><Scissors size={16} /> Edit plan</span></div>
          <label>Target duration <output>{targetDuration.toFixed(0)}s</output><input type="range" min="2" max={Math.min(60, asset?.metadata.duration_seconds ?? 60)} step="1" value={targetDuration} disabled={!asset || Boolean(lockedRenderId)} onChange={(event) => setTargetDuration(Number(event.target.value))} /></label>
          <fieldset><legend>Baseline strategy</legend><div className="strategy-grid"><button type="button" className={strategy === 'baseline_a' ? 'selected' : ''} onClick={() => setStrategy('baseline_a')}><strong>Baseline A</strong><span>Shot-aware</span></button><button type="button" className={strategy === 'baseline_b' ? 'selected' : ''} disabled={!music || music.analysis.is_silent} onClick={() => setStrategy('baseline_b')}><strong>Baseline B</strong><span>Beat-aligned</span></button></div></fieldset>
          <fieldset disabled={Boolean(lockedRenderId)}><legend>Aspect ratio</legend><div className="ratio-grid">{['16:9', '9:16', '1:1'].map((item) => <button type="button" className={ratio === item ? 'selected' : ''} key={item} onClick={() => setRatio(item)}>{item}<span>{item === '16:9' ? 'Landscape' : item === '9:16' ? 'Portrait' : 'Square'}</span></button>)}</div></fieldset>
          <label>Export preset<select disabled={Boolean(lockedRenderId)} value={exportPreset} onChange={(event) => { const value = event.target.value as ExportPreset; setExportPreset(value); if (value === 'cinematic_trailer') { setRatio('16:9'); setFramingMode('fit') } else if (value === 'vertical_teaser') { setRatio('9:16'); setFramingMode('fill') } else if (value === 'square_promo') { setRatio('1:1'); setFramingMode('fill') } }}><option value="cinematic_trailer">Cinematic trailer</option><option value="vertical_teaser">Vertical teaser</option><option value="square_promo">Square promotion</option><option value="custom">Custom</option></select></label>
          <label>Framing<select disabled={Boolean(lockedRenderId)} value={framingMode} onChange={(event) => setFramingMode(event.target.value as FramingMode)}><option value="fit">Fit with letterbox</option><option value="fill">Fill and crop</option></select></label>
          {framingMode === 'fill' && <label>Crop anchor<select disabled={Boolean(lockedRenderId)} value={cropAnchor} onChange={(event) => setCropAnchor(event.target.value as CropAnchor)}><option value="center">Center</option><option value="top">Top</option><option value="bottom">Bottom</option><option value="left">Left</option><option value="right">Right</option></select></label>}
          <button className="secondary-button" disabled={!analysis || phase === 'planning' || Boolean(lockedRenderId)} onClick={() => void handlePlan()}>{phase === 'planning' ? <LoaderCircle className="spin" size={17} /> : <WandSparkles size={17} />} Generate timeline</button>
          <button className="render-button" disabled={!clips.length || phase === 'rendering' || uploadingClosing} onClick={() => void handleRender()}>{phase === 'rendering' ? <><LoaderCircle className="spin" size={18} /> Rendering & verifying…</> : <><Clapperboard size={18} /> {lockedRenderId ? 'Render locked picture' : `Render ${clips.length || ''} ${planSource === 'agent' ? 'agent' : 'baseline'} clips`}</>}</button>
          {error && <div className="error"><X size={16} />{error}</div>}
        </aside>
      </div>

      <section className="panel soundtrack-panel"><div className="panel-title"><span><Music size={16} /> Optional soundtrack</span>{music && <small>{music.original_name}</small>}</div>
        {!music ? <button className="music-drop" onClick={() => musicInput.current?.click()}><Upload size={17} /><span>Upload MP3 or WAV for beat-aware editing</span></button> : <div className="music-analysis"><Waveform music={music} /><button className="icon-button" title="Replace soundtrack" onClick={() => musicInput.current?.click()}><Upload size={16} /></button></div>}
        {music && <div className="audio-mix-controls"><label>Mix behavior<select value={audioMixMode} onChange={(event) => setAudioMixMode(event.target.value as AudioMixMode)}><option value="dialogue_ducking">Duck under transcript dialogue</option><option value="fixed">Fixed soundtrack gain</option></select></label><label>Music gain <output>{Math.round(soundtrackVolume * 100)}%</output><input type="range" min="0" max="1" step="0.01" value={soundtrackVolume} onChange={(event) => { const value = Number(event.target.value); setSoundtrackVolume(value); setDuckedSoundtrackVolume((current) => Math.min(current, value)) }} /></label>{audioMixMode === 'dialogue_ducking' && <label>Ducked gain <output>{Math.round(duckedSoundtrackVolume * 100)}%</output><input type="range" min="0" max={soundtrackVolume} step="0.01" value={duckedSoundtrackVolume} onChange={(event) => setDuckedSoundtrackVolume(Number(event.target.value))} /></label>}<label className="normalize-check"><input type="checkbox" checked={normalizeLoudness} onChange={(event) => setNormalizeLoudness(event.target.checked)} /> Normalize final audio to −16 LUFS</label>{audioMixMode === 'dialogue_ducking' && !transcript?.has_speech && <p>Ducking will use transcript intervals once speech evidence is available; otherwise the normal gain is retained.</p>}</div>}
        <input ref={musicInput} hidden type="file" disabled={uploadingSoundtrack} accept=".mp3,.wav,.m4a,.aac,.flac" onChange={(event) => {
          const file = event.currentTarget.files?.[0]
          event.currentTarget.value = ''
          void handleMusic(file)
        }} />
        {uploadingSoundtrack && <p role="status">Analyzing soundtrack…</p>}
        {soundtrackError && <p className="error" role="alert">{soundtrackError}</p>}
      </section>

      <section className="panel agent-panel">
        <div className="panel-title"><span><BrainCircuit size={17} /> Agentic trailer planner</span><small className={provider?.model_configured ? 'provider-ready' : 'provider-missing'}>{provider?.model_configured ? `${provider.model_provider} · ${provider.planner_model}` : provider?.hosted_inference_enabled === false ? 'Public studio' : 'Provider not configured'}</small></div>
        <div className="agent-layout">
          <div className="brief-form">
            <label>Genre or style<input value={genre} onChange={(event) => setGenre(event.target.value)} /></label>
            <label>Desired mood<input value={mood} onChange={(event) => setMood(event.target.value)} placeholder="tense, mysterious" /></label>
            <label>Narrative pacing<select value={pacing} onChange={(event) => setPacing(event.target.value as CreativeBrief['narrative_pacing'])}><option value="slow_build">Slow build</option><option value="steady">Steady</option><option value="fast">Fast</option><option value="crescendo">Crescendo</option></select></label>
            <label>Music synchronization<select value={musicSync} onChange={(event) => setMusicSync(event.target.value as CreativeBrief['music_sync_preference'])}><option value="none">None</option><option value="subtle">Subtle</option><option value="strong">Strong</option></select></label>
            <label>Dialogue preference<select value={dialoguePreference} onChange={(event) => setDialoguePreference(event.target.value as DialoguePreference)}><option value="preserve_important_dialogue">Preserve important dialogue</option><option value="selective_dialogue">Selective dialogue</option><option value="music_only">Music-only trailer</option></select></label>
            <label>Speech language<input value={transcriptionLanguage} onChange={(event) => setTranscriptionLanguage(event.target.value || 'auto')} placeholder="auto, es, hi, ja…" /></label>
            <label>Subtitles<select value={subtitleMode} onChange={(event) => { setSubtitleMode(event.target.value as SubtitleMode); setMultiTrackEnabled(event.target.value !== 'none' || multiTrackEnabled) }}><option value="none">None</option><option value="original">Original language</option><option value="english">English</option><option value="bilingual">Bilingual</option></select></label>
            <label className="spoiler-check"><input type="checkbox" checked={translateToEnglish} onChange={(event) => setTranslateToEnglish(event.target.checked)} /> Translate speech to English for planning</label>
            <label className="spoiler-check"><input type="checkbox" checked={burnSubtitles} disabled={subtitleMode === 'none'} onChange={(event) => { setBurnSubtitles(event.target.checked); setMultiTrackEnabled(true) }} /> Burn subtitles into MP4</label>
            <label>Themes<input value={themes} onChange={(event) => setThemes(event.target.value)} placeholder="isolation, discovery" /></label>
            <label>Important visual elements<input value={visualElements} onChange={(event) => setVisualElements(event.target.value)} placeholder="city lights, close-ups" /></label>
            <label className="wide">Excluded source ranges<input value={excludedRanges} onChange={(event) => setExcludedRanges(event.target.value)} placeholder="8-10, 22.5-25" /></label>
            <label className="wide">Creative direction<textarea value={briefNotes} onChange={(event) => setBriefNotes(event.target.value)} /></label>
            <label className="spoiler-check"><input type="checkbox" checked={avoidSpoilers} onChange={(event) => setAvoidSpoilers(event.target.checked)} /> Avoid spoilers</label>
            <label className="spoiler-check"><input type="checkbox" checked={useEachShotOnce} onChange={(event) => setUseEachShotOnce(event.target.checked)} /> Use each source shot once</label>
            <label className="spoiler-check"><input type="checkbox" checked={allowSourceAccents && dialoguePreference !== 'music_only'} disabled={dialoguePreference === 'music_only' || !asset?.metadata.has_audio} onChange={(event) => setAllowSourceAccents(event.target.checked)} /> Allow brief source audio accents</label>
          </div>
          <div className="agent-actions">
            <div className="provider-card"><span>Vision</span><strong>{provider?.vision_model ?? '—'}</strong><span>Transcription</span><strong>{provider?.transcription_model ?? '—'}</strong><p>API keys remain server-side and are never persisted.</p></div>
            <button className="secondary-button" disabled={!analysis || !provider?.model_configured || (!!asset?.metadata.has_audio && !provider?.transcription_configured) || phase === 'understanding'} onClick={() => void handlePrepareEvidence()}>{phase === 'understanding' ? <LoaderCircle className="spin" size={17} /> : <Eye size={17} />} Inspect speech & frames</button>
            <button className="agent-button" disabled={!semantic || !transcript || !provider?.model_configured || phase === 'planning' || Boolean(lockedRenderId)} onClick={() => void handleAgentPlan()}>{phase === 'planning' ? <LoaderCircle className="spin" size={17} /> : <BrainCircuit size={17} />} Plan with evidence tools</button>
            {agentPlan && !agentPlan.validation.passed && <><label className="revision-feedback">Revision direction<textarea value={revisionFeedback} onChange={(event) => setRevisionFeedback(event.target.value)} /></label><button className="agent-button" disabled={phase === 'planning'} onClick={() => void handleRevision()}>{phase === 'planning' ? <LoaderCircle className="spin" size={17} /> : <WandSparkles size={17} />} Revise failed plan (max 2)</button></>}
            {!provider?.model_configured && <p className="provider-help">{provider?.hosted_inference_enabled === false ? <>Upload footage, edit a timeline and render using Baselines A/B. Hosted AI generation is disabled in the public studio. <a href="/demo/">Watch a saved AI editing run.</a></> : <>Set MODEL_API_KEY or OPENAI_API_KEY in <code>.env</code>. Baselines remain available without it.</>}</p>}
          </div>
        </div>
      </section>

      {(transcript || semantic) && <div className="evidence-grid">
        <section className="panel transcript-panel"><div className="panel-title"><span><MessageSquareText size={16} /> Timestamped transcript</span><small>{transcript?.has_speech ? `${transcript.language} · ${transcript.segments.length} segments` : 'No speech detected'}</small></div><div className="transcript-list">{transcript?.segments.length ? transcript.segments.map((segment) => <div key={segment.id}><time>{formatTime(segment.start_seconds)}–{formatTime(segment.end_seconds)}</time><p>{segment.text}</p>{segment.translated_text && <p className="translation">EN · {segment.translated_text}</p>}<span className={segment.cut_safe_after ? 'safe-cut' : 'protected-cut'}>{segment.cut_safe_after ? 'safe boundary' : 'protect dialogue'}</span></div>) : <p className="evidence-empty">No timestamped speech segments are available.</p>}</div></section>
        <section className="panel agent-trace-panel"><div className="panel-title"><span>Agent evidence trace</span><small>{agentPlan ? `${agentPlan.tool_trace.length} calls · revision ${agentPlan.revision_number}` : '0 tool calls'}</small></div>{agentPlan ? <><p className="agent-strategy">{agentPlan.overall_strategy}</p><div className="agent-trace">{agentPlan.tool_trace.map((call) => <div key={call.call_id}><b>{call.sequence}</b><span><strong>{call.tool_name}</strong><small>{call.output_summary}</small></span><em>{call.latency_seconds.toFixed(3)}s</em></div>)}</div><div className="agent-usage">{agentPlan.usage.total_tokens} tokens · {agentPlan.processing_latency_seconds.toFixed(2)}s · {agentPlan.usage.estimated_cost_usd == null ? 'cost not configured' : `$${agentPlan.usage.estimated_cost_usd.toFixed(5)}`}</div>{!agentPlan.validation.passed && <div className="revision-failures">{agentPlan.validation.checks.filter((check) => !check.passed).map((check) => <div key={check.name}><X size={12} /><span><strong>{check.name.replaceAll('_', ' ')}</strong><small>{check.actual}</small></span></div>)}</div>}{agentPlan.validation.warnings.length > 0 && <div className="quality-warnings">{agentPlan.validation.warnings.map((warning) => <div key={warning.name}><WandSparkles size={12} /><span><strong>{warning.name.replaceAll('_', ' ')}</strong><small>{warning.actual} · {warning.suggestion}</small></span></div>)}</div>}</> : <p className="evidence-empty">Prepare evidence, then run the agent to see each explicit retrieval and submission tool.</p>}</section>
      </div>}

      {analysis && <section className="panel shots-panel"><div className="panel-title"><span>Detected shots</span><small>{analysis.shot_count} candidates · {semantic ? 'hosted observations attached' : 'click to append'}</small></div><div className="shot-strip semantic-shots">{analysis.shots.map((shot) => { const observation = observations.get(shot.id); return <button type="button" className="shot-card" key={shot.id} onClick={() => addShot(shot.index)}><img src={shot.frame_url} alt={`Shot ${shot.index + 1}`} /><span><strong>{shot.index + 1}</strong>{formatTime(shot.start_seconds)}–{formatTime(shot.end_seconds)}</span><small>light {Math.round(shot.brightness * 100)} · motion {Math.round(shot.motion_intensity * 100)}</small>{Boolean(shot.additional_frames?.length) && <div className="shot-samples">{shot.additional_frames?.map((sample) => <img key={sample.frame_url} src={sample.frame_url} loading="lazy" alt={`Source frame at ${sample.time_seconds.toFixed(2)} seconds`} />)}</div>}{observation && <div className="shot-observation"><b>{observation.setting}</b><p>{observation.observable_actions.join(', ') || 'No clear action'}</p><span>{observation.visual_mood.join(' · ')} · {Math.round(observation.confidence * 100)}% confidence</span></div>}</button> })}</div></section>}

      {provider?.picture_lock_available && (lockedRenderId || (result?.validation.passed && result.render_settings)) && <section className="panel picture-lock-panel">
        <div className="panel-title"><span>Picture lock</span></div>
        <label><input type="checkbox" checked={Boolean(lockedRenderId)} disabled={phase === 'rendering' || uploadingClosing || (!lockedRenderId && !result?.validation.passed)} onChange={(event) => {
          setLockedRenderId(event.target.checked ? result?.id ?? null : null)
          setReplaceEnding(false)
          setClosingSource(null)
          setClosingStart(''); setClosingEnd('')
        }} /> Keep cuts, timing, framing and on-screen text from this render</label>
        {lockedRenderId && <>
          <p>Replace the soundtrack and render from the locked edit. An optional source ending replaces only the matching duration at the end.</p>
          <label><input type="checkbox" checked={replaceEnding} disabled={!multiTrackEnabled || phase === 'rendering' || uploadingClosing} onChange={(event) => setReplaceEnding(event.target.checked)} /> Require source footage for the ending</label>
          {replaceEnding && <fieldset disabled={phase === 'rendering' || uploadingClosing}>
            <legend>Closing source and exact trim</legend>
            <span>{(closingSource ?? asset)?.original_name}</span>
            <button className="action action-accent" type="button" onClick={() => closingInput.current?.click()}><Upload size={16} aria-hidden="true" />{uploadingClosing ? 'Uploading…' : 'Upload a separate closing source'}</button>
            {closingSource && closingSource.id !== asset?.id && <button type="button" onClick={() => setClosingSource(null)}>Use primary video</button>}
            <input ref={closingInput} hidden type="file" accept="video/mp4,video/quicktime,.m4v" onChange={(event) => { void handleClosingSource(event.target.files?.[0]); event.target.value = '' }} />
            {closingSource && closingSource.id !== asset?.id && <video controls preload="metadata" src={closingSource.media_url} />}
            <label>Source in (seconds) <input type="number" min="0" step="0.001" value={closingStart} onChange={(event) => setClosingStart(event.target.value)} /></label>
            <label>Source out (seconds) <input type="number" min="0" step="0.001" value={closingEnd} onChange={(event) => setClosingEnd(event.target.value)} /></label>
          </fieldset>}
        </>}
      </section>}

      <section className="panel timeline-panel multi-timeline" inert={Boolean(lockedRenderId)}><div className="panel-title"><span>Multi-clip timeline</span><small>{clips.length} clips · {timelineDuration.toFixed(2)}s</small></div>
        {clips.length ? <><div className="track clip-track">{clips.map((clip, index) => <div className="clip" key={`${clip.shot_id}-${index}`} style={{ width: `${(clipDuration(clip) / timelineDuration) * 100}%` }}><span>{index + 1}</span><small>{clipDuration(clip).toFixed(1)}s</small></div>)}</div><div className="clip-editor">{clips.map((clip, index) => { const availableSegments = transcript?.segments.filter((segment) => segment.start_seconds >= clip.source_start_seconds - 0.05 && segment.end_seconds <= clip.source_end_seconds + 0.05) ?? []; return <div className="clip-row" key={`${clip.shot_id}-${index}`}><b>{index + 1}</b><span title={clip.narrative_purpose}>{clip.narrative_purpose ?? clip.label ?? 'Custom clip'}{clip.music_cue_id && <small className="clip-score-cue">Score cue · {music?.analysis.music_cues?.find((cue) => cue.id === clip.music_cue_id)?.kind ?? clip.music_cue_id}</small>}</span><label>In <input type="number" step="0.1" min="0" max={asset?.metadata.duration_seconds} value={clip.source_start_seconds} onChange={(event) => updateClip(index, 'source_start_seconds', Number(event.target.value))} /></label><label>Out <input type="number" step="0.1" min="0" max={asset?.metadata.duration_seconds} value={clip.source_end_seconds} onChange={(event) => updateClip(index, 'source_end_seconds', Number(event.target.value))} /></label><label className="audio-policy">Source audio<select value={clip.source_audio_policy} onChange={(event) => updateAudioPolicy(index, event.target.value as SourceAudioPolicy)}><option value="preserve_dialogue">Preserve dialogue</option><option value="mute_source_audio">Mute source</option><option value="preserve_selected_dialogue">Selected dialogue</option></select></label>{clip.source_audio_policy === 'preserve_selected_dialogue' && <label className="dialogue-segments">Complete segments<select multiple value={clip.selected_dialogue_segment_ids} onChange={(event) => updateSelectedDialogue(index, Array.from(event.currentTarget.selectedOptions, (option) => option.value))}>{availableSegments.map((segment) => <option value={segment.id} key={segment.id}>{formatTime(segment.start_seconds)} {segment.text}</option>)}</select></label>}<button title="Move left" disabled={index === 0} onClick={() => moveClip(index, -1)}><ArrowLeft size={14} /></button><button title="Move right" disabled={index === clips.length - 1} onClick={() => moveClip(index, 1)}><ArrowRight size={14} /></button><button title="Remove clip" onClick={() => normalize(clips.filter((_, clipIndex) => clipIndex !== index))}><Trash2 size={14} /></button></div> })}</div></> : <div className="timeline-empty">Generate a baseline or an evidence-grounded agent plan to begin.</div>}
      </section>

      <section className="panel multitrack-panel" inert={Boolean(lockedRenderId)}>
        <div className="panel-title"><span>Phase 4 tracks</span><small>{multiTrackEnabled ? 'multi-track render enabled' : 'legacy EDL compatible'}</small></div>
        <div className="track-lane video-lane"><b>VIDEO</b><div>{clips.map((clip, index) => <div className="track-item" key={`video-track-${index}`}><span>V{index + 1} · {clipDuration(clip).toFixed(2)}s</span>{index < clips.length - 1 && <><select value={clip.transition_to_next?.kind ?? 'hard_cut'} onChange={(event) => updateTransition(index, event.target.value as VisualTransitionKind, clip.transition_to_next?.duration_seconds || 0.5)}><option value="hard_cut">Hard cut</option><option value="cross_dissolve">Cross-dissolve</option><option value="fade_to_black">Fade to black</option><option value="fade_from_black">Fade from black</option></select>{clip.transition_to_next?.kind !== 'hard_cut' && <input aria-label={`Transition ${index + 1} duration`} type="number" min="0.05" max="3" step="0.05" value={clip.transition_to_next.duration_seconds} onChange={(event) => updateTransition(index, clip.transition_to_next.kind, Number(event.target.value))} />}</>}</div>)}</div></div>
        <div className="track-lane dialogue-lane"><b>DIALOGUE</b><div>{dialogueTrack.length ? dialogueTrack.map((item, index) => { const segment = transcript?.segments.find((candidate) => candidate.id === item.transcript_segment_id); return <div className={`track-item relation-${item.edit_kind}`} key={item.id}><span>{item.edit_kind.replace('_', '-').toUpperCase()} · {segment?.text ?? item.transcript_segment_id}</span><label>At <input type="number" min="0" max={timelineDuration} step="0.05" value={item.timeline_start_seconds} onChange={(event) => updateDialogue(index, { timeline_start_seconds: Number(event.target.value) })} /></label><label>Relation <select value={item.edit_kind} onChange={(event) => updateDialogue(index, { edit_kind: event.target.value as DialogueEditKind })}><option value="synchronous">Synchronous</option><option value="j_cut">J-cut</option><option value="l_cut">L-cut</option><option value="overlay">Overlay</option></select></label><label>Fade in <input type="number" min="0" max="3" step="0.01" value={item.fade_in_seconds} onChange={(event) => updateDialogue(index, { fade_in_seconds: Number(event.target.value) })} /></label><label>Fade out <input type="number" min="0" max="3" step="0.01" value={item.fade_out_seconds} onChange={(event) => updateDialogue(index, { fade_out_seconds: Number(event.target.value) })} /></label><button title="Remove dialogue item" onClick={() => setDialogueTrack(dialogueTrack.filter((_, itemIndex) => itemIndex !== index))}><Trash2 size={14} /></button></div> }) : <span className="empty-track">No independently placed dialogue.</span>}</div></div>
        {transcript?.has_speech && <div className="dialogue-palette"><span>Add complete dialogue</span>{transcript.segments.map((segment) => <button type="button" disabled={dialogueTrack.some((item) => item.transcript_segment_id === segment.id)} onClick={() => addDialogueSegment(segment.id)} key={segment.id}>{formatTime(segment.start_seconds)} {segment.text}</button>)}</div>}
        <div className="track-lane soundtrack-lane"><b>MUSIC</b><div>{music ? <div className="track-item soundtrack-item"><span>{music.original_name}</span><label>Fade in <input type="number" min="0" max="5" step="0.1" value={soundtrackFadeIn} onChange={(event) => { setSoundtrackFadeIn(Number(event.target.value)); setMultiTrackEnabled(true) }} /></label><label>Fade out <input type="number" min="0" max="5" step="0.1" value={soundtrackFadeOut} onChange={(event) => { setSoundtrackFadeOut(Number(event.target.value)); setMultiTrackEnabled(true) }} /></label><small>{audioMixMode === 'dialogue_ducking' ? 'dialogue ducking' : 'fixed gain'}</small></div> : <span className="empty-track">No soundtrack.</span>}</div></div>
        {sourceAccents.length > 0 && <div className="track-lane"><b>SOURCE AUDIO</b><div>{sourceAccents.map((accent, index) => <div className="track-item" key={accent.id}><span>{accent.timeline_start_seconds.toFixed(2)}s · source {accent.source_start_seconds.toFixed(2)}–{accent.source_end_seconds.toFixed(2)}s</span><button title="Remove source audio accent" onClick={() => setSourceAccents(sourceAccents.filter((_, itemIndex) => itemIndex !== index))}><Trash2 size={14} /></button></div>)}</div></div>}
        <div className="track-lane subtitle-lane"><b>SUBTITLES</b><div><div className="track-item"><label>Mode <select value={subtitleMode} onChange={(event) => { setSubtitleMode(event.target.value as SubtitleMode); setMultiTrackEnabled(true) }}><option value="none">Off</option><option value="original">Original</option><option value="english">English</option><option value="bilingual">Bilingual</option></select></label><label><input type="checkbox" checked={burnSubtitles} disabled={subtitleMode === 'none'} onChange={(event) => setBurnSubtitles(event.target.checked)} /> Burn in</label><span>SRT is exported whenever subtitles are enabled.</span></div></div></div>
        <div className="track-lane title-lane"><b>TITLES</b><div>{titleCards.map((card, index) => <div className="track-item" key={card.id}><input value={card.text} aria-label={`Title ${index + 1} text`} onChange={(event) => setTitleCards(titleCards.map((item, itemIndex) => itemIndex === index ? { ...item, text: event.target.value } : item))} /><label>In <input type="number" min="0" max={timelineDuration} step="0.1" value={card.start_seconds} onChange={(event) => setTitleCards(titleCards.map((item, itemIndex) => itemIndex === index ? { ...item, start_seconds: Number(event.target.value) } : item))} /></label><label>Out <input type="number" min="0" max={timelineDuration} step="0.1" value={card.end_seconds} onChange={(event) => setTitleCards(titleCards.map((item, itemIndex) => itemIndex === index ? { ...item, end_seconds: Number(event.target.value) } : item))} /></label><select value={card.placement} onChange={(event) => setTitleCards(titleCards.map((item, itemIndex) => itemIndex === index ? { ...item, placement: event.target.value as TitleCard['placement'] } : item))}><option value="opening">Opening</option><option value="intermediate">Intermediate</option><option value="closing">Closing</option></select><select value={card.position} onChange={(event) => setTitleCards(titleCards.map((item, itemIndex) => itemIndex === index ? { ...item, position: event.target.value as TitleCard['position'] } : item))}><option value="top">Top</option><option value="center">Center</option><option value="bottom">Bottom</option></select><label>Size <input type="number" min="20" max="140" value={card.font_size} onChange={(event) => setTitleCards(titleCards.map((item, itemIndex) => itemIndex === index ? { ...item, font_size: Number(event.target.value) } : item))} /></label><label>Fade in <input type="number" min="0" max="2" step="0.05" value={card.fade_in_seconds} onChange={(event) => setTitleCards(titleCards.map((item, itemIndex) => itemIndex === index ? { ...item, fade_in_seconds: Number(event.target.value) } : item))} /></label><label>Fade out <input type="number" min="0" max="2" step="0.05" value={card.fade_out_seconds} onChange={(event) => setTitleCards(titleCards.map((item, itemIndex) => itemIndex === index ? { ...item, fade_out_seconds: Number(event.target.value) } : item))} /></label><button title="Remove title" onClick={() => setTitleCards(titleCards.filter((_, itemIndex) => itemIndex !== index))}><Trash2 size={14} /></button></div>)}<div className="track-actions"><button onClick={() => addTitleCard('opening')}>+ Opening</button><button onClick={() => addTitleCard('intermediate')}>+ Intermediate</button><button onClick={() => addTitleCard('closing')}>+ Closing</button></div></div></div>
        <div className="track-lane overlay-lane"><b>TEXT</b><div>{textOverlays.map((overlay, index) => <div className="track-item" key={overlay.id}><input value={overlay.text} aria-label={`Overlay ${index + 1} text`} onChange={(event) => setTextOverlays(textOverlays.map((item, itemIndex) => itemIndex === index ? { ...item, text: event.target.value } : item))} /><label>In <input type="number" min="0" max={timelineDuration} step="0.1" value={overlay.start_seconds} onChange={(event) => setTextOverlays(textOverlays.map((item, itemIndex) => itemIndex === index ? { ...item, start_seconds: Number(event.target.value) } : item))} /></label><label>Out <input type="number" min="0" max={timelineDuration} step="0.1" value={overlay.end_seconds} onChange={(event) => setTextOverlays(textOverlays.map((item, itemIndex) => itemIndex === index ? { ...item, end_seconds: Number(event.target.value) } : item))} /></label><select value={overlay.position} onChange={(event) => setTextOverlays(textOverlays.map((item, itemIndex) => itemIndex === index ? { ...item, position: event.target.value as TextOverlay['position'] } : item))}><option value="top">Top</option><option value="center">Center</option><option value="bottom">Bottom</option></select><label>Size <input type="number" min="14" max="110" value={overlay.font_size} onChange={(event) => setTextOverlays(textOverlays.map((item, itemIndex) => itemIndex === index ? { ...item, font_size: Number(event.target.value) } : item))} /></label><label>Fade in <input type="number" min="0" max="2" step="0.05" value={overlay.fade_in_seconds} onChange={(event) => setTextOverlays(textOverlays.map((item, itemIndex) => itemIndex === index ? { ...item, fade_in_seconds: Number(event.target.value) } : item))} /></label><label>Fade out <input type="number" min="0" max="2" step="0.05" value={overlay.fade_out_seconds} onChange={(event) => setTextOverlays(textOverlays.map((item, itemIndex) => itemIndex === index ? { ...item, fade_out_seconds: Number(event.target.value) } : item))} /></label><button title="Remove overlay" onClick={() => setTextOverlays(textOverlays.filter((_, itemIndex) => itemIndex !== index))}><Trash2 size={14} /></button></div>)}<button onClick={addTextOverlay}>+ Text overlay</button></div></div>
      </section>

      <section className="panel versions-panel">
        {versions.some((item) => !item.is_reference) && <label>Resume saved edit <select value="" onChange={(event) => {
          const item = versions.find((version) => version.id === event.target.value)
          if (item) void handleResume(item)
        }}><option value="">Select a version</option>{versions.filter((item) => !item.is_reference).map((item) => <option value={item.id} key={item.id}>{item.name}</option>)}</select></label>}
        <div className="panel-title"><span>Saved trailer versions</span><small>{versions.length} versions in this project</small></div>
        {provider?.model_configured && <small>Critique model · {provider.critique_model ?? provider.planner_model}</small>}
        <label>Post-render revision limit <select value={revisionLimit} onChange={(event) => setRevisionLimit(Number(event.target.value))}>
          <option value={1}>1 revision</option><option value={2}>2 revisions</option>
        </select></label>
        {phase === 'understanding' && <p role="status">Analysis or review is running.</p>}
        {versions.filter((item) => selectedVersions.includes(item.id) && item.critiques.length).map((item) => {
          const critique = item.critiques.at(-1)!
          return <details key={item.id}><summary>{item.name} · critique evidence and usage</summary>
            <p>{critique.model} · {critique.usage.total_tokens} tokens · {critique.latency_seconds.toFixed(2)}s</p>
            {critique.observations.map((observation, index) => <p key={index}>
              {observation.category} · {observation.evidence_refs.join(', ')}
            </p>)}
          </details>
        })}
        <div className="version-save">
          <input aria-label="Version name" value={versionName} onChange={(event) => setVersionName(event.target.value)} placeholder="Version name" />
          <select aria-label="Version preset" value={variationPreset} onChange={(event) => setVariationPreset(event.target.value as TrailerVariationPreset)}><option value="cinematic_theatrical">Cinematic theatrical</option><option value="action_teaser">Action teaser</option><option value="emotional_character">Emotional character</option><option value="suspense_mystery">Suspense / mystery</option><option value="music_driven_promo">Music-driven promo</option><option value="custom">Custom</option></select>
          <button className="action action-primary" disabled={!result || savingVersion} onClick={() => void handleSaveVersion()}><Save size={16} aria-hidden="true" />{savingVersion ? 'Saving…' : 'Save current render'}</button>
          <button className="action" onClick={() => referenceInput.current?.click()}><Upload size={16} aria-hidden="true" />Upload official reference</button>
          <input ref={referenceInput} hidden type="file" accept="video/mp4,video/quicktime,.m4v" onChange={(event) => void handleReference(event.target.files?.[0])} />
        </div>
        {saveNotice && <p className={saveNotice.failed ? 'error' : undefined} role={saveNotice.failed ? 'alert' : 'status'}>{saveNotice.message}</p>}
        <div className="version-grid">{versions.map((item) => {
          const critique = item.critiques.at(-1)
          const reviewDisabled = item.is_reference || !item.render?.validation.passed || !provider?.model_configured || phase === 'understanding' || Boolean(changeRequest?.pending)
          return <article className="version-card" key={item.id}>
            <label><input type="checkbox" checked={selectedVersions.includes(item.id)} onChange={(event) => {
              setSelectedVersions((selected) => event.target.checked ? [...selected, item.id] : selected.filter((id) => id !== item.id))
            }} /> Compare</label>
            <strong>{item.name}</strong>
            <small>{item.is_reference ? 'Official reference · isolated' : `${item.preset.replaceAll('_', ' ')} · revision ${item.revision_number}`}</small>
            {item.render?.output_url && <video controls preload="metadata" src={item.render.output_url} />}
            {item.render?.output_url && !item.is_reference && <a className="download" href={item.render.output_url} download>
              <Download size={16} /> Download this version
            </a>}
            {item.evidence?.contact_sheet_url && <img className="contact-sheet" src={item.evidence.contact_sheet_url} alt={`${item.name} sampled contact sheet`} />}
            {item.evidence && <small>{item.evidence.shot_count} output shots · {item.evidence.unique_source_shots ?? '—'} unique source shots · {item.evidence.unintended_black_frame_count} unexpected black samples · {item.evidence.integrated_loudness_lufs?.toFixed(1) ?? '—'} LUFS</small>}
            {critique && <div className={`critique-decision ${critique.decision}`}>
              <b>{critique.decision} · model judgment</b><span>{critique.summary}</span>
              {critique.observations.map((observation, index) => <p key={index}>
                <em>{observation.severity}</em> {observation.observation}
                <small>{observation.suggested_revision}</small>
              </p>)}
            </div>}
            {!item.is_reference && <div className="version-actions">
              <button className="action" disabled={reviewDisabled || Boolean(critique)} onClick={() => void handleCritique(item.id)}><MessageSquareText size={15} aria-hidden="true" />Critique render</button>
              <button className="action action-accent" disabled={reviewDisabled || !item.plan || item.revision_number >= 2 || Boolean(item.render?.render_settings?.picture_lock)} onClick={() => void handleCritique(item.id, true)}><WandSparkles size={15} aria-hidden="true" />Critique and revise</button>
            </div>}
            {item.selection_rationale && <p>{item.selection_rationale}</p>}
            {item.requested_change && <p className="version-request"><strong>Requested change</strong> {item.requested_change}</p>}
            {!item.is_reference && item.render?.validation.passed && item.render.output_url && item.render.render_settings && (
              item.render.render_settings.picture_lock
                ? <small>For shot changes, request a revision from the unlocked version.</small>
                : <details className="change-request">
                  <summary>Request changes</summary>
                  <form onSubmit={(event) => { event.preventDefault(); void handleRenderChange(item.id, event.currentTarget) }}>
                    <label>What should change?<textarea name="feedback" required maxLength={1200} rows={3} placeholder="Replace the opening shot with a clearer view of the character." /></label>
                    <label>Editing scope<select name="clip" defaultValue="">
                      <option value="">Apply the request to the timeline</option>
                      {item.render.timeline.map((clip, index) => <option value={index} key={clip.order}>Only replace shot {index + 1}{index === 0 ? ' (opening)' : ''}</option>)}
                    </select></label>
                    <small>A single-shot replacement keeps the cut timing and other tracks. It requires a muted shot or footage without attached source audio.</small>
                    {!provider?.model_configured && <small>AI planning must be configured to request changes.</small>}
                    <button type="submit" className="action action-primary" disabled={reviewDisabled}>
                      <WandSparkles size={15} aria-hidden="true" />Render requested change
                    </button>
                    {changeRequest?.versionId === item.id && <p role="status">{changeRequest.message}</p>}
                  </form>
                </details>
            )}
          </article>
        })}</div>
      </section>

      <section className="panel comparison-panel">
        <div className="panel-title"><span>Comparative evaluation</span><small>Measurements, model judgments, and human ratings remain separate</small></div>
        {comparison && <div className="comparison-scroll"><table>
          <thead><tr><th>Version</th><th>Mapped dialogue lines</th><th>Render seconds</th><th>Source diversity</th></tr></thead>
          <tbody>{comparison.rows.map((row) => <tr key={row.version_id}>
            <td>{row.name}</td><td>{row.dialogue_segments_retained ?? '—'}</td>
            <td>{row.rendering_latency_seconds?.toFixed(2) ?? '—'}</td>
            <td>{row.source_diversity_ratio == null ? '—' : `${Math.round(row.source_diversity_ratio * 100)}%`}</td>
          </tr>)}</tbody>
        </table></div>}
        <div className="comparison-actions">
          <button className="action action-primary" disabled={!selectedVersions.length} onClick={() => void handleCompare()}><GitCompareArrows size={16} aria-hidden="true" />Compare selected</button>
          <button className="action action-accent" disabled={selectedVersions.length !== 2 || blindCandidates.length !== 2} onClick={openBlindComparison}><Shuffle size={16} aria-hidden="true" />Blind A/B</button>
          <div className="comparison-exports" role="group" aria-label="Comparison exports">
            <button className="action" disabled={!selectedVersions.length} onClick={() => void handleComparisonDownload('json')}><Download size={15} aria-hidden="true" />Download JSON</button>
            <button className="action" disabled={!selectedVersions.length} onClick={() => void handleComparisonDownload('csv')}><Download size={15} aria-hidden="true" />Download CSV</button>
          </div>
        </div>
        <dialog className="blind-review" ref={blindDialog} aria-labelledby="blind-title" onClose={() => { setBlindVersions([]); setBlindChoice(null) }}>
          <div className="panel-title"><h2 id="blind-title">Blind A/B</h2><button className="action" type="button" onClick={() => blindDialog.current?.close()}><X size={16} aria-hidden="true" />Close</button></div>
          <div className="blind-players">{blindVersions.map((item, index) => <div key={item.id}><h3>{index === 0 ? 'A' : 'B'}{blindChoice ? ` · ${item.name}` : ''}</h3><video controls preload="metadata" aria-label={index === 0 ? 'Version A playback' : 'Version B playback'} src={item.render?.output_url ?? ''} /></div>)}</div>
          {blindChoice ? <p role="status">{blindChoice === 'Tie' ? 'You chose no preference.' : `You preferred ${blindChoice}.`}</p> : <div className="comparison-actions"><button className="action action-accent" onClick={() => setBlindChoice('A')}>Prefer A</button><button className="action action-accent" onClick={() => setBlindChoice('B')}>Prefer B</button><button className="action" onClick={() => setBlindChoice('Tie')}>No preference</button></div>}
        </dialog>
        <div className="manual-ratings">{versions.filter((item) => selectedVersions.includes(item.id)).map((item) => <div key={item.id}><strong>{item.name}</strong>{[['opening_hook','Hook'],['narrative_coherence','Coherence'],['pacing','Pacing'],['emotional_impact','Emotion'],['spoiler_avoidance','Spoilers'],['cinematic_quality','Cinematic']].map(([key, label]) => <label key={key}>{label}<input type="number" min="1" max="5" step="1" value={manualRatings[item.id]?.[key] ?? ''} onChange={(event) => rateVersion(item.id, key, event.target.value)} /></label>)}</div>)}</div>
        {comparison && <div className="comparison-scroll"><table><thead><tr><th>Version</th><th>Duration</th><th>Shots</th><th>Unique</th><th>Repeat</th><th>Beat error</th><th>LUFS</th><th>Violations</th><th>Tokens</th><th>Critic</th></tr></thead><tbody>{comparison.rows.map((row) => <tr key={row.version_id}><td>{row.name}<small>{row.kind}</small></td><td>{row.duration_seconds?.toFixed(2) ?? '—'}</td><td>{row.shot_count ?? '—'}</td><td>{row.unique_source_shots ?? '—'}</td><td>{row.repeated_source_clips ?? '—'}</td><td>{row.beat_alignment_error_seconds?.toFixed(3) ?? '—'}</td><td>{row.integrated_loudness_lufs?.toFixed(1) ?? '—'}</td><td>{row.constraint_violations ?? '—'}</td><td>{row.model_tokens ?? '—'}</td><td>{row.model_decision ?? '—'}</td></tr>)}</tbody></table></div>}
      </section>

      <div className="results-grid"><section className="panel output-panel"><div className="panel-title"><span>Rendered trailer</span>{result?.validation.passed && <small className="verified"><Check size={13} /> Verified</small>}</div>{result?.output_url ? <><video controls autoPlay src={result.output_url} /><a className="download" href={result.output_url} download><Download size={16} /> Download MP4</a>{result.subtitle_url && <a className="download" href={result.subtitle_url} download><Download size={16} /> Download SRT</a>}</> : <div className="empty-output"><Clapperboard size={28} /><span>Your assembled trailer will appear here</span></div>}</section>
        <section className="panel trace-panel"><div className="panel-title"><span>Validation & metrics</span><small>{result?.trace.length ?? 0} events</small></div>{result?.metrics && <div className="metric-grid"><div><strong>{result.metrics.output_duration_error_seconds.toFixed(3)}s</strong><span>duration error</span></div><div><strong>{result.metrics.cut_to_beat_alignment_error_seconds?.toFixed(3) ?? 'n/a'}s</strong><span>beat error</span></div><div><strong>{result.metrics.integrated_loudness_lufs?.toFixed(1) ?? 'n/a'}</strong><span>output LUFS</span></div><div><strong>{result.metrics.dialogue_ducking_ranges}</strong><span>ducking ranges</span></div><div><strong>{result.metrics.processing_latency_seconds.toFixed(2)}s</strong><span>render latency</span></div><div><strong>{result.metrics.timeline_constraint_violations}</strong><span>violations</span></div></div>}<div className="trace-list">{result ? result.trace.map((event) => <div className="trace-row" key={event.sequence}><span className={`trace-dot ${event.status}`}>{event.status === 'complete' ? <Check size={12} /> : event.status === 'failed' ? <X size={12} /> : <LoaderCircle size={12} />}</span><div><strong>{event.stage}</strong><p>{event.message}</p></div></div>) : <p className="trace-empty">Render a timeline to inspect objective checks and evaluation metrics.</p>}</div>{result && <><div className="checks">{result.validation.checks.map((check) => <div key={check.name}><span>{check.passed ? <Check size={13} /> : <X size={13} />}{check.name.replaceAll('_', ' ')}</span><small>{check.actual}</small></div>)}</div>{result.validation.warnings.length > 0 && <div className="quality-warnings">{result.validation.warnings.map((warning) => <div key={warning.name}><WandSparkles size={12} /><span><strong>{warning.name.replaceAll('_', ' ')}</strong><small>{warning.actual}</small></span></div>)}</div>}</>}</section>
      </div>
    </main>
  </div>
}
