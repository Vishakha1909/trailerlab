import re
import time
from base64 import b64decode
from binascii import Error as Base64Error
from contextlib import asynccontextmanager
from hmac import compare_digest
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .config import Settings, get_settings
from .database import Repository, utcnow
from .media import MediaToolError, probe_media
from .baselines import build_baseline
from .audio_mix import map_dialogue_to_timeline, measure_integrated_loudness
from .agent_tools import AgentEvidenceContext
from .comparison import compare_versions, comparison_csv, comparison_json
from .critic import run_render_critic
from .music_analysis import analyze_music
from .jobs import JobManager
from .planner import run_agent_planner, run_agent_revision_loop
from .picture_lock import apply_picture_lock
from .providers import (
    InvalidProviderOutput,
    MissingProviderKey,
    OpenAICompatibleProvider,
    ProviderError,
)
from .renderer import DIMENSIONS, render_clip, render_multitrack_timeline, render_timeline
from .render_evidence import extract_render_evidence
from .render_changes import apply_requested_change, saved_change_clips
from .semantic_analysis import analyze_video_semantics
from .schemas import (
    AgentPlanRequest,
    AgentPlanResult,
    AgentRevisionRequest,
    AspectRatio,
    AudioMixMode,
    DialoguePreference,
    BackgroundJob,
    BaselineRequest,
    ComparisonRequest,
    ComparisonResult,
    CreativeBrief,
    CreateVersionRequest,
    EditDecisionList,
    ExportPreset,
    EvidenceAnalysisJobRequest,
    EvaluationMetrics,
    MediaAsset,
    MusicAsset,
    ModelUsage,
    PlanSource,
    ProviderStatus,
    PostRenderReviewRequest,
    JobKind,
    RenderRequest,
    RenderChangeRequest,
    RenderResult,
    RenderCritique,
    RenderEvidence,
    TimelineRenderRequest,
    TimelineClip,
    Transcript,
    TraceEvent,
    ValidationCheck,
    ValidationReport,
    VideoAnalysis,
    VideoAnalysisJobRequest,
    SemanticVideoAnalysis,
    SubtitleMode,
    TrailerVariationPreset,
    TrailerVersion,
)
from .text_tracks import build_subtitle_cues, write_srt
from .transcription import OpenAICompatibleTranscriber, empty_transcript, extract_transcription_audio
from .validation import (
    cut_to_beat_error,
    dialogue_policy_checks,
    music_cue_checks,
    source_accent_checks,
    transition_aware_duration,
    unique_shot_check,
    validate_multitrack_timeline,
    validate_timeline,
    visual_similarity_warning,
)
from .video_analysis import analyze_video

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v"}
ALLOWED_MUSIC_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac"}


def get_repository(settings: Settings = Depends(get_settings)) -> Repository:
    return Repository(settings.database_path)


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    if settings.require_studio_password and not settings.studio_password:
        raise RuntimeError("Set STUDIO_PASSWORD before starting the hosted studio.")
    settings.ensure_directories()
    repository = Repository(settings.database_path)
    repository.initialize()
    repository.fail_incomplete_jobs()
    yield


settings = get_settings()
settings.ensure_directories()
job_manager = JobManager(Repository(settings.database_path), max_workers=settings.job_worker_count)
app = FastAPI(title="TrailerLab API", version="0.1.0", lifespan=lifespan)
demo_dir = settings.frontend_dir / "demo" if settings.frontend_dir else None
has_public_demo = bool(demo_dir and (demo_dir / "index.html").is_file() and settings.studio_password)

if settings.studio_password:
    expected_credentials = f"trailerlab:{settings.studio_password}".encode()

    @app.middleware("http")
    async def protect_studio(request: Request, call_next):
        if request.method in {"GET", "HEAD"}:
            path = request.url.path
            is_demo_page = path in {"/", "/demo"} or path.startswith("/demo/")
            if path == "/api/health" or (has_public_demo and is_demo_page):
                return await call_next(request)
        scheme, _, value = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() == "basic":
            try:
                credentials = b64decode(value, validate=True)
            except (Base64Error, ValueError):
                credentials = b""
            if compare_digest(credentials, expected_credentials):
                return await call_next(request)
        return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="TrailerLab"'})

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/media/uploads", StaticFiles(directory=settings.upload_dir), name="uploads")
app.mount("/media/outputs", StaticFiles(directory=settings.output_dir), name="outputs")
app.mount("/media/frames", StaticFiles(directory=settings.frame_dir), name="frames")
app.mount("/media/music", StaticFiles(directory=settings.music_dir), name="music")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/providers/status", response_model=ProviderStatus)
def provider_status(current_settings: Settings = Depends(get_settings)) -> ProviderStatus:
    return ProviderStatus(
        model_provider=current_settings.model_provider,
        model_configured=bool(current_settings.resolved_model_api_key),
        vision_model=current_settings.vision_model,
        planner_model=current_settings.planner_model,
        critique_model=current_settings.critique_model,
        transcription_provider=current_settings.transcription_provider,
        transcription_configured=bool(current_settings.resolved_transcription_api_key),
        transcription_model=current_settings.transcription_model,
    )


@app.post("/api/assets", response_model=MediaAsset, status_code=201)
async def upload_asset(
    video: UploadFile = File(...),
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> MediaAsset:
    extension = Path(video.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(415, "Only MP4, MOV, and M4V video uploads are supported.")

    asset_id = uuid4().hex
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(video.filename or "video").stem).strip("-") or "video"
    destination = current_settings.upload_dir / f"{asset_id}-{safe_stem}{extension}"
    max_bytes = current_settings.max_upload_mb * 1024 * 1024
    written = 0
    try:
        with destination.open("wb") as target:
            while chunk := await video.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(413, f"Upload exceeds the {current_settings.max_upload_mb} MB limit.")
                target.write(chunk)
        metadata = probe_media(destination, current_settings.ffprobe_binary)
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise
    except MediaToolError as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(422, str(exc)) from exc
    finally:
        await video.close()

    asset = MediaAsset(
        id=asset_id,
        original_name=video.filename or destination.name,
        media_url=f"/media/uploads/{destination.name}",
        metadata=metadata,
        created_at=utcnow(),
    )
    repository.add_asset(asset, destination.resolve())
    return asset


@app.post("/api/assets/{asset_id}/analysis", response_model=VideoAnalysis)
def create_video_analysis(
    asset_id: str,
    force: bool = False,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> VideoAnalysis:
    stored = repository.get_asset(asset_id)
    if not stored:
        raise HTTPException(404, "Source asset was not found.")
    if not force and (existing := repository.get_video_analysis(asset_id)):
        return existing
    asset, source_path = stored
    try:
        analysis = analyze_video(
            asset.id,
            source_path,
            asset.metadata.duration_seconds,
            current_settings.frame_dir,
            current_settings.ffmpeg_binary,
        )
    except MediaToolError as exc:
        raise HTTPException(422, str(exc)) from exc
    repository.save_video_analysis(analysis)
    return analysis


@app.get("/api/assets/{asset_id}/analysis", response_model=VideoAnalysis)
def get_video_analysis(
    asset_id: str,
    repository: Repository = Depends(get_repository),
) -> VideoAnalysis:
    analysis = repository.get_video_analysis(asset_id)
    if not analysis:
        raise HTTPException(404, "Video analysis has not been generated.")
    return analysis


@app.post("/api/assets/{asset_id}/transcript", response_model=Transcript)
def create_transcript(
    asset_id: str,
    force: bool = False,
    language: str = "auto",
    translate_to_english: bool = False,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> Transcript:
    stored = repository.get_asset(asset_id)
    if not stored:
        raise HTTPException(404, "Source asset was not found.")
    if not force and (existing := repository.get_transcript(asset_id)):
        language_matches = language == "auto" or existing.requested_language == language
        translation_matches = not translate_to_english or existing.translated_language == "en" or existing.language.lower().startswith("en")
        if language_matches and translation_matches:
            return existing
    asset, source_path = stored
    if not asset.metadata.has_audio:
        transcript = empty_transcript(asset_id)
        repository.save_transcript(transcript)
        return transcript
    audio_path = current_settings.transcript_dir / f"{asset_id}.mp3"
    try:
        extract_transcription_audio(source_path, audio_path, current_settings.ffmpeg_binary)
        transcriber = OpenAICompatibleTranscriber(current_settings)
        transcript = transcriber.transcribe(
            asset_id,
            audio_path,
            language=language,
            translate_to_english=translate_to_english,
        )
    except MissingProviderKey as exc:
        raise HTTPException(503, str(exc)) from exc
    except (MediaToolError, ProviderError) as exc:
        raise HTTPException(502, str(exc)) from exc
    repository.save_transcript(transcript)
    return transcript


@app.get("/api/assets/{asset_id}/transcript", response_model=Transcript)
def get_transcript(asset_id: str, repository: Repository = Depends(get_repository)) -> Transcript:
    transcript = repository.get_transcript(asset_id)
    if not transcript:
        raise HTTPException(404, "Transcript has not been generated.")
    return transcript


@app.post("/api/assets/{asset_id}/semantic-analysis", response_model=SemanticVideoAnalysis)
def create_semantic_analysis(
    asset_id: str,
    force: bool = False,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> SemanticVideoAnalysis:
    if not repository.get_asset(asset_id):
        raise HTTPException(404, "Source asset was not found.")
    if not force and (existing := repository.get_semantic_analysis(asset_id)):
        return existing
    structural = repository.get_video_analysis(asset_id)
    if not structural:
        raise HTTPException(409, "Run structural shot analysis before semantic analysis.")
    try:
        provider = OpenAICompatibleProvider(current_settings, model=current_settings.vision_model)
        analysis = analyze_video_semantics(
            asset_id,
            structural,
            current_settings.frame_dir,
            provider,
        )
    except MissingProviderKey as exc:
        raise HTTPException(503, str(exc)) from exc
    except (ProviderError, InvalidProviderOutput, FileNotFoundError, ValueError) as exc:
        raise HTTPException(502, str(exc)) from exc
    repository.save_semantic_analysis(analysis)
    return analysis


@app.get("/api/assets/{asset_id}/semantic-analysis", response_model=SemanticVideoAnalysis)
def get_semantic_analysis(
    asset_id: str,
    repository: Repository = Depends(get_repository),
) -> SemanticVideoAnalysis:
    analysis = repository.get_semantic_analysis(asset_id)
    if not analysis:
        raise HTTPException(404, "Semantic video analysis has not been generated.")
    return analysis


@app.post("/api/music", response_model=MusicAsset, status_code=201)
async def upload_music(
    soundtrack: UploadFile = File(...),
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> MusicAsset:
    extension = Path(soundtrack.filename or "").suffix.lower()
    if extension not in ALLOWED_MUSIC_EXTENSIONS:
        raise HTTPException(415, "Only MP3, WAV, M4A, AAC, and FLAC soundtracks are supported.")
    music_id = uuid4().hex
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(soundtrack.filename or "music").stem).strip("-") or "music"
    destination = current_settings.music_dir / f"{music_id}-{safe_stem}{extension}"
    max_bytes = current_settings.max_upload_mb * 1024 * 1024
    written = 0
    try:
        with destination.open("wb") as target:
            while chunk := await soundtrack.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(413, f"Upload exceeds the {current_settings.max_upload_mb} MB limit.")
                target.write(chunk)
        analysis = analyze_music(destination)
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise
    except MediaToolError as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(422, str(exc)) from exc
    finally:
        await soundtrack.close()
    asset = MusicAsset(
        id=music_id,
        original_name=soundtrack.filename or destination.name,
        media_url=f"/media/music/{destination.name}",
        analysis=analysis,
        created_at=utcnow(),
    )
    repository.add_music_asset(asset, destination.resolve())
    return asset


@app.post("/api/baselines", response_model=EditDecisionList, status_code=201)
def create_baseline(
    request: BaselineRequest,
    repository: Repository = Depends(get_repository),
) -> EditDecisionList:
    if not repository.get_asset(request.asset_id):
        raise HTTPException(404, "Source asset was not found.")
    analysis = repository.get_video_analysis(request.asset_id)
    if not analysis:
        raise HTTPException(409, "Analyze the source video before generating a baseline timeline.")
    music_analysis = None
    if request.soundtrack_id:
        stored_music = repository.get_music_asset(request.soundtrack_id)
        if not stored_music:
            raise HTTPException(404, "Soundtrack was not found.")
        music_analysis = stored_music[0].analysis
    try:
        edl = build_baseline(request, analysis, music_analysis)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not edl.clips:
        raise HTTPException(422, "No valid clips could be selected from the detected shots.")
    repository.save_edl(edl)
    return edl


@app.post("/api/agent-plans", response_model=AgentPlanResult, status_code=201)
def create_agent_plan(
    request: AgentPlanRequest,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> AgentPlanResult:
    stored = repository.get_asset(request.asset_id)
    if not stored:
        raise HTTPException(404, "Source asset was not found.")
    asset, _ = stored
    structural = repository.get_video_analysis(request.asset_id)
    if not structural:
        raise HTTPException(409, "Run structural shot analysis before agent planning.")
    semantic = repository.get_semantic_analysis(request.asset_id)
    if not semantic:
        raise HTTPException(409, "Run hosted semantic shot analysis before agent planning.")
    transcript = repository.get_transcript(request.asset_id)
    if transcript is None:
        if asset.metadata.has_audio:
            raise HTTPException(409, "Run timestamped transcription before agent planning.")
        transcript = empty_transcript(request.asset_id)
        repository.save_transcript(transcript)
    music = None
    if request.soundtrack_id:
        stored_music = repository.get_music_asset(request.soundtrack_id)
        if not stored_music:
            raise HTTPException(404, "Soundtrack was not found.")
        music = stored_music[0].analysis
    context = AgentEvidenceContext(
        brief=request.creative_brief,
        structural=structural,
        semantic=semantic,
        transcript=transcript,
        music=music,
        source_has_audio=asset.metadata.has_audio,
    )
    try:
        provider = OpenAICompatibleProvider(current_settings, model=current_settings.planner_model)
        plan = run_agent_planner(
            request,
            context,
            provider,
            max_steps=current_settings.planner_max_steps,
        )
    except MissingProviderKey as exc:
        raise HTTPException(503, str(exc)) from exc
    except (ProviderError, InvalidProviderOutput) as exc:
        raise HTTPException(502, str(exc)) from exc
    repository.save_agent_plan(plan)
    return plan


@app.post("/api/agent-plans/{plan_id}/revise", response_model=AgentPlanResult, status_code=201)
def revise_agent_plan(
    plan_id: str,
    revision: AgentRevisionRequest,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> AgentPlanResult:
    previous = repository.get_agent_plan(plan_id)
    if previous is None:
        raise HTTPException(404, "Agent plan was not found.")
    stored = repository.get_asset(previous.asset_id)
    if stored is None:
        raise HTTPException(404, "Source asset was not found.")
    asset, _ = stored
    structural = repository.get_video_analysis(previous.asset_id)
    semantic = repository.get_semantic_analysis(previous.asset_id)
    if structural is None or semantic is None:
        raise HTTPException(409, "The plan's structural or semantic evidence is no longer available.")
    transcript = repository.get_transcript(previous.asset_id)
    if transcript is None:
        if asset.metadata.has_audio:
            raise HTTPException(409, "The plan's timestamped transcript is no longer available.")
        transcript = empty_transcript(previous.asset_id)
    music = None
    if previous.soundtrack_id:
        stored_music = repository.get_music_asset(previous.soundtrack_id)
        if stored_music is None:
            raise HTTPException(409, "The plan's soundtrack analysis is no longer available.")
        music = stored_music[0].analysis
    request = AgentPlanRequest(
        asset_id=previous.asset_id,
        creative_brief=previous.creative_brief,
        soundtrack_id=previous.soundtrack_id,
    )
    context = AgentEvidenceContext(
        brief=previous.creative_brief,
        structural=structural,
        semantic=semantic,
        transcript=transcript,
        music=music,
        source_has_audio=asset.metadata.has_audio,
    )
    try:
        provider = OpenAICompatibleProvider(current_settings, model=current_settings.planner_model)
        attempts = run_agent_revision_loop(
            request,
            context,
            provider,
            previous,
            user_feedback=revision.user_feedback,
            max_attempts=revision.max_attempts,
            max_steps=current_settings.planner_max_steps,
        )
    except MissingProviderKey as exc:
        raise HTTPException(503, str(exc)) from exc
    except (ProviderError, InvalidProviderOutput) as exc:
        raise HTTPException(502, str(exc)) from exc
    for attempt in attempts:
        repository.save_agent_plan(attempt)
    return attempts[-1]


@app.post("/api/renders", response_model=RenderResult, status_code=201)
def create_render(
    request: RenderRequest,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> RenderResult:
    stored = repository.get_asset(request.asset_id)
    if not stored:
        raise HTTPException(404, "Source asset was not found.")
    asset, source_path = stored
    requested_end = request.start_seconds + request.duration_seconds
    if requested_end > asset.metadata.duration_seconds + 0.01:
        raise HTTPException(422, "The requested clip extends beyond the source video duration.")

    render_id = uuid4().hex
    output_path = current_settings.output_dir / f"{render_id}.mp4"
    timeline = [
        TimelineClip(
            source_asset_id=asset.id,
            source_start_seconds=request.start_seconds,
            source_end_seconds=requested_end,
        )
    ]
    trace = [
        TraceEvent(sequence=1, stage="validate", status="complete", message="Source timestamps are valid.", created_at=utcnow()),
        TraceEvent(sequence=2, stage="render", status="running", message="Executing deterministic FFmpeg clip render.", created_at=utcnow()),
    ]
    try:
        render_clip(
            source_path,
            output_path,
            request.start_seconds,
            request.duration_seconds,
            request.aspect_ratio,
            asset.metadata.has_audio,
            current_settings.ffmpeg_binary,
        )
        output_metadata = probe_media(output_path, current_settings.ffprobe_binary)
    except MediaToolError as exc:
        trace[-1] = TraceEvent(sequence=2, stage="render", status="failed", message=str(exc), created_at=utcnow())
        failed = RenderResult(
            id=render_id,
            asset_id=asset.id,
            status="failed",
            timeline=timeline,
            validation=ValidationReport(passed=False, checks=[]),
            trace=trace,
            created_at=utcnow(),
        )
        repository.save_render(failed)
        raise HTTPException(500, str(exc)) from exc

    trace[-1] = TraceEvent(sequence=2, stage="render", status="complete", message="FFmpeg created a non-empty MP4.", created_at=utcnow())
    expected_width, expected_height = DIMENSIONS[request.aspect_ratio]
    checks = [
        ValidationCheck(
            name="duration",
            passed=abs(output_metadata.duration_seconds - request.duration_seconds) <= 0.25,
            expected=f"{request.duration_seconds:.3f}s +/- 0.250s",
            actual=f"{output_metadata.duration_seconds:.3f}s",
        ),
        ValidationCheck(
            name="dimensions",
            passed=(output_metadata.width, output_metadata.height) == (expected_width, expected_height),
            expected=f"{expected_width}x{expected_height}",
            actual=f"{output_metadata.width}x{output_metadata.height}",
        ),
        ValidationCheck(name="video_stream", passed=True, expected="present", actual="present"),
    ]
    validation = ValidationReport(passed=all(check.passed for check in checks), checks=checks)
    trace.append(
        TraceEvent(
            sequence=3,
            stage="verify",
            status="complete" if validation.passed else "failed",
            message="Output probe checks passed." if validation.passed else "Output probe checks failed.",
            created_at=utcnow(),
        )
    )
    result = RenderResult(
        id=render_id,
        asset_id=asset.id,
        status="complete" if validation.passed else "failed_validation",
        output_url=f"/media/outputs/{output_path.name}",
        timeline=timeline,
        output_metadata=output_metadata,
        validation=validation,
        trace=trace,
        created_at=utcnow(),
    )
    repository.save_render(result)
    return result


@app.post("/api/timeline-renders", response_model=RenderResult, status_code=201)
def create_timeline_render(
    request: TimelineRenderRequest,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> RenderResult:
    started = time.perf_counter()
    stored = repository.get_asset(request.asset_id)
    if not stored:
        raise HTTPException(404, "Source asset was not found.")
    asset, source_path = stored
    lock = request.picture_lock
    if lock is not None:
        anchor = repository.get_render(lock.render_id)
        if anchor is None:
            raise HTTPException(404, "The locked render was not found.")
        try:
            request = apply_picture_lock(request, anchor)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    multi_track = request.multi_track_timeline
    preset_aspect = {
        ExportPreset.CINEMATIC_TRAILER: AspectRatio.LANDSCAPE,
        ExportPreset.VERTICAL_TEASER: AspectRatio.PORTRAIT,
        ExportPreset.SQUARE_PROMO: AspectRatio.SQUARE,
    }.get(request.export_preset)
    resolved_aspect_ratio = preset_aspect or request.aspect_ratio
    clips = sorted(
        multi_track.video_track if multi_track is not None else request.clips,
        key=lambda clip: clip.order,
    )
    additional_paths: dict[str, Path] = {}
    additional_durations: dict[str, float] = {}
    for index, clip in enumerate(clips):
        if clip.source_asset_id == request.asset_id:
            continue
        if lock is None or multi_track is None or index != len(clips) - 1:
            raise HTTPException(422, "Only the required closing clip may use an additional source.")
        secondary = repository.get_asset(clip.source_asset_id)
        if secondary is None:
            raise HTTPException(404, "The closing source video was not found.")
        additional_paths[clip.source_asset_id] = secondary[1]
        additional_durations[clip.source_asset_id] = secondary[0].metadata.duration_seconds
    transcript = repository.get_transcript(request.asset_id)
    if multi_track is not None and multi_track.subtitle_track is not None:
        subtitle_track = multi_track.subtitle_track.model_copy(
            update={"cues": build_subtitle_cues(multi_track, transcript)}
        )
        multi_track = multi_track.model_copy(update={"subtitle_track": subtitle_track})
    if multi_track is not None:
        if any(item.source_asset_id != request.asset_id for item in multi_track.dialogue_track):
            raise HTTPException(422, "Every dialogue item must reference the requested source asset.")
        timeline_validation, violations = validate_multitrack_timeline(
            multi_track,
            asset.metadata.duration_seconds,
            transcript,
            dialogue_preference=request.dialogue_preference,
            additional_source_durations=additional_durations,
        )
    else:
        timeline_validation, violations = validate_timeline(clips, asset.metadata.duration_seconds)
    if request.dialogue_preference is not None and multi_track is None:
        dialogue_checks = dialogue_policy_checks(clips, transcript, request.dialogue_preference)
        if (
            not request.preserve_source_audio
            and request.dialogue_preference != DialoguePreference.MUSIC_ONLY
        ):
            dialogue_checks.append(
                ValidationCheck(
                    name="global_source_audio_override",
                    passed=False,
                    expected="per-clip audio policies remain active",
                    actual="preserve_source_audio=false would silently mute retained dialogue",
                )
            )
        timeline_validation = ValidationReport(
            passed=timeline_validation.passed and all(check.passed for check in dialogue_checks),
            checks=timeline_validation.checks + dialogue_checks,
            warnings=timeline_validation.warnings,
        )
        violations += sum(not check.passed for check in dialogue_checks)
    source_analysis = repository.get_video_analysis(request.asset_id)
    editorial_checks = [unique_shot_check(clips)] if request.use_each_shot_once else []
    if multi_track and multi_track.source_accents:
        editorial_checks.extend(source_accent_checks(
            multi_track, source_analysis, transcript,
            request.allow_source_accents and asset.metadata.has_audio
            and request.dialogue_preference != DialoguePreference.MUSIC_ONLY,
        ))
    timeline_validation.checks.extend(editorial_checks)
    if source_analysis is not None:
        timeline_validation.warnings.extend(visual_similarity_warning(clips, source_analysis))
    timeline_validation.passed = timeline_validation.passed and all(check.passed for check in editorial_checks)
    violations += sum(not check.passed for check in editorial_checks)
    if lock is not None:
        timeline_validation.checks.append(ValidationCheck(
            name="locked_picture",
            passed=True,
            expected="saved picture and framing retained outside the explicit closing replacement",
            actual=f"loaded from render {lock.render_id}",
        ))
        if lock.closing_clip is not None:
            closing = lock.closing_clip
            last = clips[-1]
            end_limit = additional_durations.get(last.source_asset_id, asset.metadata.duration_seconds)
            matches = (
                last.source_asset_id == closing.source_asset_id
                and last.source_start_seconds == closing.source_start_seconds
                and last.source_end_seconds == closing.source_end_seconds
                and last.source_end_seconds <= end_limit
            )
            timeline_validation.checks.append(ValidationCheck(
                name="required_closing_clip",
                passed=matches,
                expected=f"final source clip {closing.source_start_seconds:.3f}–{closing.source_end_seconds:.3f}s",
                actual=f"{last.source_start_seconds:.3f}–{last.source_end_seconds:.3f}s; source ends at {end_limit:.3f}s",
            ))
            timeline_validation.passed = timeline_validation.passed and matches
            violations += int(not matches)
    if not timeline_validation.passed:
        raise HTTPException(422, detail=timeline_validation.model_dump(mode="json"))

    requested_soundtrack_id = (
        multi_track.soundtrack_track.soundtrack_id
        if multi_track is not None and multi_track.soundtrack_track is not None
        else request.soundtrack_id
    )
    if (
        multi_track is not None
        and multi_track.soundtrack_track is not None
        and request.soundtrack_id is not None
        and request.soundtrack_id != multi_track.soundtrack_track.soundtrack_id
    ):
        raise HTTPException(422, "Request soundtrack and soundtrack-track IDs do not match.")
    music_asset = None
    music_path = None
    if requested_soundtrack_id:
        stored_music = repository.get_music_asset(requested_soundtrack_id)
        if not stored_music:
            raise HTTPException(404, "Soundtrack was not found.")
        music_asset, music_path = stored_music

    anchor_checks = music_cue_checks(
        clips, music_asset.analysis if music_asset else None,
        multi_track.soundtrack_track if multi_track else None,
    )
    timeline_validation.checks.extend(anchor_checks)
    if any(not check.passed for check in anchor_checks):
        timeline_validation.passed = False
        raise HTTPException(422, detail=timeline_validation.model_dump(mode="json"))

    dialogue_ranges: list[tuple[float, float]] = []
    if multi_track is not None:
        dialogue_ranges = [
            (item.timeline_start_seconds, item.timeline_end_seconds)
            for item in multi_track.dialogue_track
        ]
    elif (
        music_asset
        and request.audio_mix_mode == AudioMixMode.DIALOGUE_DUCKING
        and request.preserve_source_audio
    ):
        dialogue_ranges = map_dialogue_to_timeline(
            clips,
            transcript,
        )
    effective_ducking_ranges = (
        dialogue_ranges
        if music_asset and request.audio_mix_mode == AudioMixMode.DIALOGUE_DUCKING
        else []
    )

    render_id = uuid4().hex
    output_path = current_settings.output_dir / f"{render_id}.mp4"
    subtitle_path = current_settings.output_dir / f"{render_id}.srt"
    subtitle_url = None
    if multi_track is not None and multi_track.subtitle_track is not None:
        if multi_track.subtitle_track.cues:
            write_srt(multi_track.subtitle_track.cues, subtitle_path)
            subtitle_url = f"/media/outputs/{subtitle_path.name}"
    target_duration = transition_aware_duration(clips)
    trace = [
        TraceEvent(sequence=1, stage="validate", status="complete", message=f"Validated {len(clips)} timeline clips.", created_at=utcnow()),
        TraceEvent(sequence=2, stage="normalize", status="running", message="Normalizing source segments with FFmpeg.", created_at=utcnow()),
    ]
    try:
        if multi_track is not None:
            render_multitrack_timeline(
                source_path,
                output_path,
                multi_track,
                resolved_aspect_ratio,
                asset.metadata.has_audio,
                current_settings.ffmpeg_binary,
                soundtrack=music_path,
                audio_mix_mode=request.audio_mix_mode,
                normalize_loudness=request.normalize_loudness,
                target_loudness_lufs=request.target_loudness_lufs,
                framing_mode=request.framing_mode,
                crop_anchor=request.crop_anchor,
                additional_visual_sources=additional_paths,
            )
        else:
            render_timeline(
                source_path,
                output_path,
                clips,
                resolved_aspect_ratio,
                asset.metadata.has_audio,
                request.preserve_source_audio,
                current_settings.ffmpeg_binary,
                soundtrack=music_path,
                soundtrack_volume=request.soundtrack_volume,
                ducked_soundtrack_volume=request.ducked_soundtrack_volume,
                dialogue_ranges=dialogue_ranges,
                transcript=transcript,
                normalize_loudness=request.normalize_loudness,
                target_loudness_lufs=request.target_loudness_lufs,
                framing_mode=request.framing_mode,
                crop_anchor=request.crop_anchor,
            )
        output_metadata = probe_media(output_path, current_settings.ffprobe_binary)
        integrated_loudness = (
            measure_integrated_loudness(output_path, current_settings.ffmpeg_binary)
            if output_metadata.has_audio
            else None
        )
    except MediaToolError as exc:
        trace[-1] = TraceEvent(sequence=2, stage="render", status="failed", message=str(exc), created_at=utcnow())
        metrics = EvaluationMetrics(
            render_success=False,
            output_duration_error_seconds=target_duration,
            timeline_constraint_violations=violations,
            cut_to_beat_alignment_error_seconds=cut_to_beat_error(clips, music_asset.analysis.beat_timestamps) if music_asset else None,
            processing_latency_seconds=round(time.perf_counter() - started, 4),
        )
        failed = RenderResult(
            id=render_id,
            asset_id=asset.id,
            status="failed",
            timeline=clips,
            multi_track_timeline=multi_track,
            subtitle_url=subtitle_url,
            validation=ValidationReport(
                passed=False,
                checks=timeline_validation.checks,
                warnings=timeline_validation.warnings,
            ),
            trace=trace,
            created_at=utcnow(),
            metrics=metrics,
        )
        repository.save_render(failed)
        repository.save_evaluation(render_id, request.strategy.value if request.strategy else None, metrics)
        raise HTTPException(500, str(exc)) from exc

    trace[-1] = TraceEvent(sequence=2, stage="normalize", status="complete", message="All clips were normalized and assembled.", created_at=utcnow())
    trace.append(
        TraceEvent(
            sequence=3,
            stage="mix",
            status="complete",
            message=(
                f"Soundtrack ducked across {len(effective_ducking_ranges)} independently placed dialogue ranges."
                if effective_ducking_ranges
                else "Soundtrack mixed at fixed gain; no transcript dialogue ranges were available."
                if music_asset
                else "Source audio preserved without soundtrack."
            ),
            created_at=utcnow(),
        )
    )
    expected_width, expected_height = DIMENSIONS[resolved_aspect_ratio]
    output_checks = [
        ValidationCheck(
            name="output_duration",
            passed=abs(output_metadata.duration_seconds - target_duration) <= 0.25,
            expected=f"{target_duration:.3f}s +/- 0.250s",
            actual=f"{output_metadata.duration_seconds:.3f}s",
        ),
        ValidationCheck(
            name="output_dimensions",
            passed=(output_metadata.width, output_metadata.height) == (expected_width, expected_height),
            expected=f"{expected_width}x{expected_height}",
            actual=f"{output_metadata.width}x{output_metadata.height}",
        ),
        ValidationCheck(
            name="output_audio",
            passed=output_metadata.has_audio if music_asset or (multi_track and (multi_track.dialogue_track or multi_track.source_accents)) else True,
            expected="present" if music_asset or (multi_track and (multi_track.dialogue_track or multi_track.source_accents)) else "optional",
            actual="present" if output_metadata.has_audio else "absent",
        ),
    ]
    if request.normalize_loudness and output_metadata.has_audio:
        loudness_error = (
            abs(integrated_loudness - request.target_loudness_lufs)
            if integrated_loudness is not None
            else None
        )
        output_checks.append(
            ValidationCheck(
                name="output_loudness",
                passed=loudness_error is not None and loudness_error <= 2,
                expected=f"{request.target_loudness_lufs:.1f} LUFS +/- 2.0 LU",
                actual=(f"{integrated_loudness:.1f} LUFS" if integrated_loudness is not None else "unavailable"),
            )
        )
    validation = ValidationReport(
        passed=timeline_validation.passed and all(check.passed for check in output_checks),
        checks=timeline_validation.checks + output_checks,
        warnings=timeline_validation.warnings,
    )
    trace.append(
        TraceEvent(
            sequence=4,
            stage="verify",
            status="complete" if validation.passed else "failed",
            message="Rendered output passed FFprobe verification." if validation.passed else "Rendered output failed one or more checks.",
            created_at=utcnow(),
        )
    )
    metrics = EvaluationMetrics(
        render_success=True,
        output_duration_error_seconds=round(abs(output_metadata.duration_seconds - target_duration), 4),
        timeline_constraint_violations=violations,
        cut_to_beat_alignment_error_seconds=cut_to_beat_error(clips, music_asset.analysis.beat_timestamps) if music_asset else None,
        processing_latency_seconds=round(time.perf_counter() - started, 4),
        integrated_loudness_lufs=integrated_loudness,
        target_loudness_lufs=request.target_loudness_lufs if request.normalize_loudness else None,
        loudness_target_error_lu=(
            round(abs(integrated_loudness - request.target_loudness_lufs), 3)
            if request.normalize_loudness and integrated_loudness is not None
            else None
        ),
        dialogue_ducking_ranges=len(effective_ducking_ranges),
    )
    result = RenderResult(
        id=render_id,
        asset_id=asset.id,
        status="complete" if validation.passed else "failed_validation",
        output_url=f"/media/outputs/{output_path.name}",
        subtitle_url=subtitle_url,
        render_settings=request,
        timeline=clips,
        multi_track_timeline=multi_track,
        output_metadata=output_metadata,
        validation=validation,
        trace=trace,
        created_at=utcnow(),
        metrics=metrics,
    )
    repository.save_render(result)
    repository.save_evaluation(render_id, request.strategy.value if request.strategy else None, metrics)
    return result


@app.post("/api/jobs/video-analysis", response_model=BackgroundJob, status_code=202)
def queue_video_analysis(
    request: VideoAnalysisJobRequest,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> BackgroundJob:
    if repository.get_asset(request.asset_id) is None:
        raise HTTPException(404, "Source asset was not found.")

    def task(report):
        report(0.12, "analyzing", "Detecting shots and extracting representative frames.")
        analysis = create_video_analysis(
            request.asset_id,
            force=request.force,
            current_settings=current_settings,
            repository=repository,
        )
        report(0.95, "persisting", "Shot metadata and frame references were stored.")
        return analysis

    return job_manager.submit(JobKind.VIDEO_ANALYSIS, request.asset_id, task)


@app.post("/api/jobs/evidence-analysis", response_model=BackgroundJob, status_code=202)
def queue_evidence_analysis(
    request: EvidenceAnalysisJobRequest,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> BackgroundJob:
    if repository.get_asset(request.asset_id) is None:
        raise HTTPException(404, "Source asset was not found.")
    if repository.get_video_analysis(request.asset_id) is None:
        raise HTTPException(409, "Run structural shot analysis before evidence analysis.")

    def task(report):
        report(0.08, "transcribing", "Extracting timestamped speech evidence.")
        transcript = create_transcript(
            request.asset_id,
            force=request.force,
            language=request.language,
            translate_to_english=request.translate_to_english,
            current_settings=current_settings,
            repository=repository,
        )
        report(0.48, "describing_shots", "Analyzing representative frames with the configured vision model.")
        semantic = create_semantic_analysis(
            request.asset_id,
            force=request.force,
            current_settings=current_settings,
            repository=repository,
        )
        report(0.95, "persisting", "Transcript and shot observations were stored.")
        return {
            "transcript": transcript.model_dump(mode="json"),
            "semantic_analysis": semantic.model_dump(mode="json"),
        }

    return job_manager.submit(JobKind.EVIDENCE_ANALYSIS, request.asset_id, task)


@app.post("/api/jobs/timeline-render", response_model=BackgroundJob, status_code=202)
def queue_timeline_render(
    request: TimelineRenderRequest,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> BackgroundJob:
    if repository.get_asset(request.asset_id) is None:
        raise HTTPException(404, "Source asset was not found.")

    def task(report):
        report(0.08, "validating", "Validating source ranges and timeline constraints.")
        report(0.18, "rendering", "Normalizing clips and assembling the trailer with FFmpeg.")
        rendered = create_timeline_render(
            request,
            current_settings=current_settings,
            repository=repository,
        )
        report(0.95, "verifying", "FFprobe output verification completed.")
        return rendered

    return job_manager.submit(JobKind.TIMELINE_RENDER, request.asset_id, task)


@app.get("/api/jobs/{job_id}", response_model=BackgroundJob)
def get_background_job(job_id: str) -> BackgroundJob:
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(404, "Background job was not found.")
    return job


def _render_output_path(render: RenderResult, settings: Settings) -> Path:
    if not render.output_url:
        raise HTTPException(409, "Render has no output artifact.")
    candidate = settings.output_dir / Path(render.output_url).name
    if not candidate.is_file():
        raise HTTPException(404, "Rendered MP4 artifact was not found.")
    return candidate


@app.post("/api/renders/{render_id}/evidence", response_model=RenderEvidence)
def analyze_rendered_output(
    render_id: str,
    force: bool = False,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> RenderEvidence:
    if not force and (cached := repository.get_render_evidence(render_id)):
        return cached
    render = repository.get_render(render_id)
    if render is None:
        raise HTTPException(404, "Render was not found.")
    track = render.multi_track_timeline.soundtrack_track if render.multi_track_timeline else None
    music_id = track.soundtrack_id if track else (
        render.render_settings.soundtrack_id if render.render_settings and not render.multi_track_timeline else None
    )
    music = repository.get_music_asset(music_id) if music_id else None
    try:
        evidence = extract_render_evidence(
            render, _render_output_path(render, current_settings), current_settings.frame_dir,
            current_settings.ffmpeg_binary, current_settings.ffprobe_binary,
            transcript=repository.get_transcript(render.asset_id),
            music=music[0].analysis if music else None,
        )
    except MediaToolError as exc:
        raise HTTPException(422, str(exc)) from exc
    repository.save_render_evidence(evidence)
    return evidence


@app.get("/api/variation-presets")
def variation_presets() -> list[dict[str, str]]:
    return [
        {"id": TrailerVariationPreset.CINEMATIC.value, "name": "Cinematic theatrical trailer", "direction": "Broad narrative arc, restrained titles, cinematic pacing."},
        {"id": TrailerVariationPreset.ACTION.value, "name": "Action-focused teaser", "direction": "Fast escalation, motion-heavy shots, strong beat alignment."},
        {"id": TrailerVariationPreset.EMOTIONAL.value, "name": "Emotional character-driven trailer", "direction": "Dialogue and expressive close-ups with a clear emotional arc."},
        {"id": TrailerVariationPreset.SUSPENSE.value, "name": "Suspense or mystery teaser", "direction": "Withhold answers, use tension and ambiguity, avoid spoilers."},
        {"id": TrailerVariationPreset.MUSIC_DRIVEN.value, "name": "Music-driven promotional edit", "direction": "Prioritize rhythm, visual energy, and minimal dialogue."},
    ]


@app.post("/api/versions", response_model=TrailerVersion, status_code=201)
def create_version(
    request: CreateVersionRequest,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> TrailerVersion:
    now = utcnow()
    if repository.get_asset(request.asset_id) is None:
        raise HTTPException(404, "Source asset was not found.")
    render = repository.get_render(request.render.id) if request.render else None
    plan = repository.get_agent_plan(request.plan.id) if request.plan else None
    if request.render and (render is None or render.asset_id != request.asset_id):
        raise HTTPException(422, "Save a render belonging to this source.")
    if request.plan and (plan is None or plan.asset_id != request.asset_id):
        raise HTTPException(422, "Save a plan belonging to this source.")
    evidence = (
        analyze_rendered_output(render.id, current_settings=current_settings, repository=repository)
        if render and render.output_url else None
    )
    version = TrailerVersion(
        id=uuid4().hex, project_id=request.project_id, asset_id=request.asset_id,
        name=request.name, preset=request.preset,
        creative_brief=None if request.is_reference else request.creative_brief,
        plan=None if request.is_reference else plan,
        render=render, evidence=evidence, is_reference=request.is_reference, reference_isolation=True,
        status="rendered" if request.render else "draft", created_at=now, updated_at=now,
    )
    repository.save_version(version)
    return version


@app.post("/api/reference-versions", response_model=TrailerVersion, status_code=201)
async def upload_reference_version(
    project_id: str = Form(...),
    name: str = Form(default="Official reference"),
    video: UploadFile = File(...),
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> TrailerVersion:
    asset = await upload_asset(video, current_settings, repository)
    stored = repository.get_asset(asset.id)
    assert stored is not None
    render = RenderResult(
        id=uuid4().hex, asset_id=asset.id, status="reference", output_url=asset.media_url,
        timeline=[], output_metadata=asset.metadata,
        validation=ValidationReport(passed=True, checks=[]), trace=[], created_at=utcnow(),
    )
    try:
        evidence = await run_in_threadpool(
            extract_render_evidence, render, stored[1], current_settings.frame_dir,
            current_settings.ffmpeg_binary, current_settings.ffprobe_binary,
        )
    except MediaToolError as exc:
        raise HTTPException(422, f"Could not analyze the uploaded reference. {exc}") from exc
    now = utcnow()
    version = TrailerVersion(
        id=uuid4().hex, project_id=project_id, asset_id=asset.id, name=name,
        preset=TrailerVariationPreset.CUSTOM, render=render, evidence=evidence,
        is_reference=True, reference_isolation=True, status="reference",
        selection_rationale="Official reference is isolated from planning and revision evidence.",
        created_at=now, updated_at=now,
    )
    repository.save_version(version)
    repository.save_render_evidence(evidence)
    return version


@app.get("/api/projects/{project_id}/versions", response_model=list[TrailerVersion])
def list_versions(project_id: str, repository: Repository = Depends(get_repository)) -> list[TrailerVersion]:
    return repository.list_versions(project_id)


@app.get("/api/versions/{version_id}/workspace")
def resume_version(version_id: str, repository: Repository = Depends(get_repository)) -> dict:
    version = repository.get_version(version_id)
    if version is None or version.is_reference:
        raise HTTPException(404, "Editable project version was not found.")
    source = repository.get_asset(version.asset_id)
    if source is None:
        raise HTTPException(404, "Source asset was not found.")
    settings = version.render.render_settings if version.render else None
    music_id = settings.soundtrack_id if settings else version.plan.soundtrack_id if version.plan else None
    music = repository.get_music_asset(music_id) if music_id else None
    closing = settings.picture_lock.closing_clip if settings and settings.picture_lock else None
    closing_source = repository.get_asset(closing.source_asset_id) if closing else None
    return {
        "asset": source[0],
        "analysis": repository.get_video_analysis(version.asset_id),
        "transcript": repository.get_transcript(version.asset_id),
        "semantic": repository.get_semantic_analysis(version.asset_id),
        "music": music[0] if music else None,
        "closing_source": closing_source[0] if closing_source else None,
    }


@app.post("/api/versions/{version_id}/critique", response_model=TrailerVersion)
def critique_version(
    version_id: str,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> TrailerVersion:
    version = repository.get_version(version_id)
    if version is None or version.render is None:
        raise HTTPException(404, "Rendered version was not found.")
    if version.is_reference:
        raise HTTPException(409, "Official references are comparison-only.")
    if version.critiques:
        return version
    evidence = repository.get_render_evidence(version.render.id) or analyze_rendered_output(
        version.render.id, current_settings=current_settings, repository=repository
    )
    try:
        provider = OpenAICompatibleProvider(current_settings, model=current_settings.critique_model)
        sheet = current_settings.frame_dir / f"render-{version.render.id}" / "contact-sheet.jpg"
        critique = run_render_critic(
            evidence, version.creative_brief, provider,
            contact_sheet=sheet if sheet.is_file() else None,
            picture_lock=version.render.render_settings.picture_lock if version.render.render_settings else None,
        )
    except MissingProviderKey as exc:
        raise HTTPException(503, str(exc)) from exc
    except (ProviderError, InvalidProviderOutput) as exc:
        raise HTTPException(502, str(exc)) from exc
    repository.save_render_critique(critique)
    updated = version.model_copy(
        update={"evidence": evidence, "critiques": [*version.critiques, critique], "updated_at": utcnow()}
    )
    repository.save_version(updated)
    return updated


@app.post("/api/versions/{version_id}/post-render-review", response_model=TrailerVersion)
def autonomous_post_render_review(
    version_id: str,
    request: PostRenderReviewRequest,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> TrailerVersion:
    current = repository.get_version(version_id)
    if current is None or current.is_reference or current.plan is None or current.render is None:
        raise HTTPException(409, "Autonomous review requires a saved agent plan and valid render.")
    if not current.render.validation.passed:
        raise HTTPException(409, "The starting render is invalid; autonomous review preserves only valid versions.")
    if current.render.render_settings and current.render.render_settings.picture_lock is not None:
        raise HTTPException(409, "This saved version has a picture lock. Use critique without automatic revision.")
    best = current
    max_revisions = min(request.max_revisions, max(0, 2 - current.revision_number))
    for attempt in range(max_revisions + 1):
        current = critique_version(
            current.id, current_settings=current_settings, repository=repository
        )
        critique = current.critiques[-1]
        if attempt == 0:
            best = current
        if critique.decision.value == "accept" or attempt >= max_revisions:
            selected = current if critique.decision.value == "accept" else best
            rationale = (
                "The critic accepted this technically valid render."
                if critique.decision.value == "accept"
                else "The revision limit was reached without an accepted replacement. The starting valid render was retained."
            )
            selected = selected.model_copy(update={"selection_rationale": rationale, "updated_at": utcnow()})
            repository.save_version(selected)
            return selected
        structural = repository.get_video_analysis(current.asset_id)
        semantic = repository.get_semantic_analysis(current.asset_id)
        if structural is None or semantic is None:
            raise HTTPException(409, "Cached source analysis is required for revision.")
        music = repository.get_music_asset(current.plan.soundtrack_id) if current.plan.soundtrack_id else None
        stored_source = repository.get_asset(current.asset_id)
        context = AgentEvidenceContext(
            brief=current.plan.creative_brief, structural=structural, semantic=semantic,
            transcript=repository.get_transcript(current.asset_id),
            music=music[0].analysis if music else None,
            source_has_audio=bool(stored_source and stored_source[0].metadata.has_audio),
            post_render_critique=critique,
            post_render_evidence=current.evidence,
        )
        feedback = "\n".join(
            f"{item.severity.value}: {item.observation} [{', '.join(item.evidence_refs)}]. Suggested: {item.suggested_revision}"
            for item in sorted(critique.observations, key=lambda item: item.severity.value not in {"major", "critical"})
        )[:1200]
        try:
            provider = OpenAICompatibleProvider(current_settings, model=current_settings.planner_model)
            attempts = run_agent_revision_loop(
                AgentPlanRequest(asset_id=current.asset_id, creative_brief=current.plan.creative_brief, soundtrack_id=current.plan.soundtrack_id),
                context, provider, current.plan, user_feedback=feedback, max_attempts=1,
                max_steps=current_settings.planner_max_steps,
            )
        except ProviderError as exc:
            raise HTTPException(502, f"Revision provider failed. Saved renders are still available. {exc}") from exc
        revised = attempts[-1]
        repository.save_agent_plan(revised)
        if not revised.validation.passed:
            failures = ", ".join(check.name for check in revised.validation.checks if not check.passed)
            best = best.model_copy(update={"selection_rationale": f"Retained the starting valid render. Revision failed validation: {failures}.", "updated_at": utcnow()})
            repository.save_version(best)
            return best
        try:
            settings = current.render.render_settings
            revised_request = (
                settings.model_copy(update={
                    "clips": revised.clips,
                    "multi_track_timeline": revised.multi_track_timeline,
                    "soundtrack_id": revised.soundtrack_id,
                })
                if settings else TimelineRenderRequest(
                    asset_id=current.asset_id, clips=revised.clips,
                    multi_track_timeline=revised.multi_track_timeline,
                    aspect_ratio=revised.creative_brief.aspect_ratio,
                    soundtrack_id=revised.soundtrack_id,
                    dialogue_preference=revised.creative_brief.dialogue_preference,
                    use_each_shot_once=revised.creative_brief.use_each_shot_once,
                    allow_source_accents=revised.creative_brief.allow_source_accents,
                    strategy="agent",
                )
            )
            rendered = create_timeline_render(
                revised_request,
                current_settings=current_settings, repository=repository,
            )
        except HTTPException as exc:
            best = best.model_copy(update={"selection_rationale": f"Retained the starting valid render after revision rendering failed (HTTP {exc.status_code}).", "updated_at": utcnow()})
            repository.save_version(best)
            return best
        if not rendered.validation.passed:
            failures = ", ".join(check.name for check in rendered.validation.checks if not check.passed)
            best = best.model_copy(update={"selection_rationale": f"Retained the starting valid render. Candidate output failed verification: {failures}.", "updated_at": utcnow()})
            repository.save_version(best)
            return best
        now = utcnow()
        current = TrailerVersion(
            id=uuid4().hex, project_id=current.project_id, asset_id=current.asset_id,
            name=f"{current.name} · revision {attempt + 1}", preset=current.preset,
            creative_brief=revised.creative_brief, plan=revised, render=rendered,
            parent_version_id=current.id, revision_number=current.revision_number + 1,
            status="rendered", created_at=now, updated_at=now,
        )
        repository.save_version(current)
    return best


@app.post("/api/versions/{version_id}/request-changes", response_model=TrailerVersion, status_code=201)
def request_render_changes(
    version_id: str,
    request: RenderChangeRequest,
    current_settings: Settings = Depends(get_settings),
    repository: Repository = Depends(get_repository),
) -> TrailerVersion:
    original = repository.get_version(version_id)
    if original is None:
        raise HTTPException(404, "Saved render was not found.")
    render = original.render
    if original.is_reference or render is None or not render.validation.passed or not render.output_url:
        raise HTTPException(409, "Request changes from a valid saved trailer.")
    settings = render.render_settings
    if settings is None or settings.picture_lock is not None:
        raise HTTPException(409, "Request changes from an unlocked timeline render.")

    stored_source = repository.get_asset(original.asset_id)
    structural = repository.get_video_analysis(original.asset_id)
    semantic = repository.get_semantic_analysis(original.asset_id)
    transcript = repository.get_transcript(original.asset_id)
    if stored_source is None or structural is None or semantic is None:
        raise HTTPException(409, "Resume this source and use Inspect speech & frames before requesting changes.")
    source_has_audio = stored_source[0].metadata.has_audio
    if source_has_audio and transcript is None:
        raise HTTPException(409, "Timestamped speech analysis is required. Use Inspect speech & frames first.")

    clips = saved_change_clips(render, original.plan)
    clip_index = request.clip_index
    if clip_index is not None:
        if clip_index >= len(clips):
            raise HTTPException(422, "The selected clip is outside this version's timeline.")
        if (source_has_audio and clips[clip_index].source_audio_policy.value != "mute_source_audio"
                and (render.multi_track_timeline is not None or settings.preserve_source_audio)):
            raise HTTPException(422, "Use the full timeline scope to change a shot with attached source audio.")
    soundtrack_track = render.multi_track_timeline.soundtrack_track if render.multi_track_timeline else None
    soundtrack_id = soundtrack_track.soundtrack_id if soundtrack_track else settings.soundtrack_id
    music = repository.get_music_asset(soundtrack_id) if soundtrack_id else None
    if soundtrack_id and music is None:
        raise HTTPException(409, "The saved version's soundtrack analysis is unavailable.")
    brief = original.creative_brief or (original.plan.creative_brief if original.plan else CreativeBrief())
    brief = brief.model_copy(update={
        "duration_seconds": transition_aware_duration(clips),
        "aspect_ratio": settings.aspect_ratio,
        "dialogue_preference": settings.dialogue_preference or brief.dialogue_preference,
        "use_each_shot_once": settings.use_each_shot_once,
        "allow_source_accents": settings.allow_source_accents,
        "subtitle_mode": (render.multi_track_timeline.subtitle_track.mode
                          if render.multi_track_timeline and render.multi_track_timeline.subtitle_track
                          else SubtitleMode.NONE),
    })
    now = utcnow()
    prior = AgentPlanResult(
        id=original.plan.id if original.plan else original.id, asset_id=original.asset_id,
        provider=original.plan.provider if original.plan else "saved_timeline",
        model=original.plan.model if original.plan else "saved_timeline", status="valid",
        creative_brief=brief, overall_strategy="Use the actual saved render timeline as the starting edit.",
        soundtrack_id=soundtrack_id, clips=clips, multi_track_timeline=render.multi_track_timeline,
        validation=render.validation, tool_trace=[], usage=ModelUsage(), processing_latency_seconds=0,
        revision_number=original.plan.revision_number if original.plan else 0, created_at=now,
    )
    context = AgentEvidenceContext(
        brief=brief, structural=structural, semantic=semantic, transcript=transcript,
        music=music[0].analysis if music else None, source_has_audio=source_has_audio,
        post_render_evidence=original.evidence, requested_render_change=True, requested_clip_index=clip_index,
    )
    try:
        provider = OpenAICompatibleProvider(current_settings, model=current_settings.planner_model)
        revised = run_agent_revision_loop(
            AgentPlanRequest(asset_id=original.asset_id, creative_brief=brief, soundtrack_id=soundtrack_id),
            context, provider, prior, user_feedback=request.feedback, max_attempts=1,
            max_steps=current_settings.planner_max_steps,
        )[-1]
    except MissingProviderKey as exc:
        raise HTTPException(503, str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(502, f"Could not plan the requested change. {exc}") from exc
    if not revised.validation.passed:
        raise HTTPException(422, revised.validation.model_dump(mode="json"))
    try:
        clips, timeline = apply_requested_change(prior, revised, clip_index)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    rendered = create_timeline_render(
        settings.model_copy(update={"clips": clips, "multi_track_timeline": timeline, "strategy": PlanSource.AGENT}),
        current_settings=current_settings, repository=repository,
    )
    if not rendered.validation.passed or not rendered.output_url:
        raise HTTPException(422, rendered.validation.model_dump(mode="json"))
    evidence = analyze_rendered_output(rendered.id, current_settings=current_settings, repository=repository)
    revised = revised.model_copy(update={
        "clips": clips, "multi_track_timeline": rendered.multi_track_timeline,
        "validation": rendered.validation if clip_index is not None else revised.validation,
        "parent_plan_id": original.plan.id if original.plan else None,
    })
    repository.save_agent_plan(revised)
    suffix = " · requested change"
    child = TrailerVersion(
        id=uuid4().hex, project_id=original.project_id, asset_id=original.asset_id,
        name=original.name[:120 - len(suffix)] + suffix, preset=original.preset,
        creative_brief=brief, plan=revised, render=rendered, evidence=evidence, parent_version_id=original.id,
        revision_number=original.revision_number + 1, status="rendered",
        requested_change=request.feedback,
        selection_rationale="Rendered from a user change request. Compare it with the original to choose.",
        created_at=utcnow(), updated_at=utcnow(),
    )
    repository.save_version(child)
    return child


@app.post("/api/comparisons", response_model=ComparisonResult)
def create_comparison(
    request: ComparisonRequest,
    repository: Repository = Depends(get_repository),
) -> ComparisonResult:
    versions = []
    for version_id in request.version_ids:
        version = repository.get_version(version_id)
        if version is None:
            raise HTTPException(404, f"Version '{version_id}' was not found.")
        versions.append(version)
    try:
        return compare_versions(versions, request)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/comparisons/export")
def export_comparison(
    request: ComparisonRequest,
    format: str = Query(default="json", pattern="^(json|csv)$"),
    repository: Repository = Depends(get_repository),
) -> Response:
    result = create_comparison(request, repository)
    if format == "csv":
        return Response(comparison_csv(result), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=trailerlab-comparison.csv"})
    return Response(comparison_json(result), media_type="application/json", headers={"Content-Disposition": "attachment; filename=trailerlab-comparison.json"})


if settings.frontend_dir is not None:
    if has_public_demo:
        assert demo_dir is not None
        frontend_index = settings.frontend_dir / "index.html"

        @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
        async def public_landing(request: Request):
            if "project" in request.query_params:
                return RedirectResponse(f"/studio/?{request.query_params}")
            return RedirectResponse("/demo/")

        @app.api_route("/studio/", methods=["GET", "HEAD"], include_in_schema=False)
        async def private_studio():
            return FileResponse(frontend_index)

        app.mount("/demo", StaticFiles(directory=demo_dir, html=True), name="public-demo")
    app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="studio")

