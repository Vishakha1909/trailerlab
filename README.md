# TrailerLab

Try the [public editing studio](https://trailerlab.onrender.com/) with your own footage, deterministic timeline generation and MP4 export. Watch the [saved CHARGE demo](https://trailerlab.onrender.com/demo/) for an example of the hosted AI workflow. The [portfolio branch](https://github.com/Vishakha1909/trailerlab/tree/portfolio/astra-music) adds whole-film shot sampling, music-aware cut refinement, and a [GPT‑6.3 Astra versus GPT‑6 Sol comparison](https://github.com/Vishakha1909/trailerlab/blob/portfolio/astra-music/backend/evaluation/portfolio_astra_charge/REPORT.md).

TrailerLab is an evidence-grounded, music-aware cinematic trailer editor. Phase 3 adds configurable multimodal understanding and bounded tool-using planning. Phase 4A adds backwards-compatible independent video, dialogue, and soundtrack tracks. The consolidated Phase 4B–4D milestone adds multilingual transcription and translation, timeline-derived subtitles, title cards, text overlays, crop anchors, and presentation-ready export presets. Every submitted or revised plan still passes through deterministic validation and the real FFmpeg renderer.

Phase 4E adds actual rendered-output evidence, a bounded structured critic, at most two conservative post-render revisions, independently persisted creative versions, isolated official references, deterministic/model/human comparison, and JSON/CSV evaluation export. The presentation workflow is documented in `docs/PRESENTATION_DEMO.md`.

## Implemented architecture

### Backend

- `app/main.py`: FastAPI upload, analysis, baseline, render, revision, and background-job routes.
- `app/schemas.py`: Pydantic media, analysis, music, EDL, per-clip source-audio policy, visual transition, independent dialogue/soundtrack track, validation, trace, and evaluation contracts.
- `app/video_analysis.py`: PySceneDetect content detection, FFmpeg thumbnails, and OpenCV brightness/motion sampling.
- `app/music_analysis.py`: librosa decoding/onset/RMS analysis plus a deterministic SciPy tempo/beat tracker.
- `app/baselines.py`: Baseline A shot-aware selection and Baseline B musical-event timing.
- `app/transcription.py`: configurable hosted timestamped transcription with automatic/explicit language selection, multilingual boundary punctuation, original-language preservation, and optional English translation.
- `app/providers.py`: OpenAI-compatible Responses adapter, multimodal structured output, bounded retries, explicit provider errors, token usage, latency, and optional price-based cost estimates.
- `app/semantic_analysis.py`: per-shot VLM observation orchestration with frame/timestamp provenance.
- `app/agent_tools.py`: strict evidence-retrieval, revision-context, and multi-track plan-submission tool contracts.
- `app/planner.py`: bounded single-planner tool loop, evidence-grounded dialogue placement, transition-aware validation feedback, independent EDL validation, and a maximum-three-attempt revision loop.
- `app/jobs.py`: persistent laptop-scale worker queue with bounded concurrency, progress updates, explicit failures, and restart recovery.
- `app/renderer.py`: Phase 1 single-clip rendering plus normalized segment assembly, deterministic fit/fill crop anchors, hard cuts/cross-dissolves/fades, independent PCM dialogue placement, soundtrack mixing, libass text rendering, and EBU loudness normalization.
- `app/text_tracks.py`: retained-dialogue subtitle mapping, UTF-8 SRT export, bilingual cue formatting, and Unicode ASS generation for burned subtitles, title cards, and overlays.
- `app/audio_mix.py`: source-to-timeline dialogue mapping, FFmpeg gain-envelope construction, and integrated LUFS measurement.
- `app/validation.py`: source-range, transition-aware duration, dialogue completeness/uniqueness/placement, track-overlap, soundtrack, dialogue-policy, cut-to-beat, and non-blocking diversity checks.
- `app/database.py`: additive SQLite persistence for assets, analyses, transcripts, semantic observations, EDLs, agent plans, renders, traces, and evaluation metrics.
- `evaluation/`: reproducible synthetic A/B fixture and recorded results.

### Frontend

The React/TypeScript studio supports:

- Source upload and playback.
- Detected-shot thumbnails with brightness and motion values.
- Optional soundtrack upload with waveform, tempo, and beat markers.
- Baseline A/B selection.
- Multi-clip timeline generation.
- Clip insertion, removal, trimming, and reordering.
- 16:9, 9:16, and 1:1 export.
- Render playback/download, execution trace, validation checks, and evaluation metrics.
- Typed creative brief fields and explicit provider status.
- Timestamped transcript viewer with protected dialogue boundaries.
- Hosted shot descriptions with confidence and uncertainty.
- Agent-selected timeline purposes, evidence references, tool-call trace, token usage, latency, and optional cost.
- Validation-directed revision controls with user feedback and visible revision lineage.
- Polling progress for structural analysis, hosted evidence analysis, and FFmpeg timeline renders.
- Fixed-gain or transcript-aware soundtrack mixing, adjustable ducked gain, optional −16 LUFS normalization, and measured output audio metrics.
- Creative-brief dialogue preferences plus per-clip preserve, mute, or selected-complete-dialogue controls.
- Non-blocking repetition and source-diversity warnings visible to both users and the revision planner.
- Separate video, dialogue, and soundtrack lanes with editable hard cuts, fades, cross-dissolves, complete-dialogue placement, J-cut/L-cut relationships, and per-track fades.
- Automatic or explicitly selected transcription language with optional English translations shown alongside original dialogue.
- Original, English, or bilingual subtitle modes; retained dialogue follows independent output-timeline placement, exports UTF-8 SRT, and can be burned into the MP4.
- Opening, intermediate, and closing title cards plus timed text overlays with positioning, size, color contracts, and fades.
- Cinematic 16:9, vertical 9:16, and square 1:1 presets with fit/fill framing and center/top/bottom/left/right crop anchors.

The original Phase 1 `/api/assets` and `/api/renders` contracts remain available.

## Prerequisites

- Python 3.11+; the current project was verified on Python 3.13.
- Node.js 20+.
- FFmpeg and FFprobe on `PATH`.

On Windows:

```powershell
winget install --id Gyan.FFmpeg -e --scope user
```

Open a new terminal after installation and verify:

```powershell
ffmpeg -version
ffprobe -version
```

Executable paths can instead be configured through `FFMPEG_BINARY` and `FFPROBE_BINARY` in `.env`.

Hosted Phase 3A features additionally require an API key. Configure either `MODEL_API_KEY` or `OPENAI_API_KEY`; transcription can use the same key or a separate `TRANSCRIPTION_API_KEY`. Endpoint and model names are configurable in `.env`. No key is required for Baselines A/B.
`JOB_WORKER_COUNT` controls background concurrency and defaults to two workers to avoid oversubscribing a 16 GB laptop.

## Run locally

Backend, from the repository root:

```powershell
cd "C:\00 Vishakha\vishakha\BU\Fall 6\trailerlab"
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements-dev.txt
python -m uvicorn app.main:app --app-dir backend --reload
```

Frontend, in another terminal:

```powershell
cd "C:\00 Vishakha\vishakha\BU\Fall 6\trailerlab\frontend"
npm install
npm run dev
```

Open <http://localhost:5173>. Interactive API documentation is at <http://localhost:8000/docs>.

## API routes

- `GET /api/health`: liveness check.
- `POST /api/assets`: Phase 1 video upload and FFprobe metadata.
- `POST /api/assets/{asset_id}/analysis`: idempotent shot analysis and representative-frame extraction.
- `GET /api/assets/{asset_id}/analysis`: retrieve stored shot analysis.
- `POST|GET /api/assets/{asset_id}/transcript`: generate or retrieve timestamped English transcription.
- `POST|GET /api/assets/{asset_id}/semantic-analysis`: generate or retrieve hosted per-shot observations.
- `POST /api/music`: upload and analyze an MP3/WAV/M4A/AAC/FLAC soundtrack.
- `POST /api/baselines`: generate a structured Baseline A or B EDL.
- `GET /api/providers/status`: report provider/model availability without exposing credentials.
- `POST /api/agent-plans`: run the bounded evidence-tool planner and persist its validated EDL and trace.
- `POST /api/agent-plans/{plan_id}/revise`: retrieve structured failures through a tool and run one to three bounded replacement-plan attempts.
- `POST /api/jobs/video-analysis`: enqueue shot detection and frame extraction.
- `POST /api/jobs/evidence-analysis`: enqueue transcription followed by hosted shot understanding.
- `POST /api/jobs/timeline-render`: enqueue deterministic multi-clip rendering and verification.
- `GET /api/jobs/{job_id}`: poll persistent state, stage, progress, result, or explicit error.
- `POST /api/renders`: preserved Phase 1 single-clip render.
- `POST /api/timeline-renders`: validate, assemble, mix, probe, evaluate, and persist a multi-clip render.
- `/media/uploads/*`, `/media/frames/*`, `/media/music/*`, `/media/outputs/*`: development media delivery.

## Tests

Fast unit suite:

```powershell
$env:PYTHONPATH = "backend"
python -m pytest backend\tests -q
```

Real FFmpeg integration suite:

```powershell
$env:PYTHONPATH = "backend"
$env:RUN_MEDIA_INTEGRATION = "1"
python -m pytest backend\tests -q
```

Frontend checks:

```powershell
cd frontend
npm run lint
npm run build
```

The integration fixtures generate media in temporary directories. They verify FFprobe metadata, hard-cut shots and thumbnails, music features, Baseline B, a fixture-only tool-using agent plan, validation-directed revision, persistent job success/failure/restart behavior, real multi-clip rendering, soundtrack mixing, cross-dissolve duration, audio fades, output dimensions, and decoded dialogue frequency across a visual cut. The fixture provider exists only in tests and is never a production fallback.

Phase 4E review and comparison coverage lives in `backend/tests/test_phase4e.py`. Run it with `RUN_MEDIA_INTEGRATION=1` to probe a real MP4, extract a contact sheet, and pass the resulting evidence to the labeled fixture critic. `CRITIQUE_MODEL` selects the hosted critic for studio use.

Phase 4A was locally verified on December 6, 2026 with Python 3.13.5, Node 22.18.0, and FFmpeg/FFprobe 9.1. The fast backend suite passed 48 tests with 6 opt-in media tests skipped; the complete media suite passed all 54 tests in 226.39 seconds. Frontend ESLint and the Vite production build also passed. No hosted provider call was made for this phase. The machine-readable record is `backend/evaluation/phase4a_results.json`.

Phase 4B–4D was locally verified on December 6, 2026 without hosted inference. The focused finishing suite passed 24 contract tests with 2 opt-in media tests skipped; its dedicated real FFmpeg suite passed all 5 tests, including a burned Hindi/English subtitle render with a Hindi title, timed overlay, and vertical anchored crop. The fast backend regression passed 52 tests with 7 opt-in media tests skipped, and the complete real-media suite passed all 59 tests in 318.71 seconds. Frontend ESLint and the production build passed. See `backend/evaluation/phase4b_4d_results.json`.

Real hosted transcription, semantic analysis, first-pass planning, validation-directed revision, and final agent rendering were exercised on November 29, 2026. Without credentials, provider endpoints still return explicit `503` errors and the deterministic baselines remain functional.

## Reproducible baseline evaluation

```powershell
$env:PYTHONPATH = "backend"
python backend\evaluation\run_baseline_evaluation.py
```

The script generates a 12-second four-shot H.264/AAC source and a 120 BPM click track. It overwrites `backend/evaluation/baseline_results.json` with measured results from both actual renders. Current recorded measurements are evidence from one run, not performance guarantees.

`backend/evaluation/phase3a_results.json` records the real hosted comparison, including transcription, semantic observations, tool usage, first-pass validation failures, revision, baseline renders, agent render metrics, latency, and token usage. Cost remains null because optional provider price inputs were not configured.

`backend/evaluation/phase3b_results.json` records the bounded-revision test and real-render verification separately from hosted-model results.

`backend/evaluation/phase4a_results.json` records the local multi-track implementation checks and real FFmpeg regression result without changing any historical Phase 2/3 artifacts.

`backend/evaluation/phase4b_4d_results.json` records the consolidated multilingual, text-finishing, framing, frontend, and real-media checks. It is additive; historical evaluation JSON and MP4 files were not changed.

The November 29 hosted run also preserves `hosted_evidence_2026-11-29.json`, `hosted_agent_plan_2026-11-29.json`, and the verified `hosted_agent_trailer_2026-11-29.mp4` artifact.

## Important limitations

- Background work runs in a bounded in-process thread pool and is persisted to SQLite. A process restart marks unfinished work as explicitly interrupted; it does not automatically resume FFmpeg or hosted requests.
- Shot detection uses hard-cut content detection and can miss gradual transitions or over-segment rapid flashes.
- Brightness and motion remain lightweight sampled features; semantic observations require the configured hosted VLM and are never fabricated locally.
- On Python 3.13/Windows, librosa's Numba-backed `beat_track` caused a native access violation. TrailerLab therefore keeps librosa for decoding, onset strength, and RMS, but uses a tested SciPy peak/autocorrelation tracker for tempo and beat-grid estimation.
- Agent plans discourage source cuts inside timestamped speech; Baseline A/B behavior remains unchanged for evaluation continuity.
- Dialogue ducking depends on timestamped transcript evidence. Muted clips do not trigger ducking; selected-dialogue clips duck music only across the retained complete segments.
- Loudness normalization uses the same measured two-pass FFmpeg `loudnorm` path for baseline and agent renders, preventing dialogue ducking from giving strategies different mastering behavior.
- Uploaded media and generated outputs use local filesystem storage for development.
- `whisper-1` is the default transcription model because it currently exposes verbose segment timestamps; it is configurable and should be replaced when the provider retires it.
- Agent planning and revision still run synchronously; structural analysis, evidence analysis, and timeline rendering use the polling job API.
- Revision is deliberately limited to one to three attempts and only receives deterministic failures plus optional user feedback. A rejected submission may be corrected inside the same bounded tool loop, but it cannot run beyond the configured planner step limit.
- Visual cuts may occur inside spoken intervals when the clip explicitly mutes source audio. Retained source dialogue must be complete, and preserve-important briefs require at least one explicitly retained complete segment.
- Phase 4A renders one primary source video, one non-overlapping dialogue lane, and one soundtrack lane. Dialogue may be sourced from any complete transcript segment and placed over any visual, but deliberately overlapping dialogue items are rejected to prevent accidental duplication.
- Cross-dissolves re-encode intermediate video segments and can be slower on a 16 GB laptop. Fade-to/from-black transitions do not reduce output duration; only cross-dissolve overlap does.
- Unknown extension-track records remain preserved; subtitles, title cards, and text overlays now use dedicated typed and rendered fields.
- English translation uses the configured OpenAI-compatible audio translation endpoint and aligns its timestamped segments with the original transcript. Providers that return a materially different segmentation may require a later word-level aligner.
- Title cards occupy explicit intervals inside the existing trailer duration and replace the underlying image with a configurable solid background during those intervals; they do not currently insert extra runtime automatically.
- Unicode SRT is portable, while burned non-Latin glyph coverage depends on locally installed fonts and libass font fallback.
- Subject-aware reframing is intentionally not enabled: the available lightweight shot observations do not provide reliable per-frame subject coordinates. Deterministic crop anchors are used instead.
- Phase 4B–4D agent contracts and deterministic fixture-provider behavior are tested locally; hosted planning was not rerun and no API credits were spent.
- No subjective cinematic critic is treated as an objective oracle.

## Manual Phase 4 presentation check

For changes to a successful render, save it under **Saved trailer versions** and open **Request changes** on its card. Describe the edit and choose a scope. **Only replace shot** preserves the other clips, transitions and tracks, and requires a muted clip or a clip without attached source audio. A whole-timeline request gives the planner more flexibility. The source must have cached speech and frame evidence. Start from an unlocked version for picture edits. A verified result is saved separately, with the original and revised MP4 selected for comparison.

1. Start the backend and frontend with the commands above, then upload a short video and optionally a soundtrack.
2. In the evidence controls, enter `auto` or an ISO language hint such as `es`, `hi`, or `ja`. Enable English translation when the agent should reason from English while retaining original dialogue, then run evidence analysis. A baseline remains usable without hosted evidence.
3. Build a baseline or agent timeline. In **Phase 4 tracks**, choose visual transitions and independently place complete dialogue.
4. Add a complete dialogue segment, change its output `At` time, select synchronous, J-cut, L-cut, or overlay, and set dialogue fade-in/fade-out values. The linked visual relationship must match the selected edit kind.
5. Choose original, English, or bilingual subtitles and optionally enable **Burn in**. Add opening/intermediate/closing titles or timed text overlays; edit their timing, position, type size, and fades.
6. Choose Cinematic trailer, Vertical teaser, Square promotion, or Custom. For fill framing, select a crop anchor.
7. Set soundtrack fades and choose fixed gain or dialogue ducking, then render.
8. Confirm the validation panel passes, play the returned MP4, and download both MP4 and SRT when subtitles are enabled.

## Hosted verification result

The end-to-end hosted path is operational: real transcription produced three timestamped segments, hosted vision produced four observations, and the original hosted revision rendered a verified 1280x720 MP4 with audio. The November 29 audio-aware rerun reused that evidence and improved shot diversity from one unique shot to all four source shots, but its bounded revisions muted every clip and correctly remained invalid under `preserve_important_dialogue`. The complete historical/new comparison and all four normalized MP4s are preserved in `backend/evaluation/hosted_audio_policy_2026-11-29/`.

The planner now returns deterministic failed checks directly from a rejected `submit_edit_plan` call, allowing the same bounded tool workflow to correct dialogue policy, source ranges, duration, and other hard failures before consuming a separate revision attempt. This behavior is covered locally without making another hosted request.

A production deployment would replace the in-process workers with an external durable queue before horizontal scaling. Subjective critique and human approval checkpoints should remain separate from deterministic validation rather than silently expanding the revision bound.
