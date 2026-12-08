import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .music_cues import detect_music_cues
from .schemas import (
    AgentPlanResult,
    BackgroundJob,
    EditDecisionList,
    EvaluationMetrics,
    MediaAsset,
    MediaMetadata,
    MusicAsset,
    MusicAnalysis,
    RenderResult,
    SemanticVideoAnalysis,
    Transcript,
    VideoAnalysis,
    JobState,
    MultiTrackTimeline,
    RenderCritique,
    RenderEvidence,
    TimelineClip,
    TimelineRenderRequest,
    TraceEvent,
    TrailerVersion,
    ValidationReport,
)


class Repository:
    def __init__(self, database_path: Path):
        self.database_path = database_path

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS assets (
                    id TEXT PRIMARY KEY, original_name TEXT NOT NULL, stored_path TEXT NOT NULL,
                    media_url TEXT NOT NULL, metadata_json TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS renders (
                    id TEXT PRIMARY KEY, asset_id TEXT NOT NULL, status TEXT NOT NULL,
                    output_url TEXT, timeline_json TEXT NOT NULL, output_metadata_json TEXT,
                    validation_json TEXT NOT NULL, created_at TEXT NOT NULL,
                    FOREIGN KEY(asset_id) REFERENCES assets(id)
                );
                CREATE TABLE IF NOT EXISTS trace_events (
                    render_id TEXT NOT NULL, sequence INTEGER NOT NULL, stage TEXT NOT NULL,
                    status TEXT NOT NULL, message TEXT NOT NULL, created_at TEXT NOT NULL,
                    PRIMARY KEY(render_id, sequence)
                );
                CREATE TABLE IF NOT EXISTS video_analyses (
                    asset_id TEXT PRIMARY KEY, analysis_json TEXT NOT NULL,
                    created_at TEXT NOT NULL, FOREIGN KEY(asset_id) REFERENCES assets(id)
                );
                CREATE TABLE IF NOT EXISTS music_assets (
                    id TEXT PRIMARY KEY, original_name TEXT NOT NULL, stored_path TEXT NOT NULL,
                    media_url TEXT NOT NULL, analysis_json TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS edit_decision_lists (
                    id TEXT PRIMARY KEY, asset_id TEXT NOT NULL, strategy TEXT NOT NULL,
                    edl_json TEXT NOT NULL, created_at TEXT NOT NULL,
                    FOREIGN KEY(asset_id) REFERENCES assets(id)
                );
                CREATE TABLE IF NOT EXISTS evaluations (
                    render_id TEXT PRIMARY KEY, strategy TEXT, metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL, FOREIGN KEY(render_id) REFERENCES renders(id)
                );
                CREATE TABLE IF NOT EXISTS transcripts (
                    asset_id TEXT PRIMARY KEY, transcript_json TEXT NOT NULL,
                    created_at TEXT NOT NULL, FOREIGN KEY(asset_id) REFERENCES assets(id)
                );
                CREATE TABLE IF NOT EXISTS semantic_analyses (
                    asset_id TEXT PRIMARY KEY, analysis_json TEXT NOT NULL,
                    created_at TEXT NOT NULL, FOREIGN KEY(asset_id) REFERENCES assets(id)
                );
                CREATE TABLE IF NOT EXISTS agent_plans (
                    id TEXT PRIMARY KEY, asset_id TEXT NOT NULL, status TEXT NOT NULL,
                    provider TEXT NOT NULL, model TEXT NOT NULL, plan_json TEXT NOT NULL,
                    created_at TEXT NOT NULL, FOREIGN KEY(asset_id) REFERENCES assets(id)
                );
                CREATE TABLE IF NOT EXISTS background_jobs (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, state TEXT NOT NULL,
                    progress REAL NOT NULL, stage TEXT NOT NULL, message TEXT NOT NULL,
                    asset_id TEXT NOT NULL, result_json TEXT, error TEXT,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS render_evidence (
                    render_id TEXT PRIMARY KEY, evidence_json TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS render_critiques (
                    id TEXT PRIMARY KEY, render_id TEXT NOT NULL, critique_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trailer_versions (
                    id TEXT PRIMARY KEY, project_id TEXT NOT NULL, asset_id TEXT NOT NULL,
                    version_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                """
            )
            render_columns = {
                row["name"] for row in db.execute("PRAGMA table_info(renders)").fetchall()
            }
            if "multi_track_json" not in render_columns:
                db.execute("ALTER TABLE renders ADD COLUMN multi_track_json TEXT")
            if "subtitle_url" not in render_columns:
                db.execute("ALTER TABLE renders ADD COLUMN subtitle_url TEXT")
            if "render_settings_json" not in render_columns:
                db.execute("ALTER TABLE renders ADD COLUMN render_settings_json TEXT")

    def add_asset(self, asset: MediaAsset, stored_path: Path) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?)",
                (
                    asset.id,
                    asset.original_name,
                    str(stored_path),
                    asset.media_url,
                    asset.metadata.model_dump_json(),
                    asset.created_at.isoformat(),
                ),
            )

    def get_asset(self, asset_id: str) -> tuple[MediaAsset, Path] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
        if not row:
            return None
        return (
            MediaAsset(
                id=row["id"],
                original_name=row["original_name"],
                media_url=row["media_url"],
                metadata=MediaMetadata.model_validate_json(row["metadata_json"]),
                created_at=datetime.fromisoformat(row["created_at"]),
            ),
            Path(row["stored_path"]),
        )

    def save_render(self, render: RenderResult) -> None:
        with self.connect() as db:
            db.execute(
                """
                INSERT OR REPLACE INTO renders (
                    id, asset_id, status, output_url, timeline_json,
                    output_metadata_json, validation_json, created_at, multi_track_json,
                    subtitle_url, render_settings_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    render.id,
                    render.asset_id,
                    render.status,
                    render.output_url,
                    json.dumps([clip.model_dump(mode="json") for clip in render.timeline]),
                    render.output_metadata.model_dump_json() if render.output_metadata else None,
                    render.validation.model_dump_json(),
                    render.created_at.isoformat(),
                    (
                        render.multi_track_timeline.model_dump_json()
                        if render.multi_track_timeline is not None
                        else None
                    ),
                    render.subtitle_url,
                    render.render_settings.model_dump_json() if render.render_settings else None,
                ),
            )
            db.executemany(
                "INSERT OR REPLACE INTO trace_events VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (render.id, event.sequence, event.stage, event.status, event.message, event.created_at.isoformat())
                    for event in render.trace
                ],
            )

    def save_video_analysis(self, analysis: VideoAnalysis) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO video_analyses VALUES (?, ?, ?)",
                (analysis.asset_id, analysis.model_dump_json(), analysis.created_at.isoformat()),
            )

    def get_render(self, render_id: str) -> RenderResult | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM renders WHERE id = ?", (render_id,)).fetchone()
            traces = db.execute(
                "SELECT * FROM trace_events WHERE render_id = ? ORDER BY sequence", (render_id,)
            ).fetchall()
            evaluation = db.execute(
                "SELECT metrics_json FROM evaluations WHERE render_id = ?", (render_id,)
            ).fetchone()
        if row is None:
            return None
        return RenderResult(
            id=row["id"], asset_id=row["asset_id"], status=row["status"],
            output_url=row["output_url"], subtitle_url=row["subtitle_url"],
            timeline=[TimelineClip.model_validate(item) for item in json.loads(row["timeline_json"])],
            multi_track_timeline=(
                MultiTrackTimeline.model_validate_json(row["multi_track_json"])
                if row["multi_track_json"] else None
            ),
            output_metadata=(
                MediaMetadata.model_validate_json(row["output_metadata_json"])
                if row["output_metadata_json"] else None
            ),
            validation=ValidationReport.model_validate_json(row["validation_json"]),
            trace=[
                TraceEvent(
                    sequence=item["sequence"], stage=item["stage"], status=item["status"],
                    message=item["message"], created_at=datetime.fromisoformat(item["created_at"]),
                )
                for item in traces
            ],
            metrics=(EvaluationMetrics.model_validate_json(evaluation["metrics_json"]) if evaluation else None),
            render_settings=(
                TimelineRenderRequest.model_validate_json(row["render_settings_json"])
                if row["render_settings_json"] else None
            ),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def save_render_evidence(self, evidence: RenderEvidence) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO render_evidence VALUES (?, ?, ?)",
                (evidence.render_id, evidence.model_dump_json(), evidence.created_at.isoformat()),
            )

    def get_render_evidence(self, render_id: str) -> RenderEvidence | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT evidence_json FROM render_evidence WHERE render_id = ?", (render_id,)
            ).fetchone()
        return RenderEvidence.model_validate_json(row["evidence_json"]) if row else None

    def save_render_critique(self, critique: RenderCritique) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO render_critiques VALUES (?, ?, ?, ?)",
                (critique.id, critique.render_id, critique.model_dump_json(), critique.created_at.isoformat()),
            )

    def list_render_critiques(self, render_id: str) -> list[RenderCritique]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT critique_json FROM render_critiques WHERE render_id = ? ORDER BY created_at",
                (render_id,),
            ).fetchall()
        return [RenderCritique.model_validate_json(row["critique_json"]) for row in rows]

    def save_version(self, version: TrailerVersion) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO trailer_versions VALUES (?, ?, ?, ?, ?, ?)",
                (
                    version.id, version.project_id, version.asset_id, version.model_dump_json(),
                    version.created_at.isoformat(), version.updated_at.isoformat(),
                ),
            )

    def get_version(self, version_id: str) -> TrailerVersion | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT version_json FROM trailer_versions WHERE id = ?", (version_id,)
            ).fetchone()
        return TrailerVersion.model_validate_json(row["version_json"]) if row else None

    def list_versions(self, project_id: str) -> list[TrailerVersion]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT version_json FROM trailer_versions WHERE project_id = ? ORDER BY created_at",
                (project_id,),
            ).fetchall()
        return [TrailerVersion.model_validate_json(row["version_json"]) for row in rows]

    def get_video_analysis(self, asset_id: str) -> VideoAnalysis | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT analysis_json FROM video_analyses WHERE asset_id = ?", (asset_id,)
            ).fetchone()
        return VideoAnalysis.model_validate_json(row["analysis_json"]) if row else None

    def add_music_asset(self, asset: MusicAsset, stored_path: Path) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT INTO music_assets VALUES (?, ?, ?, ?, ?, ?)",
                (
                    asset.id,
                    asset.original_name,
                    str(stored_path),
                    asset.media_url,
                    asset.analysis.model_dump_json(),
                    asset.created_at.isoformat(),
                ),
            )

    def get_music_asset(self, asset_id: str) -> tuple[MusicAsset, Path] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM music_assets WHERE id = ?", (asset_id,)).fetchone()
        if not row:
            return None
        analysis = MusicAnalysis.model_validate_json(row["analysis_json"])
        if "music_cues" not in analysis.model_fields_set:
            analysis.music_cues = detect_music_cues(analysis)
        return (
            MusicAsset(
                id=row["id"],
                original_name=row["original_name"],
                media_url=row["media_url"],
                analysis=analysis,
                created_at=datetime.fromisoformat(row["created_at"]),
            ),
            Path(row["stored_path"]),
        )

    def save_edl(self, edl: EditDecisionList) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO edit_decision_lists VALUES (?, ?, ?, ?, ?)",
                (edl.id, edl.asset_id, edl.strategy.value, edl.model_dump_json(), edl.created_at.isoformat()),
            )

    def save_evaluation(self, render_id: str, strategy: str | None, metrics: EvaluationMetrics) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO evaluations VALUES (?, ?, ?, ?)",
                (render_id, strategy, metrics.model_dump_json(), utcnow().isoformat()),
            )

    def save_transcript(self, transcript: Transcript) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO transcripts VALUES (?, ?, ?)",
                (transcript.asset_id, transcript.model_dump_json(), transcript.created_at.isoformat()),
            )

    def get_transcript(self, asset_id: str) -> Transcript | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT transcript_json FROM transcripts WHERE asset_id = ?", (asset_id,)
            ).fetchone()
        return Transcript.model_validate_json(row["transcript_json"]) if row else None

    def save_semantic_analysis(self, analysis: SemanticVideoAnalysis) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO semantic_analyses VALUES (?, ?, ?)",
                (analysis.asset_id, analysis.model_dump_json(), analysis.created_at.isoformat()),
            )

    def get_semantic_analysis(self, asset_id: str) -> SemanticVideoAnalysis | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT analysis_json FROM semantic_analyses WHERE asset_id = ?", (asset_id,)
            ).fetchone()
        return SemanticVideoAnalysis.model_validate_json(row["analysis_json"]) if row else None

    def save_agent_plan(self, plan: AgentPlanResult) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO agent_plans VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    plan.id,
                    plan.asset_id,
                    plan.status,
                    plan.provider,
                    plan.model,
                    plan.model_dump_json(),
                    plan.created_at.isoformat(),
                ),
            )

    def get_agent_plan(self, plan_id: str) -> AgentPlanResult | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT plan_json FROM agent_plans WHERE id = ?", (plan_id,)
            ).fetchone()
        return AgentPlanResult.model_validate_json(row["plan_json"]) if row else None

    def save_job(self, job: BackgroundJob) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO background_jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job.id,
                    job.kind.value,
                    job.state.value,
                    job.progress,
                    job.stage,
                    job.message,
                    job.asset_id,
                    json.dumps(job.result) if job.result is not None else None,
                    job.error,
                    job.created_at.isoformat(),
                    job.updated_at.isoformat(),
                ),
            )

    def get_job(self, job_id: str) -> BackgroundJob | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM background_jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        return BackgroundJob(
            id=row["id"],
            kind=row["kind"],
            state=row["state"],
            progress=row["progress"],
            stage=row["stage"],
            message=row["message"],
            asset_id=row["asset_id"],
            result=json.loads(row["result_json"]) if row["result_json"] else None,
            error=row["error"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def fail_incomplete_jobs(self) -> int:
        now = utcnow().isoformat()
        with self.connect() as db:
            cursor = db.execute(
                """
                UPDATE background_jobs
                SET state = ?, stage = ?, message = ?, error = ?, updated_at = ?
                WHERE state IN (?, ?)
                """,
                (
                    JobState.FAILED.value,
                    "interrupted",
                    "The application stopped before this job completed.",
                    "Job interrupted by application restart.",
                    now,
                    JobState.QUEUED.value,
                    JobState.RUNNING.value,
                ),
            )
            return cursor.rowcount


def utcnow() -> datetime:
    return datetime.now(timezone.utc)

