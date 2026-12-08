import json
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Callable
from uuid import uuid4

from pydantic import BaseModel

from .database import Repository, utcnow
from .schemas import BackgroundJob, JobKind, JobState


ProgressCallback = Callable[[float, str, str], None]
JobTask = Callable[[ProgressCallback], BaseModel | dict[str, object]]


class JobManager:
    """Small, persistent in-process job queue for laptop-scale media work."""

    def __init__(self, repository: Repository, max_workers: int = 2):
        self.repository = repository
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="trailerlab-job")
        self._lock = Lock()

    def submit(self, kind: JobKind, asset_id: str, task: JobTask) -> BackgroundJob:
        now = utcnow()
        job = BackgroundJob(
            id=uuid4().hex,
            kind=kind,
            state=JobState.QUEUED,
            progress=0,
            stage="queued",
            message="Waiting for an available worker.",
            asset_id=asset_id,
            created_at=now,
            updated_at=now,
        )
        self.repository.save_job(job)
        self.executor.submit(self._run, job.id, task)
        return job

    def get(self, job_id: str) -> BackgroundJob | None:
        return self.repository.get_job(job_id)

    def _update(
        self,
        job_id: str,
        *,
        state: JobState | None = None,
        progress: float | None = None,
        stage: str | None = None,
        message: str | None = None,
        result: dict[str, object] | None = None,
        error: str | None = None,
    ) -> BackgroundJob:
        with self._lock:
            current = self.repository.get_job(job_id)
            if current is None:
                raise RuntimeError(f"Background job {job_id} disappeared from persistence.")
            updated = current.model_copy(update={
                "state": state or current.state,
                "progress": current.progress if progress is None else max(0, min(1, progress)),
                "stage": stage or current.stage,
                "message": message or current.message,
                "result": result if result is not None else current.result,
                "error": error,
                "updated_at": utcnow(),
            })
            self.repository.save_job(updated)
            return updated

    def _run(self, job_id: str, task: JobTask) -> None:
        self._update(
            job_id,
            state=JobState.RUNNING,
            progress=0.02,
            stage="starting",
            message="Worker started.",
        )

        def report(progress: float, stage: str, message: str) -> None:
            self._update(
                job_id,
                state=JobState.RUNNING,
                progress=progress,
                stage=stage,
                message=message,
            )

        try:
            raw_result = task(report)
            if isinstance(raw_result, BaseModel):
                result = raw_result.model_dump(mode="json")
            else:
                result = raw_result
            self._update(
                job_id,
                state=JobState.COMPLETE,
                progress=1,
                stage="complete",
                message="Job completed successfully.",
                result=result,
            )
        except Exception as exc:  # Errors are persisted and surfaced through polling.
            detail = getattr(exc, "detail", None)
            if isinstance(detail, (dict, list)):
                error = json.dumps(detail, separators=(",", ":"))
            else:
                error = str(detail or exc) or exc.__class__.__name__
            self._update(
                job_id,
                state=JobState.FAILED,
                progress=1,
                stage="failed",
                message="Job failed.",
                error=error,
            )

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=False)
