import time

from app.database import Repository, utcnow
from app.jobs import JobManager
from app.schemas import BackgroundJob, JobKind, JobState


def wait_for_terminal(manager: JobManager, job_id: str) -> BackgroundJob:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        job = manager.get(job_id)
        assert job is not None
        if job.state in {JobState.COMPLETE, JobState.FAILED}:
            return job
        time.sleep(0.01)
    raise AssertionError("Background job did not reach a terminal state.")


def test_job_manager_persists_progress_and_result(tmp_path) -> None:
    repository = Repository(tmp_path / "jobs.db")
    repository.initialize()
    manager = JobManager(repository, max_workers=1)
    try:
        def task(report):
            report(0.4, "working", "Processing fixture.")
            return {"value": 42}

        queued = manager.submit(JobKind.VIDEO_ANALYSIS, "asset", task)
        completed = wait_for_terminal(manager, queued.id)
        assert completed.state == JobState.COMPLETE
        assert completed.progress == 1
        assert completed.result == {"value": 42}
        assert repository.get_job(queued.id) == completed
    finally:
        manager.shutdown()


def test_job_manager_surfaces_failures_without_fake_results(tmp_path) -> None:
    repository = Repository(tmp_path / "jobs.db")
    repository.initialize()
    manager = JobManager(repository, max_workers=1)
    try:
        def task(_report):
            raise RuntimeError("fixture failed explicitly")

        queued = manager.submit(JobKind.TIMELINE_RENDER, "asset", task)
        failed = wait_for_terminal(manager, queued.id)
        assert failed.state == JobState.FAILED
        assert failed.result is None
        assert failed.error == "fixture failed explicitly"
    finally:
        manager.shutdown()


def test_incomplete_jobs_are_marked_failed_after_restart(tmp_path) -> None:
    repository = Repository(tmp_path / "jobs.db")
    repository.initialize()
    now = utcnow()
    repository.save_job(BackgroundJob(
        id="interrupted",
        kind=JobKind.EVIDENCE_ANALYSIS,
        state=JobState.RUNNING,
        progress=0.5,
        stage="describing_shots",
        message="Still working.",
        asset_id="asset",
        created_at=now,
        updated_at=now,
    ))
    assert repository.fail_incomplete_jobs() == 1
    recovered = repository.get_job("interrupted")
    assert recovered is not None
    assert recovered.state == JobState.FAILED
    assert recovered.stage == "interrupted"
