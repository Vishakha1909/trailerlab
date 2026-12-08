"""One CHARGE acceptance run, using the running studio's local database."""
import json
import shutil
import time
from pathlib import Path

import httpx
from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder

from app import main
from app.config import get_settings
from app.database import Repository
from app.providers import OpenAICompatibleProvider, ProviderError
from app.schemas import (
    AgentPlanRequest, BaselineRequest, ComparisonRequest, CreateVersionRequest, CreativeBrief,
    PostRenderReviewRequest, SourceAudioPolicy, TimelineRenderRequest,
)
from app.semantic_analysis import analyze_video_semantics


def main_run():
    out = Path("media/real-film/outputs/charge-acceptance")
    marker = out / "run.json"
    if marker.exists():
        raise RuntimeError("Acceptance run already started. Preserve existing evidence.")
    calls = []
    report = {"status": "running", "calls": calls, "excerpt_in": 12, "excerpt_out": 98,
              "audio_bed_in": 42, "audio_bed_out": 62, "vision_limit": 12, "hosted_model_request_limit": 40}
    stage = "setup"
    settings = get_settings().model_copy(update={"provider_max_retries": 0, "planner_max_steps": 7})
    repo = Repository(settings.database_path)

    def write(name, value):
        (out / f"{name}.json").write_text(json.dumps(jsonable_encoder(value), ensure_ascii=False, indent=2), encoding="utf-8")

    def progress(value):
        nonlocal stage
        stage = value
        report["stage"] = value
        write("run", report)
        print(value, flush=True)

    class AuditedProvider(OpenAICompatibleProvider):
        def _post(self, path, payload):
            if len(calls) >= 40:
                raise ProviderError("Acceptance run reached its model request limit.")
            started = time.perf_counter()
            row = {"stage": stage, "configured_model": self.model}
            calls.append(row)
            try:
                data, elapsed = super()._post(path, payload)
                row.update(model=data.get("model"), response_id=data.get("id"), latency_seconds=elapsed,
                           usage=self._usage(data).model_dump(mode="json"),
                           tools=[item.get("name") for item in data.get("output", []) if item.get("type") == "function_call"])
                return data, elapsed
            except ProviderError:
                row.update(status="provider_error", latency_seconds=time.perf_counter() - started)
                raise
            finally:
                write("hosted-calls", calls)

    def upload(client, route, field, filename):
        with (out / filename).open("rb") as f:
            result = client.post(route, files={field: (filename, f)})
        result.raise_for_status()
        return result.json()["id"]

    def preserve(version, label):
        write(label, version)
        if version.render and version.render.output_url:
            source = settings.output_dir / Path(version.render.output_url).name
            shutil.copy2(source, out / f"{label}.mp4")
        if version.evidence and version.evidence.contact_sheet_url:
            relative = version.evidence.contact_sheet_url.removeprefix("/media/frames/")
            shutil.copy2(settings.frame_dir / relative, out / f"{label}-contact.jpg")

    main.OpenAICompatibleProvider = AuditedProvider
    progress("setup")
    try:
        with repo.connect() as db:
            candidates = [json.loads(row[0]) for row in db.execute(
                "SELECT version_json FROM trailer_versions ORDER BY created_at DESC"
            )]
        reference = next(v for v in candidates if v["is_reference"] and v["name"] == "Charge_Teaser.mp4")
        project = reference["project_id"]
        report["project_id"] = project
        report["reference_id"] = reference["id"]
        with httpx.Client(base_url="http://127.0.0.1:8000", timeout=180, trust_env=False) as client:
            asset = upload(client, "/api/assets", "video", "CHARGE-excerpt-0012-0138.mp4")
            music_id = upload(client, "/api/music", "soundtrack", "CHARGE-full-film-stereo-bed.wav")
        report["source_id"] = asset
        music = repo.get_music_asset(music_id)[0]
        write("music-analysis", music.analysis)
        if music.analysis.is_silent or not music.analysis.beat_timestamps:
            raise ValueError("The full-film audio bed has no usable beat grid.")
        brief = CreativeBrief(
            duration_seconds=20, aspect_ratio="16:9", genre="cinematic science-fiction action",
            desired_mood=["futuristic", "tense", "urgent"], narrative_pacing="crescendo",
            music_sync_preference="strong", dialogue_preference="music_only", avoid_spoilers=True,
            important_visual_elements=["industrial environment", "central character", "action escalation"],
            additional_instructions=(
                "Establish the futuristic atmosphere and central character, gradually build tension, and accelerate "
                "toward a dramatic action crescendo. Use diverse shots, intentional pacing and the supplied beat grid "
                "where useful. Avoid revealing the resolution. Use a closing black title card with the exact project "
                "title CHARGE, cited as creative_brief. Keep source dialogue muted. The supplied separate soundtrack "
                "is a continuous audio passage from the full film. Use it from 0 to trailer end at gain 0.35."
            ),
        )
        progress("local shot analysis")
        shots = main.create_video_analysis(asset, current_settings=settings, repository=repo)
        write("structural-analysis", shots)
        progress("hosted transcription")
        transcript = main.create_transcript(asset, current_settings=settings, repository=repo)
        write("transcript", transcript)
        report["transcription_http_requests"] = 1
        report["audio_bed_transcript_overlap"] = [
            s.model_dump(mode="json") for s in transcript.segments
            if s.start_seconds < 50 and s.end_seconds > 30
        ]
        progress("hosted vision")
        count = min(12, len(shots.shots))
        indexes = [round(i * (len(shots.shots) - 1) / max(1, count - 1)) for i in range(count)]
        sampled = shots.model_copy(update={"shots": [shots.shots[i] for i in indexes], "shot_count": count})
        semantic = analyze_video_semantics(asset, sampled, settings.frame_dir, AuditedProvider(settings, settings.vision_model))
        repo.save_semantic_analysis(semantic)
        write("semantic-analysis", semantic)
        progress("hosted planning")
        plan = main.create_agent_plan(AgentPlanRequest(asset_id=asset, soundtrack_id=music_id, creative_brief=brief), settings, repo)
        write("agent-plan", plan)
        mix = dict(asset_id=asset, soundtrack_id=music_id, dialogue_preference="music_only",
                   preserve_source_audio=False, aspect_ratio="16:9", normalize_loudness=True,
                   audio_mix_mode="fixed", soundtrack_volume=0.35)
        if plan.validation.passed:
            progress("agent render")
            rendered = main.create_timeline_render(TimelineRenderRequest(
                **mix, clips=plan.clips, multi_track_timeline=plan.multi_track_timeline, strategy="agent",
            ), settings, repo)
            original = main.create_version(CreateVersionRequest(
                project_id=project, asset_id=asset, name="CHARGE · Agent original", plan=plan, render=rendered,
                creative_brief=brief, preset="action_teaser",
            ), settings, repo)
            preserve(original, "agent-original")
            if rendered.validation.passed:
                progress("hosted critique and bounded revision")
                try:
                    selected = main.autonomous_post_render_review(original.id, PostRenderReviewRequest(max_revisions=1), settings, repo)
                    report["selected_version_id"] = selected.id
                    report["selection_rationale"] = selected.selection_rationale
                except HTTPException as error:
                    report["review_error"] = str(error.detail)
            else:
                report["review_error"] = "Original render failed deterministic verification."
            for version in repo.list_versions(project):
                if version.id == original.id:
                    preserve(version, "agent-original")
                elif version.parent_version_id == original.id:
                    preserve(version, "agent-revision-1")
        else:
            report["agent_error"] = "Planner returned an invalid EDL within the configured bound."
        progress("local baselines")
        for strategy in ("baseline_a", "baseline_b"):
            edl = main.create_baseline(BaselineRequest(
                asset_id=asset, soundtrack_id=music_id, strategy=strategy, target_duration_seconds=20,
            ), repo)
            clips = [clip.model_copy(update={"source_audio_policy": SourceAudioPolicy.MUTE_SOURCE_AUDIO}) for clip in edl.clips]
            rendered = main.create_timeline_render(TimelineRenderRequest(**mix, clips=clips, strategy=strategy), settings, repo)
            baseline = main.create_version(CreateVersionRequest(
                project_id=project, asset_id=asset, name=f"CHARGE · {strategy.replace('_', ' ').title()}",
                render=rendered, creative_brief=brief, preset="action_teaser",
            ), settings, repo)
            preserve(baseline, strategy)
        progress("comparison exports")
        versions = [v for v in repo.list_versions(project) if v.asset_id == asset or v.id == reference["id"]]
        write("saved-versions", versions)
        comparison = ComparisonRequest(version_ids=[v.id for v in versions])
        for kind in ("json", "csv"):
            result = main.export_comparison(comparison, kind, repo)
            (out / f"comparison.{kind}").write_bytes(result.body)
        report.update(status="completed", version_ids=[v.id for v in versions])
    except Exception as error:
        report.update(status="stopped", failed_stage=stage,
                      error=str(error.detail if isinstance(error, HTTPException) else error))
    finally:
        for field in ("error", "review_error"):
            if field in report:
                for secret in (settings.resolved_model_api_key, settings.resolved_transcription_api_key):
                    if secret:
                        report[field] = report[field].replace(secret, "[redacted]")
        write("run", report)
        print(report["status"], flush=True)


if __name__ == "__main__":
    main_run()
