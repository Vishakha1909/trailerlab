"""One bounded hosted verification using the original synthetic fixture cache."""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder

from app import main
from app.config import get_settings
from app.database import Repository
from app.providers import OpenAICompatibleProvider, ProviderError
from app.schemas import (
    AgentPlanRequest, BaselineRequest, ComparisonRequest, CreativeBrief,
    CreateVersionRequest, PostRenderReviewRequest, TimelineRenderRequest,
)


def run(cache_dir: Path, output: Path, resume_review: bool = False, export_only: bool = False) -> None:
    asset_id = "8afd35c5c1cd453cbf231b888e48559d"
    music_id = "7c3fa5eddc204fa4a14531c737c2689f"
    if not (resume_review or export_only):
        output.mkdir(parents=True, exist_ok=False)
    settings = get_settings().model_copy(update={
        "data_dir": output, "provider_max_retries": 0, "planner_max_steps": 5,
        "provider_timeout_seconds": 90,
    })
    settings.ensure_directories()
    repo = Repository(settings.database_path)
    repo.initialize()
    cache = Repository(cache_dir / "trailerlab.db")
    calls = []
    injected = False
    stage = "cache"
    report = {"mode": "hosted with cached hosted transcription and vision", "calls": calls,
              "hosted_request_limit": 16, "max_post_render_revisions": 1}
    if export_only:
        previous = json.loads((output / "run.json").read_text(encoding="utf-8"))
        report.update(previous)
    if resume_review:
        previous = json.loads((output / "run.json").read_text(encoding="utf-8"))
        calls.extend(previous["calls"])
        report.update({key: value for key, value in previous.items() if key not in {"status", "failure", "failed_stage", "calls"}})
        report["recovery"] = "Retried local frame extraction after full-range JPEG and final-frame seek fixes."
        backup_name = "run-before-recovery"
        if (output / f"{backup_name}.json").exists():
            backup_name += "-2"
        (output / f"{backup_name}.json").write_text(json.dumps(previous, indent=2), encoding="utf-8")

    def save(name, value):
        payload = jsonable_encoder(value)
        (output / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    class AuditedProvider(OpenAICompatibleProvider):
        def _post(self, path, payload):
            if len(calls) >= 16:
                raise ProviderError("Verification reached its hosted request limit.")
            started = time.perf_counter()
            row = {"stage": stage, "configured_model": self.model}
            calls.append(row)
            try:
                data, latency = super()._post(path, payload)
                row.update(model=data.get("model"), response_id=data.get("id"), latency_seconds=latency,
                           usage=self._usage(data).model_dump(mode="json"),
                           tool_calls=[{"name": item.get("name"), "call_id": item.get("call_id")}
                                       for item in data.get("output", []) if item.get("type") == "function_call"])
                return data, latency
            except ProviderError:
                row.update(status="provider_error", latency_seconds=round(time.perf_counter() - started, 3))
                raise
            finally:
                save("hosted-calls", calls)

        def planner_turn(self, **kwargs):
            nonlocal injected
            turn = super().planner_turn(**kwargs)
            if stage == "plan" and not injected:
                for call in turn.function_calls:
                    if call.name == "submit_edit_plan":
                        proposal = json.loads(call.arguments)
                        if proposal.get("clips"):
                            save("unmodified-first-submission", proposal)
                            proposal["clips"][0]["source_end_seconds"] = 99
                            call.arguments = json.dumps(proposal)
                            injected = True
                            report["inline_probe"] = "Harness changed first clip end to 99 seconds once."
                            break
            return turn

    def finish_comparison(original):
        mix = dict(asset_id=asset_id, soundtrack_id=music_id, normalize_loudness=True)
        for strategy in (() if export_only else ("baseline_a", "baseline_b")):
            edl = main.create_baseline(BaselineRequest(
                asset_id=asset_id, soundtrack_id=music_id, strategy=strategy, target_duration_seconds=8,
            ), repo)
            baseline = main.create_timeline_render(TimelineRenderRequest(
                **mix, clips=edl.clips, strategy=strategy,
            ), settings, repo)
            main.create_version(CreateVersionRequest(
                project_id=original.project_id, asset_id=asset_id, name=strategy,
                render=baseline, creative_brief=original.creative_brief,
            ), settings, repo)
        reopened = Repository(settings.database_path)
        versions = reopened.list_versions(original.project_id)
        assert reopened.get_version(original.id).render.id == original.render.id
        assert (settings.output_dir / Path(original.render.output_url).name).is_file()
        save("resumed-project", main.resume_version(original.id, reopened))
        save("saved-versions", [version.model_dump(mode="json") for version in versions])
        comparison = ComparisonRequest(version_ids=[version.id for version in versions])
        for kind in ("json", "csv"):
            response = main.export_comparison(comparison, kind, reopened)
            (output / f"comparison.{kind}").write_bytes(response.body)
        report["original_preserved"] = True
        report["status"] = "completed"

    main.OpenAICompatibleProvider = AuditedProvider
    try:
        if export_only:
            stage = "comparison"
            original = repo.list_versions("final-hosted-verification")[0]
            finish_comparison(original)
            return
        if resume_review:
            stage = "review"
            original, revised = repo.list_versions("final-hosted-verification")
            assert revised.parent_version_id == original.id and revised.render.validation.passed
            assert original.critiques[-1].decision.value == "revise" and not revised.critiques
            # Finish the interrupted review without opening another revision attempt.
            reviewed = main.critique_version(revised.id, settings, repo)
            selected = reviewed if reviewed.critiques[-1].decision.value == "accept" else original
            reason = ("The critic accepted this technically valid render." if selected.id == revised.id else
                      "The revision limit was reached without an accepted replacement. The starting valid render was retained.")
            selected = selected.model_copy(update={"selection_rationale": reason, "updated_at": main.utcnow()})
            repo.save_version(selected)
            save("selected-version", selected)
            report["selected_version_id"] = selected.id
            stage = "comparison"
            finish_comparison(original)
            return
        asset, source_path = cache.get_asset(asset_id)
        music, music_path = cache.get_music_asset(music_id)
        structural = cache.get_video_analysis(asset_id)
        semantic = cache.get_semantic_analysis(asset_id)
        transcript = cache.get_transcript(asset_id)
        assert semantic.model == settings.vision_model and transcript.model == settings.transcription_model
        assert {shot.id for shot in structural.shots} == {item.shot_id for item in semantic.observations}
        source = settings.upload_dir / source_path.name
        soundtrack = settings.music_dir / music_path.name
        shutil.copy2(source_path, source)
        shutil.copy2(music_path, soundtrack)
        shutil.copytree(cache_dir / "frames" / asset_id, settings.frame_dir / asset_id)
        report["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        repo.add_asset(asset, source.resolve())
        repo.add_music_asset(music, soundtrack.resolve())
        repo.save_video_analysis(structural)
        repo.save_semantic_analysis(semantic)
        repo.save_transcript(transcript)
        save("cached-transcript", main.create_transcript(asset_id, current_settings=settings, repository=repo))
        save("cached-vision", main.create_semantic_analysis(asset_id, current_settings=settings, repository=repo))
        brief = CreativeBrief(
            duration_seconds=8, genre="abstract rhythm", desired_mood=["building energy"],
            dialogue_preference="preserve_important_dialogue",
            additional_instructions=(
                "Use the independent dialogue track for one complete retrieved line. "
                "Mute video source audio to avoid duplication. An unlinked overlay starting at 0 is fine. "
                "Use simple hard cuts and no titles. Match the 8 second duration."
            ),
            allow_title_cards=False,
        )
        stage = "plan"
        plan = main.create_agent_plan(AgentPlanRequest(asset_id=asset_id, soundtrack_id=music_id, creative_brief=brief), settings, repo)
        save("agent-plan", plan)
        stage = "render"
        if not plan.validation.passed:
            raise ValueError("Hosted planning ended with an invalid EDL.")
        mix = dict(asset_id=asset_id, soundtrack_id=music_id, normalize_loudness=True)
        render = main.create_timeline_render(TimelineRenderRequest(
            **mix, clips=plan.clips, multi_track_timeline=plan.multi_track_timeline,
            strategy="agent", dialogue_preference=brief.dialogue_preference,
        ), settings, repo)
        save("agent-original-render", render)
        project = "final-hosted-verification"
        original = main.create_version(CreateVersionRequest(
            project_id=project, asset_id=asset_id, name="Hosted original", plan=plan, render=render, creative_brief=brief,
        ), settings, repo)
        save("original-version", original)
        if render.validation.passed:
            stage = "review"
            selected = main.autonomous_post_render_review(original.id, PostRenderReviewRequest(), settings, repo)
            save("selected-version", selected)
            report["selected_version_id"] = selected.id
        else:
            report["review_skipped"] = "Starting render failed output validation."
        stage = "comparison"
        finish_comparison(original)
    except (HTTPException, ValueError, ProviderError) as error:
        report.update(status="stopped", failed_stage=stage,
                      failure=str(error.detail if isinstance(error, HTTPException) else error))
        for value in (settings.resolved_model_api_key, settings.resolved_transcription_api_key):
            if value:
                report["failure"] = report["failure"].replace(value, "[redacted]")
        print(stage, "stopped. See run.json.")
    finally:
        save("run", report)
        print(output.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume-review", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    run(args.cache, args.output.resolve(), args.resume_review, args.export_only)
