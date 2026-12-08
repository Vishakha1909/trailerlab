import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

from app.schemas import (
    AgentPlanResult,
    DialoguePreference,
    EditDecisionList,
    SemanticVideoAnalysis,
    SourceAudioPolicy,
    TimelineClip,
    Transcript,
    VideoAnalysis,
)
from app.validation import dialogue_policy_checks, timeline_quality_warnings


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--previous-plan", type=Path, required=True)
    parser.add_argument("--updated-plan", type=Path, required=True)
    parser.add_argument("--render-metrics", type=Path, required=True)
    parser.add_argument("--previous-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    db = sqlite3.connect(args.database)
    db.row_factory = sqlite3.Row
    transcript = Transcript.model_validate_json(
        db.execute("SELECT transcript_json FROM transcripts WHERE asset_id = ?", (args.asset_id,)).fetchone()[0]
    )
    semantic = SemanticVideoAnalysis.model_validate_json(
        db.execute("SELECT analysis_json FROM semantic_analyses WHERE asset_id = ?", (args.asset_id,)).fetchone()[0]
    )
    structural = VideoAnalysis.model_validate_json(
        db.execute("SELECT analysis_json FROM video_analyses WHERE asset_id = ?", (args.asset_id,)).fetchone()[0]
    )
    edl_rows = db.execute(
        "SELECT strategy, edl_json FROM edit_decision_lists WHERE asset_id = ? ORDER BY created_at DESC",
        (args.asset_id,),
    ).fetchall()
    baselines: dict[str, EditDecisionList] = {}
    for row in edl_rows:
        baselines.setdefault(row["strategy"], EditDecisionList.model_validate_json(row["edl_json"]))
    previous = AgentPlanResult.model_validate(load_json(args.previous_plan))
    updated = AgentPlanResult.model_validate(load_json(args.updated_plan))
    render_metrics = {item["strategy"]: item for item in load_json(args.render_metrics)}
    previous_results = load_json(args.previous_results)
    plan_rows = db.execute("SELECT id, plan_json FROM agent_plans WHERE asset_id = ?", (args.asset_id,)).fetchall()
    persisted_plans = {
        row["id"]: AgentPlanResult.model_validate_json(row["plan_json"])
        for row in plan_rows
    }
    chain: list[AgentPlanResult] = []
    current = updated
    while True:
        chain.append(current)
        if not current.parent_plan_id:
            break
        current = persisted_plans[current.parent_plan_id]
    updated_tokens = sum(plan.usage.total_tokens for plan in chain)
    updated_latency = round(sum(plan.processing_latency_seconds for plan in chain), 4)
    observations = {item.shot_id: item for item in semantic.observations}
    structural_shots = {item.id: item for item in structural.shots}
    preference = updated.creative_brief.dialogue_preference

    strategies: dict[str, list[TimelineClip]] = {
        "baseline_a": baselines["baseline_a"].clips,
        "baseline_b": baselines["baseline_b"].clips,
        "previous_agent": previous.clips,
        "updated_agent": updated.clips,
    }

    def preserved_segments(clips: list[TimelineClip]) -> list[str]:
        preserved: set[str] = set()
        for clip in clips:
            if clip.source_audio_policy == SourceAudioPolicy.MUTE_SOURCE_AUDIO:
                continue
            for segment in transcript.segments:
                if (
                    segment.start_seconds >= clip.source_start_seconds - 0.05
                    and segment.end_seconds <= clip.source_end_seconds + 0.05
                    and (
                        clip.source_audio_policy == SourceAudioPolicy.PRESERVE_DIALOGUE
                        or segment.id in clip.selected_dialogue_segment_ids
                    )
                ):
                    preserved.add(segment.id)
        return sorted(preserved)

    def adherence(clips: list[TimelineClip], metrics: dict, dialogue_passed: bool) -> dict:
        shot_ids = [clip.shot_id for clip in clips if clip.shot_id]
        first_observation = observations.get(shot_ids[0]) if shot_ids else None
        last_observation = observations.get(shot_ids[-1]) if shot_ids else None
        first_structural = structural_shots.get(shot_ids[0]) if shot_ids else None
        last_structural = structural_shots.get(shot_ids[-1]) if shot_ids else None
        crescendo = bool(
            first_observation and last_observation and first_structural and last_structural
            and (
                last_observation.intensity >= first_observation.intensity + 0.2
                or last_structural.brightness >= first_structural.brightness + 0.15
            )
        )
        observation_text = " ".join(
            " ".join(
                [
                    observations[shot_id].setting,
                    *observations[shot_id].visible_entities,
                    *observations[shot_id].observable_actions,
                    *observations[shot_id].visual_mood,
                    *observations[shot_id].narrative_functions,
                ]
            ).lower()
            for shot_id in set(shot_ids)
            if shot_id in observations
        )
        checks = {
            "duration_target": metrics["duration_error"] <= 0.25,
            "strong_music_alignment": metrics["beat_error"] is not None and metrics["beat_error"] <= 0.1,
            "source_diversity": len(set(shot_ids)) / structural.shot_count >= 0.75,
            "crescendo_progression": crescendo,
            "important_visual_elements": "geometric" in observation_text or "high-contrast" in observation_text or "high contrast" in observation_text,
            "dialogue_preference": dialogue_passed,
        }
        return {
            "score": sum(checks.values()),
            "maximum": len(checks),
            "checks": checks,
            "rubric_note": "Deterministic proxy rubric; mood and cinematic quality still require human review.",
        }

    results = {}
    for name, clips in strategies.items():
        metrics = render_metrics[name]
        dialogue_checks = dialogue_policy_checks(clips, transcript, preference)
        failed_dialogue = [check.name for check in dialogue_checks if not check.passed]
        shot_ids = [clip.shot_id for clip in clips if clip.shot_id]
        counts = Counter(shot_ids)
        warnings = timeline_quality_warnings(clips)
        results[name] = {
            "clips": len(clips),
            "unique_shots_selected": len(counts),
            "available_source_shots": structural.shot_count,
            "source_footage_diversity": round(len(counts) / structural.shot_count, 4),
            "repeated_clip_count": len(shot_ids) - len(counts),
            "maximum_uses_of_one_shot": max(counts.values()) if counts else 0,
            "shot_usage": dict(counts),
            "quality_warnings": [warning.name for warning in warnings],
            "audio_policy_counts": dict(Counter(clip.source_audio_policy.value for clip in clips)),
            "complete_dialogue_segments_preserved": preserved_segments(clips),
            "dialogue_validation_passed": not failed_dialogue,
            "dialogue_validation_failures": failed_dialogue,
            "creative_brief_adherence": adherence(clips, metrics, not failed_dialogue),
            "duration_error_seconds": metrics["duration_error"],
            "cut_to_beat_alignment_error_seconds": metrics["beat_error"],
            "integrated_loudness_lufs": metrics["loudness"],
            "loudness_target_error_lu": metrics["loudness_error"],
            "render_validation_violations": metrics["violations"],
            "combined_validation_violations": metrics["violations"] + len(failed_dialogue),
            "render_status": metrics["render_status"],
            "render_latency_seconds": metrics["render_latency"],
            "output_file": metrics["output_file"],
        }

    results["baseline_a"].update({"revision_attempts": 0, "planner_tokens": 0, "planner_inference_latency_seconds": 0})
    results["baseline_b"].update({"revision_attempts": 0, "planner_tokens": 0, "planner_inference_latency_seconds": 0})
    results["previous_agent"].update({
        "revision_attempts": previous_results["hosted_agent_revision"]["attempts_used"],
        "planner_tokens": previous_results["hosted_agent_first_pass"]["total_tokens"] + previous_results["hosted_agent_revision"]["total_tokens"],
        "planner_inference_latency_seconds": round(previous_results["hosted_agent_first_pass"]["processing_latency_seconds"] + previous_results["hosted_agent_revision"]["processing_latency_seconds"], 4),
    })
    results["updated_agent"].update({
        "revision_attempts": updated.revision_number,
        "planner_tokens": updated_tokens,
        "planner_inference_latency_seconds": updated_latency,
        "final_planner_status": updated.status,
        "hard_validation_failures": [check.name for check in updated.validation.checks if not check.passed],
    })
    payload = {
        "generated_at": "2026-11-29",
        "fixture_reused": True,
        "transcription_reused": True,
        "semantic_analysis_reused": True,
        "new_hosted_planning_workflows": 1,
        "model_configuration": {
            "provider": updated.provider,
            "model": updated.model,
            "matches_previous_hosted_plan": (
                updated.provider == previous.provider and updated.model == previous.model
            ),
        },
        "creative_brief": updated.creative_brief.model_dump(mode="json"),
        "historical_reference_artifacts": {
            "plan": "backend/evaluation/hosted_agent_plan_2026-11-29.json",
            "render": "backend/evaluation/hosted_agent_trailer_2026-11-29.mp4",
            "evidence": "backend/evaluation/hosted_evidence_2026-11-29.json",
            "results": "backend/evaluation/phase3a_results.json",
        },
        "new_evaluation_artifacts": {
            "directory": "backend/evaluation/hosted_audio_policy_2026-11-29",
            "first_pass_plan": "updated_agent_first_pass.json",
            "final_plan": "updated_agent_final.json",
            "render_metrics": "render_metrics.json",
        },
        "output_settings": {
            "aspect_ratio": "16:9",
            "video_dimensions": "1280x720",
            "audio_codec": "aac",
            "audio_sample_rate_hz": 48000,
            "soundtrack_volume": 0.4,
            "ducked_soundtrack_volume": 0.1,
            "normalization": "measured two-pass loudnorm",
            "target_loudness_lufs": -16,
        },
        "dialogue_preference": DialoguePreference.PRESERVE_IMPORTANT_DIALOGUE.value,
        "api_cost_usd": None,
        "api_cost_note": "The provider response exposed token usage but no billable currency amount; no cost was estimated.",
        "strategies": results,
        "limitations": [
            "Creative-brief adherence is a documented deterministic proxy rubric, not a subjective quality judgment.",
            "The updated agent exhausted two revisions and still muted all source dialogue, so its EDL remains invalid under preserve-important-dialogue.",
            "Rendered outputs were still produced with identical media settings for visual and audio comparison; dialogue-policy failures are reported separately.",
        ],
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
