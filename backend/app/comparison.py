import csv
import io
import json

from .database import utcnow
from .schemas import ComparisonRequest, ComparisonResult, ComparisonRow, TrailerVersion


def compare_versions(versions: list[TrailerVersion], request: ComparisonRequest) -> ComparisonResult:
    by_id = {version.id: version for version in versions}
    rows: list[ComparisonRow] = []
    for version_id in request.version_ids:
        version = by_id.get(version_id)
        if version is None:
            raise ValueError(f"Unknown version '{version_id}'.")
        evidence = version.evidence
        metrics = version.render.metrics if version.render else None
        tokens = None
        if version.plan is not None:
            tokens = version.plan.usage.total_tokens
        if version.critiques:
            tokens = (tokens or 0) + sum(item.usage.total_tokens for item in version.critiques)
        rows.append(
            ComparisonRow(
                version_id=version.id, name=version.name,
                kind=(
                    "official_reference" if version.is_reference
                    else "agent_revised" if version.revision_number
                    else version.render.render_settings.strategy.value
                    if version.render and version.render.render_settings and version.render.render_settings.strategy
                    else "agent" if version.plan else version.preset.value
                ),
                duration_seconds=(evidence.duration_seconds if evidence else None),
                shot_count=(evidence.shot_count if evidence else None),
                unique_source_shots=(evidence.unique_source_shots if evidence and not version.is_reference else None),
                repeated_source_clips=(evidence.repeated_source_clips if evidence and not version.is_reference else None),
                source_diversity_ratio=(evidence.source_diversity_ratio if evidence and not version.is_reference else None),
                beat_alignment_error_seconds=(evidence.beat_alignment_error_seconds if evidence and not version.is_reference else None),
                dialogue_segments_retained=(evidence.dialogue_segments_retained if evidence and not version.is_reference else None),
                integrated_loudness_lufs=(evidence.integrated_loudness_lufs if evidence else None),
                constraint_violations=(metrics.timeline_constraint_violations if metrics and not version.is_reference else None),
                rendering_latency_seconds=(metrics.processing_latency_seconds if metrics and not version.is_reference else None),
                model_tokens=tokens,
                model_decision=(version.critiques[-1].decision if version.critiques else None),
                human_ratings=request.manual_ratings.get(version.id),
            )
        )
    return ComparisonResult(rows=rows, generated_at=utcnow())


def comparison_json(result: ComparisonResult) -> str:
    return json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2)


def comparison_csv(result: ComparisonResult) -> str:
    stream = io.StringIO(newline="")
    fields = list(ComparisonRow.model_fields)
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in result.rows:
        payload = row.model_dump(mode="json")
        payload["human_ratings"] = (
            json.dumps(payload["human_ratings"], ensure_ascii=False) if payload["human_ratings"] else ""
        )
        writer.writerow(payload)
    return stream.getvalue()
