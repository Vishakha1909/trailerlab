import json
import base64
import time
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .database import utcnow
from .providers import InvalidProviderOutput, PlanningProvider, merge_usage
from .schemas import (
    AgentToolCall, CreativeBrief, CritiqueDecision, CritiqueObservation,
    ModelUsage, PictureLock, RenderCritique, RenderEvidence,
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EmptyArgs(StrictModel):
    pass


class SubmitCritiqueArgs(StrictModel):
    decision: CritiqueDecision
    summary: str = Field(min_length=3, max_length=1600)
    observations: list[CritiqueObservation] = Field(min_length=1, max_length=30)
    category_scores: dict[str, float] = Field(default_factory=dict)


TOOL_MODELS = {
    "inspect_render_measurements": EmptyArgs,
    "inspect_visual_samples": EmptyArgs,
    "inspect_source_mappings": EmptyArgs,
    "inspect_creative_brief": EmptyArgs,
    "submit_render_critique": SubmitCritiqueArgs,
}


def _tool_definitions() -> list[dict[str, object]]:
    descriptions = {
        "inspect_render_measurements": "Retrieve deterministic duration, format, audio, shot, pacing, subtitle, black/frozen-frame, and beat measurements.",
        "inspect_visual_samples": "Retrieve sampled-frame and contact-sheet references. Do not claim visual facts beyond these references.",
        "inspect_source_mappings": "Retrieve source-to-output mappings and diversity measurements.",
        "inspect_creative_brief": "Retrieve the original creative brief for adherence and spoiler review.",
        "submit_render_critique": "Submit the structured accept-or-revise critique with evidence references and actionable revisions.",
    }
    return [
        {
            "type": "function", "name": name, "description": descriptions[name], "strict": False,
            "parameters": model.model_json_schema(),
        }
        for name, model in TOOL_MODELS.items()
    ]


CRITIC_INSTRUCTIONS = """You are TrailerLab's bounded post-render critic. Evaluate the actual rendered
trailer, not merely its plan. Use the evidence tools before deciding. Distinguish deterministic measurements
from subjective judgments. Review opening hook, coherence, brief adherence, pacing/tension, variety,
dialogue, music sync, titles/subtitles, spoilers, and technical weaknesses. Every observation must cite only
returned evidence IDs. If a picture lock is present, treat the current closing requirement as overriding
earlier title instructions and distinguish audio suggestions from locked picture changes.
Scores are subjective aids, never proof of improvement. Finish with exactly one
submit_render_critique call. Revise only for actionable major weaknesses; otherwise accept."""


def _execute(
    name: str, evidence: RenderEvidence, brief: CreativeBrief | None, picture_lock: PictureLock | None,
) -> dict[str, object]:
    if name == "inspect_render_measurements":
        return {
            "evidence_ids": [
                "metric:duration", "metric:resolution", "metric:audio", "metric:shots",
                "metric:diversity", "metric:black_frozen", "metric:loudness",
                "metric:dialogue_subtitles", "metric:beat_alignment",
            ],
            "measurements": evidence.model_dump(
                mode="json", exclude={"sampled_frames", "output_shots", "source_mappings"}
            ),
            "output_shots": [
                {"evidence_ref": f"shot:{index}", **item.model_dump(mode="json")}
                for index, item in enumerate(evidence.output_shots)
            ],
        }
    if name == "inspect_visual_samples":
        return {
            "contact_sheet_url": evidence.contact_sheet_url,
            "frames": [
                {"evidence_ref": f"frame:{index}", **item.model_dump(mode="json")}
                for index, item in enumerate(evidence.sampled_frames)
            ],
        }
    if name == "inspect_source_mappings":
        return {
            "unique_source_shots": evidence.unique_source_shots,
            "repeated_source_clips": evidence.repeated_source_clips,
            "source_diversity_ratio": evidence.source_diversity_ratio,
            "mappings": [
                {"evidence_ref": f"mapping:{index}", **item}
                for index, item in enumerate(evidence.source_mappings)
            ],
        }
    if name == "inspect_creative_brief":
        return {
            "evidence_ref": "brief",
            "creative_brief": brief.model_dump(mode="json") if brief else None,
            "picture_lock": picture_lock.model_dump(mode="json") if picture_lock else None,
        }
    raise InvalidProviderOutput(f"Unknown critic tool '{name}'.")


def _valid_refs(evidence: RenderEvidence) -> set[str]:
    refs = {"brief"}
    refs.update({
        "metric:duration", "metric:resolution", "metric:audio", "metric:shots",
        "metric:diversity", "metric:black_frozen", "metric:loudness",
        "metric:dialogue_subtitles", "metric:beat_alignment",
    })
    refs.update(f"frame:{index}" for index in range(len(evidence.sampled_frames)))
    refs.update(f"shot:{index}" for index in range(len(evidence.output_shots)))
    refs.update(f"mapping:{index}" for index in range(len(evidence.source_mappings)))
    return refs


def run_render_critic(
    evidence: RenderEvidence,
    brief: CreativeBrief | None,
    provider: PlanningProvider,
    *,
    max_steps: int = 6,
    contact_sheet: Path | None = None,
    picture_lock: PictureLock | None = None,
) -> RenderCritique:
    started = time.perf_counter()
    response_id = None
    tool_outputs = None
    usage = ModelUsage()
    trace: list[AgentToolCall] = []
    inspected: set[str] = set()
    for _ in range(max_steps):
        turn = provider.planner_turn(
            instructions=CRITIC_INSTRUCTIONS, tools=_tool_definitions(),
            initial_input=f"Critique rendered trailer {evidence.render_id} through tools.",
            previous_response_id=response_id, tool_outputs=tool_outputs,
        )
        response_id = turn.response_id
        usage = merge_usage(usage, turn.usage)
        tool_outputs = []
        previously_inspected = inspected.copy()
        for call in turn.function_calls:
            model = TOOL_MODELS.get(call.name)
            if model is None:
                raise InvalidProviderOutput(f"Critic requested unknown tool '{call.name}'.")
            try:
                arguments = model.model_validate(json.loads(call.arguments))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise InvalidProviderOutput(f"Invalid critic tool arguments: {exc}") from exc
            if call.name == "submit_render_critique":
                assert isinstance(arguments, SubmitCritiqueArgs)
                if not {"inspect_render_measurements", "inspect_visual_samples", "inspect_source_mappings", "inspect_creative_brief"}.issubset(previously_inspected):
                    raise InvalidProviderOutput("Critic submitted before inspecting required rendered evidence.")
                allowed = _valid_refs(evidence)
                unknown = sorted({ref for item in arguments.observations for ref in item.evidence_refs} - allowed)
                if unknown:
                    raise InvalidProviderOutput(f"Critique cited unknown evidence: {unknown}")
                if any(not 0 <= score <= 10 for score in arguments.category_scores.values()):
                    raise InvalidProviderOutput("Critique category scores must be between 0 and 10.")
                return RenderCritique(
                    id=uuid4().hex, render_id=evidence.render_id,
                    provider=provider.provider_name, model=provider.model,
                    decision=arguments.decision, summary=arguments.summary,
                    observations=arguments.observations, category_scores=arguments.category_scores,
                    usage=usage, latency_seconds=round(time.perf_counter() - started, 4),
                    tool_trace=trace, created_at=utcnow(),
                )
            output = _execute(call.name, evidence, brief, picture_lock)
            inspected.add(call.name)
            trace.append(
                AgentToolCall(
                    sequence=len(trace) + 1, call_id=call.call_id, tool_name=call.name,
                    arguments=arguments.model_dump(mode="json"), status="complete",
                    output_summary=f"Returned {call.name.replace('_', ' ')}.",
                    latency_seconds=0,
                )
            )
            tool_outputs.append({"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(output)})
            if call.name == "inspect_visual_samples" and contact_sheet is not None:
                encoded = base64.b64encode(contact_sheet.read_bytes()).decode("ascii")
                tool_outputs.append({
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Rendered contact sheet, in frame ID order, read left to right."},
                        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}", "detail": "high"},
                    ],
                })
        if not turn.function_calls:
            raise InvalidProviderOutput("Critic returned prose instead of a structured tool decision.")
    raise InvalidProviderOutput("Critic exceeded the bounded step limit without a decision.")
