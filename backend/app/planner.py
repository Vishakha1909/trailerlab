import json
import time
from dataclasses import replace
from uuid import uuid4

from .agent_tools import (
    AgentEvidenceContext,
    SubmitPlanArgs,
    execute_evidence_tool,
    parse_tool_arguments,
    planner_tool_definitions,
)
from .database import utcnow
from .music_sync import align_music_only_cuts
from .providers import InvalidProviderOutput, PlanningProvider, ProviderError, merge_usage
from .schemas import (
    AgentPlanRequest,
    AgentPlanResult,
    AgentTimelineClip,
    AgentToolCall,
    DialogueTrackClip,
    DialoguePreference,
    ModelUsage,
    MusicSyncPreference,
    MultiTrackTimeline,
    PlanSource,
    SoundtrackTrack,
    SubtitleTrack,
    TextOverlay,
    TitleCard,
    ValidationCheck,
    ValidationReport,
)
from .text_tracks import build_subtitle_cues
from .validation import (
    dialogue_policy_checks, music_cue_checks, source_accent_checks, unique_shot_check,
    validate_multitrack_timeline, validate_timeline, visual_similarity_warning,
)


PLANNER_INSTRUCTIONS = """You are TrailerLab's bounded trailer-planning component.
You must ground every edit in retrieved timestamped evidence. Do not infer identities, plot events,
relationships, or spoilers not supported by tool output. First call get_creative_brief. Then call
get_shot_observations. Always inspect search_transcript, including when it may contain no speech.
For non-English footage, reason from translated_text when available while preserving original-language
dialogue and timestamps in the edit.
Inspect get_music_features when a soundtrack is available. Select only timestamps inside returned
shots, respect excluded ranges, and make the total duration match the brief. Every clip must choose
an explicit source_audio_policy. Preserve only complete dialogue segments; visual cuts may occur inside
spoken intervals when that clip explicitly mutes source audio. Prefer the independent dialogue track
for complete spoken segments, and use evidence-grounded synchronous, J-cut, L-cut, or overlay timing.
Choose restrained visual transitions and soundtrack fades. Obey the creative brief's dialogue preference
and never silently discard requested dialogue. Title cards and overlays are optional; every generated text
item must cite retrieved shot IDs, transcript segment IDs, or creative_brief and must not invent dialogue,
names, dates, plot events, or claims unsupported by those references.

When music synchronization is requested, prefer a few cue-driven edits. Let longer shots breathe over a build,
consider an intentional hold or contrast at a break, and time a key visual change to a measured impact.
Beat timestamps are secondary suggestions. Do not cut on every beat. For a clip starting on a selected cue,
set music_cue_id to its retrieved ID and explain the visual purpose. Cue timestamps are relative to the score;
account for its start on the trailer timeline. Leave this field empty on clips that are not anchored to a cue.
Use the wide shot search as a whole-film overview, then narrow by time for promising passages. A smaller
returned shot list is a sample, not the full candidate set. Use late footage only when it serves the brief.
Only when allow_source_accents is true, the source has audio, and dialogue preference is not music-only,
you may place up to four short, low-gain excerpts of the original audio mix from speech-free source ranges.
Use source_accents for a deliberate moment of atmosphere or action, and cite its shot ID. The mix is not
an isolated effects stem. Leave it empty when the transcript or soundtrack evidence is unclear.
Finish by calling submit_edit_plan with an explanation and evidence references for every clip. If the
tool rejects the plan with deterministic validation failures, correct those failures and resubmit within
the remaining step bound. Never submit an accepted plan twice. Do not return a prose-only plan."""

REVISION_INSTRUCTIONS = """You are TrailerLab's bounded trailer-plan revision component.
You must first call get_revision_context and inspect every deterministic validation failure and any
user feedback. Inspect quality warnings as improvement targets, not hard failures. Then retrieve the
creative brief and timestamped evidence again through the provided tools. Correct hard failures and
improve shot diversity when feasible without inventing unsupported footage, identities, dialogue, or events.
Keep or deliberately replace the small number of score-cue anchors that support the creative brief.
Finish by calling submit_edit_plan. If it returns deterministic validation failures, correct them and
resubmit within the remaining step bound. Never submit an accepted plan twice. Do not merely explain a
correction: submit a complete replacement timeline."""

RENDER_CHANGE_INSTRUCTIONS = """The existing rendered timeline is valid. Treat the user feedback
in get_revision_context as the objective. Preserve all clips, trims, transitions, and tracks that
the user did not ask to change. Avoid opportunistic quality edits. If only_edit_clip_number is set,
change only that clip's visual source shot and trim, keep its exact duration and position, and
preserve the original cut order and audio. Submit a complete timeline even for a single-clip edit."""


def _summary(name: str, output: dict[str, object]) -> str:
    if name == "get_creative_brief":
        return "Returned validated creative brief."
    if name == "get_revision_context":
        failures = output.get("failed_checks", [])
        warnings = output.get("quality_warnings", [])
        return (
            f"Returned prior plan, {len(failures) if isinstance(failures, list) else 0} validation failures, "
            f"and {len(warnings) if isinstance(warnings, list) else 0} quality warnings."
        )
    if name == "search_transcript":
        return f"Returned {len(output.get('segments', [])) if isinstance(output.get('segments'), list) else 0} transcript segments."
    if name == "get_shot_observations":
        return f"Returned {len(output.get('observations', [])) if isinstance(output.get('observations'), list) else 0} shot observations."
    if name == "get_music_features":
        cues = output.get("music_cues", [])
        return f"Returned soundtrack features and {len(cues)} score cues." if output.get("available") else "No soundtrack is available."
    if name == "submit_edit_plan":
        if output.get("accepted") is False:
            failures = output.get("failed_checks", [])
            return f"Rejected plan with {len(failures) if isinstance(failures, list) else 0} deterministic failures."
        return f"Accepted {len(output.get('clips', [])) if isinstance(output.get('clips'), list) else 0} planned clips."
    return "Tool completed."


def _validate_agent_submission(
    request: AgentPlanRequest,
    submission: SubmitPlanArgs,
    context: AgentEvidenceContext,
    retrieved_music_cues: set[str],
) -> tuple[list[AgentTimelineClip], MultiTrackTimeline, ValidationReport]:
    shots = {shot.id: shot for shot in context.structural.shots}
    clips: list[AgentTimelineClip] = []
    extra_checks: list[ValidationCheck] = []
    for order, proposed in enumerate(submission.clips):
        shot = shots.get(proposed.shot_id)
        shot_ok = bool(
            shot
            and proposed.source_start_seconds >= shot.start_seconds - 0.01
            and proposed.source_end_seconds <= shot.end_seconds + 0.01
        )
        extra_checks.append(
            ValidationCheck(
                name=f"clip_{order + 1}_shot_provenance",
                passed=shot_ok,
                expected=f"timestamps inside shot {proposed.shot_id}",
                actual=f"{proposed.source_start_seconds:.3f}-{proposed.source_end_seconds:.3f}s",
            )
        )
        excluded = any(
            max(proposed.source_start_seconds, blocked.start_seconds)
            < min(proposed.source_end_seconds, blocked.end_seconds)
            for blocked in request.creative_brief.excluded_ranges
        )
        extra_checks.append(
            ValidationCheck(
                name=f"clip_{order + 1}_excluded_ranges",
                passed=not excluded,
                expected="no overlap with excluded source ranges",
                actual="overlap" if excluded else "clear",
            )
        )
        clips.append(
            AgentTimelineClip(
                source_asset_id=request.asset_id,
                source_start_seconds=proposed.source_start_seconds,
                source_end_seconds=proposed.source_end_seconds,
                order=order,
                shot_id=proposed.shot_id,
                label=f"Agent clip {order + 1}",
                narrative_purpose=proposed.narrative_purpose,
                selection_evidence=proposed.selection_evidence,
                music_cue_id=proposed.music_cue_id,
                source_audio_policy=proposed.source_audio_policy,
                selected_dialogue_segment_ids=proposed.selected_dialogue_segment_ids,
                transition_to_next=proposed.transition_to_next,
            )
        )
    dialogue_track = [
        DialogueTrackClip(
            id=item.id,
            source_asset_id=request.asset_id,
            transcript_segment_id=item.transcript_segment_id,
            source_start_seconds=item.source_start_seconds,
            source_end_seconds=item.source_end_seconds,
            timeline_start_seconds=item.timeline_start_seconds,
            linked_visual_clip_order=item.linked_visual_clip_order,
            edit_kind=item.edit_kind,
            fade_in_seconds=item.fade_in_seconds,
            fade_out_seconds=item.fade_out_seconds,
            gain=item.gain,
        )
        for item in submission.dialogue_track
    ]
    proposed_soundtrack = submission.soundtrack_track
    soundtrack_track = (
        SoundtrackTrack(
            soundtrack_id=request.soundtrack_id,
            timeline_start_seconds=proposed_soundtrack.timeline_start_seconds,
            timeline_end_seconds=proposed_soundtrack.timeline_end_seconds,
            volume=proposed_soundtrack.volume,
            ducked_volume=proposed_soundtrack.ducked_volume,
            fade_in_seconds=proposed_soundtrack.fade_in_seconds,
            fade_out_seconds=proposed_soundtrack.fade_out_seconds,
            loop=proposed_soundtrack.loop,
        )
        if proposed_soundtrack is not None and request.soundtrack_id is not None
        else SoundtrackTrack(soundtrack_id=request.soundtrack_id)
        if request.soundtrack_id is not None
        else None
    )
    if proposed_soundtrack is None and context.requested_render_change and context.previous_plan is not None:
        prior_timeline = context.previous_plan.multi_track_timeline
        soundtrack_track = prior_timeline.soundtrack_track if prior_timeline else None
    if (
        context.music is not None and not context.music.is_silent and soundtrack_track is not None
        and request.creative_brief.music_sync_preference == MusicSyncPreference.STRONG
        and request.creative_brief.dialogue_preference == DialoguePreference.MUSIC_ONLY
        and not submission.dialogue_track and not submission.source_accents
        and not context.requested_render_change
    ):
        clips = align_music_only_cuts(
            clips, shots, request.creative_brief, context.music, soundtrack_track, retrieved_music_cues,
        )
    title_cards = [
        TitleCard(
            id=item.id,
            text=item.text,
            start_seconds=item.start_seconds,
            end_seconds=item.end_seconds,
            placement=item.placement,
            position=item.position,
            fade_in_seconds=item.fade_in_seconds,
            fade_out_seconds=item.fade_out_seconds,
            evidence_refs=item.evidence_refs,
            user_supplied=False,
        )
        for item in submission.title_cards
    ]
    text_overlays = [
        TextOverlay(
            id=item.id,
            text=item.text,
            start_seconds=item.start_seconds,
            end_seconds=item.end_seconds,
            position=item.position,
            fade_in_seconds=item.fade_in_seconds,
            fade_out_seconds=item.fade_out_seconds,
            evidence_refs=item.evidence_refs,
            user_supplied=False,
        )
        for item in submission.text_overlays
    ]
    timeline = MultiTrackTimeline(
        video_track=clips,
        dialogue_track=dialogue_track,
        source_accents=submission.source_accents,
        soundtrack_track=soundtrack_track,
        subtitle_track=SubtitleTrack(mode=request.creative_brief.subtitle_mode),
        title_cards=title_cards,
        text_overlays=text_overlays,
    )
    if timeline.subtitle_track is not None:
        timeline.subtitle_track.cues = build_subtitle_cues(timeline, context.transcript)
    uses_multitrack_features = bool(
        submission.dialogue_track
        or submission.source_accents
        or submission.soundtrack_track
        or submission.title_cards
        or submission.text_overlays
        or request.creative_brief.subtitle_mode.value != "none"
        or any(clip.transition_to_next.duration_seconds > 0 for clip in clips)
    )
    if request.creative_brief.use_each_shot_once:
        extra_checks.append(unique_shot_check(clips))
    extra_checks.extend(source_accent_checks(
        timeline, context.structural, context.transcript,
        request.creative_brief.allow_source_accents and context.source_has_audio
        and request.creative_brief.dialogue_preference.value != "music_only",
    ))
    for item in timeline.source_accents:
        extra_checks.append(ValidationCheck(
            name=f"source_accent_{item.id}_excluded_ranges",
            passed=all(item.source_end_seconds <= blocked.start_seconds or item.source_start_seconds >= blocked.end_seconds
                       for blocked in request.creative_brief.excluded_ranges),
            expected="source audio outside excluded ranges",
            actual=f"{item.source_start_seconds:.3f}-{item.source_end_seconds:.3f}s",
        ))
    extra_checks.extend(music_cue_checks(
        clips, context.music, soundtrack_track,
        allowed_cue_ids=retrieved_music_cues if request.creative_brief.music_sync_preference.value != "none" else set(),
    ))
    if uses_multitrack_features:
        base_report, _ = validate_multitrack_timeline(
            timeline,
            source_duration=max(shot.end_seconds for shot in context.structural.shots),
            transcript=context.transcript,
            target_duration=request.creative_brief.duration_seconds,
            dialogue_preference=request.creative_brief.dialogue_preference,
        )
    else:
        base_report, _ = validate_timeline(
            clips,
            source_duration=max(shot.end_seconds for shot in context.structural.shots),
            target_duration=request.creative_brief.duration_seconds,
        )
    duration_checks: list[ValidationCheck] = []
    for index, clip in enumerate(clips):
        duration = clip.duration_seconds
        passed = (
            request.creative_brief.min_clip_duration_seconds
            <= duration
            <= request.creative_brief.max_clip_duration_seconds
        )
        duration_checks.append(
            ValidationCheck(
                name=f"agent_clip_{index + 1}_duration_constraint",
                passed=passed,
                expected=(
                    f"{request.creative_brief.min_clip_duration_seconds:.3f}-"
                    f"{request.creative_brief.max_clip_duration_seconds:.3f}s"
                ),
                actual=f"{duration:.3f}s",
            )
        )
    dialogue_checks = [] if uses_multitrack_features else dialogue_policy_checks(
        clips,
        context.transcript,
        request.creative_brief.dialogue_preference,
    )
    if proposed_soundtrack is not None and request.soundtrack_id is None:
        extra_checks.append(
            ValidationCheck(
                name="soundtrack_evidence",
                passed=False,
                expected="soundtrack settings only when a soundtrack is available",
                actual="settings supplied without a soundtrack asset",
            )
        )
    valid_text_evidence = {"creative_brief", *shots.keys()}
    if context.transcript is not None:
        valid_text_evidence.update(segment.id for segment in context.transcript.segments)
    for kind, items in (("title", title_cards), ("overlay", text_overlays)):
        for index, item in enumerate(items):
            refs_ok = bool(item.evidence_refs) and all(
                ref in valid_text_evidence for ref in item.evidence_refs
            )
            extra_checks.append(
                ValidationCheck(
                    name=f"agent_{kind}_{index + 1}_evidence",
                    passed=refs_ok,
                    expected="only retrieved shot/transcript IDs or creative_brief",
                    actual=str(item.evidence_refs),
                )
            )
    checks = base_report.checks + duration_checks + extra_checks + dialogue_checks
    return clips, timeline, ValidationReport(
        passed=all(check.passed for check in checks),
        checks=checks,
        warnings=base_report.warnings + visual_similarity_warning(clips, context.structural),
    )


def run_agent_planner(
    request: AgentPlanRequest,
    context: AgentEvidenceContext,
    provider: PlanningProvider,
    max_steps: int = 8,
    previous_plan: AgentPlanResult | None = None,
    revision_feedback: str = "",
) -> AgentPlanResult:
    started = time.perf_counter()
    is_revision = previous_plan is not None
    if is_revision:
        context = replace(
            context,
            previous_plan=previous_plan,
            revision_feedback=revision_feedback,
        )
    tools = planner_tool_definitions(revision=is_revision)
    instructions = REVISION_INSTRUCTIONS if is_revision else PLANNER_INSTRUCTIONS
    instructions += (
        " Use duration_seconds=0 for hard cuts and a positive duration for fades and dissolves."
        " If submit_edit_plan rejects malformed arguments, fix them and resubmit the complete plan."
    )
    if context.requested_render_change:
        instructions = f"{instructions}\n\n{RENDER_CHANGE_INSTRUCTIONS}"
    trace: list[AgentToolCall] = []
    observed_tools: set[str] = set()
    retrieved_music_cues: set[str] = set()
    usage = ModelUsage()
    previous_response_id: str | None = None
    pending_outputs: list[dict[str, object]] | None = None
    submission: SubmitPlanArgs | None = None
    last_rejected_submission: SubmitPlanArgs | None = None
    last_rejected_clips: list[AgentTimelineClip] | None = None
    last_rejected_timeline: MultiTrackTimeline | None = None
    last_rejected_validation: ValidationReport | None = None
    last_argument_error: str | None = None

    for step in range(max_steps):
        turn = provider.planner_turn(
            instructions=instructions,
            tools=tools,
            initial_input=(
                f"{'Revise the saved plan ' + previous_plan.id if previous_plan else 'Plan a trailer'} "
                f"for asset {request.asset_id}. A soundtrack is "
                f"{'available' if request.soundtrack_id else 'not available'}. Retrieve all evidence through tools."
                if step == 0
                else None
            ),
            previous_response_id=previous_response_id,
            tool_outputs=pending_outputs,
        )
        usage = merge_usage(usage, turn.usage)
        previous_response_id = turn.response_id
        if not turn.function_calls:
            raise InvalidProviderOutput(
                "Planner returned no tool calls before submitting an edit plan. Prose-only plans are not accepted."
            )
        pending_outputs = []
        for call in turn.function_calls:
            tool_started = time.perf_counter()
            try:
                arguments = parse_tool_arguments(call.name, call.arguments)
            except InvalidProviderOutput as exc:
                if call.name != "submit_edit_plan":
                    raise
                arguments = None
                last_argument_error = str(exc)
                output = {
                    "accepted": False,
                    "error": f"Correct the tool arguments and resubmit the complete plan. {exc}",
                }
                status = "rejected"
            else:
                output = execute_evidence_tool(call.name, arguments, context)
                status = "complete"

            if arguments is not None and call.name == "submit_edit_plan":
                required = {"get_creative_brief", "get_shot_observations", "search_transcript"}
                if is_revision:
                    required.add("get_revision_context")
                if context.music is not None:
                    required.add("get_music_features")
                missing = sorted(required - observed_tools)
                if missing:
                    status = "rejected"
                    output = {"accepted": False, "error": f"Required evidence tools not yet called: {missing}"}
                else:
                    assert isinstance(arguments, SubmitPlanArgs)
                    proposed_clips, proposed_timeline, proposed_validation = _validate_agent_submission(
                        request, arguments, context, retrieved_music_cues
                    )
                    if proposed_validation.passed:
                        submission = arguments
                        output = {"accepted": True, **output}
                    else:
                        status = "rejected"
                        last_rejected_submission = arguments
                        last_rejected_clips = proposed_clips
                        last_rejected_timeline = proposed_timeline
                        last_rejected_validation = proposed_validation
                        output = {
                            "accepted": False,
                            "error": "Deterministic validation failed. Correct every failed check and resubmit.",
                            "failed_checks": [
                                check.model_dump(mode="json")
                                for check in proposed_validation.checks
                                if not check.passed
                            ],
                            "quality_warnings": [
                                warning.model_dump(mode="json")
                                for warning in proposed_validation.warnings
                            ],
                        }
            elif arguments is not None:
                observed_tools.add(call.name)
                if call.name == "get_music_features":
                    retrieved_music_cues.update(cue["id"] for cue in output.get("music_cues", []))
            trace.append(
                AgentToolCall(
                    sequence=len(trace) + 1,
                    call_id=call.call_id,
                    tool_name=call.name,
                    arguments=arguments.model_dump(mode="json") if arguments is not None else {},
                    status=status,
                    output_summary=(
                        "Rejected invalid plan arguments."
                        if arguments is None else _summary(call.name, output)
                    ),
                    latency_seconds=round(time.perf_counter() - tool_started, 4),
                )
            )
            pending_outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": json.dumps(output, separators=(",", ":")),
                }
            )
        if submission is not None:
            clips, multi_track_timeline, validation = _validate_agent_submission(
                request, submission, context, retrieved_music_cues
            )
            return AgentPlanResult(
                id=uuid4().hex,
                asset_id=request.asset_id,
                source=PlanSource.AGENT,
                provider=provider.provider_name,
                model=provider.model,
                status="valid" if validation.passed else "invalid",
                creative_brief=request.creative_brief,
                overall_strategy=submission.overall_strategy,
                soundtrack_id=request.soundtrack_id,
                clips=clips,
                multi_track_timeline=multi_track_timeline,
                validation=validation,
                tool_trace=trace,
                usage=usage,
                processing_latency_seconds=round(time.perf_counter() - started, 4),
                parent_plan_id=previous_plan.id if previous_plan else None,
                revision_number=(previous_plan.revision_number + 1) if previous_plan else 0,
                revision_feedback=revision_feedback if previous_plan else "",
                created_at=utcnow(),
            )
    if (
        last_rejected_submission is not None
        and last_rejected_clips is not None
        and last_rejected_timeline is not None
        and last_rejected_validation is not None
    ):
        return AgentPlanResult(
            id=uuid4().hex,
            asset_id=request.asset_id,
            source=PlanSource.AGENT,
            provider=provider.provider_name,
            model=provider.model,
            status="invalid",
            creative_brief=request.creative_brief,
            overall_strategy=last_rejected_submission.overall_strategy,
            soundtrack_id=request.soundtrack_id,
            clips=last_rejected_clips,
            multi_track_timeline=last_rejected_timeline,
            validation=last_rejected_validation,
            tool_trace=trace,
            usage=usage,
            processing_latency_seconds=round(time.perf_counter() - started, 4),
            parent_plan_id=previous_plan.id if previous_plan else None,
            revision_number=(previous_plan.revision_number + 1) if previous_plan else 0,
            revision_feedback=revision_feedback if previous_plan else "",
            created_at=utcnow(),
        )
    if last_argument_error is not None:
        raise InvalidProviderOutput(f"Planner did not correct the edit plan within {max_steps} steps. {last_argument_error}")
    raise ProviderError(f"Planner did not submit an edit plan within the {max_steps}-step bound.")


def run_agent_revision_loop(
    request: AgentPlanRequest,
    context: AgentEvidenceContext,
    provider: PlanningProvider,
    previous_plan: AgentPlanResult,
    *,
    user_feedback: str = "",
    max_attempts: int = 2,
    max_steps: int = 8,
) -> list[AgentPlanResult]:
    """Run a finite validation-directed revision loop and return every attempted plan."""
    attempts: list[AgentPlanResult] = []
    current = previous_plan
    for _ in range(max_attempts):
        revised = run_agent_planner(
            request,
            context,
            provider,
            max_steps=max_steps,
            previous_plan=current,
            revision_feedback=user_feedback,
        )
        attempts.append(revised)
        if revised.validation.passed:
            break
        current = revised
    return attempts

