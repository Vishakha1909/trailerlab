from .schemas import (
    AgentPlanResult, AgentTimelineClip, MultiTrackTimeline, RenderResult, SubtitleMode, TimelineClip,
)


def saved_change_clips(render: RenderResult, plan: AgentPlanResult | None) -> list[AgentTimelineClip]:
    by_trim = {
        (clip.source_asset_id, clip.source_start_seconds, clip.source_end_seconds): clip
        for clip in (plan.clips if plan else [])
    }
    clips = []
    for clip in sorted(render.timeline, key=lambda item: item.order):
        source = by_trim.get((clip.source_asset_id, clip.source_start_seconds, clip.source_end_seconds))
        clips.append(AgentTimelineClip(
            **TimelineClip.model_validate(clip.model_dump()).model_dump(),
            narrative_purpose=source.narrative_purpose if source else "Existing saved clip",
            selection_evidence=source.selection_evidence if source else [clip.shot_id or "saved_timeline"],
        ))
    return clips


def apply_requested_change(
    previous: AgentPlanResult, revised: AgentPlanResult, clip_index: int | None,
) -> tuple[list[AgentTimelineClip], MultiTrackTimeline | None]:
    old = previous.multi_track_timeline
    new = revised.multi_track_timeline
    if clip_index is not None:
        if len(revised.clips) != len(previous.clips):
            raise ValueError("The plan must return the same number of clips for a single-shot replacement.")
        original, replacement = previous.clips[clip_index], revised.clips[clip_index]
        if abs(original.duration_seconds - replacement.duration_seconds) > 0.001:
            raise ValueError("The replacement shot must match the original clip duration.")
        if (original.source_start_seconds, original.source_end_seconds) == (
            replacement.source_start_seconds, replacement.source_end_seconds,
        ):
            raise ValueError("The plan did not replace the selected shot.")
        clips = list(previous.clips)
        clips[clip_index] = original.model_copy(update={
            "shot_id": replacement.shot_id,
            "source_start_seconds": replacement.source_start_seconds,
            "source_end_seconds": replacement.source_start_seconds + original.duration_seconds,
            "narrative_purpose": replacement.narrative_purpose,
            "selection_evidence": replacement.selection_evidence,
        })
        return clips, old.model_copy(update={"video_track": clips}) if old else None

    if old is not None and new is not None:
        # Retain styling fields that the planning tool does not expose.
        previous_titles = {item.id: item for item in old.title_cards}
        previous_overlays = {item.id: item for item in old.text_overlays}
        titles = [
            item.model_copy(update=previous_titles[item.id].model_dump(
                include={"font_family", "font_size", "text_color", "background_color"},
            )) if item.id in previous_titles else item
            for item in new.title_cards
        ]
        overlays = [
            item.model_copy(update=previous_overlays[item.id].model_dump(
                include={"font_family", "font_size", "text_color"},
            )) if item.id in previous_overlays else item
            for item in new.text_overlays
        ]
        subtitles = new.subtitle_track
        if old.subtitle_track is not None and subtitles is not None:
            subtitles = old.subtitle_track.model_copy(update={"mode": subtitles.mode, "cues": []})
        new = new.model_copy(update={
            "title_cards": titles, "text_overlays": overlays,
            "subtitle_track": subtitles, "extension_tracks": old.extension_tracks,
        })
    if _edit_content(previous.clips, old) == _edit_content(revised.clips, new):
        raise ValueError("The planner returned the same edit. Try a more specific change request.")
    return revised.clips, new


def _edit_content(clips: list[AgentTimelineClip], timeline: MultiTrackTimeline | None) -> tuple:
    clip_content = [
        clip.model_dump(include={
            "source_asset_id", "source_start_seconds", "source_end_seconds", "order",
            "source_audio_policy", "selected_dialogue_segment_ids", "transition_to_next",
        })
        for clip in clips
    ]
    tracks = timeline.model_dump(exclude={
        "schema_version": True, "video_track": True, "subtitle_track": {"cues"},
        "title_cards": {"__all__": {"user_supplied", "evidence_refs", "id"}},
        "text_overlays": {"__all__": {"user_supplied", "evidence_refs", "id"}},
    }) if timeline else {}
    if timeline and (timeline.subtitle_track is None or timeline.subtitle_track.mode == SubtitleMode.NONE):
        tracks.pop("subtitle_track")
    return clip_content, {name: value for name, value in tracks.items() if value}
