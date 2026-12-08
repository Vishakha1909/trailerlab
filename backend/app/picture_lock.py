from .schemas import (
    DialogueEditKind,
    MultiTrackTimeline,
    RenderResult,
    RequiredClosingClip,
    SoundtrackTrack,
    SourceAudioPolicy,
    TimelineClip,
    TimelineRenderRequest,
    VisualTransition,
    VisualTransitionKind,
)
from .validation import transition_aware_duration, visual_timeline_ranges


def replace_closing_picture(
    timeline: MultiTrackTimeline, closing: RequiredClosingClip,
) -> MultiTrackTimeline:
    clips = sorted(timeline.video_track, key=lambda clip: clip.order)
    duration = transition_aware_duration(clips)
    splice = round(duration - (closing.source_end_seconds - closing.source_start_seconds), 6)
    if splice <= 0:
        raise ValueError("The closing clip must leave some of the locked picture intact.")

    visual_timeline_ranges_by_order = visual_timeline_ranges(clips)
    prefix: list[TimelineClip] = []
    for clip in clips:
        start, end = visual_timeline_ranges_by_order[clip.order]
        if start >= splice:
            break
        transition = clip.transition_to_next
        fading_out = transition.kind in {
            VisualTransitionKind.CROSS_DISSOLVE, VisualTransitionKind.FADE_TO_BLACK,
        }
        if fading_out and end - transition.duration_seconds < splice <= end:
            if splice == end and transition.kind == VisualTransitionKind.FADE_TO_BLACK:
                prefix.append(clip)
                break
            raise ValueError("The closing splice falls inside a visual transition. Adjust the closing clip length.")
        if end > splice:
            clip = clip.model_copy(update={
                "source_end_seconds": round(clip.source_start_seconds + splice - start, 6),
                "transition_to_next": VisualTransition(),
            })
        prefix.append(clip)
        if end >= splice:
            break

    last = prefix[-1]
    if last.transition_to_next.kind != VisualTransitionKind.FADE_TO_BLACK:
        prefix[-1] = last.model_copy(update={"transition_to_next": VisualTransition()})
    if any(item.start_seconds < splice < item.end_seconds for item in [*timeline.title_cards, *timeline.text_overlays]):
        raise ValueError("The closing splice cuts through existing text. Adjust the closing clip length.")
    kept_orders = {clip.order for clip in prefix}
    dialogue = [
        item.model_copy(update={"linked_visual_clip_order": None, "edit_kind": DialogueEditKind.OVERLAY})
        if item.linked_visual_clip_order is not None
        and (item.linked_visual_clip_order not in kept_orders or item.timeline_end_seconds > splice)
        else item
        for item in timeline.dialogue_track
    ]
    return timeline.model_copy(update={
        "video_track": [*prefix, TimelineClip(
            **closing.model_dump(), order=last.order + 1, label="Required closing footage",
            source_audio_policy=SourceAudioPolicy.MUTE_SOURCE_AUDIO,
        )],
        "dialogue_track": dialogue,
        "title_cards": [item for item in timeline.title_cards if item.end_seconds <= splice],
        "text_overlays": [item for item in timeline.text_overlays if item.end_seconds <= splice],
    })


def apply_picture_lock(request: TimelineRenderRequest, anchor: RenderResult) -> TimelineRenderRequest:
    lock = request.picture_lock
    settings = anchor.render_settings
    if lock is None or settings is None or not anchor.validation.passed or not anchor.output_url:
        raise ValueError("Lock the picture from a verified, editable render.")
    if anchor.asset_id != request.asset_id:
        raise ValueError("The picture lock belongs to a different source video.")

    timeline = anchor.multi_track_timeline
    if lock.closing_clip:
        if timeline is None:
            raise ValueError("Replacing a locked ending requires a multi-track render.")
        timeline = replace_closing_picture(timeline, lock.closing_clip)
    clips = timeline.video_track if timeline else anchor.timeline
    if request.soundtrack_id != settings.soundtrack_id:
        clips = [clip.model_copy(update={"music_cue_id": None}) for clip in clips]
    if timeline is not None:
        track = None
        if request.soundtrack_id:
            requested_track = request.multi_track_timeline.soundtrack_track if request.multi_track_timeline else None
            previous = requested_track or timeline.soundtrack_track
            base = previous.model_dump() if previous else {}
            track = SoundtrackTrack(**{
                **base,
                "soundtrack_id": request.soundtrack_id,
                "volume": request.soundtrack_volume,
                "ducked_volume": request.ducked_soundtrack_volume,
            })
        timeline = timeline.model_copy(update={"soundtrack_track": track, "video_track": clips})

    return request.model_copy(update={
        "clips": clips,
        "multi_track_timeline": timeline,
        "aspect_ratio": settings.aspect_ratio,
        "export_preset": settings.export_preset,
        "framing_mode": settings.framing_mode,
        "crop_anchor": settings.crop_anchor,
        "preserve_source_audio": settings.preserve_source_audio,
        "dialogue_preference": settings.dialogue_preference,
        "strategy": settings.strategy,
    })
