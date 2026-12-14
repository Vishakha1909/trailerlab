from .schemas import (
    AgentTimelineClip, CreativeBrief, MusicAnalysis, ShotSegment, SoundtrackTrack,
    SourceAudioPolicy, VisualTransitionKind,
)
from .validation import soundtrack_beat_times, soundtrack_window, transition_aware_duration, visual_timeline_ranges


MAX_CUT_ADJUSTMENT_SECONDS = 0.18


def align_music_only_cuts(
    clips: list[AgentTimelineClip],
    shots: dict[str, ShotSegment],
    brief: CreativeBrief,
    music: MusicAnalysis,
    track: SoundtrackTrack,
    retrieved_cue_ids: set[str],
) -> list[AgentTimelineClip]:
    """Nudge nearby hard cuts by exchanging time between adjacent source trims."""
    duration = transition_aware_duration(clips)
    track_start, track_end = soundtrack_window(music, duration, track)
    beats = soundtrack_beat_times(music, duration, track)
    cues = {
        cue.id: track.timeline_start_seconds + cue.time_seconds
        for cue in music.music_cues if cue.id in retrieved_cue_ids
    }
    aligned = clips.copy()
    for index in range(1, len(aligned)):
        left, right = aligned[index - 1:index + 1]
        if any(clip.source_audio_policy != SourceAudioPolicy.MUTE_SOURCE_AUDIO for clip in (left, right)):
            continue
        adjacent = aligned[max(0, index - 2):index + 1]
        if any(clip.transition_to_next.kind != VisualTransitionKind.HARD_CUT for clip in adjacent):
            continue
        cut = visual_timeline_ranges(aligned)[right.order][0]
        if not track_start <= cut < track_end:
            continue
        if right.music_cue_id is not None:
            cue_time = cues.get(right.music_cue_id)
            if cue_time is None or cue_time >= track_end:
                continue
            target = cue_time
        elif beats:
            target = min(beats, key=lambda beat: abs(beat - cut))
        else:
            continue
        delta = round(target - cut, 6)
        if not 0 < abs(delta) <= MAX_CUT_ADJUSTMENT_SECONDS:
            continue
        candidates = (
            left.model_copy(update={"source_end_seconds": round(left.source_end_seconds + delta, 6)}),
            right.model_copy(update={"source_start_seconds": round(right.source_start_seconds + delta, 6)}),
        )
        for clip in candidates:
            shot = shots.get(clip.shot_id or "")
            if (
                shot is None
                or not shot.start_seconds <= clip.source_start_seconds < clip.source_end_seconds <= shot.end_seconds
                or not brief.min_clip_duration_seconds <= clip.duration_seconds <= brief.max_clip_duration_seconds
                or any(
                    clip.source_start_seconds < blocked.end_seconds and clip.source_end_seconds > blocked.start_seconds
                    for blocked in brief.excluded_ranges
                )
            ):
                break
        else:
            aligned[index - 1:index + 1] = candidates
    return aligned
