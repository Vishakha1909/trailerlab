import math
from uuid import uuid4

from .database import utcnow
from .schemas import (
    BaselineRequest,
    BaselineStrategy,
    EditDecisionList,
    MusicAnalysis,
    ShotSegment,
    TimelineClip,
    VideoAnalysis,
)


def _evenly_spaced(items: list[ShotSegment], count: int) -> list[ShotSegment]:
    if count >= len(items):
        return items
    if count <= 1:
        return [items[len(items) // 2]]
    indexes = [round(index * (len(items) - 1) / (count - 1)) for index in range(count)]
    return [items[index] for index in indexes]


def _beat_durations(
    target: float,
    beats: list[float],
    minimum: float,
    maximum: float,
) -> list[float]:
    boundaries = [0.0]
    cursor = 0.0
    while target - cursor > maximum + 1e-6:
        ideal = cursor + min(maximum, max(minimum, 3.0))
        candidates = [beat for beat in beats if cursor + minimum <= beat <= min(cursor + maximum, target)]
        chosen = min(candidates, key=lambda beat: abs(beat - ideal)) if candidates else min(cursor + maximum, target)
        if chosen <= cursor + 1e-6:
            break
        boundaries.append(chosen)
        cursor = chosen
    if target - boundaries[-1] >= minimum or len(boundaries) == 1:
        boundaries.append(target)
    else:
        boundaries[-1] = target
    return [right - left for left, right in zip(boundaries, boundaries[1:])]


def build_baseline(
    request: BaselineRequest,
    analysis: VideoAnalysis,
    music: MusicAnalysis | None,
) -> EditDecisionList:
    valid_shots = [shot for shot in analysis.shots if shot.duration_seconds >= request.min_clip_duration_seconds]
    if not valid_shots:
        valid_shots = analysis.shots

    target = min(request.target_duration_seconds, sum(shot.duration_seconds for shot in valid_shots))
    if request.strategy == BaselineStrategy.B:
        if music is None:
            raise ValueError("Baseline B requires analyzed music.")
        desired_durations = _beat_durations(
            target,
            music.beat_timestamps or music.onset_timestamps,
            request.min_clip_duration_seconds,
            request.max_clip_duration_seconds,
        )
    else:
        clip_count = max(1, math.ceil(target / request.max_clip_duration_seconds))
        ideal = target / clip_count
        desired_durations = [ideal] * clip_count

    selected = _evenly_spaced(valid_shots, min(len(valid_shots), len(desired_durations)))
    remaining_shots = [shot for shot in valid_shots if shot not in selected]
    shot_queue = selected + remaining_shots
    clips: list[TimelineClip] = []
    remaining = target
    duration_index = 0
    for shot in shot_queue:
        if remaining <= 0.01:
            break
        desired = desired_durations[min(duration_index, len(desired_durations) - 1)]
        duration = min(desired, request.max_clip_duration_seconds, shot.duration_seconds, remaining)
        if duration < request.min_clip_duration_seconds and clips:
            continue
        start = shot.start_seconds + max(0.0, (shot.duration_seconds - duration) / 2)
        clips.append(
            TimelineClip(
                source_asset_id=request.asset_id,
                source_start_seconds=round(start, 3),
                source_end_seconds=round(start + duration, 3),
                order=len(clips),
                shot_id=shot.id,
                label=f"Shot {shot.index + 1}",
            )
        )
        remaining -= duration
        duration_index += 1

    if remaining > 0.01:
        for shot in valid_shots:
            if remaining <= 0.01:
                break
            duration = min(request.max_clip_duration_seconds, shot.duration_seconds, remaining)
            if duration < request.min_clip_duration_seconds and clips:
                shots_by_id = {candidate.id: candidate for candidate in valid_shots}
                for existing in reversed(clips):
                    source_shot = shots_by_id.get(existing.shot_id or "")
                    if not source_shot:
                        continue
                    slack = max(0.0, source_shot.end_seconds - existing.source_end_seconds)
                    added = min(slack, remaining)
                    existing.source_end_seconds = round(existing.source_end_seconds + added, 3)
                    remaining -= added
                    if remaining <= 0.01:
                        break
                break
            clips.append(
                TimelineClip(
                    source_asset_id=request.asset_id,
                    source_start_seconds=shot.start_seconds,
                    source_end_seconds=round(shot.start_seconds + duration, 3),
                    order=len(clips),
                    shot_id=shot.id,
                    label=f"Shot {shot.index + 1}",
                )
            )
            remaining -= duration

    actual = sum(clip.duration_seconds for clip in clips)
    return EditDecisionList(
        id=uuid4().hex,
        asset_id=request.asset_id,
        strategy=request.strategy,
        target_duration_seconds=request.target_duration_seconds,
        actual_duration_seconds=round(actual, 3),
        soundtrack_id=request.soundtrack_id,
        clips=clips,
        created_at=utcnow(),
    )

