import numpy as np

from .schemas import MusicAnalysis, MusicCue


def detect_music_cues(analysis: MusicAnalysis) -> list[MusicCue]:
    """Find a small set of relative energy changes and accent onsets in the source score."""
    duration = analysis.duration_seconds
    if analysis.is_silent or duration < 1.5 or len(analysis.rms_energy) < 8:
        return []

    times = np.array([point.time_seconds for point in analysis.rms_energy])
    levels = 20 * np.log10(np.maximum([point.value for point in analysis.rms_energy], 1e-5))

    def level(start: float, end: float) -> float:
        samples = np.interp(np.linspace(start, end, 9), times, levels)
        return float(np.median(samples))

    candidates: list[MusicCue] = []

    def add(kind: str, time: float, start: float, end: float, change: float) -> None:
        candidates.append(MusicCue(
            id=f"score:{kind}:{time:.3f}", kind=kind, time_seconds=round(time, 4),
            start_seconds=round(start, 4), end_seconds=round(end, 4), change_db=round(change, 2),
        ))

    step = max(0.1, duration / 1800)
    for time in np.arange(0.8, duration - 0.8, step):
        before, after = level(time - 0.8, time - 0.15), level(time + 0.12, time + 0.8)
        if before >= -60 and before - after >= 6:
            add("break", time, time, time + 0.8, after - before)

    for end in np.arange(3.2, duration, max(0.2, step)):
        windows = [level(end - 3.2 + index * 0.8, end - 2.4 + index * 0.8) for index in range(4)]
        steps = np.diff(windows)
        if windows[-1] >= -60 and windows[-1] - windows[0] >= 4 and min(steps) >= -1 and sum(steps >= 0.7) >= 2:
            add("build", end, end - 3.2, end, windows[-1] - windows[0])

    for time in analysis.onset_timestamps:
        if not 0.4 <= time <= duration - 0.35:
            continue
        before, after = level(time - 0.4, time - 0.1), level(time, time + 0.3)
        if after >= -55 and after - before >= 3.5:
            add("impact", time, max(0, time - 0.12), min(duration, time + 0.18), after - before)

    selected: list[MusicCue] = []
    for kind in ("build", "break", "impact"):
        ranked = sorted((cue for cue in candidates if cue.kind == kind), key=lambda cue: -abs(cue.change_db))
        for cue in ranked:
            matching = [other for other in selected if other.kind == kind]
            if len(matching) == 4:
                break
            if all(abs(cue.time_seconds - other.time_seconds) >= 2 for other in matching):
                selected.append(cue)
    return sorted(selected, key=lambda cue: cue.time_seconds)
