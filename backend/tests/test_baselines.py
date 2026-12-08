from datetime import datetime, timezone

from app.baselines import build_baseline
from app.schemas import (
    BaselineRequest,
    BaselineStrategy,
    FeaturePoint,
    MusicAnalysis,
    ShotSegment,
    VideoAnalysis,
)


def make_analysis() -> VideoAnalysis:
    shots = [
        ShotSegment(
            id=f"shot-{index}",
            index=index,
            start_seconds=index * 4,
            end_seconds=(index + 1) * 4,
            duration_seconds=4,
            representative_time_seconds=index * 4 + 2,
            frame_url=f"/shot-{index}.jpg",
            brightness=0.5,
            motion_intensity=index / 10,
        )
        for index in range(5)
    ]
    return VideoAnalysis(
        asset_id="video",
        detector="fixture",
        shot_count=len(shots),
        shots=shots,
        processing_latency_seconds=0.1,
        created_at=datetime.now(timezone.utc),
    )


def make_music() -> MusicAnalysis:
    return MusicAnalysis(
        duration_seconds=20,
        tempo_bpm=120,
        beat_timestamps=[value * 0.5 for value in range(41)],
        onset_timestamps=[],
        waveform=[FeaturePoint(time_seconds=0, value=1)],
        rms_energy=[FeaturePoint(time_seconds=0, value=0.5)],
        processing_latency_seconds=0.1,
    )


def test_baseline_a_creates_multiple_valid_clips() -> None:
    edl = build_baseline(
        BaselineRequest(asset_id="video", target_duration_seconds=10, strategy=BaselineStrategy.A),
        make_analysis(),
        None,
    )
    assert len(edl.clips) >= 2
    assert edl.actual_duration_seconds == 10
    assert [clip.order for clip in edl.clips] == list(range(len(edl.clips)))


def test_baseline_b_places_internal_cuts_on_beats() -> None:
    edl = build_baseline(
        BaselineRequest(
            asset_id="video",
            target_duration_seconds=9,
            strategy=BaselineStrategy.B,
            soundtrack_id="music",
        ),
        make_analysis(),
        make_music(),
    )
    cursor = 0.0
    for clip in edl.clips[:-1]:
        cursor += clip.duration_seconds
        assert min(abs(cursor - beat) for beat in make_music().beat_timestamps) < 0.01


def test_small_duration_remainder_never_extends_past_a_shot() -> None:
    analysis = make_analysis()
    analysis.shots[-1].end_seconds = 19.98
    analysis.shots[-1].duration_seconds = 3.98
    edl = build_baseline(
        BaselineRequest(
            asset_id="video",
            target_duration_seconds=19.99,
            strategy=BaselineStrategy.B,
            soundtrack_id="music",
            max_clip_duration_seconds=4,
        ),
        analysis,
        make_music(),
    )
    shot_ends = {shot.id: shot.end_seconds for shot in analysis.shots}
    assert all(clip.source_end_seconds <= shot_ends[clip.shot_id or ""] for clip in edl.clips)

