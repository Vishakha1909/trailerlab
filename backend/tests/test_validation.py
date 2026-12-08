from app.schemas import TimelineClip
from app.validation import cut_to_beat_error, validate_timeline


def test_timeline_validation_reports_invalid_source_range() -> None:
    clips = [TimelineClip(source_asset_id="v", source_start_seconds=8, source_end_seconds=12, order=0)]
    report, violations = validate_timeline(clips, source_duration=10)
    assert report.passed is False
    assert violations == 1


def test_cut_to_beat_error_uses_internal_output_cuts() -> None:
    clips = [
        TimelineClip(source_asset_id="v", source_start_seconds=0, source_end_seconds=2, order=0),
        TimelineClip(source_asset_id="v", source_start_seconds=3, source_end_seconds=5, order=1),
    ]
    assert cut_to_beat_error(clips, [0, 2.1, 4]) == 0.1

