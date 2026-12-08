from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.audio_mix import map_dialogue_to_timeline, music_volume_filter
from app.schemas import TimelineClip, TimelineRenderRequest, Transcript, TranscriptSegment


def transcript() -> Transcript:
    return Transcript(
        asset_id="asset",
        language="en",
        provider="fixture",
        model="fixture",
        full_text="First line. Second line.",
        has_speech=True,
        segments=[
            TranscriptSegment(id="a", start_seconds=1, end_seconds=2, text="First line.", sentence_complete=True, cut_safe_after=True),
            TranscriptSegment(id="b", start_seconds=5, end_seconds=7, text="Second line.", sentence_complete=True, cut_safe_after=True),
        ],
        processing_latency_seconds=0,
        created_at=datetime.now(timezone.utc),
    )


def test_dialogue_ranges_follow_trimmed_reordered_timeline() -> None:
    clips = [
        TimelineClip(source_asset_id="asset", source_start_seconds=4, source_end_seconds=6, order=0),
        TimelineClip(source_asset_id="asset", source_start_seconds=0, source_end_seconds=3, order=1),
    ]
    ranges = map_dialogue_to_timeline(clips, transcript(), padding_seconds=0)
    assert ranges == [(1.0, 2.0), (3.0, 4.0)]


def test_music_volume_filter_contains_transcript_intervals() -> None:
    expression = music_volume_filter(0.35, 0.1, [(1, 2), (3.5, 4.25)])
    assert "between(t\\,1.000\\,2.000)" in expression
    assert "0.100" in expression
    assert expression.endswith(":eval=frame")


def test_ducking_volume_cannot_exceed_normal_music_volume() -> None:
    with pytest.raises(ValidationError, match="Ducked soundtrack volume"):
        TimelineRenderRequest(
            asset_id="asset",
            clips=[TimelineClip(source_asset_id="asset", source_start_seconds=0, source_end_seconds=2)],
            soundtrack_volume=0.2,
            ducked_soundtrack_volume=0.3,
        )
