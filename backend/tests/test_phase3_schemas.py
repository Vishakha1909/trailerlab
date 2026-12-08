from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.schemas import CreativeBrief, ShotObservation, TimeRange, TranscriptSegment


def test_transcript_segment_requires_valid_timestamps() -> None:
    with pytest.raises(ValidationError):
        TranscriptSegment(
            id="segment",
            start_seconds=2,
            end_seconds=1,
            text="Invalid.",
            sentence_complete=True,
            cut_safe_after=True,
        )


def test_shot_observation_schema_rejects_invalid_confidence() -> None:
    with pytest.raises(ValidationError):
        ShotObservation(
            shot_id="shot",
            start_seconds=0,
            end_seconds=2,
            frame_url="/frame.jpg",
            setting="A visible room",
            intensity=0.5,
            confidence=1.2,
        )


def test_creative_brief_validates_ranges_and_clip_bounds() -> None:
    with pytest.raises(ValidationError):
        CreativeBrief(min_clip_duration_seconds=5, max_clip_duration_seconds=2)
    with pytest.raises(ValidationError):
        TimeRange(start_seconds=4, end_seconds=3)


def test_creative_brief_accepts_typed_constraints() -> None:
    brief = CreativeBrief(
        duration_seconds=20,
        genre="suspense",
        desired_mood=["tense", "mysterious"],
        important_themes=["isolation"],
        excluded_ranges=[TimeRange(start_seconds=8, end_seconds=10, reason="spoiler")],
    )
    assert brief.genre == "suspense"
    assert brief.excluded_ranges[0].reason == "spoiler"

