import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.agent_tools import ProposedTitleCard
from app.media import probe_media
from app.renderer import framing_filter, render_multitrack_timeline
from app.schemas import (
    CropAnchor,
    DialogueEditKind,
    DialogueTrackClip,
    FramingMode,
    MultiTrackTimeline,
    SubtitleMode,
    SubtitleTrack,
    TextOverlay,
    TimelineClip,
    TitleCard,
    Transcript,
    TranscriptSegment,
)
from app.text_tracks import build_subtitle_cues, write_srt
from app.transcription import parse_transcription_response
from app.validation import validate_multitrack_timeline


def multilingual_transcript() -> Transcript:
    return Transcript(
        asset_id="asset",
        language="hi",
        requested_language="auto",
        translated_language="en",
        provider="fixture",
        model="fixture",
        full_text="हम साथ चलेंगे।",
        translated_full_text="We will go together.",
        has_speech=True,
        segments=[
            TranscriptSegment(
                id="line-hi",
                start_seconds=0.5,
                end_seconds=1.6,
                text="हम साथ चलेंगे।",
                translated_text="We will go together.",
                sentence_complete=True,
                cut_safe_after=True,
            )
        ],
        processing_latency_seconds=0,
        created_at=datetime.now(timezone.utc),
    )


def test_transcription_parser_preserves_detected_unicode_language() -> None:
    transcript = parse_transcription_response(
        "asset",
        {
            "language": "ja",
            "text": "行きましょう。",
            "segments": [{"start": 0.2, "end": 1.1, "text": "行きましょう。"}],
        },
        "fixture",
        "fixture",
        0,
        requested_language="auto",
    )
    assert transcript.language == "ja"
    assert transcript.requested_language == "auto"
    assert transcript.segments[0].text == "行きましょう。"


def test_bilingual_subtitles_follow_independent_dialogue_mapping_and_export_utf8(tmp_path: Path) -> None:
    transcript = multilingual_transcript()
    timeline = MultiTrackTimeline(
        video_track=[
            TimelineClip(
                source_asset_id="asset", source_start_seconds=0, source_end_seconds=3, order=0
            )
        ],
        dialogue_track=[
            DialogueTrackClip(
                id="dialogue",
                source_asset_id="asset",
                transcript_segment_id="line-hi",
                source_start_seconds=0.5,
                source_end_seconds=1.6,
                timeline_start_seconds=1.2,
                edit_kind=DialogueEditKind.OVERLAY,
            )
        ],
        subtitle_track=SubtitleTrack(mode=SubtitleMode.BILINGUAL),
    )
    cues = build_subtitle_cues(timeline, transcript)
    assert cues[0].start_seconds == 1.2
    assert cues[0].end_seconds == pytest.approx(2.3)
    assert cues[0].translated_text == "We will go together."
    output = tmp_path / "dialogue.srt"
    write_srt(cues, output)
    text = output.read_text(encoding="utf-8")
    assert "हम साथ चलेंगे।" in text
    assert "We will go together." in text
    assert "00:00:01,200 --> 00:00:02,300" in text


def test_subtitle_translation_and_title_timing_are_validated() -> None:
    transcript = multilingual_transcript()
    cue = build_subtitle_cues(
        MultiTrackTimeline(
            video_track=[TimelineClip(source_asset_id="asset", source_start_seconds=0, source_end_seconds=3)],
            dialogue_track=[
                DialogueTrackClip(
                    id="dialogue", source_asset_id="asset", transcript_segment_id="line-hi",
                    source_start_seconds=0.5, source_end_seconds=1.6,
                    timeline_start_seconds=1, edit_kind=DialogueEditKind.OVERLAY,
                )
            ],
            subtitle_track=SubtitleTrack(mode=SubtitleMode.BILINGUAL),
        ),
        transcript,
    )[0]
    cue.translated_text = None
    timeline = MultiTrackTimeline(
        video_track=[TimelineClip(source_asset_id="asset", source_start_seconds=0, source_end_seconds=3)],
        subtitle_track=SubtitleTrack(mode=SubtitleMode.BILINGUAL, cues=[cue]),
        title_cards=[
            TitleCard(
                id="closing", text="COMING SOON", start_seconds=2, end_seconds=3,
                placement="closing", evidence_refs=[], user_supplied=True,
            )
        ],
    )
    report, _ = validate_multitrack_timeline(timeline, 3, transcript)
    assert not report.passed
    assert any(check.name == "subtitle_translation_availability" and not check.passed for check in report.checks)
    assert any(check.name == "title_card_1_placement" and check.passed for check in report.checks)


def test_agent_title_requires_grounding_and_crop_anchor_filters_are_deterministic() -> None:
    with pytest.raises(ValidationError):
        ProposedTitleCard(
            id="invented", text="A SECRET KING RETURNS", start_seconds=0,
            end_seconds=1, placement="opening", evidence_refs=[],
        )
    fill = framing_filter(720, 1280, FramingMode.FILL, CropAnchor.TOP)
    assert "force_original_aspect_ratio=increase" in fill
    assert "crop=720:1280:(iw-ow)/2:0" in fill
    fit = framing_filter(1280, 720, FramingMode.FIT, CropAnchor.CENTER)
    assert "force_original_aspect_ratio=decrease" in fit
    assert "pad=1280:720" in fit


@pytest.mark.skipif(
    os.environ.get("RUN_MEDIA_INTEGRATION") != "1",
    reason="Set RUN_MEDIA_INTEGRATION=1 for burned text and reframing integration.",
)
def test_real_ffmpeg_burns_unicode_subtitles_titles_and_vertical_crop(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    assert ffmpeg and ffprobe
    source = tmp_path / "source.mp4"
    output = tmp_path / "finished.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-y", "-f", "lavfi", "-i",
            "testsrc2=size=640x360:rate=30:duration=3", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", str(source),
        ],
        check=True,
        capture_output=True,
    )
    transcript = multilingual_transcript()
    timeline = MultiTrackTimeline(
        video_track=[TimelineClip(source_asset_id="asset", source_start_seconds=0, source_end_seconds=3)],
        subtitle_track=SubtitleTrack(
            mode=SubtitleMode.BILINGUAL,
            burn_in=True,
            cues=build_subtitle_cues(
                MultiTrackTimeline(
                    video_track=[TimelineClip(source_asset_id="asset", source_start_seconds=0, source_end_seconds=3)],
                    dialogue_track=[
                        DialogueTrackClip(
                            id="dialogue", source_asset_id="asset", transcript_segment_id="line-hi",
                            source_start_seconds=0.5, source_end_seconds=1.6,
                            timeline_start_seconds=1.2, edit_kind=DialogueEditKind.OVERLAY,
                        )
                    ],
                    subtitle_track=SubtitleTrack(mode=SubtitleMode.BILINGUAL),
                ),
                transcript,
            ),
        ),
        title_cards=[
            TitleCard(
                id="opening", text="प्रस्तुत है", start_seconds=0, end_seconds=0.8,
                placement="opening", user_supplied=True,
            )
        ],
        text_overlays=[
            TextOverlay(
                id="overlay", text="DECEMBER 7", start_seconds=2, end_seconds=2.8,
                position="top", user_supplied=True,
            )
        ],
    )
    commands = render_multitrack_timeline(
        source, output, timeline, "9:16", False, ffmpeg,
        framing_mode=FramingMode.FILL, crop_anchor=CropAnchor.TOP,
    )
    metadata = probe_media(output, ffprobe)
    assert (metadata.width, metadata.height) == (720, 1280)
    assert metadata.duration_seconds == pytest.approx(3, abs=0.2)
    serialized = " ".join(" ".join(command) for command in commands)
    assert "force_original_aspect_ratio=increase" in serialized
    assert "drawbox=" in serialized
    assert "ass=filename=" in serialized
