import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest
import numpy as np
from pydantic import ValidationError
from scipy.io import wavfile

from app.media import probe_media
from app.database import Repository
from app.renderer import render_multitrack_timeline
from app.schemas import (
    DialogueEditKind,
    DialoguePreference,
    DialogueTrackClip,
    MultiTrackTimeline,
    MediaAsset,
    MediaMetadata,
    RenderResult,
    SoundtrackTrack,
    TimelineClip,
    Transcript,
    TranscriptSegment,
    VisualTransition,
    VisualTransitionKind,
    ValidationReport,
)
from app.validation import transition_aware_duration, validate_multitrack_timeline


def transcript(*segments: TranscriptSegment) -> Transcript:
    return Transcript(
        asset_id="asset",
        language="en",
        provider="fixture",
        model="fixture",
        full_text=" ".join(segment.text for segment in segments),
        has_speech=bool(segments),
        segments=list(segments),
        processing_latency_seconds=0,
        created_at=datetime.now(timezone.utc),
    )


def segment(identifier: str, start: float, end: float) -> TranscriptSegment:
    return TranscriptSegment(
        id=identifier,
        start_seconds=start,
        end_seconds=end,
        text=f"Complete line {identifier}.",
        sentence_complete=True,
        cut_safe_after=True,
    )


def video_track() -> list[TimelineClip]:
    return [
        TimelineClip(
            source_asset_id="asset",
            source_start_seconds=0,
            source_end_seconds=2,
            order=0,
            transition_to_next=VisualTransition(
                kind=VisualTransitionKind.CROSS_DISSOLVE,
                duration_seconds=0.5,
            ),
        ),
        TimelineClip(
            source_asset_id="asset",
            source_start_seconds=2,
            source_end_seconds=4,
            order=1,
        ),
    ]


def test_legacy_timeline_clip_defaults_to_hard_cut() -> None:
    clip = TimelineClip.model_validate(
        {
            "source_asset_id": "asset",
            "source_start_seconds": 0,
            "source_end_seconds": 2,
            "order": 0,
        }
    )
    assert clip.transition_to_next.kind == VisualTransitionKind.HARD_CUT
    assert clip.transition_to_next.duration_seconds == 0


def test_cross_dissolve_reduces_output_duration() -> None:
    assert transition_aware_duration(video_track()) == 3.5


def test_complete_dialogue_can_start_before_associated_visual_as_j_cut() -> None:
    spoken = segment("j", 2.2, 3.2)
    timeline = MultiTrackTimeline(
        video_track=video_track(),
        dialogue_track=[
            DialogueTrackClip(
                id="dialogue-j",
                source_asset_id="asset",
                transcript_segment_id="j",
                source_start_seconds=2.2,
                source_end_seconds=3.2,
                timeline_start_seconds=1.1,
                linked_visual_clip_order=1,
                edit_kind=DialogueEditKind.J_CUT,
            )
        ],
    )
    report, violations = validate_multitrack_timeline(
        timeline,
        4,
        transcript(spoken),
        dialogue_preference=DialoguePreference.PRESERVE_IMPORTANT_DIALOGUE,
    )
    assert report.passed
    assert violations == 0


def test_complete_dialogue_can_continue_after_visual_as_l_cut() -> None:
    spoken = segment("l", 0.4, 1.6)
    timeline = MultiTrackTimeline(
        video_track=video_track(),
        dialogue_track=[
            DialogueTrackClip(
                id="dialogue-l",
                source_asset_id="asset",
                transcript_segment_id="l",
                source_start_seconds=0.4,
                source_end_seconds=1.6,
                timeline_start_seconds=1.2,
                linked_visual_clip_order=0,
                edit_kind=DialogueEditKind.L_CUT,
            )
        ],
    )
    report, _ = validate_multitrack_timeline(timeline, 4, transcript(spoken))
    assert report.passed


def test_dialogue_overlay_from_another_shot_preserves_source_mapping() -> None:
    spoken = segment("overlay", 2.4, 3.2)
    timeline = MultiTrackTimeline(
        video_track=video_track(),
        dialogue_track=[
            DialogueTrackClip(
                id="dialogue-overlay",
                source_asset_id="asset",
                transcript_segment_id="overlay",
                source_start_seconds=2.4,
                source_end_seconds=3.2,
                timeline_start_seconds=0.2,
                linked_visual_clip_order=0,
                edit_kind=DialogueEditKind.OVERLAY,
            )
        ],
    )
    report, _ = validate_multitrack_timeline(timeline, 4, transcript(spoken))
    assert report.passed


def test_duplicate_or_truncated_dialogue_is_rejected() -> None:
    spoken = segment("line", 0.4, 1.4)
    item = DialogueTrackClip(
        id="one",
        source_asset_id="asset",
        transcript_segment_id="line",
        source_start_seconds=0.5,
        source_end_seconds=1.4,
        timeline_start_seconds=0,
        edit_kind=DialogueEditKind.OVERLAY,
    )
    duplicate = item.model_copy(update={"id": "two", "timeline_start_seconds": 2})
    report, violations = validate_multitrack_timeline(
        MultiTrackTimeline(video_track=video_track(), dialogue_track=[item, duplicate]),
        4,
        transcript(spoken),
    )
    assert not report.passed
    assert violations >= 3
    assert any(check.name == "dialogue_segment_uniqueness" and not check.passed for check in report.checks)


def test_audio_and_visual_transition_bounds_are_validated() -> None:
    with pytest.raises(ValidationError, match="fades"):
        DialogueTrackClip(
            id="bad",
            source_asset_id="asset",
            transcript_segment_id="line",
            source_start_seconds=0,
            source_end_seconds=1,
            timeline_start_seconds=0,
            fade_in_seconds=0.7,
            fade_out_seconds=0.7,
        )
    with pytest.raises(ValidationError, match="Hard cuts"):
        VisualTransition(kind=VisualTransitionKind.HARD_CUT, duration_seconds=0.2)


def test_multitrack_timeline_is_persisted_without_changing_legacy_timeline_json(tmp_path: Path) -> None:
    repository = Repository(tmp_path / "trailerlab.db")
    repository.initialize()
    now = datetime.now(timezone.utc)
    asset = MediaAsset(
        id="asset",
        original_name="fixture.mp4",
        media_url="/media/uploads/fixture.mp4",
        metadata=MediaMetadata(
            duration_seconds=4,
            size_bytes=1,
            width=320,
            height=180,
            has_audio=True,
            streams=[],
        ),
        created_at=now,
    )
    repository.add_asset(asset, tmp_path / "fixture.mp4")
    timeline = MultiTrackTimeline(video_track=video_track())
    repository.save_render(
        RenderResult(
            id="render",
            asset_id="asset",
            status="complete",
            timeline=timeline.video_track,
            multi_track_timeline=timeline,
            validation=ValidationReport(passed=True, checks=[]),
            trace=[],
            created_at=now,
        )
    )
    with repository.connect() as db:
        row = db.execute(
            "SELECT timeline_json, multi_track_json FROM renders WHERE id = 'render'"
        ).fetchone()
    assert row is not None
    assert '"source_start_seconds"' in row["timeline_json"]
    assert '"schema_version":2' in row["multi_track_json"]


@pytest.mark.skipif(
    os.environ.get("RUN_MEDIA_INTEGRATION") != "1",
    reason="Set RUN_MEDIA_INTEGRATION=1 to run real Phase 4A FFmpeg rendering.",
)
def test_real_multitrack_render_with_l_cut_overlay_fades_and_dissolve(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    assert ffmpeg and ffprobe
    source = tmp_path / "source.mp4"
    soundtrack = tmp_path / "music.wav"
    output = tmp_path / "phase4a.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=6",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(source),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-y", "-f", "lavfi", "-i",
            "sine=frequency=180:sample_rate=48000:duration=6", str(soundtrack),
        ],
        check=True,
        capture_output=True,
    )
    spoken_l = segment("l", 0.5, 1.5)
    spoken_overlay = segment("overlay", 4.0, 4.8)
    clips = [
        TimelineClip(
            source_asset_id="asset", source_start_seconds=0, source_end_seconds=2, order=0,
            transition_to_next=VisualTransition(kind=VisualTransitionKind.CROSS_DISSOLVE, duration_seconds=0.5),
        ),
        TimelineClip(
            source_asset_id="asset", source_start_seconds=2, source_end_seconds=4, order=1,
            transition_to_next=VisualTransition(kind=VisualTransitionKind.FADE_TO_BLACK, duration_seconds=0.35),
        ),
        TimelineClip(source_asset_id="asset", source_start_seconds=4, source_end_seconds=6, order=2),
    ]
    timeline = MultiTrackTimeline(
        video_track=clips,
        dialogue_track=[
            DialogueTrackClip(
                id="l-cut", source_asset_id="asset", transcript_segment_id="l",
                source_start_seconds=0.5, source_end_seconds=1.5, timeline_start_seconds=1.4,
                linked_visual_clip_order=0, edit_kind=DialogueEditKind.L_CUT,
                fade_in_seconds=0.05, fade_out_seconds=0.1,
            ),
            DialogueTrackClip(
                id="overlay", source_asset_id="asset", transcript_segment_id="overlay",
                source_start_seconds=4, source_end_seconds=4.8, timeline_start_seconds=3.2,
                linked_visual_clip_order=2, edit_kind=DialogueEditKind.J_CUT,
                fade_in_seconds=0.05, fade_out_seconds=0.1,
            ),
        ],
        soundtrack_track=SoundtrackTrack(
            soundtrack_id="music", timeline_end_seconds=5.5,
            fade_in_seconds=0.3, fade_out_seconds=0.4,
        ),
    )
    report, _ = validate_multitrack_timeline(
        timeline,
        6,
        transcript(spoken_l, spoken_overlay),
        dialogue_preference=DialoguePreference.PRESERVE_IMPORTANT_DIALOGUE,
    )
    assert report.passed
    commands = render_multitrack_timeline(
        source,
        output,
        timeline,
        "16:9",
        True,
        ffmpeg,
        soundtrack=soundtrack,
    )
    metadata = probe_media(output, ffprobe)
    assert metadata.has_audio
    assert (metadata.width, metadata.height) == (1280, 720)
    assert metadata.duration_seconds == pytest.approx(5.5, abs=0.25)
    serialized = " ".join(" ".join(command) for command in commands)
    assert "xfade=transition=fade" in serialized
    assert "afade=t=in" in serialized
    assert "afade=t=out" in serialized
    decoded = tmp_path / "decoded.wav"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-y", "-i", str(output), "-vn", "-ac", "1",
            "-ar", "48000", str(decoded),
        ],
        check=True,
        capture_output=True,
    )
    sample_rate, samples = wavfile.read(decoded)
    normalized = samples.astype(np.float64) / max(1, np.iinfo(samples.dtype).max)

    def magnitude(at_seconds: float, frequency: float) -> float:
        start = int((at_seconds - 0.12) * sample_rate)
        window = normalized[start:start + int(0.24 * sample_rate)] * np.hanning(int(0.24 * sample_rate))
        spectrum = np.abs(np.fft.rfft(window))
        frequencies = np.fft.rfftfreq(window.size, 1 / sample_rate)
        return float(spectrum[np.argmin(np.abs(frequencies - frequency))])

    assert magnitude(2.1, 440) > magnitude(2.8, 440) * 3
