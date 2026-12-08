import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from app.media import require_binary
from app.renderer import render_timeline
from app.schemas import (
    AspectRatio,
    DialoguePreference,
    SourceAudioPolicy,
    TimelineClip,
    Transcript,
    TranscriptSegment,
)
from app.validation import dialogue_policy_checks, validate_timeline
from evaluation.run_baseline_evaluation import generate_video


def fixture_transcript() -> Transcript:
    return Transcript(
        asset_id="asset",
        language="en",
        provider="fixture",
        model="fixture",
        full_text="One complete line. Another line.",
        has_speech=True,
        segments=[
            TranscriptSegment(id="one", start_seconds=1, end_seconds=2, text="One complete line.", sentence_complete=True, cut_safe_after=True),
            TranscriptSegment(id="two", start_seconds=4.5, end_seconds=5.5, text="Another line.", sentence_complete=True, cut_safe_after=True),
        ],
        processing_latency_seconds=0,
        created_at=datetime.now(timezone.utc),
    )


def test_muted_clip_may_cut_inside_spoken_segment() -> None:
    clip = TimelineClip(
        source_asset_id="asset", source_start_seconds=1.25, source_end_seconds=1.75,
        source_audio_policy=SourceAudioPolicy.MUTE_SOURCE_AUDIO,
    )
    checks = dialogue_policy_checks([clip], fixture_transcript(), DialoguePreference.SELECTIVE_DIALOGUE)
    assert all(check.passed for check in checks)


def test_preserved_dialogue_rejects_partial_segment() -> None:
    clip = TimelineClip(
        source_asset_id="asset", source_start_seconds=1.25, source_end_seconds=2.5,
        source_audio_policy=SourceAudioPolicy.PRESERVE_DIALOGUE,
    )
    checks = dialogue_policy_checks([clip], fixture_transcript(), DialoguePreference.SELECTIVE_DIALOGUE)
    assert any(check.name == "clip_1_dialogue_policy" and not check.passed for check in checks)


def test_selected_complete_dialogue_is_explicitly_preserved() -> None:
    clip = TimelineClip(
        source_asset_id="asset", source_start_seconds=4, source_end_seconds=6,
        source_audio_policy=SourceAudioPolicy.PRESERVE_SELECTED_DIALOGUE,
        selected_dialogue_segment_ids=["two"],
    )
    checks = dialogue_policy_checks([clip], fixture_transcript(), DialoguePreference.PRESERVE_IMPORTANT_DIALOGUE)
    assert all(check.passed for check in checks)


def test_music_only_brief_rejects_retained_source_audio() -> None:
    clip = TimelineClip(
        source_asset_id="asset", source_start_seconds=0, source_end_seconds=2,
        source_audio_policy=SourceAudioPolicy.PRESERVE_DIALOGUE,
    )
    checks = dialogue_policy_checks([clip], fixture_transcript(), DialoguePreference.MUSIC_ONLY)
    assert any(check.name == "creative_brief_music_only" and not check.passed for check in checks)


def test_repetition_and_low_diversity_are_warnings_not_failures() -> None:
    clips = [
        TimelineClip(source_asset_id="asset", source_start_seconds=9.8, source_end_seconds=11.8, order=index, shot_id="same")
        for index in range(4)
    ]
    report, violations = validate_timeline(clips, source_duration=12, target_duration=8)
    assert report.passed is True
    assert violations == 0
    assert {warning.name for warning in report.warnings} == {
        "excessive_shot_repetition", "low_source_footage_diversity"
    }


@pytest.mark.skipif(
    os.getenv("RUN_MEDIA_INTEGRATION") != "1",
    reason="Set RUN_MEDIA_INTEGRATION=1 to run real per-clip source-audio rendering.",
)
def test_real_ffmpeg_respects_per_clip_audio_policy(tmp_path: Path) -> None:
    ffmpeg = require_binary(os.getenv("FFMPEG_BINARY", "ffmpeg"))
    source = tmp_path / "source.mp4"
    output = tmp_path / "audio-policies.mp4"
    pcm = tmp_path / "audio.wav"
    generate_video(source, ffmpeg)
    clips = [
        TimelineClip(source_asset_id="asset", source_start_seconds=0, source_end_seconds=2, order=0, source_audio_policy=SourceAudioPolicy.PRESERVE_DIALOGUE),
        TimelineClip(source_asset_id="asset", source_start_seconds=2, source_end_seconds=4, order=1, source_audio_policy=SourceAudioPolicy.MUTE_SOURCE_AUDIO),
        TimelineClip(source_asset_id="asset", source_start_seconds=4, source_end_seconds=6, order=2, source_audio_policy=SourceAudioPolicy.PRESERVE_SELECTED_DIALOGUE, selected_dialogue_segment_ids=["two"]),
    ]
    render_timeline(
        source, output, clips, AspectRatio.LANDSCAPE,
        source_has_audio=True, preserve_source_audio=True, ffmpeg_binary=ffmpeg,
        transcript=fixture_transcript(), normalize_loudness=False,
    )
    subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(output), "-vn", "-ac", "1", "-ar", "16000", str(pcm)],
        check=True,
    )
    rate, samples = wavfile.read(pcm)
    audio = samples.astype(np.float64)
    rms = lambda start, end: float(np.sqrt(np.mean(np.square(audio[int(start * rate):int(end * rate)]))))
    assert rms(0.25, 1.75) > rms(2.25, 3.75) * 8
    assert rms(4.6, 5.4) > rms(4.05, 4.35) * 5
