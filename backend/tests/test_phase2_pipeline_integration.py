import os
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from app.baselines import build_baseline
from app.audio_mix import measure_integrated_loudness
from app.media import probe_media, require_binary
from app.music_analysis import analyze_music
from app.renderer import render_timeline
from app.schemas import AspectRatio, BaselineRequest, BaselineStrategy
from app.validation import cut_to_beat_error, validate_timeline
from app.video_analysis import analyze_video
from evaluation.run_baseline_evaluation import generate_click_track, generate_video


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_MEDIA_INTEGRATION") != "1",
    reason="Set RUN_MEDIA_INTEGRATION=1 to run the real Phase 2 media pipeline.",
)


def test_real_analysis_baseline_and_multiclip_render(tmp_path: Path) -> None:
    ffmpeg = require_binary(os.getenv("FFMPEG_BINARY", "ffmpeg"))
    ffprobe = os.getenv("FFPROBE_BINARY", "ffprobe")
    source = tmp_path / "source.mp4"
    soundtrack = tmp_path / "clicks.wav"
    output = tmp_path / "trailer.mp4"
    generate_video(source, ffmpeg)
    generate_click_track(soundtrack)

    metadata = probe_media(source, ffprobe)
    video_analysis = analyze_video("fixture", source, metadata.duration_seconds, tmp_path / "frames", ffmpeg)
    music_analysis = analyze_music(soundtrack)
    assert video_analysis.shot_count == 4
    frame_dir = tmp_path / "frames" / "fixture"
    representative_frames = {Path(shot.frame_url).name for shot in video_analysis.shots}
    sample_frames = {
        Path(sample.frame_url).name
        for shot in video_analysis.shots
        for sample in shot.additional_frames
    }
    assert len(representative_frames) == 4
    assert sample_frames
    assert {frame.name for frame in frame_dir.glob("*.jpg")} == representative_frames | sample_frames
    assert music_analysis.tempo_bpm == pytest.approx(120, abs=2)

    edl = build_baseline(
        BaselineRequest(
            asset_id="fixture",
            target_duration_seconds=8,
            strategy=BaselineStrategy.B,
            soundtrack_id="music",
            max_clip_duration_seconds=3,
        ),
        video_analysis,
        music_analysis,
    )
    validation, violations = validate_timeline(edl.clips, metadata.duration_seconds, edl.actual_duration_seconds)
    assert validation.passed is True
    assert violations == 0
    assert cut_to_beat_error(edl.clips, music_analysis.beat_timestamps) < 0.02

    commands = render_timeline(
        source,
        output,
        edl.clips,
        AspectRatio.PORTRAIT,
        source_has_audio=True,
        preserve_source_audio=True,
        ffmpeg_binary=ffmpeg,
        soundtrack=soundtrack,
        soundtrack_volume=0.4,
        ducked_soundtrack_volume=0.1,
        dialogue_ranges=[(1, 2), (4, 5)],
        normalize_loudness=True,
        target_loudness_lufs=-16,
    )
    rendered = probe_media(output, ffprobe)
    assert rendered.duration_seconds == pytest.approx(edl.actual_duration_seconds, abs=0.25)
    assert (rendered.width, rendered.height) == (720, 1280)
    assert rendered.has_audio is True
    assert any(
        "between(t\\,1.000\\,2.000)" in part
        for command in commands
        for part in command
    )
    assert measure_integrated_loudness(output, ffmpeg) == pytest.approx(-16, abs=2)


def test_baselines_share_equivalent_two_pass_loudness_pipeline(tmp_path: Path) -> None:
    ffmpeg = require_binary(os.getenv("FFMPEG_BINARY", "ffmpeg"))
    ffprobe = os.getenv("FFPROBE_BINARY", "ffprobe")
    source = tmp_path / "source.mp4"
    soundtrack = tmp_path / "rhythmic-bed.wav"
    generate_video(source, ffmpeg)
    sample_rate = 44100
    time = np.arange(sample_rate * 12) / sample_rate
    audio = 0.16 * np.sin(2 * np.pi * 220 * time)
    for beat in np.arange(0, 12, 0.5):
        start = int(beat * sample_rate)
        end = min(len(audio), start + int(0.12 * sample_rate))
        local = np.arange(end - start) / sample_rate
        audio[start:end] += 0.42 * np.exp(-local / 0.025) * np.sin(2 * np.pi * 880 * local)
    wavfile.write(soundtrack, sample_rate, (np.clip(audio, -0.9, 0.9) * 32767).astype(np.int16))
    metadata = probe_media(source, ffprobe)
    analysis = analyze_video("fixture", source, metadata.duration_seconds, tmp_path / "frames", ffmpeg)
    music = analyze_music(soundtrack)
    measured: dict[BaselineStrategy, float] = {}
    for strategy in (BaselineStrategy.A, BaselineStrategy.B):
        edl = build_baseline(
            BaselineRequest(
                asset_id="fixture", target_duration_seconds=8, strategy=strategy,
                soundtrack_id="music", max_clip_duration_seconds=3,
            ),
            analysis,
            music,
        )
        output = tmp_path / f"{strategy.value}.mp4"
        render_timeline(
            source, output, edl.clips, AspectRatio.LANDSCAPE,
            source_has_audio=True, preserve_source_audio=True, ffmpeg_binary=ffmpeg,
            soundtrack=soundtrack, soundtrack_volume=0.4, ducked_soundtrack_volume=0.1,
            dialogue_ranges=[(0, 3.2), (3.2, 6.4)], normalize_loudness=True,
            target_loudness_lufs=-16,
        )
        value = measure_integrated_loudness(output, ffmpeg)
        assert value is not None
        measured[strategy] = value
        assert value == pytest.approx(-16, abs=1)
    assert measured[BaselineStrategy.A] == pytest.approx(measured[BaselineStrategy.B], abs=0.25)
