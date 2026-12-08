import wave
from pathlib import Path

import numpy as np

from app.music_analysis import analyze_music
from app.music_cues import detect_music_cues
from app.schemas import FeaturePoint, MusicAnalysis


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = 22050) -> None:
    pcm = np.clip(samples * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm.tobytes())


def test_silence_is_reported_without_fake_beats(tmp_path: Path) -> None:
    path = tmp_path / "silence.wav"
    write_wav(path, np.zeros(22050, dtype=np.float32))
    analysis = analyze_music(path)
    assert analysis.is_silent is True
    assert analysis.tempo_bpm == 0
    assert analysis.beat_timestamps == []
    assert analysis.music_cues == []
    assert analysis.waveform


def test_click_track_produces_music_features(tmp_path: Path) -> None:
    sample_rate = 22050
    samples = np.zeros(sample_rate * 4, dtype=np.float32)
    for offset in range(0, samples.size, sample_rate // 2):
        samples[offset : offset + 300] = np.hanning(300).astype(np.float32)
    path = tmp_path / "clicks.wav"
    write_wav(path, samples, sample_rate)
    analysis = analyze_music(path)
    assert analysis.is_silent is False
    assert analysis.tempo_bpm > 0
    assert len(analysis.beat_timestamps) >= 3
    assert analysis.rms_energy


def test_music_cues_describe_an_arc_without_requiring_beats() -> None:
    times = np.arange(0, 10, 0.04)
    amplitudes = np.interp(times, [0, 1, 4, 5, 5.04, 7, 7.04, 10], [.03, .03, .16, .16, .02, .02, .19, .19])
    analysis = MusicAnalysis(
        duration_seconds=10, tempo_bpm=0, beat_timestamps=[], onset_timestamps=[7.04],
        waveform=[], rms_energy=[FeaturePoint(time_seconds=t, value=y) for t, y in zip(times, amplitudes)],
        processing_latency_seconds=0,
    )
    cues = detect_music_cues(analysis)
    assert any(cue.kind == "build" and 3.4 <= cue.time_seconds <= 5 for cue in cues)
    assert any(cue.kind == "break" and 4.5 <= cue.time_seconds <= 5.5 for cue in cues)
    assert any(cue.kind == "impact" and cue.time_seconds == 7.04 for cue in cues)
    assert len({cue.id for cue in cues}) == len(cues) <= 12


def test_flat_score_has_no_synthetic_accents() -> None:
    analysis = MusicAnalysis(
        duration_seconds=10, tempo_bpm=120, beat_timestamps=[0.5, 1, 1.5], onset_timestamps=[1, 2, 3],
        waveform=[], rms_energy=[FeaturePoint(time_seconds=t, value=.15) for t in np.arange(0, 10, 0.04)],
        processing_latency_seconds=0,
    )
    assert detect_music_cues(analysis) == []

