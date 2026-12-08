import time
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import find_peaks

from .media import MediaToolError
from .music_cues import detect_music_cues
from .schemas import FeaturePoint, MusicAnalysis


def _sample_series(values: np.ndarray, times: np.ndarray, limit: int = 500) -> list[FeaturePoint]:
    if values.size == 0:
        return []
    indexes = np.linspace(0, values.size - 1, num=min(limit, values.size), dtype=int)
    return [
        FeaturePoint(time_seconds=round(float(times[index]), 4), value=round(float(values[index]), 5))
        for index in indexes
    ]


def analyze_music(path: Path) -> MusicAnalysis:
    started = time.perf_counter()
    try:
        samples, sample_rate = librosa.load(path, sr=22050, mono=True)
    except Exception as exc:
        raise MediaToolError(f"Soundtrack analysis failed: {exc}") from exc
    if samples.size == 0:
        raise MediaToolError("The soundtrack contains no decodable audio samples.")
    duration = float(librosa.get_duration(y=samples, sr=sample_rate))
    if duration <= 0:
        raise MediaToolError("The soundtrack duration is invalid.")

    peak = float(np.max(np.abs(samples)))
    is_silent = peak < 1e-4
    hop_length = 512
    onset_envelope = librosa.onset.onset_strength(y=samples, sr=sample_rate, hop_length=hop_length)
    frame_times = librosa.frames_to_time(np.arange(onset_envelope.size), sr=sample_rate, hop_length=hop_length)
    rms = librosa.feature.rms(y=samples, hop_length=hop_length)[0]
    rms_times = librosa.frames_to_time(np.arange(rms.size), sr=sample_rate, hop_length=hop_length)

    if is_silent or onset_envelope.size < 2:
        tempo = 0.0
        beat_times = np.array([], dtype=float)
        onset_times = np.array([], dtype=float)
    else:
        frame_rate = sample_rate / hop_length
        minimum_distance = max(1, round(frame_rate * 0.18))
        prominence = max(float(np.max(onset_envelope)) * 0.08, 1e-6)
        onset_frames, _ = find_peaks(
            onset_envelope,
            distance=minimum_distance,
            prominence=prominence,
        )
        onset_times = librosa.frames_to_time(onset_frames, sr=sample_rate, hop_length=hop_length)
        intervals = np.diff(onset_times)
        plausible = intervals[(intervals >= 0.25) & (intervals <= 1.5)]
        if plausible.size:
            beat_period = float(np.median(plausible))
        else:
            centered = onset_envelope - float(np.mean(onset_envelope))
            autocorrelation = np.correlate(centered, centered, mode="full")[centered.size - 1 :]
            min_lag = max(1, round(frame_rate * 60 / 240))
            max_lag = min(autocorrelation.size - 1, round(frame_rate * 60 / 40))
            if max_lag >= min_lag:
                beat_period = (min_lag + int(np.argmax(autocorrelation[min_lag : max_lag + 1]))) / frame_rate
            else:
                beat_period = 0.0
        tempo = 60.0 / beat_period if beat_period > 0 else 0.0
        if tempo > 0:
            anchor = float(onset_times[0]) if onset_times.size else 0.0
            beat_times = np.arange(anchor, duration + beat_period / 2, beat_period)
        else:
            beat_times = np.array([], dtype=float)

    bucket_count = min(500, max(1, samples.size // 128))
    buckets = np.array_split(np.abs(samples), bucket_count)
    waveform_values = np.array([float(bucket.max()) if bucket.size else 0.0 for bucket in buckets])
    if peak > 0:
        waveform_values /= peak
    waveform_times = np.linspace(0, duration, num=waveform_values.size, endpoint=False)

    analysis = MusicAnalysis(
        duration_seconds=round(duration, 4),
        tempo_bpm=round(max(tempo, 0.0), 3),
        beat_timestamps=[round(float(value), 4) for value in beat_times if 0 <= value <= duration],
        onset_timestamps=[round(float(value), 4) for value in onset_times if 0 <= value <= duration],
        waveform=_sample_series(waveform_values, waveform_times),
        rms_energy=_sample_series(rms, rms_times),
        processing_latency_seconds=round(time.perf_counter() - started, 4),
        is_silent=is_silent,
    )
    analysis.music_cues = detect_music_cues(analysis)
    analysis.processing_latency_seconds = round(time.perf_counter() - started, 4)
    return analysis

