import subprocess
import time
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from scenedetect import ContentDetector, SceneManager, open_video

from .database import utcnow
from .media import MediaToolError, require_binary
from .schemas import ShotFrameSample, ShotSegment, VideoAnalysis
from .shot_sampling import sample_shots_by_time


def _visual_features(source: Path, start: float, end: float) -> tuple[float, float, list[tuple[float, np.ndarray]]]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        return 0.0, 0.0, []
    margin = (end - start) * 0.12
    sample_times = np.linspace(start + margin, end - margin, num=4)
    frames: list[np.ndarray] = []
    samples: list[tuple[float, np.ndarray]] = []
    try:
        for timestamp in sample_times:
            capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000)
            ok, frame = capture.read()
            if ok:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                samples.append((float(timestamp), frame))
    finally:
        capture.release()
    if not frames:
        return 0.0, 0.0, []
    brightness = float(np.mean([frame.mean() for frame in frames]) / 255.0)
    if len(frames) < 2:
        return round(brightness, 4), 0.0, []
    motion = float(np.mean([cv2.absdiff(first, second).mean() for first, second in zip(frames, frames[1:])]) / 255.0)
    return round(brightness, 4), round(motion, 4), [samples[0], samples[-1]]


def _appearance_hash(frame_path: Path) -> str | None:
    image = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.std() < 12:
        return None
    thumbnail = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (thumbnail[:, 1:] > thumbnail[:, :-1]).reshape(-1)
    return np.packbits(bits).tobytes().hex()


def _extract_frame(source: Path, destination: Path, timestamp: float, ffmpeg_binary: str) -> None:
    binary = require_binary(ffmpeg_binary)
    result = subprocess.run(
        [
            binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{max(0, timestamp - 0.00001):.6f}",
            "-i",
            str(source),
            "-frames:v",
            "1",
            "-vf",
            "scale=480:-2:out_range=full,format=yuvj420p",
            "-q:v",
            "3",
            str(destination),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if result.returncode != 0 or not destination.is_file():
        raise MediaToolError(f"Representative frame extraction failed: {result.stderr.strip()[-1000:]}")


def analyze_video(
    asset_id: str,
    source: Path,
    duration_seconds: float,
    frame_dir: Path,
    ffmpeg_binary: str,
) -> VideoAnalysis:
    started = time.perf_counter()
    detector_name = "PySceneDetect ContentDetector(threshold=27)"
    try:
        video = open_video(str(source))
        frame_interval = 1 / video.frame_rate
        manager = SceneManager()
        manager.add_detector(ContentDetector(threshold=27.0, min_scene_len=12))
        manager.detect_scenes(video=video, show_progress=False)
        raw_scenes = manager.get_scene_list(start_in_scene=True)
        ranges = [(start.get_seconds(), end.get_seconds()) for start, end in raw_scenes]
    except Exception as exc:
        raise MediaToolError(f"Shot detection failed: {exc}") from exc

    if not ranges:
        detector_name += " + full-video fallback"
        ranges = [(0.0, duration_seconds)]
    if len(ranges) > 80:
        detector_name += f" + whole-film sample (80 of {len(ranges)} shots)"
        ranges = sample_shots_by_time(ranges, 80, lambda span: (span[0] + span[1]) / 2)
    analysis_frame_dir = frame_dir / asset_id
    analysis_frame_dir.mkdir(parents=True, exist_ok=True)
    shots: list[ShotSegment] = []
    for index, (raw_start, raw_end) in enumerate(ranges):
        start = max(0.0, min(float(raw_start), duration_seconds))
        end = max(start + 0.001, min(float(raw_end), duration_seconds))
        # A short final scene can contain just one decoded frame. Its midpoint
        # is after that frame's PTS and an accurate FFmpeg seek would return EOF.
        representative = max(start, min((start + end) / 2, end - frame_interval))
        filename = f"shot-{index:03d}.jpg"
        _extract_frame(source, analysis_frame_dir / filename, representative, ffmpeg_binary)
        brightness, motion, samples = _visual_features(source, start, end)
        additional_frames = []
        if end - start >= 3 or (end - start >= 1.2 and motion >= 0.08):
            for sample_index, (timestamp, frame) in enumerate(samples):
                name = f"shot-{index:03d}-sample-{sample_index}.jpg"
                height = max(1, round(480 * frame.shape[0] / frame.shape[1]))
                thumbnail = cv2.resize(frame, (480, height), interpolation=cv2.INTER_AREA)
                if cv2.imwrite(str(analysis_frame_dir / name), thumbnail):
                    additional_frames.append(ShotFrameSample(
                        time_seconds=round(timestamp, 3), frame_url=f"/media/frames/{asset_id}/{name}",
                    ))
        shots.append(
            ShotSegment(
                id=uuid4().hex,
                index=index,
                start_seconds=round(start, 3),
                end_seconds=round(end, 3),
                duration_seconds=round(end - start, 3),
                representative_time_seconds=round(representative, 3),
                frame_url=f"/media/frames/{asset_id}/{filename}",
                brightness=brightness,
                motion_intensity=motion,
                additional_frames=additional_frames,
                appearance_hash=_appearance_hash(analysis_frame_dir / filename),
            )
        )
    return VideoAnalysis(
        asset_id=asset_id,
        detector=detector_name,
        shot_count=len(shots),
        shots=shots,
        processing_latency_seconds=round(time.perf_counter() - started, 4),
        created_at=utcnow(),
    )

