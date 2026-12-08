import re
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from .audio_mix import measure_integrated_loudness
from .database import utcnow
from .media import MediaToolError, probe_media, require_binary
from .schemas import MusicAnalysis, OutputShotEvidence, RenderEvidence, RenderFrameEvidence, RenderResult, SourceAudioPolicy, Transcript
from .video_analysis import analyze_video


def _peak_audio(path: Path, ffmpeg_binary: str) -> float | None:
    binary = require_binary(ffmpeg_binary)
    result = subprocess.run(
        [binary, "-hide_banner", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, timeout=180, check=False,
    )
    match = re.search(r"max_volume:\s*(-?[0-9.]+) dB", result.stderr)
    return float(match.group(1)) if match else None


def _intentional(render: RenderResult, timestamp: float) -> bool:
    timeline = render.multi_track_timeline
    if timeline is None:
        return False
    if any(card.start_seconds - 0.05 <= timestamp <= card.end_seconds + 0.05 for card in timeline.title_cards):
        return True
    cursor = 0.0
    for clip in sorted(timeline.video_track, key=lambda value: value.order):
        transition = clip.transition_to_next
        if transition.kind.value in {"fade_to_black", "fade_from_black"}:
            if cursor + clip.duration_seconds - transition.duration_seconds <= timestamp <= cursor + clip.duration_seconds + transition.duration_seconds:
                return True
        cursor += clip.duration_seconds
        if transition.kind.value == "cross_dissolve":
            cursor -= transition.duration_seconds
    return False


def extract_render_evidence(
    render: RenderResult,
    output_path: Path,
    frame_root: Path,
    ffmpeg_binary: str,
    ffprobe_binary: str,
    *,
    sample_count: int = 9,
    transcript: Transcript | None = None,
    music: MusicAnalysis | None = None,
) -> RenderEvidence:
    started = time.perf_counter()
    metadata = probe_media(output_path, ffprobe_binary)
    evidence_id = uuid4().hex
    destination = frame_root / f"render-{render.id}"
    destination.mkdir(parents=True, exist_ok=True)
    analysis = analyze_video(
        f"render-{render.id}", output_path, metadata.duration_seconds, frame_root, ffmpeg_binary
    )
    capture = cv2.VideoCapture(str(output_path))
    timestamps = np.linspace(0.05, max(0.05, metadata.duration_seconds - 0.05), num=max(2, sample_count))
    frames: list[np.ndarray] = []
    samples: list[RenderFrameEvidence] = []
    previous_gray: np.ndarray | None = None
    try:
        for index, timestamp in enumerate(timestamps):
            capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000)
            ok, frame = capture.read()
            if not ok:
                continue
            scaled_width = 320
            scaled_height = max(2, round(frame.shape[0] * scaled_width / frame.shape[1]))
            scaled = cv2.resize(frame, (scaled_width, scaled_height))
            path = destination / f"sample-{index:02d}.jpg"
            cv2.imwrite(str(path), scaled)
            gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
            brightness = float(gray.mean() / 255)
            frozen = previous_gray is not None and float(cv2.absdiff(previous_gray, gray).mean() / 255) < 0.003
            black = brightness < 0.035
            intentional = _intentional(render, float(timestamp))
            samples.append(
                RenderFrameEvidence(
                    timestamp_seconds=round(float(timestamp), 3),
                    frame_url=f"/media/frames/render-{render.id}/sample-{index:02d}.jpg",
                    brightness=round(brightness, 4), frozen_from_previous=frozen,
                    black_frame=black, intentional=intentional,
                )
            )
            frames.append(scaled)
            previous_gray = gray
    finally:
        capture.release()
    contact_url = None
    if frames:
        target_height = max(frame.shape[0] for frame in frames)
        normalized = [cv2.copyMakeBorder(frame, 0, target_height - frame.shape[0], 0, 0, cv2.BORDER_CONSTANT) for frame in frames]
        columns = 3
        rows = []
        for offset in range(0, len(normalized), columns):
            row = normalized[offset:offset + columns]
            while len(row) < columns:
                row.append(np.zeros_like(normalized[0]))
            rows.append(cv2.hconcat(row))
        sheet = cv2.vconcat(rows)
        sheet_path = destination / "contact-sheet.jpg"
        cv2.imwrite(str(sheet_path), sheet)
        contact_url = f"/media/frames/render-{render.id}/contact-sheet.jpg"
    timeline = render.multi_track_timeline
    clips = timeline.video_track if timeline else render.timeline
    shot_ids = [clip.shot_id for clip in clips if clip.shot_id]
    unique_shots = len(set(shot_ids)) if shot_ids else None
    repeats = len(shot_ids) - unique_shots if unique_shots is not None else None
    subtitle_cues = timeline.subtitle_track.cues if timeline and timeline.subtitle_track else []
    subtitle_violations = sum(
        cue.end_seconds > metadata.duration_seconds + 0.05 or cue.start_seconds < 0
        for cue in subtitle_cues
    )
    mappings = []
    output_cursor = 0.0
    for index, clip in enumerate(sorted(clips, key=lambda item: item.order)):
        mappings.append(
            {
                "output_order": clip.order, "output_start_seconds": round(output_cursor, 3),
                "output_end_seconds": round(output_cursor + clip.duration_seconds, 3),
                "source_asset_id": clip.source_asset_id, "shot_id": clip.shot_id,
                "source_start_seconds": clip.source_start_seconds,
                "source_end_seconds": clip.source_end_seconds,
            }
        )
        output_cursor += clip.duration_seconds
        if index < len(clips) - 1 and clip.transition_to_next.kind.value == "cross_dissolve":
            output_cursor -= clip.transition_to_next.duration_seconds
    output_shots = [
        OutputShotEvidence(
            start_seconds=shot.start_seconds, end_seconds=shot.end_seconds,
            duration_seconds=shot.duration_seconds, frame_url=shot.frame_url,
        )
        for shot in analysis.shots
    ]
    loudness = measure_integrated_loudness(output_path, ffmpeg_binary) if metadata.has_audio else None
    retained = None
    if timeline is not None:
        retained = len(timeline.dialogue_track)
    elif transcript is not None and clips:
        keep_audio = render.render_settings is None or render.render_settings.preserve_source_audio
        retained = len({
            segment.id for clip in clips for segment in transcript.segments
            if keep_audio and metadata.has_audio
            and clip.source_audio_policy != SourceAudioPolicy.MUTE_SOURCE_AUDIO
            and (clip.source_audio_policy != SourceAudioPolicy.PRESERVE_SELECTED_DIALOGUE
                 or segment.id in clip.selected_dialogue_segment_ids)
            and clip.source_start_seconds <= segment.start_seconds
            and clip.source_end_seconds >= segment.end_seconds
        })
    beat_error = None
    if music and music.beat_timestamps:
        track = timeline.soundtrack_track if timeline else None
        start = track.timeline_start_seconds if track else 0
        end = min(metadata.duration_seconds, track.timeline_end_seconds or metadata.duration_seconds) if track else metadata.duration_seconds
        loops = max(1, int((end - start) / music.duration_seconds) + 1) if track is None or track.loop else 1
        beats = [
            start + loop * music.duration_seconds + beat
            for loop in range(loops) for beat in music.beat_timestamps
            if start + loop * music.duration_seconds + beat < end
        ]
        cuts = [shot.start_seconds for shot in output_shots[1:] if start <= shot.start_seconds < end]
        if beats and cuts:
            beat_error = round(sum(min(abs(cut - beat) for beat in beats) for cut in cuts) / len(cuts), 4)
    black = [sample for sample in samples if sample.black_frame]
    frozen = [sample for sample in samples if sample.frozen_from_previous]
    return RenderEvidence(
        id=evidence_id, render_id=render.id, duration_seconds=metadata.duration_seconds,
        width=metadata.width, height=metadata.height,
        aspect_ratio=round(metadata.width / metadata.height, 4), has_audio=metadata.has_audio,
        integrated_loudness_lufs=loudness,
        peak_audio_db=_peak_audio(output_path, ffmpeg_binary) if metadata.has_audio else None,
        sampled_frames=samples, contact_sheet_url=contact_url, output_shots=output_shots,
        shot_count=len(output_shots),
        mean_shot_duration_seconds=round(sum(item.duration_seconds for item in output_shots) / len(output_shots), 4),
        unique_source_shots=unique_shots, repeated_source_clips=repeats,
        source_diversity_ratio=round(unique_shots / len(shot_ids), 4) if shot_ids else None,
        black_frame_count=len(black), frozen_frame_count=len(frozen),
        unintended_black_frame_count=sum(not item.intentional for item in black),
        unintended_frozen_frame_count=sum(not item.intentional for item in frozen),
        dialogue_segments_retained=retained,
        subtitle_cue_count=len(subtitle_cues), subtitle_timing_violations=subtitle_violations,
        beat_alignment_error_seconds=beat_error,
        source_mappings=mappings,
        processing_latency_seconds=round(time.perf_counter() - started, 4), created_at=utcnow(),
    )
