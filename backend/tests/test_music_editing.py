import os
import shutil
import subprocess

import numpy as np
import pytest

from app.database import utcnow
from app.renderer import render_multitrack_timeline
from app.music_sync import align_music_only_cuts
from app.schemas import (
    AgentTimelineClip, AspectRatio, CreativeBrief, MusicAnalysis, MusicCue, MultiTrackTimeline,
    ShotSegment, SoundtrackTrack, SourceAccent, SourceAudioPolicy, TimelineClip, TimeRange,
    Transcript, TranscriptSegment, VideoAnalysis,
)
from app.validation import (
    cut_to_beat_error, music_cue_checks, soundtrack_beat_times, source_accent_checks,
    transition_aware_duration, unique_shot_check, visual_similarity_warning,
)


def clip(order: int, shot_id: str, cue: str | None = None) -> TimelineClip:
    return TimelineClip(source_asset_id="film", source_start_seconds=order, source_end_seconds=order + 1,
                        order=order, shot_id=shot_id, music_cue_id=cue)


def test_cue_anchors_follow_soundtrack_placement_and_retrieval():
    cue = MusicCue(id="accent", kind="impact", time_seconds=0.6, start_seconds=0.5, end_seconds=0.8, change_db=8)
    music = MusicAnalysis(duration_seconds=3, tempo_bpm=0, onset_timestamps=[0.6], beat_timestamps=[],
                          waveform=[], rms_energy=[], processing_latency_seconds=0, music_cues=[cue])
    clips = [clip(0, "first"), clip(1, "second", cue.id)]
    track = SoundtrackTrack(soundtrack_id="music", timeline_start_seconds=0.4)
    assert music_cue_checks(clips, music, track, allowed_cue_ids={cue.id})[0].passed
    assert not music_cue_checks(clips, music, track, allowed_cue_ids=set())[0].passed
    assert not music_cue_checks(clips, music, track.model_copy(update={"timeline_start_seconds": 0}))[0].passed


def analyzed_shots() -> VideoAnalysis:
    shots = [ShotSegment(
        id=key, index=i, start_seconds=i, end_seconds=i + 1, duration_seconds=1,
        representative_time_seconds=i + 0.5, frame_url=f"/{key}.jpg",
        brightness=0.3, motion_intensity=0.1, appearance_hash=f"{i + 1:016x}",
    ) for i, key in enumerate(("first", "second"))]
    return VideoAnalysis(asset_id="film", detector="fixture", shot_count=2, shots=shots,
                         processing_latency_seconds=0, created_at=utcnow())


def test_music_only_cut_nudges_respect_score_offset_and_source_exclusions() -> None:
    shots = {shot.id: shot for shot in analyzed_shots().shots}
    clips = [
        AgentTimelineClip(**clip(index, shot).model_copy(update={
            "source_start_seconds": index + 0.08, "source_end_seconds": index + 0.92,
            "source_audio_policy": SourceAudioPolicy.MUTE_SOURCE_AUDIO,
        }).model_dump(), narrative_purpose="Build tension.", selection_evidence=[shot])
        for index, shot in enumerate(shots)
    ]
    music = MusicAnalysis(duration_seconds=2, tempo_bpm=120, onset_timestamps=[], beat_timestamps=[0.6],
                          waveform=[], rms_energy=[], processing_latency_seconds=0)
    track = SoundtrackTrack(soundtrack_id="music", timeline_start_seconds=0.3, loop=False)
    brief = CreativeBrief(duration_seconds=2, genre="action", min_clip_duration_seconds=0.7)
    synced = align_music_only_cuts(clips, shots, brief, music, track, set())
    beats = soundtrack_beat_times(music, 2, track)

    assert cut_to_beat_error(clips, beats) == pytest.approx(0.06)
    assert cut_to_beat_error(synced, beats) == 0
    assert transition_aware_duration(synced) == transition_aware_duration(clips)
    assert [item.shot_id for item in synced] == [item.shot_id for item in clips]

    blocked = brief.model_copy(update={"excluded_ranges": [TimeRange(start_seconds=0.95, end_seconds=1)]})
    assert align_music_only_cuts(clips, shots, blocked, music, track, set()) == clips

    impact = MusicCue(id="impact", kind="impact", time_seconds=0.47, start_seconds=0.37, end_seconds=0.57, change_db=8)
    with_impact = music.model_copy(update={"music_cues": [impact]})
    anchored = [clips[0], clips[1].model_copy(update={"music_cue_id": impact.id})]
    synced_to_impact = align_music_only_cuts(anchored, shots, brief, with_impact, track, {impact.id})
    assert synced_to_impact[0].duration_seconds == pytest.approx(0.77)
    assert align_music_only_cuts(anchored, shots, brief, with_impact, track, set()) == anchored


def test_distinct_shot_rule_and_approximate_similarity_are_separate():
    assert not unique_shot_check([clip(0, "first"), clip(1, "first")]).passed
    different_ids = [clip(0, "first"), clip(1, "second")]
    assert unique_shot_check(different_ids).passed
    assert visual_similarity_warning(different_ids, analyzed_shots())[0].name == "visually_similar_shots"


def test_source_accents_require_opt_in_and_speech_free_evidence():
    accent = SourceAccent(id="steps", shot_id="first", source_start_seconds=0.2,
                          source_end_seconds=0.6, timeline_start_seconds=1.3)
    timeline = MultiTrackTimeline(video_track=[clip(0, "first"), clip(1, "second")], source_accents=[accent])
    transcript = Transcript(asset_id="film", language="en", provider="fixture", model="fixture",
                            full_text="speech", has_speech=True, segments=[TranscriptSegment(
                                id="line", start_seconds=0.3, end_seconds=0.5, text="speech",
                                sentence_complete=True, cut_safe_after=True,
                            )], processing_latency_seconds=0, created_at=utcnow())
    silent = transcript.model_copy(update={"segments": [], "has_speech": False})
    assert source_accent_checks(timeline, analyzed_shots(), silent, allowed=True)[0].passed
    assert not source_accent_checks(timeline, analyzed_shots(), silent, allowed=False)[0].passed
    assert not source_accent_checks(timeline, analyzed_shots(), transcript, allowed=True)[0].passed
    assert not source_accent_checks(timeline, analyzed_shots(), None, allowed=True)[0].passed


@pytest.mark.skipif(os.environ.get("RUN_MEDIA_INTEGRATION") != "1", reason="Requires real FFmpeg")
def test_ffmpeg_mixes_source_accent_only_at_the_requested_time(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg
    source, score, output = (tmp_path / name for name in ("film.mp4", "score.wav", "mixed.mp4"))
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=black:s=320x180:r=24:d=2",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:v", "libx264", "-c:a", "aac",
                    "-shortest", str(source)], check=True, capture_output=True)
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=880:duration=2", str(score)],
                   check=True, capture_output=True)
    timeline = MultiTrackTimeline(
        video_track=[clip(0, "first"), clip(1, "second")],
        soundtrack_track=SoundtrackTrack(soundtrack_id="score", fade_in_seconds=0, fade_out_seconds=0),
        source_accents=[SourceAccent(id="accent", shot_id="first", source_start_seconds=0.15,
                                    source_end_seconds=0.75, timeline_start_seconds=1.1)],
    )
    render_multitrack_timeline(source, output, timeline, AspectRatio.LANDSCAPE, True, ffmpeg,
                              soundtrack=score, normalize_loudness=False)
    pcm = subprocess.check_output([ffmpeg, "-v", "error", "-i", str(output), "-map", "0:a:0",
                                   "-ac", "1", "-ar", "8000", "-f", "f32le", "-"])
    samples = np.frombuffer(pcm, dtype="<f4")

    def tone_frequency(start: float, frequency: int) -> float:
        window = samples[round(start * 8000):round((start + 0.2) * 8000)]
        kernel = np.exp(-2j * np.pi * frequency * np.arange(window.size) / 8000)
        return float(abs(np.dot(window, kernel)))

    assert tone_frequency(0.45, 880) > 5
    assert tone_frequency(1.25, 880) > 5
    assert tone_frequency(1.25, 440) > 5
    assert tone_frequency(0.45, 440) < 0.75
