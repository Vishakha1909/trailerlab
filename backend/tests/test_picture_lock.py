import os
import shutil
import subprocess

import pytest

from fastapi import HTTPException

from app.config import Settings
from app.database import Repository, utcnow
from app.main import create_timeline_render
from app.media import probe_media
from app.picture_lock import apply_picture_lock
from app.schemas import (
    AspectRatio, MediaAsset, MultiTrackTimeline, PictureLock, RenderResult, RequiredClosingClip,
    TimelineClip, TimelineRenderRequest, TitleCard, ValidationReport,
)
from app.validation import transition_aware_duration, validate_multitrack_timeline


def saved_render() -> RenderResult:
    clips = [
        TimelineClip(source_asset_id="film", source_start_seconds=0, source_end_seconds=2, order=0),
        TimelineClip(source_asset_id="film", source_start_seconds=2, source_end_seconds=4, order=1),
    ]
    timeline = MultiTrackTimeline(video_track=clips, title_cards=[
        TitleCard(id="old", text="Old title", start_seconds=3, end_seconds=4, placement="closing"),
    ])
    settings = TimelineRenderRequest(asset_id="film", multi_track_timeline=timeline)
    return RenderResult(
        id="saved", asset_id="film", status="completed", output_url="/media/outputs/saved.mp4",
        timeline=clips, multi_track_timeline=timeline, render_settings=settings,
        validation=ValidationReport(passed=True, checks=[]), trace=[], created_at=utcnow(),
    )


def test_lock_uses_saved_picture_and_new_soundtrack():
    anchor = saved_render()
    request = TimelineRenderRequest(
        asset_id="film", soundtrack_id="new", aspect_ratio=AspectRatio.PORTRAIT,
        clips=[anchor.timeline[-1]], picture_lock=PictureLock(render_id=anchor.id),
    )
    result = apply_picture_lock(request, anchor)
    assert result.aspect_ratio == AspectRatio.LANDSCAPE
    assert result.multi_track_timeline.video_track == anchor.timeline
    assert result.multi_track_timeline.title_cards == anchor.multi_track_timeline.title_cards
    assert result.multi_track_timeline.soundtrack_track.soundtrack_id == "new"


def locked_ending_request(anchor: RenderResult, end: float = 1.5) -> TimelineRenderRequest:
    return TimelineRenderRequest(asset_id="film", picture_lock=PictureLock(
        render_id=anchor.id, closing_clip=RequiredClosingClip(
            source_asset_id="artwork", source_start_seconds=0, source_end_seconds=end,
        ),
    ))


def test_required_ending_preserves_prefix_and_run_time():
    anchor = saved_render()
    timeline = apply_picture_lock(locked_ending_request(anchor), anchor).multi_track_timeline
    first, shortened, ending = timeline.video_track
    assert first == anchor.timeline[0]
    assert (shortened.source_start_seconds, shortened.source_end_seconds) == (2, 2.5)
    assert (ending.source_asset_id, ending.source_start_seconds, ending.source_end_seconds) == ("artwork", 0, 1.5)
    assert ending.source_audio_policy == "mute_source_audio"
    assert transition_aware_duration(timeline.video_track) == 4
    assert timeline.title_cards == []
    assert len(anchor.multi_track_timeline.title_cards) == 1
    assert validate_multitrack_timeline(timeline, 4, None, additional_source_durations={"artwork": 2})[0].passed
    assert not validate_multitrack_timeline(timeline, 4, None, additional_source_durations={"artwork": 1})[0].passed


@pytest.mark.skipif(os.environ.get("RUN_MEDIA_INTEGRATION") != "1", reason="Requires real FFmpeg rendering")
def test_locked_ending_uses_external_source_in_mp4(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg
    settings = Settings(data_dir=tmp_path)
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    repository = Repository(settings.database_path)
    repository.initialize()
    anchor = saved_render()
    for asset_id, color, duration in (("film", "red", 4), ("artwork", "blue", 2)):
        path = tmp_path / f"{asset_id}.mp4"
        subprocess.run([
            ffmpeg, "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r=24:d={duration}",
            "-c:v", "libx264", str(path),
        ], check=True, capture_output=True)
        repository.add_asset(MediaAsset(
            id=asset_id, original_name=path.name, media_url=f"/media/uploads/{path.name}",
            metadata=probe_media(path, settings.ffprobe_binary), created_at=utcnow(),
        ), path)
    repository.save_render(anchor)
    with pytest.raises(HTTPException) as error:
        create_timeline_render(locked_ending_request(anchor, end=2.25), settings, repository)
    assert error.value.status_code == 422
    rendered = create_timeline_render(locked_ending_request(anchor), settings, repository)
    assert rendered.validation.passed
    assert repository.get_render(rendered.id).render_settings.picture_lock == locked_ending_request(anchor).picture_lock
    result = settings.output_dir / f"{rendered.id}.mp4"
    for time, channel in (("1", 0), ("3", 2)):
        rgb = subprocess.check_output([
            ffmpeg, "-v", "error", "-ss", time, "-i", str(result), "-frames:v", "1",
            "-vf", "scale=1:1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
        ])
        assert len(rgb) == 3
        assert rgb[channel] > 190
