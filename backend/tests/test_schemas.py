import pytest
from pydantic import ValidationError

from app.schemas import RenderRequest, TimelineClip


def test_timeline_clip_requires_forward_time() -> None:
    with pytest.raises(ValidationError):
        TimelineClip(source_asset_id="a", source_start_seconds=5, source_end_seconds=5)


def test_render_request_bounds_duration() -> None:
    with pytest.raises(ValidationError):
        RenderRequest(asset_id="a", duration_seconds=61)

