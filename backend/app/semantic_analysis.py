import time
from pathlib import Path
from typing import Protocol

from .database import utcnow
from .providers import merge_usage
from .schemas import ModelUsage, SemanticVideoAnalysis, ShotObservation, ShotSegment, VideoAnalysis


class VisionProvider(Protocol):
    provider_name: str
    model: str

    def analyze_shot(self, frame_path: Path, shot: ShotSegment) -> tuple[ShotObservation, ModelUsage, float]: ...


def analyze_video_semantics(
    asset_id: str,
    structural_analysis: VideoAnalysis,
    frame_dir: Path,
    provider: VisionProvider,
) -> SemanticVideoAnalysis:
    started = time.perf_counter()
    observations: list[ShotObservation] = []
    usage = ModelUsage()
    for shot in structural_analysis.shots:
        frame_name = Path(shot.frame_url).name
        frame_path = (frame_dir / asset_id / frame_name).resolve()
        expected_parent = (frame_dir / asset_id).resolve()
        if frame_path.parent != expected_parent or not frame_path.is_file():
            raise FileNotFoundError(f"Representative frame for shot {shot.index + 1} was not found.")
        observation, call_usage, _ = provider.analyze_shot(frame_path, shot)
        if observation.shot_id != shot.id:
            raise ValueError("Vision provider observation provenance does not match the requested shot.")
        observations.append(observation)
        usage = merge_usage(usage, call_usage)
    return SemanticVideoAnalysis(
        asset_id=asset_id,
        provider=provider.provider_name,
        model=provider.model,
        observations=observations,
        processing_latency_seconds=round(time.perf_counter() - started, 4),
        usage=usage,
        created_at=utcnow(),
    )

