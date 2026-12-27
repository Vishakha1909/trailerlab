from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    data_dir: Path = Path("backend/data")
    ffmpeg_binary: str = "ffmpeg"
    ffprobe_binary: str = "ffprobe"
    frontend_origin: str = "http://localhost:5173"
    frontend_dir: Path | None = None
    studio_auth_enabled: bool = True
    studio_password: str | None = None
    require_studio_password: bool = False
    hosted_inference_enabled: bool = True
    max_upload_mb: int = 500
    model_provider: str = "openai_compatible"
    model_api_key: str | None = None
    model_endpoint: str = "https://api.openai.com/v1"
    vision_model: str = "gpt-6-luna"
    planner_model: str = "gpt-6-sol"
    critique_model: str = "gpt-6-sol"
    transcription_provider: str = "openai_compatible"
    transcription_api_key: str | None = None
    transcription_endpoint: str = "https://api.openai.com/v1"
    transcription_model: str = "whisper-1"
    provider_timeout_seconds: float = 120
    provider_max_retries: int = 2
    planner_max_steps: int = 8
    job_worker_count: int = 2
    model_input_cost_per_million: float | None = None
    model_output_cost_per_million: float | None = None
    transcription_cost_per_minute: float | None = None

    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="", case_sensitive=False, extra="ignore"
    )

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def output_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def frame_dir(self) -> Path:
        return self.data_dir / "frames"

    @property
    def music_dir(self) -> Path:
        return self.data_dir / "music"

    @property
    def transcript_dir(self) -> Path:
        return self.data_dir / "transcripts"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "trailerlab.db"

    def ensure_directories(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        self.music_dir.mkdir(parents=True, exist_ok=True)
        self.transcript_dir.mkdir(parents=True, exist_ok=True)

    @property
    def resolved_model_api_key(self) -> str | None:
        import os

        if not self.hosted_inference_enabled:
            return None
        return self.model_api_key or os.getenv("OPENAI_API_KEY")

    @property
    def resolved_transcription_api_key(self) -> str | None:
        import os

        if not self.hosted_inference_enabled:
            return None
        return self.transcription_api_key or self.model_api_key or os.getenv("OPENAI_API_KEY")


@lru_cache
def get_settings() -> Settings:
    return Settings()

