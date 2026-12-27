import math
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import httpx

from .config import Settings
from .database import utcnow
from .media import MediaToolError, require_binary
from .providers import MissingProviderKey, ProviderError
from .schemas import Transcript, TranscriptSegment


def extract_transcription_audio(
    source: Path,
    destination: Path,
    ffmpeg_binary: str,
) -> None:
    binary = require_binary(ffmpeg_binary)
    result = subprocess.run(
        [
            binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "48k",
            str(destination),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if result.returncode != 0 or not destination.is_file() or destination.stat().st_size == 0:
        destination.unlink(missing_ok=True)
        raise MediaToolError(f"Audio extraction for transcription failed: {result.stderr.strip()[-1200:]}")


def parse_transcription_response(
    asset_id: str,
    data: dict[str, object],
    provider: str,
    model: str,
    latency_seconds: float,
    cost_per_minute: float | None = None,
    requested_language: str = "auto",
) -> Transcript:
    raw_segments = data.get("segments", [])
    if not isinstance(raw_segments, list):
        raise ProviderError("Transcription provider returned invalid segments.")
    cleaned: list[tuple[float, float, str, float | None]] = []
    for raw in raw_segments:
        if not isinstance(raw, dict):
            continue
        text = str(raw.get("text", "")).strip()
        if not text or float(raw.get("no_speech_prob", 0) or 0) >= 0.8:
            continue
        try:
            start = float(raw["start"])
            end = float(raw["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError("Transcription segment is missing valid timestamps.") from exc
        if start < 0 or end <= start:
            raise ProviderError("Transcription segment has an invalid timestamp range.")
        avg_logprob = raw.get("avg_logprob")
        confidence = None
        if isinstance(avg_logprob, (int, float)):
            confidence = round(min(max(math.exp(float(avg_logprob)), 0), 1), 4)
        cleaned.append((start, end, text, confidence))

    segments: list[TranscriptSegment] = []
    for index, (start, end, text, confidence) in enumerate(cleaned):
        next_start = cleaned[index + 1][0] if index + 1 < len(cleaned) else None
        sentence_complete = text.rstrip().endswith(
            (".", "?", "!", "…", "。", "？", "！", "؟", "।")
        )
        gap_after = (next_start - end) if next_start is not None else 1.0
        segments.append(
            TranscriptSegment(
                id=uuid4().hex,
                start_seconds=round(start, 3),
                end_seconds=round(end, 3),
                text=text,
                confidence=confidence,
                sentence_complete=sentence_complete,
                cut_safe_after=sentence_complete or gap_after >= 0.35,
            )
        )
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    assert isinstance(usage, dict)
    usage_seconds = float(usage["seconds"]) if isinstance(usage.get("seconds"), (int, float)) else None
    full_text = str(data.get("text", "")).strip() or " ".join(segment.text for segment in segments)
    language = str(data.get("language", "en"))
    return Transcript(
        asset_id=asset_id,
        language=language,
        requested_language=requested_language,
        provider=provider,
        model=model,
        full_text=full_text,
        has_speech=bool(segments),
        segments=segments,
        processing_latency_seconds=round(latency_seconds, 4),
        usage_seconds=usage_seconds,
        estimated_cost_usd=(
            round(usage_seconds / 60 * cost_per_minute, 8)
            if usage_seconds is not None and cost_per_minute is not None
            else None
        ),
        created_at=utcnow(),
    )


def empty_transcript(asset_id: str) -> Transcript:
    return Transcript(
        asset_id=asset_id,
        language="en",
        requested_language="auto",
        provider="not_required",
        model="none",
        full_text="",
        has_speech=False,
        segments=[],
        processing_latency_seconds=0,
        usage_seconds=0,
        estimated_cost_usd=0,
        created_at=utcnow(),
    )


class OpenAICompatibleTranscriber:
    provider_name = "openai_compatible"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider_name = settings.transcription_provider
        self.api_key = settings.resolved_transcription_api_key
        self.endpoint = settings.transcription_endpoint.rstrip("/")
        self.model = settings.transcription_model
        if not settings.hosted_inference_enabled:
            raise MissingProviderKey("Hosted AI generation is disabled in this studio.")
        if not self.api_key:
            raise MissingProviderKey(
                "Timestamped transcription is not configured. Set TRANSCRIPTION_API_KEY, MODEL_API_KEY, or OPENAI_API_KEY."
            )

    def _request(
        self,
        audio_path: Path,
        route: str,
        language: str,
    ) -> tuple[dict[str, object], float]:
        started = time.perf_counter()
        with audio_path.open("rb") as audio, httpx.Client(
            timeout=self.settings.provider_timeout_seconds
        ) as client:
            form = {
                "model": self.model,
                "response_format": "verbose_json",
                "timestamp_granularities[]": "segment",
            }
            if route == "transcriptions" and language.lower() != "auto":
                form["language"] = language
            response = client.post(
                f"{self.endpoint}/audio/{route}",
                headers={"Authorization": f"Bearer {self.api_key}"},
                data=form,
                files={"file": (audio_path.name, audio, "audio/mpeg")},
            )
        latency = time.perf_counter() - started
        if response.status_code >= 400:
            detail = response.text[:1500]
            if response.status_code not in {408, 409, 429} and response.status_code < 500:
                raise ProviderError(
                    f"Transcription provider returned HTTP {response.status_code}: {detail}"
                )
            raise httpx.HTTPStatusError(detail, request=response.request, response=response)
        data = response.json()
        if not isinstance(data, dict):
            raise ProviderError("Transcription provider returned a non-object response.")
        return data, latency

    def transcribe(
        self,
        asset_id: str,
        audio_path: Path,
        language: str = "auto",
        translate_to_english: bool = False,
    ) -> Transcript:
        last_error: Exception | None = None
        for attempt in range(self.settings.provider_max_retries + 1):
            try:
                data, latency = self._request(audio_path, "transcriptions", language)
                transcript = parse_transcription_response(
                    asset_id,
                    data,
                    self.provider_name,
                    self.model,
                    latency,
                    self.settings.transcription_cost_per_minute,
                    language,
                )
                if translate_to_english and transcript.has_speech and not transcript.language.lower().startswith("en"):
                    translated, translation_latency = self._request(audio_path, "translations", "auto")
                    translated_transcript = parse_transcription_response(
                        asset_id,
                        translated,
                        self.provider_name,
                        self.model,
                        translation_latency,
                        self.settings.transcription_cost_per_minute,
                        language,
                    )
                    for original, english in zip(transcript.segments, translated_transcript.segments):
                        original.translated_text = english.text
                    transcript.translated_language = "en"
                    transcript.translated_full_text = translated_transcript.full_text
                    transcript.processing_latency_seconds = round(
                        transcript.processing_latency_seconds + translation_latency, 4
                    )
                    if transcript.estimated_cost_usd is not None and translated_transcript.estimated_cost_usd is not None:
                        transcript.estimated_cost_usd = round(
                            transcript.estimated_cost_usd + translated_transcript.estimated_cost_usd, 8
                        )
                return transcript
            except ProviderError:
                raise
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                if attempt >= self.settings.provider_max_retries:
                    break
                time.sleep(0.25 * (attempt + 1))
        raise ProviderError(f"Transcription failed after bounded retries: {last_error}")

