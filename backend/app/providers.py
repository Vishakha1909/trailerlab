import base64
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import Settings
from .schemas import ModelUsage, ShotObservation, ShotSegment


class ProviderError(RuntimeError):
    """A hosted provider request failed explicitly."""


class MissingProviderKey(ProviderError):
    pass


class InvalidProviderOutput(ProviderError):
    pass


class VisionObservationPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    visible_entities: list[str] = Field(max_length=20)
    setting: str = Field(min_length=1, max_length=500)
    observable_actions: list[str] = Field(max_length=12)
    visual_mood: list[str] = Field(max_length=10)
    intensity: float = Field(ge=0, le=1)
    narrative_functions: list[str] = Field(max_length=8)
    confidence: float = Field(ge=0, le=1)
    uncertainty: str | None = Field(max_length=500)


@dataclass
class FunctionCall:
    call_id: str
    name: str
    arguments: str


@dataclass
class ModelTurn:
    response_id: str
    function_calls: list[FunctionCall]
    output_text: str
    usage: ModelUsage
    latency_seconds: float


class PlanningProvider(Protocol):
    provider_name: str
    model: str

    def planner_turn(
        self,
        *,
        instructions: str,
        tools: list[dict[str, object]],
        initial_input: str | None = None,
        previous_response_id: str | None = None,
        tool_outputs: list[dict[str, object]] | None = None,
    ) -> ModelTurn: ...


def merge_usage(first: ModelUsage, second: ModelUsage) -> ModelUsage:
    return ModelUsage(
        input_tokens=first.input_tokens + second.input_tokens,
        output_tokens=first.output_tokens + second.output_tokens,
        total_tokens=first.total_tokens + second.total_tokens,
        estimated_cost_usd=(
            round((first.estimated_cost_usd or 0) + (second.estimated_cost_usd or 0), 8)
            if first.estimated_cost_usd is not None or second.estimated_cost_usd is not None
            else None
        ),
    )


class OpenAICompatibleProvider:
    provider_name = "openai_compatible"

    def __init__(self, settings: Settings, model: str | None = None):
        self.settings = settings
        self.provider_name = settings.model_provider
        self.api_key = settings.resolved_model_api_key
        self.endpoint = settings.model_endpoint.rstrip("/")
        self.model = model or settings.planner_model
        if not settings.hosted_inference_enabled:
            raise MissingProviderKey("Hosted AI generation is disabled in this studio.")
        if not self.api_key:
            raise MissingProviderKey(
                "Hosted model inference is not configured. Set MODEL_API_KEY or OPENAI_API_KEY."
            )

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _post(self, path: str, payload: dict[str, object]) -> tuple[dict[str, object], float]:
        last_error: Exception | None = None
        for attempt in range(self.settings.provider_max_retries + 1):
            started = time.perf_counter()
            try:
                with httpx.Client(timeout=self.settings.provider_timeout_seconds) as client:
                    response = client.post(f"{self.endpoint}/{path.lstrip('/')}", headers=self._headers(), json=payload)
                latency = time.perf_counter() - started
                if response.status_code >= 400:
                    detail = response.text[:1500]
                    if response.status_code not in {408, 409, 429} and response.status_code < 500:
                        raise ProviderError(f"Provider returned HTTP {response.status_code}: {detail}")
                    raise httpx.HTTPStatusError(detail, request=response.request, response=response)
                data = response.json()
                if not isinstance(data, dict):
                    raise InvalidProviderOutput("Provider response was not a JSON object.")
                return data, latency
            except ProviderError:
                raise
            except (httpx.HTTPError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt >= self.settings.provider_max_retries:
                    break
                time.sleep(0.25 * (attempt + 1))
        raise ProviderError(f"Provider request failed after bounded retries: {last_error}")

    def _usage(self, data: dict[str, object]) -> ModelUsage:
        raw = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        assert isinstance(raw, dict)
        input_tokens = int(raw.get("input_tokens", 0) or 0)
        output_tokens = int(raw.get("output_tokens", 0) or 0)
        estimated_cost = None
        if (
            self.settings.model_input_cost_per_million is not None
            and self.settings.model_output_cost_per_million is not None
        ):
            estimated_cost = round(
                input_tokens * self.settings.model_input_cost_per_million / 1_000_000
                + output_tokens * self.settings.model_output_cost_per_million / 1_000_000,
                8,
            )
        return ModelUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=int(raw.get("total_tokens", input_tokens + output_tokens) or 0),
            estimated_cost_usd=estimated_cost,
        )

    @staticmethod
    def _output_text(data: dict[str, object]) -> str:
        direct = data.get("output_text")
        if isinstance(direct, str):
            return direct
        texts: list[str] = []
        for item in data.get("output", []) if isinstance(data.get("output"), list) else []:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            for content in item.get("content", []) if isinstance(item.get("content"), list) else []:
                if isinstance(content, dict) and content.get("type") == "output_text" and isinstance(content.get("text"), str):
                    texts.append(content["text"])
        return "\n".join(texts)

    def analyze_shot(self, frame_path: Path, shot: ShotSegment) -> tuple[ShotObservation, ModelUsage, float]:
        frames = [(shot.representative_time_seconds, frame_path)]
        for sample in shot.additional_frames:
            sample_path = (frame_path.parent / Path(sample.frame_url).name).resolve()
            if sample_path.parent == frame_path.parent.resolve() and sample_path.is_file():
                frames.append((sample.time_seconds, sample_path))
        images = []
        for timestamp, image_path in sorted(frames):
            mime = "image/jpeg" if image_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
            encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
            images.extend([
                {"type": "input_text", "text": f"Source frame at {timestamp:.3f}s."},
                {"type": "input_image", "image_url": f"data:{mime};base64,{encoded}", "detail": "low"},
            ])
        schema = VisionObservationPayload.model_json_schema()
        payload: dict[str, object] = {
            "model": self.settings.vision_model,
            "instructions": (
                "Describe directly visible evidence in these timestamped frames from one shot. "
                "Use differences across frames as evidence of action only when visibly established. "
                "Do not infer identities, relationships, plot twists, off-screen events, or protected traits. "
                "Use uncertainty when the images are ambiguous. Return the required JSON schema."
            ),
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                f"Analyze shot {shot.index + 1}, source time {shot.start_seconds:.3f}-"
                                f"{shot.end_seconds:.3f}s. Brightness={shot.brightness:.3f}, "
                                f"motion={shot.motion_intensity:.3f}."
                            ),
                        },
                        *images,
                    ],
                }
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "shot_observation",
                    "strict": True,
                    "schema": schema,
                }
            },
        }
        data, latency = self._post("responses", payload)
        try:
            semantic = VisionObservationPayload.model_validate_json(self._output_text(data))
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            raise InvalidProviderOutput(f"Vision model returned invalid structured output: {exc}") from exc
        return (
            ShotObservation(
                shot_id=shot.id,
                start_seconds=shot.start_seconds,
                end_seconds=shot.end_seconds,
                frame_url=shot.frame_url,
                **semantic.model_dump(),
            ),
            self._usage(data),
            latency,
        )

    def planner_turn(
        self,
        *,
        instructions: str,
        tools: list[dict[str, object]],
        initial_input: str | None = None,
        previous_response_id: str | None = None,
        tool_outputs: list[dict[str, object]] | None = None,
    ) -> ModelTurn:
        payload: dict[str, object] = {
            "model": self.model,
            "instructions": instructions,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": True,
        }
        if previous_response_id:
            payload["previous_response_id"] = previous_response_id
            payload["input"] = tool_outputs or []
        else:
            payload["input"] = initial_input or "Plan the trailer using the available evidence tools."
        data, latency = self._post("responses", payload)
        calls: list[FunctionCall] = []
        output = data.get("output", [])
        if isinstance(output, list):
            for item in output:
                if isinstance(item, dict) and item.get("type") == "function_call":
                    if not all(isinstance(item.get(key), str) for key in ("call_id", "name", "arguments")):
                        raise InvalidProviderOutput("Provider returned a malformed function call.")
                    calls.append(FunctionCall(item["call_id"], item["name"], item["arguments"]))
        response_id = data.get("id")
        if not isinstance(response_id, str) or not response_id:
            raise InvalidProviderOutput("Provider response is missing an id.")
        return ModelTurn(
            response_id=response_id,
            function_calls=calls,
            output_text=self._output_text(data),
            usage=self._usage(data),
            latency_seconds=latency,
        )

