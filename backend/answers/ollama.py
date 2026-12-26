"""Native local Ollama API with schemas, bounded output and no cloud fallback."""

import json

import httpx
from pydantic import ValidationError

from backend.answers.models import DraftAnswer, GenerationFailed, GenerationUnavailable, TokenUsage
from backend.config import Settings


class OllamaGenerator:
    def __init__(self, settings: Settings, *, client=None):
        self.settings = settings
        self.client = client or httpx.Client(
            base_url=settings.ollama_url,
            timeout=httpx.Timeout(
                settings.generation_timeout_seconds,
                connect=min(5, settings.generation_timeout_seconds),
            ),
            trust_env=False,
        )

    def close(self):
        self.client.close()

    def generate(self, system_prompt: str, user_payload: str):
        return self.generate_structured(system_prompt, user_payload, DraftAnswer)

    def generate_structured(self, system_prompt: str, user_payload: str, schema):
        json_schema = schema.model_json_schema()
        try:
            response = self.client.post(
                "/api/chat",
                json={
                    "model": self.settings.ollama_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Return only JSON matching this schema:\n"
                            + json.dumps(json_schema)
                            + "\n\n"
                            + system_prompt,
                        },
                        {"role": "user", "content": user_payload},
                    ],
                    "format": json_schema,
                    "stream": False,
                    "think": self.settings.ollama_thinking,
                    "keep_alive": "5m",
                    "options": {
                        "temperature": 0,
                        "seed": 42,
                        "num_ctx": self.settings.ollama_context_tokens,
                        "num_predict": self.settings.answer_max_output_tokens,
                    },
                },
            )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise GenerationFailed("Local model timed out; no result was returned", 504) from exc
        except httpx.ConnectError as exc:
            raise GenerationUnavailable("Start Ollama locally and retry the request") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise GenerationUnavailable(
                    "Local model is not installed; pull the configured Ollama model first"
                ) from exc
            raise GenerationFailed("Local model server failed; check Ollama locally", 502) from exc
        except httpx.HTTPError as exc:
            raise GenerationFailed("Local model connection failed", 502) from exc
        try:
            data = response.json()
            if not isinstance(data, dict):
                raise GenerationFailed("Local model returned invalid structured output", 502)
            if data.get("error") or not data.get("done") or data.get("done_reason") != "stop":
                raise GenerationFailed("Local model returned an incomplete result", 502)
            result = schema.model_validate_json(data["message"]["content"])
            usage = TokenUsage(
                input_tokens=data.get("prompt_eval_count"), output_tokens=data.get("eval_count")
            )
            if (
                usage.output_tokens is not None
                and usage.output_tokens > self.settings.answer_max_output_tokens
            ):
                raise GenerationFailed("Local model exceeded its output-token limit", 502)
            if (
                usage.input_tokens is not None
                and usage.input_tokens >= self.settings.ollama_context_tokens
            ):
                raise GenerationFailed(
                    "Local model context limit reached; reduce supplied context", 502
                )
            return result, usage, f"ollama/{data['model']}"
        except (ValueError, KeyError, TypeError, ValidationError) as exc:
            raise GenerationFailed("Local model returned invalid structured output", 502) from exc
