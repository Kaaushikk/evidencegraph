"""Official API client: one bounded generation call, no tools or automatic retries."""

import logging

import openai

from backend.answers.models import DraftAnswer, GenerationFailed, GenerationUnavailable, TokenUsage
from backend.config import Settings

logger = logging.getLogger(__name__)


def create_generator(settings: Settings):
    if settings.generation_provider == "ollama":
        from backend.answers.ollama import OllamaGenerator

        return OllamaGenerator(settings)
    return OpenAIGenerator(settings)


class OpenAIGenerator:
    def __init__(self, settings: Settings, *, client=None):
        self.settings = settings
        if client is None:
            if (
                settings.openai_api_key is None
                or not settings.openai_api_key.get_secret_value().strip()
            ):
                raise GenerationUnavailable(
                    "Set EG_OPENAI_API_KEY in the local .env file and restart the API"
                )
            client = openai.OpenAI(
                api_key=settings.openai_api_key.get_secret_value(),
                base_url="https://api.openai.com/v1",
                timeout=settings.generation_timeout_seconds,
                max_retries=0,
            )
        self.client = client

    def close(self):
        self.client.close()

    def generate(
        self, system_prompt: str, user_payload: str
    ) -> tuple[DraftAnswer, TokenUsage, str]:
        return self.generate_structured(system_prompt, user_payload, DraftAnswer)

    def generate_structured(self, system_prompt: str, user_payload: str, schema):
        """Shared bounded transport for answers and structured research plans."""
        try:
            response = self.client.responses.parse(
                model=self.settings.answer_model,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_payload},
                ],
                text_format=schema,
                max_output_tokens=self.settings.answer_max_output_tokens,
                store=False,
            )
        except openai.APITimeoutError as exc:
            raise GenerationFailed("Model request timed out; no answer was returned", 504) from exc
        except openai.RateLimitError as exc:
            if exc.code in {"credit_balance_exhausted", "insufficient_quota"}:
                raise GenerationFailed(
                    "No model API credits are available; check API billing and spending limits", 429
                ) from exc
            raise GenerationFailed(
                "Model API quota or rate limit reached; check the provider dashboard", 429
            ) from exc
        except openai.AuthenticationError as exc:
            raise GenerationFailed(
                "Model API authentication failed; check the local API key", 503
            ) from exc
        except Exception as exc:
            logger.warning("Answer generation failed (%s)", type(exc).__name__)
            raise GenerationFailed("Model request failed; no answer was returned") from exc
        if response.status != "completed" or response.output_parsed is None:
            raise GenerationFailed("The model refused or returned an incomplete answer")
        usage = response.usage
        return (
            schema.model_validate(response.output_parsed),
            TokenUsage(
                input_tokens=usage.input_tokens if usage else None,
                output_tokens=usage.output_tokens if usage else None,
            ),
            response.model,
        )
