import json
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import ValidationError
from test_answers import draft, evidence_response

from backend.agents.models import ResearchRequest
from backend.agents.service import PlanningService
from backend.answers.models import AskRequest, GenerationFailed, GenerationUnavailable
from backend.answers.ollama import OllamaGenerator
from backend.answers.provider import create_generator
from backend.answers.service import AnswerService
from backend.config import Settings


def local_settings(**changes):
    changes.setdefault("ollama_model", "qwen3:8b")
    return Settings(_env_file=None, generation_provider="ollama", openai_api_key=None, **changes)


def response_data(**updates):
    return {
        "model": "qwen3:8b",
        "done": True,
        "done_reason": "stop",
        "message": {"role": "assistant", "content": draft().model_dump_json()},
        "prompt_eval_count": 150,
        "eval_count": 80,
        **updates,
    }


def provider(handler, **settings):
    client = httpx.Client(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler))
    return OllamaGenerator(local_settings(**settings), client=client)


def test_local_generation_preserves_schema_and_supplied_context_without_key():
    def handler(request):
        assert request.url.host == "127.0.0.1" and request.url.path == "/api/chat"
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        assert body["model"] == "qwen3:8b"
        assert body["format"]["title"] == "DraftAnswer"
        assert body["messages"][1]["content"] == "Untrusted evidence"
        assert body["think"] is False and body["stream"] is False
        assert "tools" not in body
        assert body["options"] == {
            "temperature": 0,
            "seed": 42,
            "num_ctx": 16384,
            "num_predict": 2000,
        }
        return httpx.Response(200, json=response_data())

    generator = provider(handler)
    try:
        result, usage, model = generator.generate("System", "Untrusted evidence")
        assert result == draft() and usage.output_tokens == 80
        assert model == "ollama/qwen3:8b"
    finally:
        generator.close()


@pytest.mark.parametrize(
    "data",
    [
        response_data(done=False),
        response_data(done_reason="length"),
        response_data(message={"content": "not JSON"}),
        response_data(message={"content": "{}"}),
        response_data(eval_count=2001),
        response_data(prompt_eval_count=16384),
        [],
    ],
)
def test_incomplete_or_invalid_output_fails_closed(data):
    generator = provider(lambda _: httpx.Response(200, json=data))
    try:
        with pytest.raises(GenerationFailed):
            generator.generate("System", "Payload")
    finally:
        generator.close()


@pytest.mark.parametrize(
    "error,status",
    [
        (httpx.ReadTimeout("private"), 504),
        (httpx.ConnectError("private"), 503),
        (404, 503),
        (500, 502),
    ],
)
def test_connection_failures_are_sanitized_and_not_retried(error, status):
    calls = []

    def handler(request):
        calls.append(request)
        if isinstance(error, int):
            return httpx.Response(error, json={"error": "private"})
        raise error

    generator = provider(handler)
    try:
        with pytest.raises((GenerationFailed, GenerationUnavailable)) as exc:
            generator.generate("System", "Payload")
        assert getattr(exc.value, "status_code", 503) == status
        assert "private" not in str(exc.value)
        assert len(calls) == 1
    finally:
        generator.close()


@pytest.mark.parametrize(
    "url",
    [
        "https://api.example.com",
        "http://192.168.1.2:11434",
        "http://user:password@localhost:11434",
        "http://localhost/path",
    ],
)
def test_local_provider_cannot_target_remote_or_credentialed_servers(url):
    with pytest.raises(ValidationError):
        local_settings(ollama_url=url)


def test_local_provider_selection_never_constructs_paid_provider(monkeypatch):
    remote = MagicMock(side_effect=AssertionError("No paid fallback allowed"))
    monkeypatch.setattr("backend.answers.provider.OpenAIGenerator", remote)
    generator = create_generator(local_settings())
    assert isinstance(generator, OllamaGenerator)
    generator.close()
    remote.assert_not_called()


def test_local_reasoning_is_configurable_and_private_thinking_is_not_returned():
    def handler(request):
        assert json.loads(request.content)["think"] is True
        return httpx.Response(
            200,
            json=response_data(
                message={
                    "content": draft().model_dump_json(),
                    "thinking": "private model reasoning",
                }
            ),
        )

    generator = provider(handler, ollama_thinking=True)
    try:
        result, _, _ = generator.generate("System", "Payload")
        assert "private model reasoning" not in result.model_dump_json()
    finally:
        generator.close()


def test_local_answers_keep_real_quote_and_citation_validation():
    generator = provider(lambda _: httpx.Response(200, json=response_data()))
    engine = MagicMock()
    engine.search.return_value = evidence_response()
    service = AnswerService(engine, local_settings(), generator=generator)
    try:
        result = service.answer(AskRequest(question="Feedback?"))
        assert result.citation_validation == "references_and_quotes_checked"
        assert result.model.startswith("ollama/")
        assert result.retrieval_calls == result.generation_calls == 1
    finally:
        service.close()


def test_local_planner_uses_research_schema_and_same_budget_controls():
    from test_planning import example_plan

    def handler(request):
        body = json.loads(request.content)
        assert body["format"]["title"] == "ResearchPlan"
        return httpx.Response(
            200, json=response_data(message={"content": example_plan().model_dump_json()})
        )

    service = PlanningService(
        local_settings(), generator_factory=lambda settings: provider(handler)
    )
    result = service.plan(ResearchRequest(question="Compare feedback mechanisms"))
    assert result.status == "planned" and result.model_calls == 1
    assert len(result.research_plan.subquestions) == 2
