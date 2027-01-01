import json

import httpx
import pytest

from app.config import Settings
from app.providers import (
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderError,
    _question_schema,
    parse_llm_json,
)
from app.schemas import GeneratedQuestion


def test_ollama_generates_and_independently_solves_without_api_key(monkeypatch):
    question = {
        "stem": "Which edge connects the two components of this small graph?",
        "question_type": "MCQ",
        "marks": 1,
        "options": {"A": 1, "B": 2, "C": 3, "D": 4},
        "answer": "A",
        "solution_steps": ["The only cross-component edge is e1."],
        "subject": "Algorithms",
        "topic": "Graph Algorithms",
        "subtopic": "Minimum spanning trees",
        "difficulty": "easy",
        "skill": "apply",
        "scenario_structure": "weighted graph",
        "solution_method": "inspect cut edges",
        "execution_check": {
            "kind": "automaton",
            "setup_sql": None,
            "accepting_states": None,
            "transitions": None,
        },
    }
    requests = []

    class Response:
        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {"content": self.content},
                "prompt_eval_count": 100,
                "eval_count": 25,
            }

    def fake_post(url, **kwargs):
        requests.append((url, kwargs))
        if len(requests) == 1:
            return Response(json.dumps(question))
        return Response(json.dumps({
            "answer": "A",
            "reasoning": "Only edge e1 joins the two components.",
            "is_unambiguous": True,
        }))

    monkeypatch.setattr("app.providers.HTTP_CLIENT.post", fake_post)
    provider = OllamaProvider(Settings(_env_file=None, openai_api_key="", llm_model="qwen3:8b"))
    slot = {"marks": 1, "question_type": "MCQ", "difficulty": "easy", "skill": "apply"}
    concept = {
        "subject": "Algorithms",
        "topic": "Graph Algorithms",
        "subtopic": "Minimum spanning trees",
    }

    generated = provider.generate(
        slot,
        concept,
        {},
        "scenario-1",
        retry_feedback="Keep the validator program exactly as shown in the stem.",
    )
    solved = provider.solve(generated.value)

    assert isinstance(generated.value, GeneratedQuestion)
    assert generated.value.answer == "A"
    assert generated.value.options == {"A": "1", "B": "2", "C": "3", "D": "4"}
    assert generated.value.execution_check.setup_sql == []
    assert generated.value.execution_check.accepting_states == []
    assert generated.value.execution_check.transitions == {}
    assert solved.value == {"answer": "A", "is_unambiguous": True}
    assert generated.cost_usd == solved.cost_usd == 0
    assert len(requests) == 2
    for url, kwargs in requests:
        assert url == "http://host.docker.internal:11434/api/chat"
        assert kwargs["json"]["model"] == "qwen3:8b"
        assert kwargs["json"]["stream"] is False
        assert kwargs["json"]["think"] is False
        assert "headers" not in kwargs
    assert isinstance(requests[0][1]["json"]["format"], dict)
    assert requests[0][1]["json"]["format"]["title"] == "GeneratedQuestion"
    assert "exactly as shown" in requests[0][1]["json"]["messages"][1]["content"]
    assert requests[1][1]["json"]["format"] == "json"
    solver_message = requests[1][1]["json"]["messages"][1]["content"]
    assert '"answer"' not in solver_message
    assert "solution_steps" not in solver_message


def test_generation_prompt_uses_aggregates_without_sending_source_question_text(monkeypatch):
    question = {
        "stem": "Find the value produced by this independent calculation.",
        "question_type": "NAT",
        "marks": 2,
        "options": {},
        "answer": {"min": 42, "max": 42},
        "solution_steps": ["Evaluate the expression to obtain 42."],
        "subject": "Algorithms",
        "topic": "Graph Algorithms",
        "subtopic": "Minimum spanning trees",
        "difficulty": "medium",
        "skill": "analyse",
        "scenario_structure": "independent calculation",
        "solution_method": "evaluate expression",
    }
    request_payload = {}
    provider = OpenAICompatibleProvider(Settings(_env_file=None, openai_api_key="test-key"))

    def fake_request(payload):
        request_payload.update(payload)
        return {"choices": [{"message": {"content": json.dumps(question)}}], "usage": {}}

    monkeypatch.setattr(provider, "_request", fake_request)
    provider.generate(
        {"marks": 2, "question_type": "NAT", "difficulty": "medium", "skill": "analyse"},
        {"subject": "Algorithms", "topic": "Graph Algorithms", "subtopic": "Minimum spanning trees"},
        {
            "recurring_concept_combinations": [
                ["Algorithms + Graph Algorithms", 3.25],
                ["Other + Topic", 9.0],
            ],
            "distractor_styles": [["near-boundary values", 2.5]],
            "nat_answer_formats": {"range": 4},
            "difficulty_by_topic": {"Graph Algorithms": {"medium": 3.0}},
            "type_and_marks_by_topic": {"Graph Algorithms": {"NAT:2": 3.0}},
            "source_question_text": "RAW PYQ: a distinctive original exam stem",
        },
        "scenario-1",
    )

    messages = request_payload["messages"]
    user_content = messages[1]["content"]
    summary = json.loads(user_content)["profile_summary"]
    assert summary == {
        "recurring_concept_combinations": [["Algorithms + Graph Algorithms", 3.25]],
        "distractor_styles": [["near-boundary values", 2.5]],
        "nat_answer_formats": {"range": 4},
        "difficulty_by_topic": {"medium": 3.0},
        "type_and_marks": {"NAT:2": 3.0},
    }
    assert "RAW PYQ" not in user_content
    assert "distinctive original exam stem" not in user_content
    system_prompt = messages[0]["content"]
    assert "varying the required target and numerical/scenario data" in system_prompt
    assert "Change the reasoning path and question structure" in system_prompt


def test_ollama_connection_error_explains_how_to_start_local_model(monkeypatch):
    def fail_post(url, **kwargs):
        raise httpx.ConnectError("connection refused", request=httpx.Request("POST", url))

    monkeypatch.setattr("app.providers.HTTP_CLIENT.post", fail_post)
    provider = OllamaProvider(Settings(_env_file=None))

    with pytest.raises(ProviderError, match="Cannot connect to local Ollama") as error:
        provider._request({"messages": [], "temperature": 0})

    assert "ollama pull qwen3:8b" in str(error.value)


def test_ollama_server_error_is_retryable_and_includes_detail(monkeypatch):
    url = "http://host.docker.internal:11434/api/chat"
    response = httpx.Response(
        500,
        text="model generation exceeded the context window",
        request=httpx.Request("POST", url),
    )
    monkeypatch.setattr("app.providers.HTTP_CLIENT.post", lambda *args, **kwargs: response)
    provider = OllamaProvider(Settings(_env_file=None, llm_model="qwen3:8b"))

    with pytest.raises(ProviderError) as error:
        provider._request({"messages": [], "temperature": 0})

    assert "retryable HTTP 500" in str(error.value)
    assert "context window" in str(error.value)
    assert "provider request failed" not in str(error.value)


def test_parse_llm_json_accepts_fenced_and_wrapped_objects():
    payload = {"answer": "A", "is_unambiguous": True}
    encoded = json.dumps(payload)
    assert parse_llm_json(f"```json\n{encoded}\n```") == payload
    assert parse_llm_json(f"Here is the result:\n{encoded}\nThanks.") == payload


def test_hosted_generate_rejects_truncated_json(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "choices": [{
                    "finish_reason": "length",
                    "message": {"content": '{"stem": "Compute 1+1", "options": {"A": "'},
                }],
                "usage": {},
            }

    monkeypatch.setattr("app.providers.HTTP_CLIENT.post", lambda *args, **kwargs: Response())
    provider = OpenAICompatibleProvider(Settings(_env_file=None, openai_api_key="test-key"))

    with pytest.raises(ProviderError, match="truncated"):
        provider.generate(
            {"marks": 1, "question_type": "MCQ", "difficulty": "easy", "skill": "apply"},
            {"subject": "Engineering Mathematics", "topic": "Calculus", "subtopic": "Limits"},
            {},
            "scenario-1",
        )


def test_hosted_generation_constrains_tags_to_the_selected_syllabus_concept(monkeypatch):
    question = {
        "stem": "Which edge connects the two components of this small graph?",
        "question_type": "MCQ",
        "marks": 1,
        "options": {"A": "edge e1", "B": "edge e2", "C": "edge e3", "D": "edge e4"},
        "answer": "A",
        "solution_steps": ["The only cross-component edge is e1."],
        "subject": "Engineering Mathematics",
        "topic": "Calculus",
        "subtopic": "Limits",
        "difficulty": "easy",
        "skill": "apply",
        "scenario_structure": "graph",
        "solution_method": "inspect cut edges",
    }
    request_payload = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "choices": [{"message": {"content": json.dumps(question)}}],
                "usage": {},
            }

    def fake_post(url, **kwargs):
        request_payload.update(kwargs["json"])
        return Response()

    monkeypatch.setattr("app.providers.HTTP_CLIENT.post", fake_post)
    settings = Settings(_env_file=None, openai_api_key="test-key")
    provider = OpenAICompatibleProvider(settings)

    provider.generate(
        {"marks": 1, "question_type": "MCQ", "difficulty": "easy", "skill": "apply"},
        {"subject": "Engineering Mathematics", "topic": "Calculus", "subtopic": "Limits"},
        {},
        "scenario-1",
    )

    response_format = request_payload["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["schema"]["properties"]["subject"]["enum"] == ["Engineering Mathematics"]
    assert response_format["json_schema"]["schema"]["properties"]["topic"]["enum"] == ["Calculus"]
    assert response_format["json_schema"]["schema"]["properties"]["subtopic"]["enum"] == ["Limits"]


def test_hosted_cost_estimate_uses_configured_model_rates():
    provider = OpenAICompatibleProvider(
        Settings(_env_file=None, llm_model="openai/gpt-4.1-mini")
    )

    assert provider._usage({
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500}
    })[2] == 0.0012


def test_gemini_cost_estimate_respects_free_tier_and_actual_fallback_model():
    free_provider = OpenAICompatibleProvider(Settings(
        _env_file=None,
        llm_model="gemini-3.5-flash-lite",
        llm_free_tier=True,
    ))
    assert free_provider._usage({
        "model": "gemini-3.5-flash-lite",
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
    })[2] == 0.0

    paid_provider = OpenAICompatibleProvider(Settings(
        _env_file=None,
        llm_model="gemini-3.5-flash-lite",
        llm_free_tier=False,
    ))
    assert paid_provider._usage({
        "model": "gemini-3.1-flash-lite",
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
    })[2] == 0.001


def test_hosted_provider_uses_fallback_model_after_rate_limit(monkeypatch):
    requests = []
    primary_url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    responses = [
        httpx.Response(
            429,
            text="quota exceeded",
            request=httpx.Request("POST", primary_url),
        ),
        httpx.Response(
            200,
            json={"choices": [{"message": {"content": "{}"}}]},
            request=httpx.Request("POST", primary_url),
        ),
    ]

    def fake_post(url, **kwargs):
        requests.append(kwargs)
        return responses.pop(0)

    monkeypatch.setattr("app.providers.HTTP_CLIENT.post", fake_post)
    provider = OpenAICompatibleProvider(Settings(
        _env_file=None,
        openai_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        llm_api_key="gemini-test-key",
        llm_model="gemini-3.5-flash-lite",
        llm_fallback_model="gemini-3.1-flash-lite",
    ))

    provider._request({"model": provider.settings.llm_model, "messages": []})

    assert [request["json"]["model"] for request in requests] == [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]
    assert all(request["headers"]["Authorization"] == "Bearer gemini-test-key" for request in requests)


def test_hosted_provider_does_not_fallback_for_invalid_key(monkeypatch):
    requests = []
    url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    response = httpx.Response(
        401,
        text="invalid API key",
        request=httpx.Request("POST", url),
    )

    def fake_post(request_url, **kwargs):
        requests.append(kwargs)
        return response

    monkeypatch.setattr("app.providers.HTTP_CLIENT.post", fake_post)
    provider = OpenAICompatibleProvider(Settings(
        _env_file=None,
        llm_api_key="invalid-key",
        llm_model="gemini-3.5-flash-lite",
        llm_fallback_model="gemini-3.1-flash-lite",
    ))

    with pytest.raises(ProviderError, match="HTTP 401"):
        provider._request({"model": provider.settings.llm_model, "messages": []})

    assert len(requests) == 1


@pytest.mark.parametrize(
    ("question_type", "answer_type", "answer_required"),
    [
        ("MCQ", "string", None),
        ("MSQ", "array", None),
        ("NAT", "object", ["min", "max"]),
    ],
)
def test_question_schema_constrains_answer_and_option_shapes(question_type, answer_type, answer_required):
    schema = _question_schema(
        {"question_type": question_type, "marks": 2, "difficulty": "medium", "skill": "analyse"},
        {"subject": "Algorithms", "topic": "Graphs", "subtopic": "Paths"},
    )

    assert schema["properties"]["question_type"]["enum"] == [question_type]
    assert schema["properties"]["marks"]["enum"] == [2]
    assert schema["properties"]["subject"]["enum"] == ["Algorithms"]
    if question_type == "NAT":
        assert schema["properties"]["options"]["properties"] == {}
    else:
        assert schema["properties"]["options"]["required"] == ["A", "B", "C", "D"]
    assert schema["properties"]["answer"]["type"] == answer_type
    if answer_required:
        assert schema["properties"]["answer"]["required"] == answer_required
    elif question_type == "MCQ":
        assert schema["properties"]["answer"]["enum"] == ["A", "B", "C", "D"]
    else:
        assert schema["properties"]["answer"]["minItems"] == 2
