from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings
from app.domain import hash_embedding
from app.schemas import GeneratedQuestion

HTTP_CLIENT = httpx.Client(
    timeout=httpx.Timeout(120, connect=10),
    limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
)
GENERATION_MAX_TOKENS = 4096
SOLVE_MAX_TOKENS = 1024
_FENCE_PREFIX = re.compile(r"^```(?:json)?\s*", re.IGNORECASE)
_FENCE_SUFFIX = re.compile(r"\s*```$")


def close_provider_client() -> None:
    HTTP_CLIENT.close()


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    raise TypeError("LLM message content must be text.")


def parse_llm_json(content: str) -> Any:
    text = content.strip()
    if not text:
        raise json.JSONDecodeError("LLM JSON payload is empty.", content, 0)
    if text.startswith("```"):
        text = _FENCE_PREFIX.sub("", text, count=1)
        text = _FENCE_SUFFIX.sub("", text)
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def _choice_payload(result: dict[str, Any]) -> tuple[str, str | None]:
    choice = result["choices"][0]
    finish_reason = choice.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        finish_reason = str(finish_reason)
    return _message_text(choice["message"]), finish_reason


@dataclass
class ProviderResult:
    value: Any
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class ProviderError(RuntimeError):
    pass


def _question_schema(slot: dict[str, Any], concept: dict[str, Any]) -> dict[str, Any]:
    schema = GeneratedQuestion.model_json_schema()
    properties = schema["properties"]
    for field in ("subject", "topic", "subtopic"):
        properties[field]["enum"] = [concept[field]]
    for field in ("question_type", "marks", "difficulty", "skill"):
        properties[field]["enum"] = [slot[field]]

    option_keys = ["A", "B", "C", "D"]
    if slot["question_type"] in {"MCQ", "MSQ"}:
        properties["options"] = {
            "type": "object",
            "properties": {key: {"type": "string"} for key in option_keys},
            "required": option_keys,
            "additionalProperties": False,
        }
        properties["answer"] = (
            {"type": "string", "enum": option_keys}
            if slot["question_type"] == "MCQ"
            else {
                "type": "array",
                "items": {"type": "string", "enum": option_keys},
                "minItems": 2,
                "maxItems": 4,
                "uniqueItems": True,
            }
        )
    else:
        properties["options"] = {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }
        properties["answer"] = {
            "type": "object",
            "properties": {"min": {"type": "number"}, "max": {"type": "number"}},
            "required": ["min", "max"],
            "additionalProperties": False,
        }

    schema["required"] = list(dict.fromkeys([*schema.get("required", []), "options"]))
    return schema


class OpenAICompatibleProvider:
    MODEL_PRICES_PER_TOKEN = {
        "openai/gpt-4o-mini": (0.00000015, 0.0000006),
        "openai/gpt-4.1-mini": (0.0000004, 0.0000016),
        "gemini-3.5-flash-lite": (0.0000003, 0.0000025),
        "gemini-3.1-flash-lite": (0.00000025, 0.0000015),
    }
    GEMINI_FREE_TIER_MODELS = {"gemini-3.5-flash-lite", "gemini-3.1-flash-lite"}

    def __init__(self, settings: Settings):
        self.settings = settings

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        api_key = self.settings.llm_api_key or self.settings.openai_api_key
        if not api_key:
            raise ProviderError("LLM_API_KEY (or OPENAI_API_KEY) is required for LLM generation and independent solving.")
        models = [str(payload["model"])]
        fallback_model = self.settings.llm_fallback_model.strip()
        if fallback_model and fallback_model not in models:
            models.append(fallback_model)

        for index, model in enumerate(models):
            request_payload = {**payload, "model": model}
            try:
                response = HTTP_CLIENT.post(
                    f"{self.settings.openai_base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=request_payload,
                    timeout=120,
                )
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as error:
                detail = error.response.text.strip()[:500] or str(error)
                retryable = error.response.status_code in {408, 429, 500, 502, 503, 504}
                if retryable and index + 1 < len(models):
                    continue
                raise ProviderError(
                    f"LLM provider request failed using {model} "
                    f"(HTTP {error.response.status_code}): {detail}"
                ) from error
            except (httpx.TimeoutException, httpx.ConnectError) as error:
                if index + 1 < len(models):
                    continue
                raise ProviderError(f"LLM provider request failed using {model}: {error}") from error
            except (httpx.HTTPError, ValueError) as error:
                raise ProviderError(f"LLM provider request failed using {model}: {error}") from error
        raise ProviderError("LLM provider request failed for all configured models.")

    def _usage(self, result: dict[str, Any]) -> tuple[int, int, float]:
        usage = result.get("usage", {})
        prompt = int(usage.get("prompt_tokens", 0))
        completion = int(usage.get("completion_tokens", 0))
        model = result.get("model", self.settings.llm_model)
        if self.settings.llm_free_tier and model in self.GEMINI_FREE_TIER_MODELS:
            return prompt, completion, 0.0
        prompt_price, completion_price = self.MODEL_PRICES_PER_TOKEN.get(
            model,
            self.MODEL_PRICES_PER_TOKEN["openai/gpt-4o-mini"],
        )
        cost = prompt * prompt_price + completion * completion_price
        return prompt, completion, cost

    def generate(
        self,
        slot: dict[str, Any],
        concept: dict[str, Any],
        profile: dict[str, Any],
        scenario_id: str,
        retry_feedback: str | None = None,
    ) -> ProviderResult:
        schema = _question_schema(slot, concept)
        concept_key = f'{concept.get("subject", "")} + {concept.get("topic", "")}'
        profile_summary = {
            "recurring_concept_combinations": [
                combination
                for combination in profile.get("recurring_concept_combinations", [])
                if isinstance(combination, (list, tuple))
                and len(combination) == 2
                and combination[0] == concept_key
            ],
            "distractor_styles": profile.get("distractor_styles", [])[:5],
            "nat_answer_formats": (
                profile.get("nat_answer_formats", {})
                if slot.get("question_type") == "NAT"
                else {}
            ),
            "difficulty_by_topic": profile.get("difficulty_by_topic", {}).get(concept["topic"], {}),
            "type_and_marks": profile.get("type_and_marks_by_topic", {}).get(concept["topic"], {}),
        }
        result = self._request({
            "model": self.settings.llm_model,
            "temperature": 0.4,
            "max_tokens": GENERATION_MAX_TOKENS,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "generated_question",
                    "strict": False,
                    "schema": schema,
                },
            },
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Write one original, unambiguous GATE CS-level question as JSON matching the supplied response schema. "
                        "Keep the stem and solution concise. Follow the requested slot's marks, question_type, difficulty, and skill exactly. "
                        "Copy subject, topic, and subtopic character-for-character from the assigned concept JSON. "
                        "Do not replace them with broader or related labels. Treat the assigned concept as a strict syllabus boundary. "
                        "Use only the supplied aggregate profile patterns as guidance; never copy or paraphrase source exam questions. "
                        "Reuse only broad surface formats (such as question type, answer format, and distractor style), while varying "
                        "the required target and numerical/scenario data. Change the reasoning path and question structure, not just "
                        "names or numbers; do not create a renamed or renumbered clone. Give a distinct scenario, correct key/range, and "
                        "checkable stepwise solution. For NAT answer give {min,max} (equal endpoints are allowed). "
                        "For MCQ provide exactly four choices A-D and one correct key; for MSQ provide four choices "
                        "A-D and a list of correct keys. No answer text may be ambiguous."
                        " Keep JSON compact: short stem, four brief options, and at most four short solution_steps. "
                        " For a question that needs execution verification, include an `execution_check`. Prefer "
                        "a short safe arithmetic expression; do not add Python, SQL, or automata unless that exact "
                        "program/query/automaton is essential to the concept being tested. Expressions "
                        "may use only numeric literals, parentheses, and +, -, *, /, //, %, or ** (no variables, "
                        "function calls, comprehensions, or assignments). For an arithmetic check, use only the "
                        "numbers explicitly given in the stem, evaluate the expression first, and make its exact "
                        "result the correct MCQ option or NAT answer. Do not invent a check unrelated to the stem. "
                        "If a Python or SQL check is essential, "
                        "make it short and self-contained. Python may use only assignments, augmented assignments, "
                        "bounded for-loops over range(), if statements, and print(); no imports, functions, while-loops, "
                        "or comprehensions. SQL must be one read-only SQLite SELECT with setup limited to CREATE TABLE "
                        "and INSERT statements. Copy every line of the exact verifier program/query verbatim into a "
                        "fenced code block in the stem. "
                        "The checker executes the plan and compares its result to the answer. If retry feedback is supplied, "
                        "correct that specific validation failure and do not repeat the same defect."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps({
                        "slot": slot,
                        "concept": concept,
                        "profile_summary": profile_summary,
                        "unique_scenario_seed": scenario_id,
                        "retry_feedback": retry_feedback,
                    }),
                },
            ],
        })
        prompt, completion, cost = self._usage(result)
        try:
            raw_content, finish_reason = _choice_payload(result)
            try:
                content = parse_llm_json(raw_content)
            except json.JSONDecodeError:
                if finish_reason in {"length", "max_tokens"}:
                    raise ProviderError(
                        "LLM response was truncated before valid JSON completed."
                    ) from None
                raise
            if not isinstance(content, dict):
                raise TypeError("Generated question JSON must be an object.")
            options = content.get("options")
            if isinstance(options, dict):
                content["options"] = {
                    key: str(value) if isinstance(value, (int, float)) else value
                    for key, value in options.items()
                }
            execution_check = content.get("execution_check")
            if isinstance(execution_check, dict):
                for field in ("setup_sql", "accepting_states"):
                    if execution_check.get(field) is None:
                        execution_check[field] = []
                if execution_check.get("transitions") is None:
                    execution_check["transitions"] = {}
            value = GeneratedQuestion.model_validate(content)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError, ValueError) as error:
            raise ProviderError(f"LLM returned invalid structured question JSON: {error}") from error
        return ProviderResult(value=value, prompt_tokens=prompt, completion_tokens=completion, cost_usd=cost)

    def solve(self, candidate: GeneratedQuestion) -> ProviderResult:
        result = self._request({
            "model": self.settings.llm_model,
            "temperature": 0,
            "max_tokens": SOLVE_MAX_TOKENS,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Solve the following question independently. You have not seen the author's answer or "
                        "solution. Return JSON with `answer`, `reasoning`, and boolean `is_unambiguous`. Set "
                        "`is_unambiguous` false if materially different interpretations or answers are reasonable. "
                        "For MCQ return a single option key, for MSQ a list of keys, and for NAT an exact numeric value."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps({
                        "stem": candidate.stem,
                        "question_type": candidate.question_type,
                        "options": candidate.options,
                    }),
                },
            ],
        })
        prompt, completion, cost = self._usage(result)
        try:
            raw_content, finish_reason = _choice_payload(result)
            try:
                value = parse_llm_json(raw_content)
            except json.JSONDecodeError:
                if finish_reason in {"length", "max_tokens"}:
                    raise ProviderError(
                        "Independent solver response was truncated before valid JSON completed."
                    ) from None
                raise
            if not isinstance(value, dict):
                raise TypeError("Independent solver JSON must be an object.")
            answer = value["answer"]
            is_unambiguous = value["is_unambiguous"]
            if not isinstance(is_unambiguous, bool):
                raise TypeError("is_unambiguous must be boolean")
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise ProviderError(f"Independent solver returned invalid JSON: {error}") from error
        return ProviderResult(
            value={"answer": answer, "is_unambiguous": is_unambiguous},
            prompt_tokens=prompt,
            completion_tokens=completion,
            cost_usd=cost,
        )


class OllamaProvider(OpenAICompatibleProvider):
    @staticmethod
    def _usage(result: dict[str, Any]) -> tuple[int, int, float]:
        usage = result.get("usage", {})
        return int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)), 0.0

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        base_url = self.settings.ollama_base_url.rstrip("/")
        response_format = payload.get("response_format", {})
        json_schema = response_format.get("json_schema", {}).get("schema")
        try:
            request = {
                "model": self.settings.llm_model,
                "messages": payload["messages"],
                "format": json_schema or "json",
                "stream": False,
                "options": {
                    "temperature": payload.get("temperature", 0),
                    "num_predict": payload.get("max_tokens", GENERATION_MAX_TOKENS),
                },
            }
            if self.settings.llm_model.startswith("qwen3"):
                request["think"] = False
            response = HTTP_CLIENT.post(
                f"{base_url}/api/chat",
                json=request,
                timeout=300,
            )
            response.raise_for_status()
            body = response.json()
            message = body["message"]["content"]
            if not isinstance(message, str):
                raise TypeError("message content must be text")
            return {
                "choices": [{"message": {"content": message}}],
                "usage": {
                    "prompt_tokens": body.get("prompt_eval_count", 0),
                    "completion_tokens": body.get("eval_count", 0),
                },
            }
        except httpx.ConnectError as error:
            raise ProviderError(
                f"Cannot connect to local Ollama at {base_url}. Start Ollama, then run "
                f"'ollama pull {self.settings.llm_model}' if the model is not installed."
            ) from error
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                raise ProviderError(
                    f"Ollama model '{self.settings.llm_model}' is unavailable. "
                    f"Run 'ollama pull {self.settings.llm_model}' and retry."
                ) from error
            detail = error.response.text.strip()[:500] or str(error)
            if 500 <= error.response.status_code < 600:
                raise ProviderError(
                    f"Ollama returned retryable HTTP {error.response.status_code}: {detail}"
                ) from error
            raise ProviderError(
                f"Ollama provider request failed with HTTP {error.response.status_code}: {detail}"
            ) from error
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            raise ProviderError(f"Ollama provider request failed: {error}") from error


class EmbeddingProvider:
    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def signature(self) -> str:
        if self.settings.embedding_provider == "local_hash":
            return "local_hash_v1:256"
        return f'{self.settings.embedding_provider}:{self.settings.openai_base_url}:{self.settings.embedding_model}:256'

    def embed_many_with_cost(self, texts: list[str]) -> tuple[list[list[float]], float, int]:
        if self.settings.embedding_provider == "local_hash":
            return [hash_embedding(text, 256) for text in texts], 0.0, 0
        if self.settings.embedding_provider != "openai_compatible":
            raise ProviderError(f"Unsupported embedding provider: {self.settings.embedding_provider}")
        if not self.settings.openai_api_key:
            raise ProviderError("OPENAI_API_KEY is required for the configured embedding provider.")
        vectors: list[list[float]] = []
        total_tokens = calls = 0
        for offset in range(0, len(texts), 100):
            chunk = texts[offset:offset + 100]
            try:
                response = HTTP_CLIENT.post(
                    f"{self.settings.openai_base_url.rstrip('/')}/embeddings",
                    headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                    json={"model": self.settings.embedding_model, "input": chunk, "dimensions": 256},
                    timeout=90,
                )
                response.raise_for_status()
                body = response.json()
                data = sorted(body["data"], key=lambda item: item["index"])
                chunk_vectors = [item["embedding"] for item in data]
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
                raise ProviderError(f"Embedding provider request failed: {error}") from error
            if len(chunk_vectors) != len(chunk) or any(len(vector) != 256 for vector in chunk_vectors):
                raise ProviderError("Embedding provider returned an unexpected number of vectors or dimensions.")
            vectors.extend(chunk_vectors)
            total_tokens += int(body.get("usage", {}).get("prompt_tokens", 0))
            calls += 1
        return vectors, total_tokens * 0.00000002, calls

    def embed_with_cost(self, text: str) -> tuple[list[float], float]:
        vectors, cost, _ = self.embed_many_with_cost([text])
        return vectors[0], cost
