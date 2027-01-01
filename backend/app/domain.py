from __future__ import annotations

import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter
from typing import Any


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).lower()
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def text_hash(value: str) -> str:
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()


def searchable_question_text(stem: str, options: dict[str, str] | None = None) -> str:
    return " ".join([stem, *(options or {}).values()])


def logic_fingerprint(tags: dict[str, Any], solution_method: str, scenario: str) -> str:
    inferred = infer_solution_method(scenario)
    if inferred != "general reasoning":
        solution_method = inferred
    target = asked_for_target(scenario)
    scenario = re.sub(r"\b[A-Z][a-z]{2,}\b", "<entity>", scenario)
    scenario = re.sub(r"\b\d+(?:\.\d+)?\b", "<n>", scenario.lower())
    scenario = re.sub(r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten)\b", "<n>", scenario)
    stable = {
        "topic": normalize_text(str(tags.get("topic", ""))),
        "subtopic": normalize_text(str(tags.get("subtopic", ""))),
        "method": normalize_text(solution_method),
        "scenario": normalize_text(scenario),
        "target": target,
    }
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode("utf-8")).hexdigest()


def asked_for_target(scenario: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", scenario.strip())
    final_sentence = sentences[-1] if sentences else scenario
    ask = re.search(
        r"\b(?:what|which|who|where|when|how|find|determine|calculate|compute|"
        r"evaluate|identify|select|choose|give|state|obtain|output|count|list|"
        r"construct|prove|show)\b",
        final_sentence,
        flags=re.IGNORECASE,
    )
    target = final_sentence[ask.start():] if ask else final_sentence
    for symbol, operation in (("+", "plus"), ("-", "minus"), ("*", "multiply"), ("/", "divide"), ("^", "power")):
        target = re.sub(
            rf"(?<=\d)\s*{re.escape(symbol)}\s*(?=\d)",
            f" {operation} ",
            target,
        )
    target = re.sub(r"\b[A-Z][a-z]{2,}\b", "<entity>", target)
    target = re.sub(r"\b\d+(?:\.\d+)?\b", "<n>", target.lower())
    target = re.sub(r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten)\b", "<n>", target)
    return normalize_text(target)


def infer_solution_method(text: str) -> str:
    value = text.lower()
    for terms, method in (
        (("binary search",), "binary search"),
        (("cache", "tag bit", "index bit"), "cache address mapping"),
        (("round robin", "waiting time", "turnaround time"), "cpu scheduling"),
        (("recurrence", "asymptotic", "time complexity"), "complexity analysis"),
        (("dijkstra", "minimum spanning", "shortest path"), "graph algorithm"),
        (("sql", "select ", "relational algebra"), "database query evaluation"),
        (("automaton", "dfa", "regular expression"), "automaton reasoning"),
        (("candidate key", "normal form", "functional dependency"), "relational key analysis"),
        (("probability", "random variable", "conditional"), "probability calculation"),
        (("matrix", "eigenvalue", "determinant"), "linear algebra calculation"),
        (("boolean", "karnaugh", "logic circuit"), "boolean minimization"),
        (("stack", "queue", "binary tree", "heap"), "data structure operation"),
        (("tcp", "subnet", "ipv4", "network"), "network protocol calculation"),
    ):
        if any(term in value for term in terms):
            return method
    return "general reasoning"


def hash_embedding(text: str, dimensions: int = 256) -> list[float]:
    tokens = normalize_text(text).split()
    vector = [0.0] * dimensions
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        number = int.from_bytes(digest, "big")
        index = number % dimensions
        vector[index] += 1.0 if number & 1 else -1.0
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions do not match")
    denominator = math.sqrt(sum(v * v for v in left) * sum(v * v for v in right))
    return sum(a * b for a, b in zip(left, right)) / denominator if denominator else 0.0


def find_duplicate(
    candidate: dict[str, Any],
    existing: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any] | None:
    candidate_hash = candidate.get("text_hash") or text_hash(candidate["stem"])
    candidate_logic = candidate["logic_fingerprint"]
    for item in existing:
        if item["text_hash"] == candidate_hash:
            return {"kind": "normalized_text", "question_id": item["id"], "similarity": 1.0}
        if item["logic_fingerprint"] == candidate_logic:
            return {"kind": "logic_fingerprint", "question_id": item["id"], "similarity": 1.0}
        if candidate.get("embedding") is not None and item.get("embedding") is not None:
            similarity = cosine_similarity(candidate["embedding"], item["embedding"])
            if similarity >= threshold:
                return {"kind": "embedding_similarity", "question_id": item["id"], "similarity": similarity}
    return None


def score_response(question: dict[str, Any], response: Any) -> float:
    if response in (None, "", []):
        return 0.0
    expected = question["answer"]
    marks = float(question["marks"])
    kind = question["question_type"]
    if kind == "NAT":
        if response is None:
            return 0.0
        try:
            numeric = float(response)
            low = float(expected.get("min", expected.get("value")))
            high = float(expected.get("max", expected.get("value")))
        except (TypeError, ValueError, AttributeError, KeyError):
            return 0.0
        return marks if low <= numeric <= high else 0.0
    if kind == "MSQ":
        return marks if sorted(response or []) == sorted(expected) else 0.0
    if response == expected:
        return marks
    if kind == "MCQ":
        return -(marks / 3.0) if marks == 1 else -(2.0 / 3.0)
    return 0.0


def score_attempt(questions: list[dict[str, Any]], responses: dict[str, Any]) -> dict[str, Any]:
    earned = 0.0
    possible = 0.0
    correct = 0
    attempted = 0
    breakdown: dict[str, dict[str, float]] = {}
    for question in questions:
        qid = str(question["id"])
        response = responses.get(qid)
        possible += float(question["marks"])
        if response not in (None, "", []):
            attempted += 1
        points = score_response(question, response)
        earned += points
        if points == float(question["marks"]):
            correct += 1
        topic = question["topic"]
        stats = breakdown.setdefault(topic, {"score": 0.0, "possible": 0.0, "attempted": 0.0})
        stats["score"] += points
        stats["possible"] += float(question["marks"])
        stats["attempted"] += int(response not in (None, "", []))
    return {
        "score": round(earned, 4),
        "maximum_score": round(possible, 4),
        "accuracy": round(correct / attempted, 4) if attempted else 0.0,
        "attempted": attempted,
        "question_count": len(questions),
        "topic_breakdown": breakdown,
    }


def allocate_blueprint(
    profile: dict[str, Any] | None = None,
    mode: str = "full",
    subject: str | None = None,
    topic: str | None = None,
    adaptive_topics: list[str] | None = None,
) -> list[dict[str, Any]]:
    if mode == "full":
        rng = random.Random()
        slots: list[dict[str, Any]] = []
        for section, count, marks in (("GA", 5, 1), ("GA", 5, 2)):
            slots.extend({"section": section, "subject": "General Aptitude", "topic": "General Aptitude", "marks": marks} for _ in range(count))
        adaptive_pool = [topic for topic in (adaptive_topics or []) if topic != "Engineering Mathematics"]
        adaptive_indexes = set(rng.sample(range(25), min(len(adaptive_pool), 25))) if adaptive_pool else set()
        slots.extend(
            {
                "section": "CS",
                "subject": "Engineering Mathematics" if index < 5 else None,
                "topic": "Engineering Mathematics" if index < 5 else (adaptive_pool[index % len(adaptive_pool)] if index in adaptive_indexes else None),
                "marks": 1,
            }
            for index in range(25)
        )
        adaptive_indexes = set(rng.sample(range(30), min(len(adaptive_pool), 30))) if adaptive_pool else set()
        slots.extend(
            {
                "section": "CS",
                "subject": "Engineering Mathematics" if index < 4 else None,
                "topic": "Engineering Mathematics" if index < 4 else (adaptive_pool[index % len(adaptive_pool)] if index in adaptive_indexes else None),
                "marks": 2,
            }
            for index in range(30)
        )
        return slots
    count = 10 if mode in {"subject", "topic"} else 0
    if count == 0 or (mode == "subject" and not subject) or (mode == "topic" and not topic):
        raise ValueError("Subject/topic modes require a filter and supported mode")
    topic_weights = (profile or {}).get("topic_weightage", {})
    if mode == "topic":
        selected = topic
    elif mode == "full" and adaptive_topics and profile:
        selected = max(adaptive_topics, key=lambda key: topic_weights.get(key, 0))
    else:
        selected = None
    output = []
    for index in range(count):
        marks = 1 if index < 5 else 2
        output.append({
            "section": "GA" if subject == "General Aptitude" or (mode == "topic" and topic == "General Aptitude") else "CS",
            "marks": marks,
            "subject": "General Aptitude" if mode == "topic" and topic == "General Aptitude" else subject,
            "topic": selected,
        })
    return output


def validate_full_blueprint(slots: list[dict[str, Any]]) -> None:
    if len(slots) != 65:
        raise ValueError(f"Full mock must have 65 questions, got {len(slots)}")
    counts = Counter((slot["section"], slot["marks"]) for slot in slots)
    expected = Counter({("GA", 1): 5, ("GA", 2): 5, ("CS", 1): 25, ("CS", 2): 30})
    if counts != expected:
        raise ValueError(f"Full mock slot distribution is invalid: {counts}")
    if sum(slot["marks"] for slot in slots) != 100:
        raise ValueError("Full mock must total 100 marks")
