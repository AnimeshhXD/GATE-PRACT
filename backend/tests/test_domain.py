import pytest

from app.domain import (
    allocate_blueprint,
    find_duplicate,
    hash_embedding,
    logic_fingerprint,
    score_attempt,
    score_response,
    text_hash,
    validate_full_blueprint,
)
from app.config import Settings


@pytest.mark.parametrize(
    ("question_type", "marks", "answer", "response", "expected"),
    [
        ("MCQ", 1, "A", "A", 1),
        ("MCQ", 1, "A", "B", -1 / 3),
        ("MCQ", 2, "A", "B", -2 / 3),
        ("MCQ", 2, "A", None, 0),
        ("MSQ", 2, ["A", "C"], ["A", "C"], 2),
        ("MSQ", 2, ["A", "C"], ["A"], 0),
        ("NAT", 1, {"min": 2.5, "max": 3.5}, "3", 1),
        ("NAT", 1, {"min": 2.5, "max": 3.5}, "4", 0),
    ],
)
def test_scoring(question_type, marks, answer, response, expected):
    assert score_response(
        {"question_type": question_type, "marks": marks, "answer": answer},
        response,
    ) == pytest.approx(expected)


def test_attempt_score_counts_answered_and_marked_responses():
    questions = [
        {"id": "1", "topic": "Algorithms", "marks": 1, "question_type": "MCQ", "answer": "A"},
        {"id": "2", "topic": "Algorithms", "marks": 2, "question_type": "MSQ", "answer": ["A", "B"]},
    ]
    result = score_attempt(questions, {"1": "B", "2": ["A", "B"]})
    assert result["score"] == pytest.approx(5 / 3, abs=0.0001)
    assert result["attempted"] == 2
    assert result["topic_breakdown"]["Algorithms"]["possible"] == 3


def test_full_blueprint_totals_and_engineering_mathematics():
    slots = allocate_blueprint()
    validate_full_blueprint(slots)
    assert len(slots) == 65
    assert sum(slot["marks"] for slot in slots) == 100
    assert sum(slot["marks"] for slot in slots if slot.get("subject") == "Engineering Mathematics") == 13


def test_no_repeat_checks_hash_logic_and_embedding_similarity():
    stem = "A process applies binary search to a sorted array of 64 values."
    vector = hash_embedding(stem)
    fingerprint = logic_fingerprint({"topic": "Algorithms"}, "binary search", stem)
    existing = [{
        "id": "existing",
        "text_hash": text_hash(stem),
        "logic_fingerprint": fingerprint,
        "embedding": vector,
    }]
    candidate = {"stem": stem.upper(), "logic_fingerprint": "different", "embedding": vector}
    assert find_duplicate(candidate, existing, 0.99)["kind"] == "normalized_text"
    candidate = {"stem": "A process applies binary search to a sorted array.", "logic_fingerprint": fingerprint, "embedding": vector}
    assert find_duplicate(candidate, existing, 0.99)["kind"] == "logic_fingerprint"
    candidate = {"stem": "A new stem", "logic_fingerprint": "new", "embedding": vector}
    assert find_duplicate(candidate, existing, 0.88)["kind"] == "embedding_similarity"


def test_logic_fingerprint_distinguishes_asked_target_and_operation():
    tags = {"topic": "Algorithms", "subtopic": "Graph algorithms"}
    edge_count = (
        "A graph has 5 vertices and 8 weighted edges. "
        "Determine the number of edges in a minimum spanning tree."
    )
    total_weight = (
        "A graph has 12 vertices and 20 weighted edges. "
        "Determine the total weight of a minimum spanning tree."
    )
    shortest_distance = (
        "A graph has 12 vertices and 20 weighted edges. "
        "Determine the shortest-path distance from the source to the destination."
    )

    edge_count_fingerprint = logic_fingerprint(tags, "graph algorithm", edge_count)
    assert logic_fingerprint(tags, "graph algorithm", total_weight) != edge_count_fingerprint
    assert logic_fingerprint(tags, "graph algorithm", shortest_distance) != edge_count_fingerprint


def test_logic_fingerprint_preserves_operators_in_the_asked_target():
    tags = {"topic": "Arithmetic"}
    addition = "Calculate the result of 4 + 7."
    subtraction = "Calculate the result of 4 - 7."

    assert logic_fingerprint(tags, "general reasoning", addition) != logic_fingerprint(
        tags, "general reasoning", subtraction
    )


def test_logic_fingerprint_ignores_number_and_entity_only_variants():
    tags = {"topic": "Algorithms", "subtopic": "Graph algorithms"}
    first = (
        "A graph owned by Alice has 5 vertices and 8 weighted edges. "
        "Determine the total weight of a minimum spanning tree."
    )
    variant = (
        "A graph owned by Mira has 12 vertices and 20 weighted edges. "
        "Determine the total weight of a minimum spanning tree."
    )

    assert logic_fingerprint(tags, "graph algorithm", first) == logic_fingerprint(
        tags, "graph algorithm", variant
    )


def test_blueprint_rejects_wrong_question_count():
    with pytest.raises(ValueError, match="65"):
        validate_full_blueprint(allocate_blueprint()[:-1])


def test_local_ollama_is_the_default_without_an_api_key():
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "ollama"
    assert settings.openai_api_key == ""
