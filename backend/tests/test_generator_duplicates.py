import uuid

from app.domain import asked_for_target
from app.generator import _find_database_duplicate


class NearestQuestions:
    def __init__(self, rows):
        self.rows = rows

    def all(self):
        return self.rows


class DuplicateCheckSession:
    def __init__(self, rows):
        self.rows = rows

    def execute(self, statement, *_args, **_kwargs):
        if "pg_advisory_xact_lock" in str(statement):
            return None
        return NearestQuestions(self.rows)

    def scalar(self, _statement):
        return None


def test_embedding_similarity_allows_same_format_when_asked_target_differs():
    existing_id = uuid.uuid4()
    existing_stem = (
        "A graph has 6 vertices and weighted edges. "
        "Determine the minimum number of edges in a spanning tree."
    )
    candidate_stem = (
        "A graph has 9 vertices and weighted edges. "
        "Determine the total weight of a minimum spanning tree."
    )
    candidate_target = asked_for_target(candidate_stem)

    duplicate = _find_database_duplicate(
        DuplicateCheckSession([(existing_id, existing_stem, 0.02)]),
        "candidate-hash",
        "candidate-fingerprint",
        candidate_target,
        [0.8, 0.6],
        0.88,
    )

    assert duplicate is None


def test_embedding_similarity_still_rejects_highly_similar_same_target():
    existing_id = uuid.uuid4()
    existing_stem = (
        "A graph has 6 vertices and weighted edges. "
        "Determine the total weight of a minimum spanning tree."
    )
    candidate_stem = (
        "A graph has 9 vertices and weighted edges. "
        "Determine the total weight of a minimum spanning tree."
    )

    duplicate = _find_database_duplicate(
        DuplicateCheckSession([(existing_id, existing_stem, 0.02)]),
        "candidate-hash",
        "candidate-fingerprint",
        asked_for_target(candidate_stem),
        [0.8, 0.6],
        0.88,
    )

    assert duplicate == {
        "kind": "embedding_similarity",
        "question_id": str(existing_id),
        "similarity": 0.98,
    }
