import threading
import uuid

import pytest

from app import generator
from app.config import Settings
from app.models import Question, SyllabusTopic
from app.providers import ProviderError, ProviderResult
from app.schemas import GeneratedQuestion


class FakeSession:
    def __init__(self, topics):
        self.topics = topics
        self.scalar_results = iter((topics, []))
        self.added = []

    def scalars(self, _query):
        return next(self.scalar_results)

    def add(self, value):
        self.added.append(value)

    def flush(self):
        for value in self.added:
            if isinstance(value, Question) and value.id is None:
                value.id = uuid.uuid4()

    def commit(self):
        pass


class FakeProvider:
    def __init__(self):
        self.generated = 0

    def generate(self, slot, concept, _profile, _scenario_id, retry_feedback=None):
        self.generated += 1
        question_type = slot["question_type"]
        if question_type == "MCQ":
            options, answer = {"A": "3", "B": "4", "C": "5", "D": "6"}, "A"
        elif question_type == "MSQ":
            options, answer = {"A": "3", "B": "4", "C": "5", "D": "6"}, ["A", "B"]
        else:
            options, answer = {}, {"min": 3, "max": 3}
        return ProviderResult(value=GeneratedQuestion(
            stem="A new graph problem with enough detail to be checked.",
            question_type=question_type,
            marks=slot["marks"],
            options=options,
            answer=answer,
            solution_steps=["Apply the selected graph method."],
            subject=concept["subject"],
            topic=concept["topic"],
            subtopic=concept["subtopic"],
            difficulty=slot["difficulty"],
            skill=slot["skill"],
            scenario_structure="small weighted graph",
            solution_method="inspect graph edges",
        ))

    def solve(self, candidate):
        answer = 3 if candidate.question_type == "NAT" else candidate.answer
        return ProviderResult(value={"answer": answer, "is_unambiguous": True})


def test_generation_resumes_after_the_last_committed_slot(monkeypatch):
    topic = SyllabusTopic(
        id=1,
        subject="Algorithms",
        topic="Graph Algorithms",
        subtopic="Shortest paths",
        source_path="syllabus.pdf",
    )
    db = FakeSession([topic])
    provider = FakeProvider()
    monkeypatch.setattr(generator, "validate_pyq_sources", lambda _db: None)
    monkeypatch.setattr(generator, "OllamaProvider", lambda _settings: provider)
    monkeypatch.setattr(generator, "_validate_question", lambda *_args: None)
    monkeypatch.setattr(generator, "_find_database_duplicate", lambda *_args: None)

    existing = Question(id=uuid.uuid4())
    progress = []
    slots = [{"section": "CS", "marks": 1}, {"section": "CS", "marks": 1}]
    costs_before_restart = {
        "usd": 0.0,
        "llm_calls": 4,
        "embedding_calls": 0,
        "accepted": 1,
        "rejected": 2,
        "duplicates": 1,
    }

    generated, costs = generator.generate_questions(
        db,
        slots,
        {},
        Settings(_env_file=None, llm_provider="ollama", embedding_provider="local_hash"),
        uuid.uuid4(),
        progress_callback=lambda current, total, question, totals: progress.append(
            (current, total, question.id, totals.copy())
        ),
        resume_questions=[existing],
        initial_costs=costs_before_restart,
    )

    assert len(generated) == 2
    assert generated[0] is existing
    assert provider.generated == 1
    assert costs["accepted"] == 2
    assert costs["llm_calls"] == 6
    assert progress[0][:3] == (2, 2, generated[1].id)


def test_authoring_and_independent_solving_run_with_bounded_concurrency(monkeypatch):
    topic = SyllabusTopic(
        id=1,
        subject="Algorithms",
        topic="Graph Algorithms",
        subtopic="Shortest paths",
        source_path="syllabus.pdf",
    )
    db = FakeSession([topic])
    barrier = threading.Barrier(3)
    provider = FakeProvider()
    original_generate = provider.generate

    def synchronized_generate(*args, **kwargs):
        barrier.wait(timeout=3)
        return original_generate(*args, **kwargs)

    provider.generate = synchronized_generate
    monkeypatch.setattr(generator, "validate_pyq_sources", lambda _db: None)
    monkeypatch.setattr(generator, "OllamaProvider", lambda _settings: provider)
    monkeypatch.setattr(generator, "_validate_question", lambda *_args: None)
    monkeypatch.setattr(generator, "_find_database_duplicate", lambda *_args: None)

    slots = [{"section": "CS", "marks": 1} for _ in range(3)]
    generated, costs = generator.generate_questions(
        db,
        slots,
        {},
        Settings(
            _env_file=None,
            llm_provider="ollama",
            embedding_provider="local_hash",
            generation_concurrency=3,
        ),
        uuid.uuid4(),
        progress_callback=lambda *_args: None,
    )

    assert len(generated) == 3
    assert costs["llm_calls"] == 6


def test_failed_generation_keeps_committed_progress_for_resume(monkeypatch):
    topic = SyllabusTopic(
        id=1,
        subject="Algorithms",
        topic="Graph Algorithms",
        subtopic="Shortest paths",
        source_path="syllabus.pdf",
    )

    class FailingProvider(FakeProvider):
        fail_second_slot = True

        def generate(self, slot, *args, **kwargs):
            if slot["marks"] == 2 and self.fail_second_slot:
                raise ProviderError("temporary provider overload")
            return super().generate(slot, *args, **kwargs)

    provider = FailingProvider()
    monkeypatch.setattr(generator, "validate_pyq_sources", lambda _db: None)
    monkeypatch.setattr(generator, "OllamaProvider", lambda _settings: provider)
    monkeypatch.setattr(generator, "_validate_question", lambda *_args: None)
    monkeypatch.setattr(generator, "_find_database_duplicate", lambda *_args: None)
    settings = Settings(
        _env_file=None,
        llm_provider="ollama",
        embedding_provider="local_hash",
        generation_concurrency=2,
        generation_retries=1,
    )
    slots = [{"section": "CS", "marks": 1}, {"section": "CS", "marks": 2}]
    saved_progress = []

    with pytest.raises(generator.GenerationError, match="slot 2 after retries"):
        generator.generate_questions(
            FakeSession([topic]),
            slots,
            {},
            settings,
            uuid.uuid4(),
            progress_callback=lambda current, total, question, totals: saved_progress.append(
                (current, total, question, totals.copy())
            ),
        )

    assert [(current, total) for current, total, *_ in saved_progress] == [(1, 2)]
    committed_question = saved_progress[0][2]

    provider.fail_second_slot = False
    resumed, costs = generator.generate_questions(
        FakeSession([topic]),
        slots,
        {},
        settings,
        uuid.uuid4(),
        resume_questions=[committed_question],
        initial_costs=saved_progress[0][3],
        progress_callback=lambda *_args: None,
    )

    assert resumed[0] is committed_question
    assert len(resumed) == 2
    assert costs["accepted"] == 2
    assert provider.generated == 2
