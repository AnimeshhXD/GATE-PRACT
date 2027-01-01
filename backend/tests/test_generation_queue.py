from fastapi import HTTPException

from app import main
from app.models import GenerationJob
from app.schemas import GenerateRequest


class FakeSession:
    def __init__(self, active_jobs=0):
        self.active_jobs = active_jobs
        self.added = None
        self.committed = False
        self.queries = []

    def scalar(self, query):
        self.queries.append(query)
        return self.active_jobs

    def add(self, value):
        self.added = value

    def commit(self):
        self.committed = True

    def rollback(self):
        pass


def test_attempt_creation_persists_a_job_without_running_generation(monkeypatch):
    plan = {
        "mode": "subject",
        "adaptive_topics": [],
        "slots": [{"number": 1}],
        "profile": {"profile_id": "test-profile"},
    }
    db = FakeSession()
    monkeypatch.setattr(main, "_reserve_daily_generation_job", lambda _db, _cap: None)

    def prepare(_db, request, settings):
        assert _db is db
        assert request.mode == "subject"
        assert settings is main.settings
        return plan

    monkeypatch.setattr(main, "prepare_generation", prepare)
    result = main.create_attempt(
        GenerateRequest(mode="subject", subject="Algorithms"),
        db,
    )

    assert result == {
        "id": str(db.added.id),
        "status": "queued",
        "progress_current": 0,
        "progress_total": 1,
    }
    assert isinstance(db.added, GenerationJob)
    assert db.added.request_json == plan
    assert db.committed
    assert len(db.queries) == 1


def test_attempt_creation_rejects_an_overfull_generation_queue(monkeypatch):
    db = FakeSession(active_jobs=main.settings.generation_queue_limit)
    monkeypatch.setattr(main, "_reserve_daily_generation_job", lambda _db, _cap: None)

    def prepare(_db, request, settings):
        assert _db is db
        assert request.mode == "full"
        assert settings is main.settings
        return {"mode": "full", "slots": [], "profile": {}, "adaptive_topics": []}

    monkeypatch.setattr(main, "prepare_generation", prepare)
    try:
        main.create_attempt(GenerateRequest(), db)
    except HTTPException as error:
        assert error.status_code == 429
        assert db.added is None
        assert not db.committed
    else:
        raise AssertionError("An overfull queue must reject new jobs.")
