from datetime import date

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import auth, main
from app.auth import LOGIN_ATTEMPT_LIMITER, LOGIN_FAILURE_LIMIT
from app.models import ApplicationSetting


SECRET = "test-secret-with-at-least-thirty-two-bytes"


@pytest.fixture(autouse=True)
def reset_login_limiter():
    LOGIN_ATTEMPT_LIMITER.reset()
    yield
    LOGIN_ATTEMPT_LIMITER.reset()


def test_access_tokens_are_signed_short_lived_and_have_no_identity_claims(monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "shared-password")
    monkeypatch.setenv("APP_TOKEN_SECRET", SECRET)

    token = auth.issue_access_token("shared-password", now=100)
    header, payload = token.split(".")[:2]

    assert auth.verify_access_token(token, now=100)
    assert auth._decode_segment(header) == {"alg": "HS256", "typ": "JWT"}
    assert auth._decode_segment(payload) == {"exp": 100 + auth.TOKEN_TTL_SECONDS, "iat": 100}
    assert not auth.verify_access_token(token, now=100 + auth.TOKEN_TTL_SECONDS)
    assert not auth.verify_access_token(token[:-1] + ("a" if token[-1] != "a" else "b"), now=100)


def test_login_and_endpoint_access_use_the_shared_password_and_bearer_token(monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "shared-password")
    monkeypatch.setenv("APP_TOKEN_SECRET", SECRET)

    class FakeDB:
        def execute(self, statement):
            assert statement is not None
            return None

        def scalars(self, statement):
            assert statement is not None
            return []

    db = FakeDB()

    def get_db():
        yield db

    main.app.dependency_overrides[main.get_db] = get_db
    try:
        client = TestClient(main.app)
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/review").status_code == 401

        invalid_login = client.post("/api/login", json={"password": "wrong"})
        assert invalid_login.status_code == 401

        response = client.post("/api/login", json={"password": "shared-password"})
        assert response.status_code == 200
        result = response.json()
        assert result["token_type"] == "bearer"
        assert result["expires_in"] == auth.TOKEN_TTL_SECONDS
        assert client.get(
            "/api/review",
            headers={"Authorization": f"Bearer {result['access_token']}"},
        ).status_code == 200
    finally:
        main.app.dependency_overrides.pop(main.get_db, None)


def test_login_failures_are_rate_limited(monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "shared-password")
    monkeypatch.setenv("APP_TOKEN_SECRET", SECRET)
    client = TestClient(main.app)

    for _ in range(LOGIN_FAILURE_LIMIT):
        response = client.post("/api/login", json={"password": "wrong"})
        assert response.status_code == 401

    limited = client.post("/api/login", json={"password": "wrong"})
    assert limited.status_code == 429
    assert "Try again later" in limited.json()["detail"]

    blocked_valid = client.post("/api/login", json={"password": "shared-password"})
    assert blocked_valid.status_code == 429


def test_cors_preflight_is_allowed_without_authentication():
    client = TestClient(main.app)

    response = client.options(
        "/api/analysis",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


class QuotaSession:
    def __init__(self):
        self.setting = None
        self.lock_acquired = False

    def execute(self, statement, parameters):
        assert "pg_advisory_xact_lock" in str(statement)
        assert parameters == {"lock_id": 7272029}
        self.lock_acquired = True

    def get(self, model, key):
        assert self.lock_acquired
        assert model is ApplicationSetting
        assert key == "global_daily_generation_jobs"
        return self.setting

    def add(self, setting):
        self.setting = setting


def test_daily_generation_quota_persists_counts_resets_by_utc_date_and_rejects_at_cap():
    db = QuotaSession()
    today = date(2026, 12, 28)

    main._reserve_daily_generation_job(db, 1, today=today)
    assert db.setting.value == {"date": today.isoformat(), "count": 1}

    with pytest.raises(HTTPException) as error:
        main._reserve_daily_generation_job(db, 1, today=today)
    assert error.value.status_code == 429

    tomorrow = date(2026, 12, 29)
    main._reserve_daily_generation_job(db, 1, today=tomorrow)
    assert db.setting.value == {"date": tomorrow.isoformat(), "count": 1}


def test_quota_cap_is_read_from_environment(monkeypatch):
    monkeypatch.setenv("DAILY_GENERATION_JOB_CAP", "7")
    assert main._daily_generation_job_cap() == 7

    monkeypatch.setenv("DAILY_GENERATION_JOB_CAP", "invalid")
    with pytest.raises(HTTPException) as error:
        main._daily_generation_job_cap()
    assert error.value.status_code == 503
