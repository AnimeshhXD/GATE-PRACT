from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import threading
import time
from typing import Any

from pydantic import BaseModel, Field

TOKEN_TTL_SECONDS = 6 * 60 * 60
LOGIN_FAILURE_LIMIT = 8
LOGIN_FAILURE_WINDOW_SECONDS = 300


class LoginRequest(BaseModel):
    password: str = Field(min_length=1, max_length=256)


class AuthConfigurationError(RuntimeError):
    pass


class LoginRateLimited(PermissionError):
    pass


class LoginAttemptLimiter:
    def __init__(
        self,
        max_failures: int = LOGIN_FAILURE_LIMIT,
        window_seconds: int = LOGIN_FAILURE_WINDOW_SECONDS,
    ) -> None:
        self.max_failures = max_failures
        self.window_seconds = window_seconds
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._failures.clear()

    def check(self, key: str) -> None:
        now = time.time()
        with self._lock:
            stamps = [stamp for stamp in self._failures.get(key, []) if now - stamp < self.window_seconds]
            self._failures[key] = stamps
            if len(stamps) >= self.max_failures:
                raise LoginRateLimited("Too many failed sign-in attempts. Try again later.")

    def record_failure(self, key: str) -> None:
        with self._lock:
            self._failures.setdefault(key, []).append(time.time())

    def clear(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


LOGIN_ATTEMPT_LIMITER = LoginAttemptLimiter()


def _ensure_auth_configuration(
    app_password: str | None = None,
    token_secret: str | None = None,
) -> tuple[str, bytes]:
    password = os.environ.get("APP_PASSWORD", "") if app_password is None else app_password
    secret = os.environ.get("APP_TOKEN_SECRET", "") if token_secret is None else token_secret
    if not password:
        raise AuthConfigurationError("APP_PASSWORD must be configured.")
    if len(secret.encode("utf-8")) < 32:
        raise AuthConfigurationError("APP_TOKEN_SECRET must contain at least 32 bytes.")
    return password, secret.encode("utf-8")


def _encode_segment(value: dict[str, Any]) -> str:
    encoded = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return base64.urlsafe_b64encode(encoded).rstrip(b"=").decode("ascii")


def _decode_segment(value: str) -> dict[str, Any]:
    padded = value + "=" * (-len(value) % 4)
    decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
    result = json.loads(decoded)
    if not isinstance(result, dict):
        raise ValueError("Token segment must be a JSON object.")
    return result


def issue_access_token(
    password: str,
    *,
    app_password: str | None = None,
    token_secret: str | None = None,
    now: int | None = None,
) -> str:
    expected_password, secret = _ensure_auth_configuration(app_password, token_secret)
    if not hmac.compare_digest(password.encode("utf-8"), expected_password.encode("utf-8")):
        raise PermissionError("Invalid shared password.")

    issued_at = int(time.time()) if now is None else now
    header = _encode_segment({"alg": "HS256", "typ": "JWT"})
    payload = _encode_segment({"exp": issued_at + TOKEN_TTL_SECONDS, "iat": issued_at})
    signing_input = f"{header}.{payload}".encode("ascii")
    signature = hmac.new(secret, signing_input, hashlib.sha256).digest()
    encoded_signature = base64.urlsafe_b64encode(signature).rstrip(b"=").decode("ascii")
    return f"{header}.{payload}.{encoded_signature}"


def verify_access_token(
    token: str,
    *,
    app_password: str | None = None,
    token_secret: str | None = None,
    now: int | None = None,
) -> bool:
    try:
        header_part, payload_part, signature_part = token.split(".")
        _, secret = _ensure_auth_configuration(app_password, token_secret)
        signing_input = f"{header_part}.{payload_part}".encode("ascii")
        expected_signature = hmac.new(secret, signing_input, hashlib.sha256).digest()
        padded_signature = signature_part + "=" * (-len(signature_part) % 4)
        supplied_signature = base64.urlsafe_b64decode(padded_signature.encode("ascii"))
        if not hmac.compare_digest(supplied_signature, expected_signature):
            return False

        header = _decode_segment(header_part)
        payload = _decode_segment(payload_part)
        if header != {"alg": "HS256", "typ": "JWT"} or set(payload) != {"exp", "iat"}:
            return False
        issued_at, expires_at = payload["iat"], payload["exp"]
        if type(issued_at) is not int or type(expires_at) is not int:
            return False
        current_time = int(time.time()) if now is None else now
        return (
            issued_at <= current_time
            and current_time < expires_at
            and 0 < expires_at - issued_at <= TOKEN_TTL_SECONDS
        )
    except AuthConfigurationError:
        raise
    except (UnicodeError, ValueError, TypeError, json.JSONDecodeError):
        return False


def verify_authorization_header(
    authorization: str | None,
    *,
    app_password: str | None = None,
    token_secret: str | None = None,
) -> bool:
    if authorization is None:
        return False
    scheme, separator, token = authorization.partition(" ")
    return bool(
        separator
        and scheme.casefold() == "bearer"
        and token
        and verify_access_token(token, app_password=app_password, token_secret=token_secret)
    )
