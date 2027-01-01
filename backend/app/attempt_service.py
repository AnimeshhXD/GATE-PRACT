from __future__ import annotations

import uuid
from typing import Any, Callable

from sqlalchemy.orm import Session

from app.config import Settings
from app.domain import allocate_blueprint, validate_full_blueprint
from app.generator import generate_questions, validate_pyq_sources
from app.ingestion import latest_profile
from app.models import ApplicationSetting, AttemptQuestion, MockAttempt, Question
from app.schemas import GenerateRequest


def prepare_generation(db: Session, request: GenerateRequest, settings: Settings) -> dict[str, Any]:
    validate_pyq_sources(db)
    profile = latest_profile(db, settings)
    preference = db.get(ApplicationSetting, "adaptive")
    adaptive_topics = request.adaptive_topics
    if preference and preference.value.get("enabled") and not adaptive_topics:
        adaptive_topics = preference.value.get("weak_topics", [])
    slots = allocate_blueprint(
        profile,
        mode=request.mode,
        subject=request.subject,
        topic=request.topic,
        adaptive_topics=adaptive_topics,
    )
    if request.mode == "full":
        validate_full_blueprint(slots)
    return {
        "mode": request.mode,
        "adaptive_topics": adaptive_topics,
        "slots": slots,
        "profile": profile,
    }


def execute_generation(
    db: Session,
    plan: dict[str, Any],
    settings: Settings,
    attempt_id: uuid.UUID,
    progress_callback: Callable[[int, int, Question, dict[str, Any]], None] | None = None,
    resume_questions: list[Question] | None = None,
    initial_costs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    questions, costs = generate_questions(
        db,
        plan["slots"],
        plan["profile"],
        settings,
        attempt_id,
        progress_callback=progress_callback,
        resume_questions=resume_questions,
        initial_costs=initial_costs,
    )
    duration = 10800 if plan["mode"] == "full" else 1800
    attempt = MockAttempt(
        id=attempt_id,
        mode=plan["mode"],
        blueprint=plan["slots"],
        duration_seconds=duration,
        adaptive=bool(plan["adaptive_topics"]),
    )
    db.add(attempt)
    db.flush()
    for ordinal, question in enumerate(questions):
        db.add(AttemptQuestion(attempt_id=attempt.id, question_id=question.id, ordinal=ordinal))
    return {
        "attempt_id": str(attempt.id),
        "mode": attempt.mode,
        "duration_seconds": attempt.duration_seconds,
        "question_count": len(questions),
        "estimated_api_cost_usd": round(costs["usd"], 6),
        "generation": costs,
    }
