from __future__ import annotations

import logging
import os
import socket
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError

from app.attempt_service import execute_generation
from app.config import get_settings
from app.db import SessionLocal, initialize_database
from app.generator import GenerationError
from app.models import GenerationJob, Question
from app.providers import close_provider_client

settings = get_settings()
logger = logging.getLogger("gate_generation_worker")
WORKER_ID = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex}"[:160]


def _claim_next_job() -> uuid.UUID | None:
    now = datetime.now(timezone.utc)
    lease_cutoff = now - timedelta(seconds=max(60, settings.generation_job_lease_seconds))
    with SessionLocal() as db:
        stale_jobs = list(db.scalars(
            select(GenerationJob)
            .where(
                GenerationJob.status == "running",
                GenerationJob.updated_at < lease_cutoff,
            )
            .order_by(GenerationJob.created_at)
            .with_for_update(skip_locked=True)
        ))
        for job in stale_jobs:
            job.status = "queued"
            job.worker_id = None
            job.failure_reason = None

        job = db.scalar(
            select(GenerationJob)
            .where(GenerationJob.status == "queued")
            .order_by(GenerationJob.created_at)
            .with_for_update(skip_locked=True)
            .limit(1)
        )
        if job is None:
            if stale_jobs:
                db.commit()
            return None
        job.status = "running"
        job.worker_id = WORKER_ID
        job.updated_at = now
        db.commit()
        return job.id


def _heartbeat(job_id: uuid.UUID, stop: threading.Event) -> None:
    interval = max(10.0, min(30.0, settings.generation_job_lease_seconds / 3))
    while not stop.wait(interval):
        try:
            with SessionLocal() as db:
                db.execute(
                    update(GenerationJob)
                    .where(
                        GenerationJob.id == job_id,
                        GenerationJob.status == "running",
                        GenerationJob.worker_id == WORKER_ID,
                    )
                    .values(updated_at=datetime.now(timezone.utc))
                )
                db.commit()
        except SQLAlchemyError:
            logger.exception("Heartbeat update failed for generation job %s", job_id)


def process_next_job() -> bool:
    job_id = _claim_next_job()
    if job_id is None:
        return False

    stop_heartbeat = threading.Event()
    heartbeat = threading.Thread(
        target=_heartbeat,
        args=(job_id, stop_heartbeat),
        name=f"generation-heartbeat-{job_id}",
        daemon=True,
    )
    heartbeat.start()
    with SessionLocal() as db:
        try:
            job = db.get(GenerationJob, job_id)
            if job is None or job.worker_id != WORKER_ID:
                raise RuntimeError(f"Claimed generation job {job_id} is no longer owned by this worker.")

            def save_progress(
                current: int,
                total: int,
                question: Question,
                totals: dict[str, Any],
            ) -> None:
                db.refresh(job)
                if job.status != "running" or job.worker_id != WORKER_ID:
                    raise RuntimeError(f"Generation job {job_id} is no longer owned by this worker.")
                job.completed_question_ids = [*job.completed_question_ids, str(question.id)]
                job.progress_current = current
                job.progress_total = total
                job.generation_totals = dict(totals)
                job.updated_at = datetime.now(timezone.utc)
                db.commit()

            logger.info("Starting generation job %s", job_id)
            question_ids = [uuid.UUID(value) for value in job.completed_question_ids]
            resume_questions: list[Question] = []
            for question_id in question_ids:
                question = db.get(Question, question_id)
                if question is None:
                    raise RuntimeError(f"Generation job {job_id} references a missing verified question.")
                resume_questions.append(question)
            result = execute_generation(
                db,
                job.request_json,
                settings,
                job.attempt_id,
                progress_callback=save_progress,
                resume_questions=resume_questions,
                initial_costs=job.generation_totals,
            )
            db.refresh(job)
            if job.status != "running" or job.worker_id != WORKER_ID:
                raise RuntimeError(f"Generation job {job_id} is no longer owned by this worker.")
            job.status = "completed"
            job.worker_id = None
            job.result_json = result
            job.updated_at = datetime.now(timezone.utc)
            db.commit()
            logger.info("Completed generation job %s", job_id)
        except Exception as error:
            db.rollback()
            job = db.get(GenerationJob, job_id)
            if job is not None and job.status == "running" and job.worker_id == WORKER_ID:
                job.status = "failed"
                job.worker_id = None
                if isinstance(error, (GenerationError, ValueError)):
                    job.failure_reason = str(error)
                    logger.warning("Generation job %s failed: %s", job_id, error)
                else:
                    job.failure_reason = (
                        f"Generation worker failed unexpectedly ({type(error).__name__}). "
                        "Check the worker logs and try again."
                    )
                    logger.exception("Generation job %s failed unexpectedly", job_id)
                job.updated_at = datetime.now(timezone.utc)
                db.commit()
            else:
                logger.warning("Worker lost ownership of generation job %s", job_id)
    stop_heartbeat.set()
    heartbeat.join(timeout=2)
    return True


def run_worker() -> None:
    initialize_database()
    logger.info("Generation worker %s is ready", WORKER_ID)
    try:
        while True:
            if not process_next_job():
                time.sleep(max(0.25, settings.generation_worker_poll_seconds))
    finally:
        close_provider_client()


if __name__ == "__main__":
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    run_worker()
