from __future__ import annotations

import logging
import os
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
import fitz

from app.auth import (
    TOKEN_TTL_SECONDS,
    AuthConfigurationError,
    LOGIN_ATTEMPT_LIMITER,
    LoginRateLimited,
    LoginRequest,
    issue_access_token,
    verify_authorization_header,
)
from app.config import get_settings
from app.attempt_service import prepare_generation
from app.db import get_db, initialize_database
from app.document_review import validate_document_review
from app.domain import (
    hash_embedding,
    infer_solution_method,
    logic_fingerprint,
    score_attempt,
    score_response,
    searchable_question_text,
    text_hash,
)
from app.extraction import has_indexable_stem
from app.generator import GenerationError
from app.ingestion import ingest_corpus, latest_profile, rebuild_profile
from app.models import (
    ApplicationSetting,
    AttemptQuestion,
    GenerationEvent,
    GenerationJob,
    MockAttempt,
    Question,
    QuestionReport,
    SourceDocument,
    SourceDocumentReview,
    SyllabusTopic,
)
from app.schemas import (
    AdaptiveRequest,
    CompleteDocumentReviewRequest,
    GenerateRequest,
    ManualQuestionRequest,
    ReportRequest,
    ReviewPageRequest,
    SaveResponseRequest,
)
from app.providers import close_provider_client

settings = get_settings()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    initialize_database()
    logger.info("Started %s", _app.title)
    try:
        yield
    finally:
        close_provider_client()
        logger.info("Stopped %s", _app.title)


app = FastAPI(
    title="GATE CS Mock Generator",
    version="1.0.0",
    description=(
        "Single-shared-access deployment. Configure APP_PASSWORD and APP_TOKEN_SECRET; "
        "there are no user accounts or per-user authorization claims. "
        "DAILY_GENERATION_JOB_CAP limits accepted generation jobs globally per UTC day."
    ),
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def require_shared_access(request, call_next):
    if request.method == "OPTIONS":
        return await call_next(request)
    if (request.method, request.url.path) in {
        ("GET", "/api/health"),
        ("POST", "/api/login"),
    }:
        return await call_next(request)
    try:
        if not verify_authorization_header(
            request.headers.get("authorization"),
            app_password=os.environ.get("APP_PASSWORD", settings.app_password),
            token_secret=os.environ.get("APP_TOKEN_SECRET", settings.app_token_secret),
        ):
            return JSONResponse(
                status_code=401,
                content={"detail": "A valid bearer token is required."},
                headers={"WWW-Authenticate": "Bearer"},
            )
    except AuthConfigurationError as error:
        return JSONResponse(status_code=503, content={"detail": str(error)})
    return await call_next(request)


@app.post("/api/login")
def login(payload: LoginRequest, request: Request) -> dict[str, Any]:
    client_key = request.client.host if request.client else "unknown"
    try:
        LOGIN_ATTEMPT_LIMITER.check(client_key)
        token = issue_access_token(
            payload.password,
            app_password=os.environ.get("APP_PASSWORD", settings.app_password),
            token_secret=os.environ.get("APP_TOKEN_SECRET", settings.app_token_secret),
        )
    except AuthConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except LoginRateLimited as error:
        raise HTTPException(
            status_code=429,
            detail=str(error),
            headers={"Retry-After": str(LOGIN_ATTEMPT_LIMITER.window_seconds)},
        ) from error
    except PermissionError as error:
        LOGIN_ATTEMPT_LIMITER.record_failure(client_key)
        raise HTTPException(
            status_code=401,
            detail="Invalid shared password.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from error
    LOGIN_ATTEMPT_LIMITER.clear(client_key)
    return {"access_token": token, "token_type": "bearer", "expires_in": TOKEN_TTL_SECONDS}


@app.get("/api/health")
def health(db: Session = Depends(get_db)) -> dict[str, str]:
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError as error:
        logger.exception("Database readiness check failed")
        raise HTTPException(status_code=503, detail="Database is unavailable.") from error
    return {"status": "ok", "database": "ok"}


def _daily_generation_job_cap() -> int:
    value = os.environ.get("DAILY_GENERATION_JOB_CAP", str(settings.daily_generation_job_cap))
    try:
        cap = int(value)
    except ValueError as error:
        raise HTTPException(status_code=503, detail="DAILY_GENERATION_JOB_CAP must be an integer.") from error
    if cap < 0:
        raise HTTPException(status_code=503, detail="DAILY_GENERATION_JOB_CAP cannot be negative.")
    return cap


def _reserve_daily_generation_job(
    db: Session,
    cap: int,
    *,
    today: date | None = None,
) -> None:
    current_date = (today or datetime.now(timezone.utc).date()).isoformat()
    db.execute(text("SELECT pg_advisory_xact_lock(:lock_id)"), {"lock_id": 7272029})
    counter = db.get(ApplicationSetting, "global_daily_generation_jobs")
    value = counter.value if counter is not None else {"date": current_date, "count": 0}
    if not isinstance(value, dict):
        raise HTTPException(status_code=503, detail="The persisted generation quota is invalid.")
    stored_date = value.get("date")
    try:
        date.fromisoformat(stored_date)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=503, detail="The persisted generation quota is invalid.") from error
    count = value.get("count") if stored_date == current_date else 0
    if type(count) is not int or count < 0:
        raise HTTPException(status_code=503, detail="The persisted generation quota is invalid.")
    if count >= cap:
        raise HTTPException(
            status_code=429,
            detail="The global daily generation-job limit has been reached. Try again tomorrow.",
        )

    updated_value = {"date": current_date, "count": count + 1}
    if counter is None:
        db.add(ApplicationSetting(key="global_daily_generation_jobs", value=updated_value))
    else:
        counter.value = updated_value


@app.post("/api/ingest")
def ingest(db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return ingest_corpus(db, settings)
    except (FileNotFoundError, ValueError) as error:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/api/analysis")
def analysis(db: Session = Depends(get_db)) -> dict[str, Any]:
    profile = latest_profile(db, settings)
    syllabus_rows = list(db.scalars(select(SyllabusTopic).order_by(SyllabusTopic.subject, SyllabusTopic.topic)))
    subjects = sorted({row.subject for row in syllabus_rows})
    syllabus_topics = sorted({
        (row.subject, row.topic)
        for row in syllabus_rows
    })
    return {
        "profile": profile,
        "subjects": subjects,
        "syllabus_topics": [{"subject": subject, "topic": topic} for subject, topic in syllabus_topics],
        "documents": {
            "total": db.scalar(select(func.count()).select_from(SourceDocument)) or 0,
            "needs_ocr_or_review": db.scalar(
                select(func.count()).select_from(SourceDocument).where(SourceDocument.parse_status != "parsed")
            ) or 0,
        },
        "questions": {
            "total": db.scalar(select(func.count()).select_from(Question)) or 0,
            "review_required": db.scalar(
                select(func.count()).select_from(Question).where(Question.review_required.is_(True))
            ) or 0,
            "out_of_syllabus": db.scalar(
                select(func.count()).select_from(Question).where(Question.in_syllabus.is_(False))
            ) or 0,
        },
        "generation": _generation_metrics(db),
    }


@app.get("/api/review")
def review(db: Session = Depends(get_db)) -> dict[str, Any]:
    questions = list(db.scalars(
        select(Question).where(Question.review_required.is_(True)).order_by(Question.year.desc(), Question.number)
    ))
    documents = list(db.scalars(
        select(SourceDocument).where(SourceDocument.parse_status != "parsed").order_by(SourceDocument.year.desc())
    ))
    return {
        "questions": [
            {
                "id": str(question.id),
                "source_document_id": question.source_document_id,
                "year": question.year,
                "session": question.session,
                "number": question.number,
                "exam_section": question.metadata_json.get("exam_section", "CS"),
                "subject": question.subject,
                "topic": question.topic,
                "question_type": question.question_type,
                "marks": question.marks,
                "parse_confidence": question.parse_confidence,
                "in_syllabus": question.in_syllabus,
                "review_reasons": _review_reasons(question),
                "stem": question.stem,
                "options": question.options,
                "source_page": question.source_page,
                "has_figure_or_table": question.metadata_json.get("has_figure_or_table", False),
            }
            for question in questions
        ],
        "documents": [
            {
                "id": document.id,
                "path": document.path,
                "year": document.year,
                "status": document.parse_status,
                "pages": document.page_count,
            }
            for document in documents
        ],
    }


def _source_document_for_review(document_id: int, db: Session) -> SourceDocument:
    document = db.get(SourceDocument, document_id)
    if document is None or document.document_type != "pyq":
        raise HTTPException(status_code=404, detail="PYQ source document was not found.")
    return document


def _get_document_review(document: SourceDocument, db: Session) -> SourceDocumentReview:
    review_row = db.get(SourceDocumentReview, document.id)
    if review_row is None:
        review_row = SourceDocumentReview(
            source_document_id=document.id,
            content_sha256=document.content_sha256,
            reviewed_pages=[],
            expected_questions=[],
        )
        db.add(review_row)
        db.flush()
    elif review_row.content_sha256 != document.content_sha256:
        review_row.content_sha256 = document.content_sha256
        review_row.reviewed_pages = []
        review_row.expected_questions = []
        review_row.completed_at = None
        document.parse_status = "partial_question_parse_review"
        db.flush()
    return review_row


def _review_question_data(question: Question) -> dict[str, Any]:
    return {
        "id": str(question.id),
        "session": question.session,
        "number": question.number,
        "exam_section": question.metadata_json.get("exam_section", "CS"),
        "stem": question.stem,
        "source_page": question.source_page,
        "manually_transcribed": question.metadata_json.get("manually_transcribed", False),
        "has_indexable_stem": has_indexable_stem(question.stem),
    }


@app.get("/api/review/documents/{document_id}")
def review_document_detail(document_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    document = _source_document_for_review(document_id, db)
    review_row = _get_document_review(document, db)
    questions = list(db.scalars(
        select(Question)
        .where(Question.source_document_id == document.id)
        .order_by(Question.source_page, Question.session, Question.number, Question.created_at)
    ))
    db.commit()
    return {
        "document": {
            "id": document.id,
            "path": document.path,
            "year": document.year,
            "status": document.parse_status,
            "pages": document.page_count,
            "completed_at": review_row.completed_at.isoformat() if review_row.completed_at else None,
        },
        "reviewed_pages": review_row.reviewed_pages,
        "expected_questions": review_row.expected_questions,
        "questions": [_review_question_data(question) for question in questions],
    }


@app.get("/api/review/documents/{document_id}/pages/{page_number}/image")
def review_document_page_image(document_id: int, page_number: int, db: Session = Depends(get_db)) -> StreamingResponse:
    document_row = _source_document_for_review(document_id, db)
    if page_number < 1 or page_number > document_row.page_count:
        raise HTTPException(status_code=404, detail="Source page number is outside the document.")
    try:
        document = fitz.open(document_row.path)
    except (OSError, fitz.FileDataError) as error:
        raise HTTPException(status_code=404, detail=f"Cannot open source document: {error}") from error
    try:
        image = document[page_number - 1].get_pixmap(dpi=150, alpha=False).tobytes("png")
    finally:
        document.close()
    return StreamingResponse(BytesIO(image), media_type="image/png")


@app.put("/api/review/documents/{document_id}/pages/{page_number}")
def set_document_page_review(
    document_id: int,
    page_number: int,
    request: ReviewPageRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    document = _source_document_for_review(document_id, db)
    if page_number < 1 or page_number > document.page_count:
        raise HTTPException(status_code=404, detail="Source page number is outside the document.")
    review_row = _get_document_review(document, db)
    reviewed_pages = set(review_row.reviewed_pages)
    if request.reviewed:
        reviewed_pages.add(page_number)
    else:
        reviewed_pages.discard(page_number)
        review_row.completed_at = None
        document.parse_status = "partial_question_parse_review"
    review_row.reviewed_pages = sorted(reviewed_pages)
    db.commit()
    return {"reviewed_pages": review_row.reviewed_pages}


@app.post("/api/review/documents/{document_id}/questions", status_code=status.HTTP_201_CREATED)
def add_manually_transcribed_question(
    document_id: int,
    request: ManualQuestionRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    document = _source_document_for_review(document_id, db)
    if request.page > document.page_count:
        raise HTTPException(status_code=400, detail="Question source page is outside the document.")
    if not has_indexable_stem(request.stem):
        raise HTTPException(status_code=422, detail="Enter a readable question stem before saving it.")

    review_row = _get_document_review(document, db)
    indexed_text = searchable_question_text(request.stem)
    normalized_hash = text_hash(indexed_text)
    existing = list(db.scalars(
        select(Question).where(
            Question.source_document_id == document.id,
            Question.session == request.session,
            Question.number == request.number,
        )
    ))
    duplicate = next(
        (
            question for question in existing
            if question.metadata_json.get("exam_section", "CS") == request.exam_section
            and text_hash(question.stem) == text_hash(request.stem)
        ),
        None,
    )
    if duplicate:
        db.commit()
        return {"id": str(duplicate.id), "added": False}

    review_row.completed_at = None
    document.parse_status = "partial_question_parse_review"
    tags = {"topic": "Unclassified", "subtopic": "Manual source transcription"}
    embedding = hash_embedding(indexed_text)
    question = Question(
        source_document_id=document.id,
        year=document.year,
        session=request.session,
        number=request.number,
        subject="Unclassified",
        topic="Unclassified",
        subtopic="Manual source transcription",
        question_type="UNKNOWN",
        marks=None,
        options={},
        official_answer=None,
        difficulty=None,
        skill=None,
        solution_steps=[],
        trap=None,
        stem=request.stem.strip(),
        normalized_hash=normalized_hash,
        logic_fingerprint=logic_fingerprint(tags, infer_solution_method(request.stem), request.stem),
        embedding=embedding,
        parse_confidence=1.0,
        in_syllabus=False,
        review_required=True,
        generated=False,
        source_page=request.page,
        metadata_json={
            "exam_section": request.exam_section,
            "raw_options": {},
            "embedding_provider": "local_hash_v1:256",
            "manually_transcribed": True,
        },
    )
    db.add(question)
    db.commit()
    return {"id": str(question.id), "added": True}


@app.post("/api/review/documents/{document_id}/complete")
def complete_document_review(
    document_id: int,
    request: CompleteDocumentReviewRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    document = _source_document_for_review(document_id, db)
    review_row = _get_document_review(document, db)
    questions = list(db.scalars(
        select(Question).where(Question.source_document_id == document.id)
    ))
    expected = [item.model_dump() for item in request.expected_questions]
    available = [
        {
            "session": question.session,
            "number": question.number,
            "exam_section": question.metadata_json.get("exam_section", "CS"),
            "has_indexable_stem": has_indexable_stem(question.stem),
        }
        for question in questions
    ]
    try:
        validate_document_review(
            document.page_count,
            set(review_row.reviewed_pages),
            expected,
            available,
        )
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    review_row.expected_questions = expected
    review_row.completed_at = datetime.now(timezone.utc)
    document.parse_status = "parsed"
    profile = rebuild_profile(db, settings)
    db.commit()
    return {
        "status": document.parse_status,
        "expected_questions": len(expected),
        "profile_id": profile["profile_id"],
    }


@app.get("/api/review/questions/{question_id}/page-image")
def review_page_image(question_id: uuid.UUID, db: Session = Depends(get_db)) -> StreamingResponse:
    question = db.get(Question, question_id)
    if question is None or question.source_document_id is None or question.source_page is None:
        raise HTTPException(status_code=404, detail="Source page is not available for this question.")
    source = db.get(SourceDocument, question.source_document_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Source document is not available.")
    try:
        document = fitz.open(source.path)
    except (OSError, fitz.FileDataError) as error:
        raise HTTPException(status_code=404, detail=f"Cannot open source document: {error}") from error
    page_index = question.source_page - 1
    if page_index < 0 or page_index >= len(document):
        raise HTTPException(status_code=404, detail="Source page number is outside the document.")
    image = document[page_index].get_pixmap(dpi=150, alpha=False).tobytes("png")
    document.close()
    return StreamingResponse(BytesIO(image), media_type="image/png")


@app.put("/api/preferences/adaptive")
def set_adaptive(request: AdaptiveRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    setting = db.get(ApplicationSetting, "adaptive")
    value = {"enabled": request.enabled, "weak_topics": request.weak_topics}
    if setting is None:
        db.add(ApplicationSetting(key="adaptive", value=value))
    else:
        setting.value = value
    db.commit()
    return value


@app.get("/api/preferences/adaptive")
def get_adaptive(db: Session = Depends(get_db)) -> dict[str, Any]:
    setting = db.get(ApplicationSetting, "adaptive")
    return setting.value if setting else {"enabled": False, "weak_topics": []}


@app.post("/api/attempts", status_code=status.HTTP_202_ACCEPTED)
def create_attempt(request: GenerateRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        plan = prepare_generation(db, request, settings)
        active_jobs = db.scalar(
            select(func.count())
            .select_from(GenerationJob)
            .where(GenerationJob.status.in_(("queued", "running")))
        ) or 0
        if active_jobs >= settings.generation_queue_limit:
            raise HTTPException(
                status_code=429,
                detail="The generation queue is full. Wait for an active mock to finish and try again.",
            )
        _reserve_daily_generation_job(db, _daily_generation_job_cap())
        job = GenerationJob(
            id=uuid.uuid4(),
            attempt_id=uuid.uuid4(),
            request_json=plan,
            status="queued",
            progress_current=0,
            progress_total=len(plan["slots"]),
        )
        db.add(job)
        db.commit()
        return {
            "id": str(job.id),
            "status": job.status,
            "progress_current": job.progress_current,
            "progress_total": job.progress_total,
        }
    except GenerationError as error:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(error)) from error
    except HTTPException:
        db.rollback()
        raise
    except ValueError as error:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/api/generation-jobs/{job_id}")
def get_generation_job(job_id: uuid.UUID, db: Session = Depends(get_db)) -> dict[str, Any]:
    job = db.get(GenerationJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Generation job not found.")
    return {
        "id": str(job.id),
        "status": job.status,
        "progress_current": job.progress_current,
        "progress_total": job.progress_total,
        "attempt_id": str(job.attempt_id) if job.status == "completed" else None,
        "failure_reason": job.failure_reason,
        "result": job.result_json,
    }


@app.get("/api/attempts/{attempt_id}")
def get_attempt(attempt_id: uuid.UUID, db: Session = Depends(get_db)) -> dict[str, Any]:
    attempt = _get_attempt(db, attempt_id)
    if attempt.status == "in_progress" and _remaining_seconds(attempt) <= 0:
        _submit_attempt(db, attempt)
    items = _attempt_items(db, attempt_id)
    return {
        "id": str(attempt.id),
        "mode": attempt.mode,
        "status": attempt.status,
        "started_at": attempt.started_at,
        "duration_seconds": attempt.duration_seconds,
        "remaining_seconds": max(0, _remaining_seconds(attempt)) if attempt.status == "in_progress" else 0,
        "questions": [_question_for_exam(question, item) for item, question in items],
    }


@app.put("/api/attempts/{attempt_id}/questions/{question_id}")
def save_response(
    attempt_id: uuid.UUID,
    question_id: uuid.UUID,
    request: SaveResponseRequest,
    db: Session = Depends(get_db),
) -> dict[str, str]:
    attempt = _get_attempt(db, attempt_id)
    if attempt.status != "in_progress":
        raise HTTPException(status_code=409, detail="This exam has already been submitted.")
    if _remaining_seconds(attempt) <= 0:
        _submit_attempt(db, attempt)
        raise HTTPException(status_code=409, detail="Time expired; the exam was automatically submitted.")
    item = db.scalar(select(AttemptQuestion).where(
        AttemptQuestion.attempt_id == attempt_id,
        AttemptQuestion.question_id == question_id,
    ))
    if item is None:
        raise HTTPException(status_code=404, detail="Question does not belong to this exam.")
    item.response = request.response
    item.visited = request.visited
    item.marked_for_review = request.marked_for_review
    item.time_spent_seconds += request.time_spent_seconds
    db.commit()
    return {"status": "saved"}


@app.post("/api/attempts/{attempt_id}/submit")
def submit_attempt(attempt_id: uuid.UUID, db: Session = Depends(get_db)) -> dict[str, Any]:
    attempt = _get_attempt(db, attempt_id)
    if attempt.status == "in_progress":
        _submit_attempt(db, attempt)
    return attempt.result_json or {}


@app.get("/api/attempts/{attempt_id}/results")
def get_results(attempt_id: uuid.UUID, db: Session = Depends(get_db)) -> dict[str, Any]:
    attempt = _get_attempt(db, attempt_id)
    if attempt.status == "in_progress":
        raise HTTPException(status_code=409, detail="Solutions and results are available after submission.")
    return attempt.result_json or {}


@app.get("/api/attempts/{attempt_id}/solutions")
def get_solutions(attempt_id: uuid.UUID, db: Session = Depends(get_db)) -> dict[str, Any]:
    attempt = _get_attempt(db, attempt_id)
    if attempt.status != "submitted":
        raise HTTPException(status_code=409, detail="Solutions are available only after submission.")
    return {
        "solutions": [
            {
                "id": str(question.id),
                "number": item.ordinal + 1,
                "stem": question.stem,
                "options": question.options,
                "answer": question.metadata_json["answer"],
                "solution_steps": question.solution_steps,
                "topic": question.topic,
                "your_response": item.response,
                "time_spent_seconds": item.time_spent_seconds,
            }
            for item, question in _attempt_items(db, attempt_id)
        ]
    }


@app.post("/api/attempts/{attempt_id}/questions/{question_id}/report", status_code=201)
def report_question(
    attempt_id: uuid.UUID,
    question_id: uuid.UUID,
    request: ReportRequest,
    db: Session = Depends(get_db),
) -> dict[str, str]:
    attempt = _get_attempt(db, attempt_id)
    if attempt.status != "submitted":
        raise HTTPException(status_code=409, detail="Questions can be reported after submission.")
    belongs = db.scalar(select(AttemptQuestion.id).where(
        AttemptQuestion.attempt_id == attempt_id,
        AttemptQuestion.question_id == question_id,
    ))
    if not belongs:
        raise HTTPException(status_code=404, detail="Question does not belong to this exam.")
    db.add(QuestionReport(attempt_id=attempt_id, question_id=question_id, reason=request.reason))
    db.commit()
    return {"status": "reported"}


def _get_attempt(db: Session, attempt_id: uuid.UUID) -> MockAttempt:
    attempt = db.get(MockAttempt, attempt_id)
    if attempt is None:
        raise HTTPException(status_code=404, detail="Exam not found.")
    return attempt


def _remaining_seconds(attempt: MockAttempt) -> int:
    end = attempt.started_at + timedelta(seconds=attempt.duration_seconds)
    return max(0, int((end - datetime.now(timezone.utc)).total_seconds()))


def _attempt_items(db: Session, attempt_id: uuid.UUID) -> list[tuple[AttemptQuestion, Question]]:
    return list(db.execute(
        select(AttemptQuestion, Question)
        .join(Question, Question.id == AttemptQuestion.question_id)
        .where(AttemptQuestion.attempt_id == attempt_id)
        .order_by(AttemptQuestion.ordinal)
    ).tuples())


def _question_for_exam(question: Question, item: AttemptQuestion) -> dict[str, Any]:
    response = item.response
    answered = response not in (None, "", [])
    if item.marked_for_review and answered:
        state = "answered_marked"
    elif item.marked_for_review:
        state = "marked"
    elif answered:
        state = "answered"
    elif item.visited:
        state = "not_answered"
    else:
        state = "not_visited"
    return {
        "id": str(question.id),
        "number": item.ordinal + 1,
        "subject": question.subject,
        "topic": question.topic,
        "subtopic": question.subtopic,
        "question_type": question.question_type,
        "marks": question.marks,
        "stem": question.stem,
        "options": question.options,
        "response": response,
        "visited": item.visited,
        "marked_for_review": item.marked_for_review,
        "state": state,
    }


def _submit_attempt(db: Session, attempt: MockAttempt) -> None:
    items = _attempt_items(db, attempt.id)
    questions = [
        {
            "id": question.id,
            "answer": question.metadata_json["answer"],
            "marks": question.marks,
            "question_type": question.question_type,
            "topic": question.topic,
            "subject": question.subject,
        }
        for _, question in items
    ]
    responses = {str(question.id): item.response for item, question in items}
    result = score_attempt(questions, responses)
    subject_stats: dict[str, dict[str, float]] = {}
    for item, question in items:
        stats = subject_stats.setdefault(question.subject, {"score": 0.0, "possible": 0.0})
        stats["score"] += score_response(
            {
                "answer": question.metadata_json["answer"],
                "marks": question.marks,
                "question_type": question.question_type,
            },
            item.response,
        )
        stats["possible"] += float(question.marks)
    result["subject_breakdown"] = subject_stats
    result["time_per_question_seconds"] = {
        str(question.id): item.time_spent_seconds for item, question in items
    }
    result["weak_areas"] = sorted(
        result["topic_breakdown"].items(),
        key=lambda entry: entry[1]["score"] / entry[1]["possible"] if entry[1]["possible"] else 0,
    )[:5]
    result["submitted_at"] = datetime.now(timezone.utc).isoformat()
    result["adaptive_available"] = bool(result["weak_areas"])
    attempt.status = "submitted"
    attempt.submitted_at = datetime.now(timezone.utc)
    attempt.result_json = result
    db.commit()


def _review_reasons(question: Question) -> list[str]:
    reasons = []
    if question.parse_confidence < 0.65:
        reasons.append("Low-confidence text extraction or topic classification")
    if question.question_type == "UNKNOWN":
        reasons.append("Question type could not be determined")
    if question.marks is None:
        reasons.append("Marks could not be determined")
    if question.official_answer is None:
        reasons.append("Official answer is unavailable; no answer was inferred")
    if not question.in_syllabus:
        reasons.append("Out of syllabus or not confidently classified")
    if question.metadata_json.get("has_figure_or_table"):
        reasons.append("Contains an image/figure requiring visual review")
    return reasons


def _generation_metrics(db: Session) -> dict[str, Any]:
    events = list(db.scalars(select(GenerationEvent)))
    return {
        "accepted": sum(event.outcome == "accepted" for event in events),
        "rejected": sum(event.outcome in {"rejected", "duplicate"} for event in events),
        "duplicates_caught": sum(event.outcome == "duplicate" for event in events),
        "estimated_api_cost_usd": round(sum(event.estimated_cost_usd for event in events), 6),
    }
