from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.domain import infer_solution_method, logic_fingerprint, searchable_question_text, text_hash
from app.extraction import (
    extract_pdf,
    has_indexable_stem,
    infer_year_session,
    parse_questions,
    parse_syllabus,
    question_numbering_issues,
)
from app.models import ExamProfile, Question, SourceDocument, SyllabusTopic
from app.profile import build_profile
from app.providers import EmbeddingProvider

PAPER_NAME_RE = re.compile(r"^CS(?:[12][_-]?)?20\d{2}.*\.pdf$", re.IGNORECASE)


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _store_syllabus(db: Session, path: Path, text: str) -> list[dict[str, str]]:
    topics = parse_syllabus(text)
    unique: dict[tuple[str, str, str], dict[str, str]] = {}
    for item in topics:
        key = (item["subject"], item["topic"], item["subtopic"])
        unique[key] = item
    unique[("General Aptitude", "General Aptitude", "Verbal ability, numerical ability, analytical reasoning")] = {
        "subject": "General Aptitude",
        "topic": "General Aptitude",
        "subtopic": "Verbal ability, numerical ability, analytical reasoning",
    }
    existing = {
        (row.subject, row.topic, row.subtopic)
        for row in db.scalars(select(SyllabusTopic))
    }
    for item in unique.values():
        key = (item["subject"], item["topic"], item["subtopic"])
        if key not in existing:
            db.add(SyllabusTopic(**item, source_path=str(path)))
    db.flush()
    return [{"subject": item["subject"], "topic": item["topic"], "subtopic": item["subtopic"]} for item in unique.values()]


def ingest_corpus(db: Session, settings: Settings, pyq_directory: str | None = None, syllabus_path: str | None = None) -> dict[str, Any]:
    directory = Path(pyq_directory or settings.pyq_directory)
    syllabus_file = Path(syllabus_path or settings.syllabus_path)
    if not directory.is_dir():
        raise FileNotFoundError(f"PYQ directory does not exist: {directory}")
    if not syllabus_file.is_file():
        raise FileNotFoundError(f"Syllabus PDF does not exist: {syllabus_file}")
    syllabus_text, syllabus_pages = extract_pdf(syllabus_file)
    if not syllabus_text.strip():
        raise ValueError("The syllabus PDF has no extractable text; OCR or a text-based copy is required.")
    syllabus_topics = _store_syllabus(db, syllabus_file, syllabus_text)
    syllabus_document = db.scalar(select(SourceDocument).where(SourceDocument.path == str(syllabus_file)))
    syllabus_digest = _digest(syllabus_file.read_bytes())
    if syllabus_document is None:
        db.add(SourceDocument(
            path=str(syllabus_file),
            content_sha256=syllabus_digest,
            document_type="syllabus",
            page_count=len(syllabus_pages),
            parse_status="parsed",
        ))
    else:
        syllabus_document.content_sha256 = syllabus_digest
        syllabus_document.page_count = len(syllabus_pages)
        syllabus_document.parse_status = "parsed"

    papers = sorted(path for path in directory.iterdir() if path.is_file() and PAPER_NAME_RE.match(path.name))
    document_count = question_count = newly_stored_questions = 0
    review_document_count = 0
    embedding_cost = 0.0
    embedder = EmbeddingProvider(settings)
    for path in papers:
        content = path.read_bytes()
        digest = _digest(content)
        year, session = infer_year_session(path.name)
        row = db.scalar(select(SourceDocument).where(SourceDocument.path == str(path)))
        if row is not None and row.content_sha256 == digest and row.parse_status == "parsed":
            document_count += 1
            continue
        text, pages = extract_pdf(path)
        if row is None:
            row = SourceDocument(
                path=str(path),
                content_sha256=digest,
                document_type="pyq",
                year=year,
                session=session,
                page_count=len(pages),
                parse_status="parsed",
            )
            db.add(row)
            db.flush()
        elif row.content_sha256 != digest:
            row.content_sha256 = digest
            row.year = year
            row.session = session
            row.page_count = len(pages)
        nonempty_pages = sum(bool(page["text"].strip()) for page in pages)
        if not text.strip():
            row.parse_status = "needs_ocr"
            review_document_count += 1
            document_count += 1
            continue
        parsed = parse_questions(text, pages, path.name, syllabus_topics)
        question_groups: dict[tuple[int | None, str], list[int]] = {}
        for item in parsed:
            question_groups.setdefault((item["session"], item["exam_section"]), []).append(item["number"])
        parsed_session_count = len({item["session"] for item in parsed})
        numbering_issues = question_numbering_issues(question_groups, text, parsed_session_count)
        content_issues = any(not has_indexable_stem(item["text"]) for item in parsed)
        if nonempty_pages < len(pages):
            row.parse_status = "partial_text_review"
            review_document_count += 1
        elif numbering_issues or content_issues:
            row.parse_status = "partial_question_parse_review"
            review_document_count += 1
        else:
            row.parse_status = "parsed" if parsed else (
                "needs_ocr" if re.search(r"Question Number\s*:", text, re.I) else "no_questions_detected"
            )
            if row.parse_status != "parsed":
                review_document_count += 1
        existing_questions = {
            (
                question.session,
                question.metadata_json.get("exam_section", "CS"),
                question.number,
                question.normalized_hash,
            )
            for question in db.scalars(select(Question).where(Question.source_document_id == row.id))
        }
        new_items = []
        indexed_texts = []
        for item in parsed:
            if len(item["text"]) < 10:
                continue
            indexed_text = searchable_question_text(item["text"], item["options"])
            if (item["session"], item["exam_section"], item["number"], text_hash(indexed_text)) in existing_questions:
                continue
            new_items.append(item)
            indexed_texts.append(indexed_text)
        if indexed_texts:
            vectors, cost, _ = embedder.embed_many_with_cost(indexed_texts)
            embedding_cost += cost
        else:
            vectors = []
        for item, indexed_text, embedding in zip(new_items, indexed_texts, vectors):
            stem = item["text"]
            normalized_hash = text_hash(indexed_text)
            identity = (item["session"], item["exam_section"], item["number"], normalized_hash)
            tags = {"topic": item["topic"], "subtopic": item["subtopic"]}
            fingerprint = logic_fingerprint(
                tags,
                infer_solution_method(stem),
                stem,
            )
            db.add(Question(
                source_document_id=row.id,
                year=item["year"],
                session=item["session"],
                number=item["number"],
                subject=item["subject"],
                topic=item["topic"],
                subtopic=item["subtopic"],
                question_type=item["question_type"],
                marks=item["marks"],
                options=item["options"],
                official_answer=item["official_answer"],
                difficulty=item["difficulty"],
                skill=item["skill"],
                solution_steps=item["solution_steps"],
                trap=item["trap"],
                stem=stem,
                normalized_hash=normalized_hash,
                logic_fingerprint=fingerprint,
                embedding=embedding,
                parse_confidence=item["parse_confidence"],
                in_syllabus=item["in_syllabus"],
                review_required=item["review_required"] or item["official_answer"] is None,
                source_page=item["source_page"],
                metadata_json={
                    "exam_section": item["exam_section"],
                    "has_figure_or_table": item["has_figure_or_table"],
                    "raw_options": item["options"],
                    "embedding_provider": embedder.signature,
                },
            ))
            question_count += 1
            newly_stored_questions += 1
            existing_questions.add(identity)
        document_count += 1
    db.flush()

    profile = rebuild_profile(db, settings)
    db.commit()
    return {
        "documents_seen": len(papers) + 1,
        "documents_processed": document_count + 1,
        "pyq_questions_extracted": question_count,
        "pyq_questions_added": newly_stored_questions,
        "documents_requiring_ocr_or_review": review_document_count,
        "estimated_embedding_cost_usd": round(embedding_cost, 6),
        "profile": profile,
    }


def _profile_rows(db: Session) -> list[dict[str, Any]]:
    return [
        {
            "year": question.year,
            "subject": question.subject,
            "topic": question.topic,
            "question_type": question.question_type,
            "marks": question.marks,
            "difficulty": question.difficulty,
            "trap": question.trap,
            "official_answer": question.official_answer,
            "in_syllabus": question.in_syllabus,
        }
        for question in db.scalars(select(Question))
        if not question.generated
    ]


def rebuild_profile(db: Session, settings: Settings) -> dict[str, Any]:
    profile = build_profile(_profile_rows(db), settings.recent_year_decay)
    profile_version = f'{profile["version"]}-{datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")}'
    db.add(ExamProfile(version=profile_version, profile_json=profile))
    profile["profile_id"] = profile_version
    return profile


def latest_profile(db: Session, settings: Settings) -> dict[str, Any]:
    row = db.scalar(select(ExamProfile).order_by(ExamProfile.created_at.desc(), ExamProfile.id.desc()))
    if row:
        return {**row.profile_json, "profile_id": row.version}
    return build_profile(_profile_rows(db), settings.recent_year_decay)
