from __future__ import annotations

from collections import defaultdict
from typing import Any


def validate_document_review(
    page_count: int,
    reviewed_pages: set[int],
    expected_questions: list[dict[str, Any]],
    available_questions: list[dict[str, Any]],
) -> None:
    missing_pages = sorted(set(range(1, page_count + 1)) - reviewed_pages)
    if missing_pages:
        preview = ", ".join(str(page) for page in missing_pages[:20])
        suffix = "..." if len(missing_pages) > 20 else ""
        raise ValueError(f"Review every PDF page before completing this document. Unreviewed pages: {preview}{suffix}")

    expected = [
        (item["session"], item["exam_section"], item["number"])
        for item in expected_questions
    ]
    expected_set = set(expected)
    if len(expected_set) != len(expected):
        raise ValueError("The expected question list contains duplicate session, section, and number entries.")

    numbers_by_session_section: dict[tuple[int, str], set[int]] = defaultdict(set)
    numbers_by_session: dict[int, set[int]] = defaultdict(set)
    for session, section, number in expected:
        numbers_by_session_section[(session, section)].add(number)
        numbers_by_session[session].add(number)

    for (session, section), numbers in numbers_by_session_section.items():
        if numbers != set(range(min(numbers), max(numbers) + 1)):
            raise ValueError(f"Expected {section} question numbers for session {session} must be contiguous.")
    for session, numbers in numbers_by_session.items():
        if numbers != set(range(1, max(numbers) + 1)):
            raise ValueError(f"Expected question numbers for session {session} must start at 1 without gaps.")

    available = {
        (item["session"], item["exam_section"], item["number"])
        for item in available_questions
        if item["has_indexable_stem"]
    }
    missing_questions = sorted(expected_set - available)
    if missing_questions:
        preview = ", ".join(
            f"session {session} {section} Q{number}"
            for session, section, number in missing_questions[:20]
        )
        suffix = "..." if len(missing_questions) > 20 else ""
        raise ValueError(f"Add or correct a readable stem for every expected question. Missing: {preview}{suffix}")
