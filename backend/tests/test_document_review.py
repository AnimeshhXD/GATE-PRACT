import pytest

from app.document_review import validate_document_review


def _question(session: int, section: str, number: int) -> dict:
    return {
        "session": session,
        "exam_section": section,
        "number": number,
        "has_indexable_stem": True,
    }


def test_document_cannot_be_completed_before_every_page_is_reviewed():
    with pytest.raises(ValueError, match="Unreviewed pages: 2"):
        validate_document_review(
            page_count=3,
            reviewed_pages={1, 3},
            expected_questions=[{"session": 1, "exam_section": "CS", "number": 1}],
            available_questions=[_question(1, "CS", 1)],
        )


def test_document_review_requires_each_expected_question_to_have_a_readable_stem():
    with pytest.raises(ValueError, match="session 1 CS Q2"):
        validate_document_review(
            page_count=1,
            reviewed_pages={1},
            expected_questions=[
                {"session": 1, "exam_section": "CS", "number": 1},
                {"session": 1, "exam_section": "CS", "number": 2},
            ],
            available_questions=[_question(1, "CS", 1)],
        )


def test_complete_review_accepts_reset_or_continuous_ga_cs_numbering():
    expected = [
        {"session": 1, "exam_section": "GA", "number": number}
        for number in range(1, 11)
    ] + [
        {"session": 1, "exam_section": "CS", "number": number}
        for number in range(1, 56)
    ]
    validate_document_review(
        page_count=2,
        reviewed_pages={1, 2},
        expected_questions=expected,
        available_questions=[_question(1, section, number) for section, end in (("GA", 10), ("CS", 55)) for number in range(1, end + 1)],
    )


def test_document_review_rejects_duplicates_and_numbering_gaps():
    duplicate = [
        {"session": 1, "exam_section": "CS", "number": 1},
        {"session": 1, "exam_section": "CS", "number": 1},
    ]
    with pytest.raises(ValueError, match="duplicate"):
        validate_document_review(1, {1}, duplicate, [_question(1, "CS", 1)])

    gap = [
        {"session": 1, "exam_section": "CS", "number": 1},
        {"session": 1, "exam_section": "CS", "number": 3},
    ]
    with pytest.raises(ValueError, match="contiguous"):
        validate_document_review(1, {1}, gap, [_question(1, "CS", 1), _question(1, "CS", 3)])
