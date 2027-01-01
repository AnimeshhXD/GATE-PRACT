from app.extraction import (
    _ocr_quality,
    declared_question_count,
    has_indexable_stem,
    infer_year_session,
    parse_questions,
    parse_syllabus,
    question_numbering_issues,
)


def test_syllabus_sections_become_subject_entries():
    topics = parse_syllabus("Section 1: Engineering Mathematics\nMatrices and determinants.\nSection 2: Digital Logic\nBoolean algebra.")
    assert topics[0]["subject"] == "Engineering Mathematics"
    assert any(topic["subject"] == "Digital Logic" for topic in topics)


def test_paper_filename_year_and_session():
    assert infer_year_session("CS12025.pdf") == (2025, 1)
    assert infer_year_session("CS2-2017.pdf") == (2017, 2)
    assert infer_year_session("CS2007.pdf") == (2007, None)


def test_parse_preserves_unknown_answers_and_flags_uncertain_question():
    text = """General Aptitude
Q.1 – Q.5 Carry ONE mark Each
Q.1
What is a simple arithmetic value?
(A) 1
(B) 2
(C) 3
(D) 4
"""
    page = [{"page": 1, "text": text, "has_images": False}]
    result = parse_questions(text, page, "CS12025.pdf", [])
    assert len(result) == 1
    assert result[0]["question_type"] == "MCQ"
    assert result[0]["marks"] == 1
    assert result[0]["official_answer"] is None
    assert result[0]["in_syllabus"] is True
    assert result[0]["review_required"] is True


def test_metadata_only_question_stems_do_not_count_as_indexed_content():
    assert not has_indexable_stem("Question Number : 1 Question Type : MCQ\nOptions :")
    assert has_indexable_stem("Question Number : 1\nA descriptive stem with enough readable content.")
    assert has_indexable_stem("Q.3\nlim\nx→4\nsin(x−4)\nx−4\n=")


def test_declared_question_ranges_reveal_missing_prefixes_and_suffixes():
    assert declared_question_count("Q1 - Q5 carry one mark each.\nQ6 - Q10 carry two marks each.") == 10
    assert declared_question_count("Q.1 — Q.5 Multiple Choice Question (MCQ), carry ONE mark each.") == 5
    repeated_header = """Q.1 to Q.5 carry one mark each.
Q.6 to Q.10 carry two marks each.
Q.1 - Q.5 Carry ONE mark Each
Q.6 - Q.10 Carry TWO marks Each
"""
    assert declared_question_count(repeated_header) == 10
    session_papers = """Q.1 to Q.5 carry one mark each.
SESSION - 1
Q.1 to Q.5 carry one mark each.
SESSION - 2
Q.1 to Q.5 carry one mark each.
"""
    assert declared_question_count(session_papers, 2) == 10
    assert declared_question_count("Q.1 to Q.5 carry one mark each.\n" * 4, 2) == 10
    assert declared_question_count("Q.1 to Q.5 carry one mark each.\nQ.46 to Q.555 carry two marks each.") == 5


def test_numbering_uses_complete_parsed_coverage_when_ocr_corrupts_mark_ranges():
    full_paper = {
        (1, "GA"): list(range(1, 11)),
        (1, "CS"): list(range(11, 66)),
    }
    ranges = """Q.1 to Q.5 carry one mark each.
Q.6 to Q.10 carry two marks each.
Q.11 to Q.22 carry one mark each.
Q.23 to Q.27 carry one mark each.
Q.28 to Q.35 carry one mark each.
Q.36 to Q.45 carry two marks each.
Q.46 to Q.555 carry two marks each.
Q.56 to Q.65 carry two marks each."""
    assert not question_numbering_issues(full_paper, ranges, 1)
    missing_last_question = {
        (1, "GA"): list(range(1, 11)),
        (1, "CS"): list(range(11, 65)),
    }
    assert question_numbering_issues(missing_last_question, ranges, 1)


def test_question_labels_with_zero_are_not_accepted_as_question_starts():
    text = "Q.0\nA table of zero and one values is shown here."
    parsed = parse_questions(text, [{"page": 1, "text": text, "has_images": False}], "CS2012.pdf", [])
    assert parsed == []


def test_ocr_quality_prefers_question_stems_over_label_only_text():
    label_only = """Q.No. 1
(A)
(B)
(C)
(D)
Q.No. 2
(A)
(B)
(C)
(D)"""
    readable = """Q.No. 1
Which option satisfies the complete condition described in this question?
(A) first
(B) second
Q.No. 2
Determine the value produced by the following sequence of operations.
(A) first
(B) second"""
    assert _ocr_quality(readable) > _ocr_quality(label_only)


def test_inline_question_labels_and_explicit_nat_are_parsed():
    text = """Q.1 - Q.2 Carry TWO marks Each
Q.1 Choose the correct response.
(A) 1
(B) 2
(C) 3
(D) 4
Q.2 The value printed by the program is ______ (Answer in integer)
"""
    page = [{"page": 1, "text": text, "has_images": False}]
    parsed = parse_questions(text, page, "CS12025.pdf", [])
    assert [item["number"] for item in parsed] == [1, 2]
    assert [item["marks"] for item in parsed] == [2, 2]
    assert parsed[0]["question_type"] == "MCQ"
    assert parsed[1]["question_type"] == "NAT"


def test_question_metadata_and_q_no_labels_are_parsed_with_numeric_mark_ranges():
    text = """SESSION - 1
Q. 1 to Q. 2 carry 1 mark each.
Question Number : 1 Question Type : MCQ
Which option follows from the complete condition described in this question?
(A) one
(B) two
(C) three
(D) four
Q.No. 2
Which option follows from the complete condition described in this question?
(A) one
(B) two
(C) three
(D) four
"""
    parsed = parse_questions(text, [{"page": 1, "text": text, "has_images": False}], "CS2015.pdf", [])
    assert [item["number"] for item in parsed] == [1, 2]
    assert [item["marks"] for item in parsed] == [1, 1]
    assert all(item["session"] == 1 for item in parsed)
    assert all(item["question_type"] == "MCQ" for item in parsed)


def test_ocr_bare_question_labels_are_parsed_only_on_ocr_pages():
    text = """Ql
The first scanned question contains enough text to identify its full stem.
Q2
The second scanned question contains enough text to identify its full stem.
"""
    parsed = parse_questions(text, [{"page": 1, "text": text, "has_images": True, "ocr_used": True}], "CS2019.pdf", [])
    assert [item["number"] for item in parsed] == [1, 2]


def _legacy_questions(first: int, last: int) -> str:
    return "\n".join(
        f"Q.{number}\nQuestion {number} has enough descriptive text to be retained."
        for number in range(first, last + 1)
    )


def test_question_range_labels_are_not_parsed_as_questions():
    text = """SESSION - 1
Q.1 to Q.65 carry one mark each.
""" + _legacy_questions(1, 65)
    parsed = parse_questions(text, [{"page": 1, "text": text, "has_images": False}], "CS2012.pdf", [])
    assert len(parsed) == 65
    assert [item["number"] for item in parsed] == list(range(1, 66))


def test_short_question_starts_are_kept_for_manual_review():
    text = "Q.1\nShort.\n\nQ.2\nThis question has enough explanatory text to be retained."
    parsed = parse_questions(text, [{"page": 1, "text": text, "has_images": False}], "CS2012.pdf", [])
    assert [item["number"] for item in parsed] == [1, 2]
    assert parsed[0]["parse_confidence"] == 0.0
    assert parsed[0]["review_required"] is True


def test_legacy_session_headers_and_ga_last_section_are_preserved():
    text = "\n".join(
        f"SESSION - {session}\n"
        + _legacy_questions(1, 55)
        + "\nGeneral Aptitude (GA) Questions\n"
        + _legacy_questions(56, 65)
        for session in range(1, 5)
    )
    parsed = parse_questions(text, [{"page": 1, "text": text, "has_images": False}], "CS2013.pdf", [])
    assert len(parsed) == 260
    assert {item["session"] for item in parsed} == {1, 2, 3, 4}
    for session in range(1, 5):
        questions = [item for item in parsed if item["session"] == session]
        assert sum(item["exam_section"] == "CS" for item in questions) == 55
        assert sum(item["exam_section"] == "GA" for item in questions) == 10
        assert all(item["exam_section"] == "GA" for item in questions if item["number"] >= 56)


def test_reset_question_numbers_distinguish_ga_cs_and_implicit_sessions():
    paper = (
        "General Aptitude - GA Set\n"
        + _legacy_questions(1, 10)
        + "\nComputer Science\n"
        + _legacy_questions(1, 55)
    )
    text = paper + "\n" + paper
    parsed = parse_questions(text, [{"page": 1, "text": text, "has_images": False}], "CS2016.pdf", [])
    assert len(parsed) == 130
    assert {item["session"] for item in parsed} == {1, 2}
    for session in (1, 2):
        questions = [item for item in parsed if item["session"] == session]
        assert sum(item["exam_section"] == "GA" for item in questions) == 10
        assert sum(item["exam_section"] == "CS" for item in questions) == 55


def test_question_labels_do_not_match_diagram_state_names():
    text = """Question paper
Q.1 Which state is reached?
(A) q0
(B) q1
(C) q2
(D) q3
"""
    result = parse_questions(text, [{"page": 1, "text": text, "has_images": False}], "CS12025.pdf", [])
    assert [item["number"] for item in result] == [1]


def test_image_only_question_is_not_silently_inferred():
    result = parse_questions("", [{"page": 1, "text": "", "has_images": True}], "CS2007.pdf", [])
    assert result == []
