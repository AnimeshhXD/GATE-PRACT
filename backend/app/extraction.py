from __future__ import annotations

import re
import shutil
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any

import fitz

SECTION_RE = re.compile(r"^\s*Section\s+\d+\s*:\s*(.*)$", re.IGNORECASE)
QUESTION_RE = re.compile(r"(?m)^\s*Q(?:\.\s*|\s+|\.?\s*No\.?\s+)([1-9]\d{0,2})\b(?!\s*(?:[-–—]|\bto\b)\s*Q\b)[.)]?[^\r\n]*$", re.I)
QUESTION_NUMBER_RE = re.compile(r"(?m)^\s*Question\s+Number\s*:\s*([1-9]\d{0,2})\b[^\r\n]*$", re.I)
OCR_BARE_QUESTION_RE = re.compile(r"(?m)^\s*Q\s*([1-9]\d{0,2}|l)\s*$", re.I)
QUESTION_LABEL_ONLY_RE = re.compile(
    r"(?im)^\s*Q(?:\.\s*|\s+|\.?\s*No\.?\s+)[1-9]\d{0,2}\s*[.)]?\s*$"
)
OPTION_RE = re.compile(r"(?m)^\s*\(([A-D])\)\s*(.*)$")
YEAR_RE = re.compile(r"(20\d{2})")
SESSION_RE = re.compile(r"(?:CS|CSE)[\s_-]*([12])[\s_-]*(20\d{2})|CS([12])[\s_-]*(20\d{2})", re.I)
SESSION_HEADER_RE = re.compile(r"\bSESSION\s*[-–—:]\s*(\d+)\b", re.I)
MARK_RANGE_RE = re.compile(
    r"Q\.?\s*(\d+)\s*(?:[-–—]|\bto\b)\s*Q\.?\s*(\d+)"
    r"(?:[^\r\n]{0,100}?)?\bCarry\s+(ONE|TWO|1|2)\s+marks?\s+Each",
    re.I,
)


def _ocr_quality(text: str) -> tuple[int, int, int]:
    starts = {
        match.start()
        for pattern in (QUESTION_RE, QUESTION_NUMBER_RE, OCR_BARE_QUESTION_RE)
        for match in pattern.finditer(text)
    }
    ordered_starts = sorted(starts)
    indexable_stems = 0
    for index, start in enumerate(ordered_starts):
        end = ordered_starts[index + 1] if index + 1 < len(ordered_starts) else len(text)
        stem = OPTION_RE.split(text[start:end], maxsplit=1)[0].strip()
        indexable_stems += has_indexable_stem(stem)
    readable_characters = len(re.sub(r"[^a-zA-Z0-9]", "", text))
    return indexable_stems, len(ordered_starts), readable_characters


def extract_pdf(path: Path) -> tuple[str, list[dict[str, Any]]]:
    document = fitz.open(path)
    image_frequency = Counter(image[0] for page in document for image in page.get_images(full=True))
    ocr_available = shutil.which("tesseract") is not None
    pages = []
    content = []
    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")
        page_images = page.get_images(full=True)
        images = [image for image in page_images if image_frequency[image[0]] <= 2]
        has_question_metadata = bool(QUESTION_NUMBER_RE.search(text))
        has_question_no_labels = bool(re.search(r"\bQ\s*\.?\s*No\.?\s*\d+\b", text, re.I))
        needs_ocr = not text.strip() or (
            bool(page_images)
            and (
                has_question_metadata
                or has_question_no_labels
                or len(text.strip()) < 1000
            )
        )
        if needs_ocr and page_images and ocr_available:
            try:
                import pytesseract
                from PIL import Image
            except ImportError as error:
                raise RuntimeError("Tesseract is installed but Python OCR dependencies are missing.") from error
            pixmap = page.get_pixmap(dpi=240, alpha=False)
            image = Image.open(BytesIO(pixmap.tobytes("png")))
            candidates = [text]
            for page_segmentation_mode in (3, 4, 6):
                candidates.append(pytesseract.image_to_string(
                    image,
                    lang="eng",
                    config=f"--psm {page_segmentation_mode}",
                ))
            best_text = max(candidates, key=_ocr_quality)
            if _ocr_quality(best_text)[0] == 0:
                candidates.append(pytesseract.image_to_string(image, lang="eng", config="--psm 11"))
                best_text = max(candidates, key=_ocr_quality)
            text = best_text
        visual_reference = bool(re.search(r"\b(?:figure|diagram|shown below|following table)\b", text, re.I))
        pages.append({
            "page": page_number,
            "text": text,
            "has_images": bool(images) or visual_reference,
            "ocr_used": bool(text.strip()) and bool(needs_ocr),
        })
        content.append(text)
    return "\n".join(content), pages


def parse_syllabus(text: str) -> list[dict[str, str]]:
    sections: list[dict[str, str]] = []
    current_subject = ""
    awaiting_subject = False
    for line in text.splitlines():
        stripped = line.strip()
        match = SECTION_RE.match(stripped)
        if match:
            current_subject = match.group(1).strip()
            awaiting_subject = not bool(current_subject)
            continue
        if not stripped or stripped.startswith("GATE 2027") or "Organizing Institute" in stripped:
            continue
        if awaiting_subject:
            current_subject = stripped
            awaiting_subject = False
            sections.append({"subject": current_subject, "topic": current_subject, "subtopic": stripped})
            continue
        if current_subject:
            topic, separator, details = stripped.partition(":")
            topic = topic.strip() if separator and len(topic.strip()) < 80 else current_subject
            subtopic = details.strip() if separator and topic != current_subject else stripped
            sections.append({"subject": current_subject, "topic": topic, "subtopic": subtopic or stripped})
    return sections


def infer_year_session(filename: str) -> tuple[int | None, int | None]:
    match = SESSION_RE.search(filename)
    if match:
        session = match.group(1) or match.group(3)
        year = match.group(2) or match.group(4)
        return int(year), int(session)
    year_match = YEAR_RE.search(filename)
    return (int(year_match.group(1)), None) if year_match else (None, None)


def _topic_for(text: str, syllabus_topics: list[dict[str, str]]) -> tuple[str, str, str, float]:
    normalized = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    best: tuple[str, str, str, float] = ("Unclassified", "Unclassified", "Needs review", 0.0)
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for item in syllabus_topics:
        groups.setdefault((item["subject"], item["topic"]), []).append(item)
    stop_words = {
        "about", "after", "also", "basic", "both", "each", "from", "given", "into",
        "model", "more", "only", "other", "over", "such", "system", "that", "their",
        "then", "there", "these", "they", "this", "using", "which", "with",
    }
    grouped_terms: dict[tuple[str, str], set[str]] = {}
    frequency: Counter[str] = Counter()
    for key, entries in groups.items():
        terms = {
            term.lower()
            for entry in entries
            for term in re.findall(r"[a-zA-Z][a-zA-Z0-9+.-]*", f'{entry["topic"]} {entry["subtopic"]}')
            if len(term) > 3 and term.lower() not in stop_words
        }
        grouped_terms[key] = terms
        frequency.update(terms)
    for key, terms in grouped_terms.items():
        matches = {term for term in terms if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", normalized)}
        if matches:
            rare_count = sum(frequency[term] <= 2 for term in matches)
            confidence = min(0.9, 0.32 + rare_count * 0.22 + (len(matches) - rare_count) * 0.04)
            score = sum(1 / frequency[term] for term in matches)
            current_score = sum(
                1 / frequency[term]
                for term in grouped_terms.get((best[0], best[1]), set())
                if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", normalized)
            )
            if score > current_score:
                group_entries = groups[key]
                subtopic = max(
                    group_entries,
                    key=lambda entry: sum(
                        re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", normalized) is not None
                        for term in re.findall(r"[a-zA-Z][a-zA-Z0-9+.-]*", entry["subtopic"])
                        if len(term) > 3 and term.lower() not in stop_words
                    ),
                )["subtopic"]
                best = (key[0], key[1], subtopic[:240], confidence)
    return best


def has_indexable_stem(stem: str) -> bool:
    content = re.sub(
        r"(?im)^\s*(?:Question\s+Number|Question\s+Type|Options|Correct|Wrong|Marks|Answer|Duration|Total\s+Marks)\s*:.*$",
        "",
        stem,
    )
    content = QUESTION_LABEL_ONLY_RE.sub("", content)
    content = OPTION_RE.split(content, maxsplit=1)[0]
    alphanumeric_count = len(re.sub(r"[^a-zA-Z0-9]", "", content))
    if alphanumeric_count >= 15:
        return True
    math_operators = re.findall(r"[=<>+\-*/^→←]", content)
    return alphanumeric_count >= 9 and len(math_operators) >= 2


def declared_question_count(text: str, session_count: int = 1) -> int:
    ranges = [
        match for match in MARK_RANGE_RE.finditer(text)
        if 1 <= int(match.group(1)) <= int(match.group(2)) <= 100
    ]
    session_markers = list(SESSION_HEADER_RE.finditer(text))
    if session_markers:
        ranges_by_session: dict[int, set[tuple[int, int]]] = {}
        for match in ranges:
            marker = next((item for item in reversed(session_markers) if item.start() < match.start()), None)
            if marker:
                ranges_by_session.setdefault(int(marker.group(1)), set()).add(
                    (int(match.group(1)), int(match.group(2)))
                )
        return sum(
            last - first + 1
            for session_ranges in ranges_by_session.values()
            for first, last in session_ranges
        )
    unique_ranges = {(int(match.group(1)), int(match.group(2))) for match in ranges}
    questions_per_session = sum(last - first + 1 for first, last in unique_ranges)
    return questions_per_session * max(session_count, 1)


def question_numbering_issues(
    question_groups: dict[tuple[int | None, str], list[int]],
    text: str,
    session_count: int,
) -> bool:
    if not question_groups:
        return bool(declared_question_count(text, session_count))
    for numbers in question_groups.values():
        unique_numbers = set(numbers)
        if len(numbers) != len(unique_numbers):
            return True
        if unique_numbers and set(range(min(unique_numbers), max(unique_numbers) + 1)) != unique_numbers:
            return True

    expected_count = declared_question_count(text, session_count)
    unique_count = sum(len(set(numbers)) for numbers in question_groups.values())
    if not expected_count or unique_count == expected_count:
        return False

    valid_ranges = [
        (int(match.group(1)), int(match.group(2)))
        for match in MARK_RANGE_RE.finditer(text)
        if 1 <= int(match.group(1)) <= int(match.group(2)) <= 100
    ]
    declared_last = max((last for _, last in valid_ranges), default=0)
    by_session: dict[int | None, set[int]] = {}
    for (session, _), numbers in question_groups.items():
        by_session.setdefault(session, set()).update(numbers)
    return not (
        declared_last
        and unique_count == declared_last * max(session_count, 1)
        and all(numbers == set(range(1, declared_last + 1)) for numbers in by_session.values())
    )


def parse_questions(text: str, pages: list[dict[str, Any]], filename: str, syllabus_topics: list[dict[str, str]]) -> list[dict[str, Any]]:
    year, file_session = infer_year_session(filename)
    starts_by_position = {
        match.start(): int(match.group(1))
        for pattern in (QUESTION_RE, QUESTION_NUMBER_RE)
        for match in pattern.finditer(text)
    }
    page_offset = 0
    for page in pages:
        if page.get("ocr_used"):
            for match in OCR_BARE_QUESTION_RE.finditer(page["text"]):
                question_number = match.group(1)
                starts_by_position[page_offset + match.start()] = (
                    1 if question_number.lower() == "l" else int(question_number)
                )
        page_offset += len(page["text"]) + 1
    starts = sorted(starts_by_position.items())
    session_markers = list(SESSION_HEADER_RE.finditer(text))
    mark_ranges = [
        (
            match.start(),
            int(match.group(1)),
            int(match.group(2)),
            1 if match.group(3).upper() in {"ONE", "1"} else 2,
        )
        for match in MARK_RANGE_RE.finditer(text)
    ]
    first_question_position = starts[0][0] if starts else len(text)
    ga_markers = list(re.finditer(r"General Aptitude", text, re.I))
    ga_first = bool(ga_markers and ga_markers[0].start() < first_question_position)
    ga_last = bool(ga_markers and ga_markers[0].start() > first_question_position)
    results: list[dict[str, Any]] = []
    active_session = file_session
    active_session_marker: int | None = None
    automatic_session = 1
    previous_number: int | None = None
    highest_number = 0
    cs_section_after_ga_reset = False
    for index, start in enumerate(starts):
        start_position, number = start
        end = starts[index + 1][0] if index + 1 < len(starts) else len(text)
        block = text[start_position:end].strip()
        if len(block) < 8:
            continue
        marker = next((item for item in reversed(session_markers) if item.start() < start_position), None)
        marker_position = marker.start() if marker else None
        if file_session is None:
            if marker:
                active_session = int(marker.group(1))
                if marker_position != active_session_marker:
                    previous_number = None
                    highest_number = 0
                    cs_section_after_ga_reset = False
                    active_session_marker = marker_position
            else:
                if previous_number is not None and number == 1 and highest_number >= 55:
                    automatic_session += 1
                    active_session = automatic_session
                    previous_number = None
                    highest_number = 0
                    cs_section_after_ga_reset = False
                elif active_session is None:
                    active_session = automatic_session
        if ga_first and previous_number == 10 and number == 1:
            cs_section_after_ga_reset = True
        if ga_first:
            exam_section = "GA" if not cs_section_after_ga_reset and number <= 10 else "CS"
        elif ga_last:
            exam_section = "GA" if number >= 56 else "CS"
        else:
            exam_section = "CS"
        previous_number = number
        highest_number = max(highest_number, number)
        options = {match.group(1): match.group(2).strip() for match in OPTION_RE.finditer(block)}
        stem = OPTION_RE.split(block, maxsplit=1)[0].strip()
        if exam_section == "GA":
            subject, topic, subtopic, topic_confidence = "General Aptitude", "General Aptitude", "General Aptitude", 0.8
        else:
            subject, topic, subtopic, topic_confidence = _topic_for(stem, syllabus_topics)
        is_msq = bool(re.search(
            r"select all|all that apply|option\s*\(s\)|statement\s*\(s\)|following statements|which of the following options",
            stem,
            re.I,
        ))
        is_nat = bool(re.search(
            r"answer in (?:integer|decimal|range)|value printed|numerical answer|answer is an? (?:integer|number)|_{3,}",
            stem,
            re.I,
        ))
        qtype = ("MSQ" if is_msq else "MCQ") if len(options) >= 2 else ("NAT" if is_nat else "UNKNOWN")
        mark_match = next(
            (marks for position, first, last, marks in reversed(mark_ranges) if position < start_position and first <= number <= last),
            None,
        )
        page_number = next(
            (page["page"] for page in pages if page["text"] and block[:80] in page["text"]),
            None,
        )
        has_low_quality_page = page_number is None or len(stem) < 35 or bool(
            page_number and pages[page_number - 1].get("ocr_used", False)
        )
        has_picture = bool(
            page_number and (
                pages[page_number - 1]["has_images"]
                or re.search(r"\b(?:figure|diagram|table below|shown below)\b", stem, re.I)
            )
        )
        confidence = min(topic_confidence, 0.45 if has_picture else 0.72)
        official_answer = None
        results.append({
            "year": year,
            "session": active_session,
            "exam_section": exam_section,
            "number": number,
            "subject": subject,
            "topic": topic,
            "subtopic": "General Aptitude" if exam_section == "GA" else ("Needs review" if topic == "Unclassified" else subtopic),
            "question_type": qtype,
            "marks": mark_match,
            "options": options,
            "official_answer": official_answer,
            "difficulty": None,
            "skill": None,
            "solution_steps": [],
            "trap": None,
            "text": stem,
            "source_page": page_number,
            "parse_confidence": 0.0 if has_low_quality_page else min(confidence, 0.35 if qtype == "UNKNOWN" else confidence),
            "in_syllabus": topic != "Unclassified" and topic_confidence >= 0.5,
            "review_required": has_low_quality_page or confidence < 0.65 or topic == "Unclassified" or qtype == "UNKNOWN" or mark_match is None or not options or not official_answer,
            "has_figure_or_table": has_picture,
        })
    return results
