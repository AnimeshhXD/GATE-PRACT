from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def build_profile(questions: list[dict[str, Any]], recent_year_decay: float = 0.85) -> dict[str, Any]:
    eligible = [
        question for question in questions
        if question.get("in_syllabus") and question.get("year") and question.get("question_type") in {"MCQ", "MSQ", "NAT"}
    ]
    latest_year = max((q["year"] for q in eligible), default=0)
    topic_weights: Counter[str] = Counter()
    type_marks: dict[str, Counter[str]] = defaultdict(Counter)
    difficulties: dict[str, Counter[str]] = defaultdict(Counter)
    skills: dict[str, Counter[str]] = defaultdict(Counter)
    concepts: Counter[str] = Counter()
    distractors: Counter[str] = Counter()
    nat_formats: Counter[str] = Counter()
    for question in eligible:
        topic = question["topic"]
        weight = recent_year_decay ** (latest_year - question["year"])
        topic_weights[topic] += weight
        type_marks[topic][f'{question["question_type"]}:{question.get("marks") or "unknown"}'] += weight
        difficulty = question.get("difficulty") or "unknown"
        difficulties[topic][difficulty] += weight
        skills[topic][question.get("skill") or "unknown"] += weight
        subject = question.get("subject", "")
        concepts[f"{subject} + {topic}"] += weight
        trap = question.get("trap")
        if trap:
            distractors[str(trap)] += weight
        if question["question_type"] == "NAT":
            answer = question.get("official_answer")
            nat_formats["range" if isinstance(answer, dict) and "min" in answer else "single_value_or_unavailable"] += weight
    total = sum(topic_weights.values())
    return {
        "version": "gate-cs-pattern-v1",
        "source_question_count": len(eligible),
        "excluded_out_of_syllabus_count": sum(not q.get("in_syllabus", False) for q in questions),
        "latest_year": latest_year or None,
        "recent_year_decay": recent_year_decay,
        "topic_weightage": {key: round(value / total, 6) for key, value in topic_weights.most_common()} if total else {},
        "type_and_marks_by_topic": {
            topic: {key: round(value, 4) for key, value in counts.items()}
            for topic, counts in type_marks.items()
        },
        "difficulty_by_topic": {
            topic: {key: round(value, 4) for key, value in counts.items()}
            for topic, counts in difficulties.items()
        },
        "skill_by_topic": {
            topic: {key: round(value, 4) for key, value in counts.items()}
            for topic, counts in skills.items()
        },
        "recurring_concept_combinations": concepts.most_common(20),
        "distractor_styles": distractors.most_common(20),
        "nat_answer_formats": dict(nat_formats),
        "limitations": [
            "Unresolved answers, marks, topics, and scans are excluded where appropriate.",
            "An empty profile means the source corpus needs review or extraction.",
        ],
    }
