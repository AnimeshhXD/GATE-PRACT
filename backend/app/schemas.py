from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ExecutionCheck(BaseModel):
    kind: Literal["expression", "python", "sql", "automaton"]
    expression: str | None = None
    program: str | None = None
    setup_sql: list[str] = Field(default_factory=list)
    query_sql: str | None = None
    start_state: str | None = None
    accepting_states: list[str] = Field(default_factory=list)
    transitions: dict[str, dict[str, str | list[str]]] = Field(default_factory=dict)
    input_string: str | None = None


class GenerateRequest(BaseModel):
    mode: Literal["full", "subject", "topic"] = "full"
    subject: str | None = None
    topic: str | None = None
    adaptive_topics: list[str] = Field(default_factory=list)


class SaveResponseRequest(BaseModel):
    response: Any = None
    visited: bool = True
    marked_for_review: bool = False
    time_spent_seconds: int = Field(default=0, ge=0)


class ReportRequest(BaseModel):
    reason: str = Field(min_length=3, max_length=2000)


class AdaptiveRequest(BaseModel):
    enabled: bool
    weak_topics: list[str] = Field(default_factory=list)


class ReviewPageRequest(BaseModel):
    reviewed: bool


class ManualQuestionRequest(BaseModel):
    session: int = Field(ge=1, le=10)
    number: int = Field(ge=1, le=100)
    exam_section: Literal["GA", "CS"]
    page: int = Field(ge=1)
    stem: str = Field(min_length=15, max_length=20000)


class ExpectedQuestionIdentity(BaseModel):
    session: int = Field(ge=1, le=10)
    number: int = Field(ge=1, le=100)
    exam_section: Literal["GA", "CS"]


class CompleteDocumentReviewRequest(BaseModel):
    expected_questions: list[ExpectedQuestionIdentity] = Field(min_length=1, max_length=500)


class GeneratedQuestion(BaseModel):
    stem: str = Field(min_length=10)
    question_type: Literal["MCQ", "MSQ", "NAT"]
    marks: Literal[1, 2]
    options: dict[str, str] = Field(default_factory=dict)
    answer: Any
    solution_steps: list[str] = Field(min_length=1)
    subject: str
    topic: str
    subtopic: str
    difficulty: Literal["easy", "medium", "hard"]
    skill: Literal["recall", "apply", "analyse"]
    trap: str | None = None
    scenario_structure: str
    solution_method: str
    execution_check: ExecutionCheck | None = None
