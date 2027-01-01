from __future__ import annotations

import random
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from sqlalchemy import or_, select, text
from sqlalchemy.orm import Session

from app.config import Settings
from app.domain import (
    asked_for_target,
    infer_solution_method,
    logic_fingerprint,
    searchable_question_text,
    text_hash,
)
from app.models import GenerationEvent, Question, SourceDocument, SyllabusTopic
from app.providers import EmbeddingProvider, OllamaProvider, OpenAICompatibleProvider, ProviderError
from app.schemas import GeneratedQuestion
from app.verification import verify_execution


class GenerationError(RuntimeError):
    pass


def validate_pyq_sources(db: Session) -> None:
    pyq_documents = list(db.scalars(select(SourceDocument).where(SourceDocument.document_type == "pyq")))
    if not pyq_documents:
        raise GenerationError("Ingest the previous-year papers before generating a mock.")
    incomplete = [document for document in pyq_documents if document.parse_status != "parsed"]
    if incomplete:
        labels = ", ".join(
            f"{document.year or 'unknown year'} ({Path(document.path).name}): {document.parse_status}"
            for document in incomplete
        )
        raise GenerationError(
            f"No-repeat verification is blocked until every PYQ source is fully indexed. "
            f"{len(incomplete)} document(s) need OCR or review: {labels}. "
            "Replace or resolve these source PDFs, then run ingestion again; the no-repeat check cannot be bypassed."
        )


def _find_database_duplicate(
    db: Session,
    candidate_hash: str,
    fingerprint: str,
    candidate_target: str,
    vector: list[float],
    threshold: float,
) -> dict[str, Any] | None:
    # Serialize each check through its following insert/commit across workers.
    db.execute(text("SELECT pg_advisory_xact_lock(7272028)"))
    question_id = db.scalar(
        select(Question.id).where(Question.normalized_hash == candidate_hash).limit(1)
    )
    if question_id is not None:
        return {"kind": "normalized_text", "question_id": str(question_id), "similarity": 1.0}

    question_id = db.scalar(
        select(Question.id).where(Question.logic_fingerprint == fingerprint).limit(1)
    )
    if question_id is not None:
        return {"kind": "logic_fingerprint", "question_id": str(question_id), "similarity": 1.0}

    distance = Question.embedding.cosine_distance(vector)
    nearest_questions = db.execute(
        select(Question.id, Question.stem, distance.label("distance"))
        .where(Question.embedding.is_not(None))
        .order_by(distance)
        .limit(25)
    ).all()
    for question_id, stem, nearest_distance in nearest_questions:
        similarity = 1.0 - float(nearest_distance)
        if similarity >= threshold and asked_for_target(stem) == candidate_target:
            return {
                "kind": "embedding_similarity",
                "question_id": str(question_id),
                "similarity": similarity,
            }
    return None


def choose_concept(
    slot: dict[str, Any],
    profile: dict[str, Any],
    topics: list[SyllabusTopic],
    rng: random.Random,
    excluded: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    eligible = [
        topic for topic in topics
        if (slot.get("section") == "GA" and topic.subject == "General Aptitude")
        or (slot.get("section") == "CS" and topic.subject != "General Aptitude")
    ]
    if slot.get("subject"):
        eligible = [topic for topic in eligible if topic.subject == slot["subject"]]
    if slot.get("topic"):
        eligible = [topic for topic in eligible if topic.topic == slot["topic"] or topic.subject == slot["topic"]]
    groups: dict[tuple[str, str], list[SyllabusTopic]] = {}
    for topic in eligible:
        groups.setdefault((topic.subject, topic.topic), []).append(topic)
    keys = [key for key in groups if key not in (excluded or set())] or list(groups)
    if not keys:
        raise GenerationError("No syllabus-approved topics are available for this blueprint slot.")
    weights = profile.get("topic_weightage", {})
    weighted = [max(0.01, float(weights.get(topic, 0.01))) for _, topic in keys]
    selected_key = rng.choices(keys, weights=weighted, k=1)[0]
    selected = rng.choice(groups[selected_key])
    return {
        "subject": selected.subject,
        "topic": selected.topic,
        "subtopic": selected.subtopic[:240],
    }


def _question_type(slot: dict[str, Any], concept: dict[str, Any], profile: dict[str, Any], rng: random.Random) -> str:
    counts = profile.get("type_and_marks_by_topic", {}).get(concept["topic"], {})
    choices: list[str] = []
    weights: list[float] = []
    for label, weight in counts.items():
        question_type, separator, marks = label.partition(":")
        if separator and marks == str(slot["marks"]) and question_type in {"MCQ", "MSQ", "NAT"} and weight > 0:
            choices.append(question_type)
            weights.append(float(weight))
    if choices:
        return rng.choices(choices, weights=weights, k=1)[0]
    return rng.choices(["MCQ", "MSQ", "NAT"], weights=[0.75, 0.1, 0.15], k=1)[0]


def _sample_profile_value(
    field: str,
    concept: dict[str, Any],
    profile: dict[str, Any],
    choices: list[str],
    fallback_weights: list[float],
    rng: random.Random,
) -> str:
    counts = profile.get(field, {}).get(concept["topic"], {})
    available = [(value, float(counts.get(value, 0))) for value in choices if counts.get(value, 0) > 0]
    if available:
        values, weights = zip(*available)
        return rng.choices(list(values), weights=list(weights), k=1)[0]
    return rng.choices(choices, weights=fallback_weights, k=1)[0]


def _same_answer(left: Any, right: Any, question_type: str) -> bool:
    if question_type == "MSQ":
        return sorted(left or []) == sorted(right or [])
    if question_type == "NAT":
        try:
            low = float(left.get("min", left.get("value")))
            high = float(left.get("max", left.get("value")))
            return low <= float(right) <= high
        except (TypeError, ValueError, AttributeError):
            return False
    return left == right


def _same_tag(left: str, right: str) -> bool:
    return " ".join(left.split()).casefold() == " ".join(right.split()).casefold()


def _validate_question(candidate: GeneratedQuestion, slot: dict[str, Any], concept: dict[str, Any]) -> None:
    if candidate.marks != slot["marks"]:
        raise ValueError("Question marks do not match the blueprint slot.")
    if not _same_tag(candidate.subject, concept["subject"]) or not _same_tag(candidate.topic, concept["topic"]):
        raise ValueError(
            f"Question subject/topic is outside its assigned syllabus concept "
            f"(received {candidate.subject!r}/{candidate.topic!r}; "
            f"expected {concept['subject']!r}/{concept['topic']!r})."
        )
    if not _same_tag(candidate.subtopic, concept["subtopic"]):
        raise ValueError("Question subtopic does not match the selected syllabus text.")
    if candidate.question_type != slot["question_type"]:
        raise ValueError("Question type does not match the sampled profile type.")
    if candidate.difficulty != slot["difficulty"] or candidate.skill != slot["skill"]:
        raise ValueError("Question difficulty/skill does not match the sampled profile.")
    if candidate.question_type in {"MCQ", "MSQ"}:
        if set(candidate.options) != {"A", "B", "C", "D"}:
            raise ValueError("MCQ/MSQ must contain exactly four options A-D.")
        correct = candidate.answer if isinstance(candidate.answer, list) else [candidate.answer]
        if not correct or any(key not in candidate.options for key in correct):
            raise ValueError("MCQ/MSQ answer keys must refer to available options.")
        if candidate.question_type == "MCQ" and len(correct) != 1:
            raise ValueError("MCQ must have exactly one correct option.")
        if candidate.question_type == "MSQ" and len(correct) < 2:
            raise ValueError("MSQ must have at least two correct options.")
    else:
        if not isinstance(candidate.answer, dict) or "min" not in candidate.answer or "max" not in candidate.answer:
            raise ValueError("NAT must specify a clear inclusive answer range.")
        if float(candidate.answer["min"]) > float(candidate.answer["max"]):
            raise ValueError("NAT answer range minimum exceeds its maximum.")
    if len(candidate.stem.strip()) < 20:
        raise ValueError("Question stem is too short to be unambiguous.")
    verify_execution(candidate)


def _insert_verified_question(
    db: Session,
    candidate: GeneratedQuestion,
    vector: list[float],
    fingerprint: str,
    embedding_signature: str,
) -> Question:
    question = Question(
        subject=candidate.subject,
        topic=candidate.topic,
        subtopic=candidate.subtopic,
        question_type=candidate.question_type,
        marks=candidate.marks,
        options=candidate.options,
        official_answer=None,
        difficulty=candidate.difficulty,
        skill=candidate.skill,
        solution_steps=candidate.solution_steps,
        trap=candidate.trap,
        stem=candidate.stem,
        normalized_hash=text_hash(searchable_question_text(candidate.stem, candidate.options)),
        logic_fingerprint=fingerprint,
        embedding=vector,
        parse_confidence=1.0,
        in_syllabus=True,
        review_required=False,
        generated=True,
        metadata_json={
            "exam_section": "GA" if candidate.subject == "General Aptitude" else "CS",
            "answer": candidate.answer,
            "scenario_structure": candidate.scenario_structure,
            "solution_method": candidate.solution_method,
            "execution_check": candidate.execution_check.model_dump() if candidate.execution_check else None,
            "embedding_provider": embedding_signature,
        },
    )
    db.add(question)
    db.flush()
    return question


def _author_and_solve(
    provider: OpenAICompatibleProvider | OllamaProvider,
    typed_slot: dict[str, Any],
    concept: dict[str, Any],
    profile: dict[str, Any],
    retry_feedback: str | None,
) -> tuple[GeneratedQuestion | None, float, int, Exception | None]:
    candidate = None
    attempt_cost = 0.0
    llm_calls = 0
    try:
        llm_calls += 1
        response = provider.generate(
            typed_slot,
            concept,
            profile,
            str(uuid.uuid4()),
            retry_feedback=retry_feedback,
        )
        attempt_cost += response.cost_usd
        candidate = response.value
        _validate_question(candidate, typed_slot, concept)

        llm_calls += 1
        solver = provider.solve(candidate)
        attempt_cost += solver.cost_usd
        if not solver.value["is_unambiguous"]:
            raise ValueError("Independent solver found the question ambiguous.")
        if not _same_answer(candidate.answer, solver.value["answer"], candidate.question_type):
            raise ValueError("Independent solver disagreed with the author answer.")
        return candidate, attempt_cost, llm_calls, None
    except (ProviderError, ValueError, TypeError) as error:
        return candidate, attempt_cost, llm_calls, error


def generate_questions(
    db: Session,
    slots: list[dict[str, Any]],
    profile: dict[str, Any],
    settings: Settings,
    attempt_id: uuid.UUID,
    progress_callback: Callable[[int, int, Question, dict[str, Any]], None] | None = None,
    resume_questions: list[Question] | None = None,
    initial_costs: dict[str, Any] | None = None,
) -> tuple[list[Question], dict[str, Any]]:
    validate_pyq_sources(db)
    if settings.llm_provider == "ollama":
        provider = OllamaProvider(settings)
    elif settings.llm_provider == "openai_compatible":
        provider = OpenAICompatibleProvider(settings)
    else:
        raise GenerationError(
            f"Unsupported LLM_PROVIDER={settings.llm_provider!r}. "
            "Use 'ollama' for local generation or 'openai_compatible' for a hosted provider."
        )
    embedder = EmbeddingProvider(settings)
    topics = list(db.scalars(select(SyllabusTopic)))
    previous_costs = initial_costs or {}
    costs = {
        "usd": float(previous_costs.get("usd", 0.0)),
        "llm_calls": int(previous_costs.get("llm_calls", 0)),
        "embedding_calls": int(previous_costs.get("embedding_calls", 0)),
        "accepted": int(previous_costs.get("accepted", 0)),
        "rejected": int(previous_costs.get("rejected", 0)),
        "duplicates": int(previous_costs.get("duplicates", 0)),
    }
    provider_metadata = Question.metadata_json["embedding_provider"].as_string()
    changed_embeddings = list(db.scalars(
        select(Question).where(
            or_(
                Question.embedding.is_(None),
                provider_metadata.is_(None),
                provider_metadata != embedder.signature,
            )
        )
    ))
    if changed_embeddings:
        texts = [
            searchable_question_text(question.stem, question.options)
            for question in changed_embeddings
        ]
        vectors, cost, calls = embedder.embed_many_with_cost(texts)
        costs["usd"] += cost
        costs["embedding_calls"] += calls
        for question, vector in zip(changed_embeddings, vectors):
            question.embedding = vector
            question.metadata_json = {
                **(question.metadata_json or {}),
                "embedding_provider": embedder.signature,
            }
        if cost:
            db.add(GenerationEvent(
                attempt_id=attempt_id,
                slot=0,
                retry=0,
                outcome="reembedding",
                reason=f"reindexed {len(changed_embeddings)} stored questions with {embedder.signature}",
                estimated_cost_usd=cost,
            ))
    rng = random.Random()
    generated = list(resume_questions or [])
    if len(generated) > len(slots):
        raise GenerationError("Stored generation progress exceeds the saved blueprint.")
    concurrency = min(4, max(1, settings.generation_concurrency))
    retries_per_concept = min(3, max(1, settings.generation_retries))

    def make_plan(slot: dict[str, Any], concepts_seen: set[tuple[str, str]]) -> dict[str, Any]:
        concept = choose_concept(slot, profile, topics, rng, concepts_seen)
        concepts_seen.add((concept["subject"], concept["topic"]))
        typed_slot = {
            **slot,
            "question_type": _question_type(slot, concept, profile, rng),
            "difficulty": _sample_profile_value(
                "difficulty_by_topic", concept, profile,
                ["easy", "medium", "hard"], [0.25, 0.5, 0.25], rng,
            ),
            "skill": _sample_profile_value(
                "skill_by_topic", concept, profile,
                ["recall", "apply", "analyse"], [0.2, 0.5, 0.3], rng,
            ),
        }
        return {"concept": concept, "typed_slot": typed_slot}

    # Provider work is isolated from the request-scoped SQLAlchemy session. Only
    # this thread validates database duplicates, inserts questions, and commits progress.
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        for batch_start in range(len(generated), len(slots), concurrency):
            batch_end = min(batch_start + concurrency, len(slots))
            plans: dict[int, dict[str, Any]] = {}
            concepts_by_slot: dict[int, set[tuple[str, str]]] = {}
            for slot_index in range(batch_start + 1, batch_end + 1):
                seen: set[tuple[str, str]] = set()
                concepts_by_slot[slot_index] = seen
                plan = make_plan(slots[slot_index - 1], seen)
                plan["future"] = executor.submit(
                    _author_and_solve, provider, plan["typed_slot"], plan["concept"],
                    profile, None,
                )
                plans[slot_index] = plan

            for slot_index in range(batch_start + 1, batch_end + 1):
                slot = slots[slot_index - 1]
                accepted = None
                plan = plans[slot_index]
                for concept_attempt in range(3):
                    if concept_attempt:
                        plan = make_plan(slot, concepts_by_slot[slot_index])
                        plan["future"] = executor.submit(
                            _author_and_solve, provider, plan["typed_slot"], plan["concept"],
                            profile, None,
                        )
                    retry_feedback = None
                    for retry in range(retries_per_concept):
                        if retry:
                            plan["future"] = executor.submit(
                                _author_and_solve, provider, plan["typed_slot"], plan["concept"],
                                profile, retry_feedback,
                            )
                        candidate, attempt_cost, llm_calls, error = plan["future"].result()
                        costs["llm_calls"] += llm_calls
                        candidate_hash = None
                        duplicate = None
                        indexed_text = None
                        if candidate is not None:
                            indexed_text = searchable_question_text(candidate.stem, candidate.options)
                            candidate_hash = text_hash(indexed_text)

                        if error is None:
                            try:
                                vector, embedding_cost = embedder.embed_with_cost(indexed_text)
                                attempt_cost += embedding_cost
                                costs["embedding_calls"] += int(
                                    embedding_cost > 0 or settings.embedding_provider == "openai_compatible"
                                )
                                fingerprint = logic_fingerprint(
                                    {"topic": candidate.topic, "subtopic": candidate.subtopic},
                                    infer_solution_method(candidate.stem),
                                    candidate.stem,
                                )
                                duplicate = _find_database_duplicate(
                                    db,
                                    candidate_hash,
                                    fingerprint,
                                    asked_for_target(candidate.stem),
                                    vector,
                                    settings.similarity_threshold,
                                )
                                if duplicate:
                                    costs["duplicates"] += 1
                                    raise ValueError(f"Duplicate rejected by {duplicate['kind']}.")
                                accepted = _insert_verified_question(
                                    db, candidate, vector, fingerprint, embedder.signature,
                                )
                            except (ProviderError, ValueError, TypeError) as processing_error:
                                error = processing_error

                        if error is None:
                            generated.append(accepted)
                            costs["accepted"] += 1
                            costs["usd"] += attempt_cost
                            db.add(GenerationEvent(
                                attempt_id=attempt_id,
                                slot=slot_index,
                                retry=retry + 1,
                                outcome="accepted",
                                candidate_hash=accepted.normalized_hash,
                                estimated_cost_usd=attempt_cost,
                            ))
                            if progress_callback is not None:
                                db.flush()
                                progress_callback(slot_index, len(slots), accepted, costs)
                            else:
                                db.commit()
                            break

                        reason = str(error)
                        retry_feedback = reason
                        costs["rejected"] += 1
                        costs["usd"] += attempt_cost
                        db.add(GenerationEvent(
                            attempt_id=attempt_id,
                            slot=slot_index,
                            retry=retry + 1,
                            outcome="duplicate" if duplicate else "rejected",
                            reason=reason,
                            candidate_hash=candidate_hash,
                            duplicate_kind=duplicate["kind"] if duplicate else None,
                            estimated_cost_usd=attempt_cost,
                        ))
                        db.commit()
                        if isinstance(error, ProviderError) and (
                            "provider request failed" in reason
                            or "OPENAI_API_KEY" in reason
                            or "Unsupported embedding provider" in reason
                        ):
                            raise GenerationError(reason) from error
                    if accepted:
                        break
                if not accepted:
                    db.flush()
                    raise GenerationError(
                        f"Could not produce a verified, non-duplicate question for slot {slot_index} after retries. "
                        "Accepted verified questions remain stored; no incomplete exam is exposed."
                    )
    return generated, costs
