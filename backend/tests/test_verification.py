import pytest

from app.schemas import GeneratedQuestion
from app.verification import ExecutionCheckError, verify_execution


def _question(**values):
    defaults = {
        "stem": "Compute the total and select the correct result.",
        "question_type": "MCQ",
        "marks": 1,
        "options": {"A": "5", "B": "6", "C": "7", "D": "8"},
        "answer": "B",
        "solution_steps": ["Add the values."],
        "subject": "Engineering Mathematics",
        "topic": "Arithmetic",
        "subtopic": "Addition.",
        "difficulty": "easy",
        "skill": "apply",
        "scenario_structure": "small sum",
        "solution_method": "addition",
    }
    return GeneratedQuestion.model_validate({**defaults, **values})


def test_safe_expression_execution_checks_answer():
    question = _question(execution_check={"kind": "expression", "expression": "2 + 4"})
    assert verify_execution(question) == 6


def test_numeric_execution_matches_options_with_units():
    question = _question(
        stem="The perimeter is 30 cm and the length is 10 cm. What is the width?",
        options={"A": "3 cm", "B": "4 cm", "C": "5 cm", "D": "6 cm"},
        answer="C",
        execution_check={"kind": "expression", "expression": "30 / 2 - 10"},
    )
    assert verify_execution(question) == 5


def test_sql_runs_read_only_against_only_in_memory_data():
    query = "SELECT SUM(value) FROM items"
    question = _question(
        stem=f"Run `{query}` on the supplied table.",
        execution_check={
            "kind": "sql",
            "setup_sql": ["CREATE TABLE items(value INTEGER)", "INSERT INTO items VALUES (2)", "INSERT INTO items VALUES (4)"],
            "query_sql": query,
        },
    )
    assert verify_execution(question) == 6


def test_automaton_is_simulated_from_transition_table():
    question = _question(
        stem="Does the supplied automaton accept the input?",
        options={"A": "Accept", "B": "Reject", "C": "Unknown", "D": "Invalid"},
        answer="A",
        execution_check={
            "kind": "automaton",
            "start_state": "q0",
            "accepting_states": ["q1"],
            "transitions": {"q0": {"1": "q1"}},
            "input_string": "1",
        },
    )
    assert verify_execution(question) is True


def test_python_stem_match_ignores_trailing_whitespace():
    program = "for i in range(3):\n    print(i)"
    question = _question(
        stem="Run this program:\nfor i in range(3):  \n    print(i)\n",
        options={"A": "0\n1\n2", "B": "0", "C": "1", "D": "2"},
        answer="A",
        execution_check={"kind": "python", "program": program},
    )
    assert verify_execution(question) == "0\n1\n2"


def test_python_execution_is_bounded_and_rejects_imports():
    question = _question(
        stem="Run this program:\nfor i in range(3):\n    print(i)",
        options={"A": "0\n1\n2", "B": "0", "C": "1", "D": "2"},
        answer="A",
        execution_check={"kind": "python", "program": "for i in range(3):\n    print(i)"},
    )
    assert verify_execution(question) == "0\n1\n2"
    unsafe = _question(
        stem="Run this program:\nimport os",
        execution_check={"kind": "python", "program": "import os"},
    )
    with pytest.raises(ExecutionCheckError):
        verify_execution(unsafe)


def test_computational_questions_without_execution_check_are_rejected():
    question = _question(stem="Compute the value of 2 + 2.")
    with pytest.raises(ExecutionCheckError, match="requires an executable"):
        verify_execution(question)


def test_worded_arithmetic_without_execution_check_is_rejected():
    question = _question(
        stem="The ratio is 3:5. If the sum is 160, what is their difference?",
        execution_check=None,
    )
    with pytest.raises(ExecutionCheckError, match="requires an executable"):
        verify_execution(question)


def test_algorithm_concept_question_does_not_require_execution():
    question = _question(
        stem="Which invariant does binary search maintain while narrowing its search interval?",
        execution_check=None,
    )

    assert verify_execution(question) is None


def test_computational_algorithm_question_still_requires_execution():
    question = _question(
        stem="A sorted array contains 128 items. Calculate the maximum number of comparisons made by binary search.",
        execution_check=None,
    )

    with pytest.raises(ExecutionCheckError, match="requires an executable"):
        verify_execution(question)
