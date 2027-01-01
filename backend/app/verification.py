from __future__ import annotations

import ast
import math
import operator
import re
import sqlite3
from typing import Any

from app.schemas import GeneratedQuestion

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_NUMERIC_OPTION = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*(?:[A-Za-z%°][A-Za-z0-9%°/^_-]*)?\s*$"
)


class ExecutionCheckError(ValueError):
    pass


def _normalized_code(value: str) -> str:
    return "\n".join(line.rstrip() for line in value.replace("\r\n", "\n").split("\n")).strip()


def _code_appears_in_stem(code: str, stem: str) -> bool:
    if not code.strip():
        return False
    if code.strip() in stem:
        return True
    return _normalized_code(code) in _normalized_code(stem)


def _safe_expression(node: ast.AST, variables: dict[str, Any] | None = None) -> Any:
    variables = variables or {}
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str, bool)):
        return node.value
    if isinstance(node, ast.Name) and node.id in variables:
        return variables[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left = _safe_expression(node.left, variables)
        right = _safe_expression(node.right, variables)
        if isinstance(node.op, ast.Pow) and abs(float(right)) > 100:
            raise ExecutionCheckError("Exponent is outside the safe bound.")
        return _BINARY[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_safe_expression(node.operand, variables))
    if isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
        values = [_safe_expression(node.left, variables)] + [_safe_expression(item, variables) for item in node.comparators]
        return all(_COMPARE[type(op)](values[index], values[index + 1]) for index, op in enumerate(node.ops))
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        results = [_safe_expression(value, variables) for value in node.values]
        return all(results) if isinstance(node.op, ast.And) else any(results)
    if isinstance(node, ast.List):
        return [_safe_expression(item, variables) for item in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_safe_expression(item, variables) for item in node.elts)
    if isinstance(node, ast.Subscript):
        return _safe_expression(node.value, variables)[_safe_expression(node.slice, variables)]
    if isinstance(node, ast.Slice):
        return slice(
            _safe_expression(node.lower, variables) if node.lower else None,
            _safe_expression(node.upper, variables) if node.upper else None,
            _safe_expression(node.step, variables) if node.step else None,
        )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        functions = {"abs": abs, "min": min, "max": max, "sum": sum, "len": len, "sqrt": math.sqrt, "log": math.log}
        function = functions.get(node.func.id)
        if function is None or node.keywords:
            raise ExecutionCheckError("Unsupported function in execution check.")
        return function(*[_safe_expression(arg, variables) for arg in node.args])
    raise ExecutionCheckError(f"Unsupported expression node: {type(node).__name__}.")


def _evaluate_expression(expression: str) -> Any:
    if len(expression) > 2000:
        raise ExecutionCheckError("Expression is too long.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ExecutionCheckError("Execution expression is invalid.") from error
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ExecutionCheckError("Expression is too complex.")
    try:
        return _safe_expression(tree.body)
    except ExecutionCheckError:
        raise
    except (ArithmeticError, OverflowError, TypeError, ValueError) as error:
        raise ExecutionCheckError(f"Execution expression failed: {error}") from error


def _run_python(program: str) -> str:
    if len(program) > 8000:
        raise ExecutionCheckError("Python verification program is too long.")
    try:
        tree = ast.parse(program, mode="exec")
    except SyntaxError as error:
        raise ExecutionCheckError("Python verification program has invalid syntax.") from error
    if sum(1 for _ in ast.walk(tree)) > 200:
        raise ExecutionCheckError("Python verification program is too complex.")
    variables: dict[str, Any] = {}
    output: list[str] = []
    loop_count = 0

    def run(statements: list[ast.stmt]) -> None:
        nonlocal loop_count
        for statement in statements:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
                variables[statement.targets[0].id] = _safe_expression(statement.value, variables)
            elif isinstance(statement, ast.AugAssign) and isinstance(statement.target, ast.Name) and type(statement.op) in _BINARY:
                left = variables.get(statement.target.id)
                variables[statement.target.id] = _BINARY[type(statement.op)](left, _safe_expression(statement.value, variables))
            elif isinstance(statement, ast.For) and isinstance(statement.target, ast.Name):
                iterator = statement.iter
                if not isinstance(iterator, ast.Call) or not isinstance(iterator.func, ast.Name) or iterator.func.id != "range":
                    raise ExecutionCheckError("Only bounded range() loops are permitted.")
                bounds = [_safe_expression(arg, variables) for arg in iterator.args]
                try:
                    iterations = range(*bounds)
                    loop_count += len(iterations)
                except (OverflowError, TypeError, ValueError) as error:
                    raise ExecutionCheckError("Python range is outside the safe bound.") from error
                if loop_count > 10000:
                    raise ExecutionCheckError("Python verification loop limit exceeded.")
                for value in iterations:
                    variables[statement.target.id] = value
                    run(statement.body)
            elif isinstance(statement, ast.If):
                run(statement.body if _safe_expression(statement.test, variables) else statement.orelse)
            elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                call = statement.value
                if not isinstance(call.func, ast.Name) or call.func.id != "print":
                    raise ExecutionCheckError("Only print() expression calls are permitted.")
                output.append(" ".join(str(_safe_expression(arg, variables)) for arg in call.args))
            elif isinstance(statement, ast.Pass):
                continue
            else:
                raise ExecutionCheckError(f"Unsupported Python statement: {type(statement).__name__}.")

    run(tree.body)
    return "\n".join(output)


def _run_sql(check: dict[str, Any], stem: str) -> Any:
    setup = check.get("setup_sql", [])
    query = check.get("query_sql", "")
    if not query or len(query) > 4000 or len(setup) > 20:
        raise ExecutionCheckError("SQL execution check is incomplete or too large.")
    normalized_query = query.strip()
    if normalized_query.endswith(";"):
        normalized_query = normalized_query[:-1]
    if not re.search(r"^\s*select\b", normalized_query, re.I) or ";" in normalized_query:
        raise ExecutionCheckError("Only a single read-only SELECT query can be verified.")
    if not _code_appears_in_stem(normalized_query, stem):
        raise ExecutionCheckError("SQL verification query must appear verbatim in the question stem.")
    connection = sqlite3.connect(":memory:")
    instruction_count = 0

    def limit_instructions() -> int:
        nonlocal instruction_count
        instruction_count += 1000
        return int(instruction_count > 100000)

    try:
        connection.set_progress_handler(limit_instructions, 1000)
        for statement in setup:
            if len(statement) > 2000 or not re.match(r"^\s*(create\s+table|insert\s+into)\b", statement, re.I):
                raise ExecutionCheckError("SQL setup may only create tables and insert question data.")
            connection.execute(statement)
        cursor = connection.execute(query)
        rows = cursor.fetchmany(101)
        if len(rows) > 100:
            raise ExecutionCheckError("SQL result exceeds the safe row bound.")
        values = [row[0] if len(row) == 1 else tuple(row) for row in rows]
        return values[0] if len(values) == 1 else values
    except sqlite3.Error as error:
        raise ExecutionCheckError(f"SQL execution failed: {error}") from error
    finally:
        connection.close()


def _run_automaton(check: dict[str, Any]) -> bool:
    transitions = check.get("transitions", {})
    start_state = check.get("start_state")
    input_string = check.get("input_string")
    if start_state is None or input_string is None or not transitions:
        raise ExecutionCheckError("Automaton verification needs states, a start state, and an input string.")
    if len(str(input_string)) > 10000 or len(transitions) > 1000:
        raise ExecutionCheckError("Automaton verification exceeds the safe input/state bound.")
    current = {str(start_state)}
    accepting = {str(value) for value in check.get("accepting_states", [])}
    for symbol in str(input_string):
        following: set[str] = set()
        for state in current:
            destinations = transitions.get(state, {}).get(symbol, [])
            following.update([destinations] if isinstance(destinations, str) else map(str, destinations))
        current = following
    return bool(current.intersection(accepting))


def _matches_answer(question: GeneratedQuestion, value: Any) -> bool:
    if question.question_type == "NAT":
        try:
            low = float(question.answer.get("min", question.answer.get("value")))
            high = float(question.answer.get("max", question.answer.get("value")))
            return low <= float(value) <= high
        except (TypeError, ValueError, AttributeError):
            return False
    values = value if isinstance(value, list) else [value]
    matched_keys = []
    for key, option in question.options.items():
        for item in values:
            if str(item).strip().casefold() == option.strip().casefold():
                matched_keys.append(key)
                continue
            try:
                option_match = _NUMERIC_OPTION.fullmatch(option)
                if option_match and float(item) == float(option_match.group(1)):
                    matched_keys.append(key)
            except (TypeError, ValueError):
                pass
    if not matched_keys and isinstance(value, bool):
        expected_words = {"true", "accept", "accepted", "yes"} if value else {"false", "reject", "rejected", "no"}
        matched_keys = [key for key, option in question.options.items() if option.strip().casefold() in expected_words]
    expected = question.answer if isinstance(question.answer, list) else [question.answer]
    return sorted(set(matched_keys)) == sorted(expected)


def requires_execution(question: GeneratedQuestion) -> bool:
    text = f"{question.stem} {question.solution_method}".lower()
    if re.search(
        r"\b(?:program output|output of (?:the )?(?:program|code)|sql|automaton|finite state)\b",
        text,
    ):
        return True
    if re.search(
        r"\b(?:perimeter|area|ratio|average|sum|difference|product|probability)\b",
        text,
    ):
        return True
    return bool(re.search(
        r"\b(?:compute|calculate|evaluate|solve|how many|what is the value|"
        r"find (?:the )?(?:value|number|position|distance|weight|cost|result)|"
        r"determine (?:the )?(?:value|number|position|distance|weight|cost|result))\b",
        text,
    ))


def verify_execution(question: GeneratedQuestion) -> Any | None:
    check = question.execution_check
    if check is None:
        if requires_execution(question):
            raise ExecutionCheckError("This numerical/code/SQL/automata question requires an executable verification check.")
        return None
    try:
        if check.kind == "expression":
            if not check.expression:
                raise ExecutionCheckError("Expression verification needs an expression.")
            value = _evaluate_expression(check.expression)
        elif check.kind == "python":
            if not check.program or not _code_appears_in_stem(check.program, question.stem):
                raise ExecutionCheckError("Python verification code must appear verbatim in the question stem.")
            value = _run_python(check.program)
        elif check.kind == "sql":
            value = _run_sql(check.model_dump(), question.stem)
        else:
            value = _run_automaton(check.model_dump())
    except ExecutionCheckError:
        raise
    except (ArithmeticError, OverflowError, sqlite3.Error, TypeError, ValueError) as error:
        raise ExecutionCheckError(f"Execution check failed safely: {error}") from error
    if not _matches_answer(question, value):
        raise ExecutionCheckError("Executed verification result disagrees with the proposed answer.")
    return value
