import pytest

from app.db import LOGIC_FINGERPRINT_VERSION, _migrate_logic_fingerprints, normalize_database_url


@pytest.mark.parametrize("scheme", ["postgres", "postgresql"])
def test_render_postgres_urls_use_the_installed_psycopg_driver(scheme):
    url = normalize_database_url(f"{scheme}://gate:p%40ss@db.example:5432/gate_mock")

    assert url.drivername == "postgresql+psycopg"
    assert url.username == "gate"
    assert url.password == "p@ss"
    assert url.host == "db.example"
    assert url.database == "gate_mock"


def test_explicit_postgres_driver_is_preserved():
    url = normalize_database_url("postgresql+psycopg://gate:gate@localhost/gate_mock")

    assert url.drivername == "postgresql+psycopg"


def test_fingerprint_migration_reindexes_existing_questions_once():
    from app.domain import infer_solution_method, logic_fingerprint

    stem = "A graph has 4 vertices. Determine the total weight of its spanning tree."

    class Rows:
        def mappings(self):
            return self

        def __iter__(self):
            return iter([{
                "id": "question-id",
                "topic": "Graph Algorithms",
                "subtopic": "Minimum spanning trees",
                "stem": stem,
            }])

    class Result:
        def __init__(self, value=None):
            self.value = value

        def scalar_one_or_none(self):
            return self.value

        def mappings(self):
            return Rows()

    class Connection:
        def __init__(self, current_version):
            self.current_version = current_version
            self.calls = []

        def execute(self, statement, parameters=None):
            query = str(statement)
            self.calls.append((query, parameters))
            if "SELECT value ->>" in query:
                return Result(self.current_version)
            if "SELECT id, topic, subtopic, stem" in query:
                return Result()
            return Result()

    connection = Connection(None)
    _migrate_logic_fingerprints(connection)

    updates = next(params for query, params in connection.calls if query.startswith("UPDATE questions"))
    assert updates == [{
        "id": "question-id",
        "fingerprint": logic_fingerprint(
            {"topic": "Graph Algorithms", "subtopic": "Minimum spanning trees"},
            infer_solution_method(stem),
            stem,
        ),
    }]
    assert connection.calls[-1][1]["value"] == f'{{"version":"{LOGIC_FINGERPRINT_VERSION}"}}'

    current = Connection(LOGIC_FINGERPRINT_VERSION)
    _migrate_logic_fingerprints(current)
    assert len(current.calls) == 1
