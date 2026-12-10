import pytest

rdflib = pytest.importorskip("rdflib")

from nl2xq.ir.grammar import parse_plan  # noqa: E402
from nl2xq.langs.base import get_adapter  # noqa: E402
from nl2xq.langs.sparql import RDFLibExecutor, schema_from_graph  # noqa: E402

TTL = """@prefix : <http://ex.org/> .
:m1 a :Movie ; :title "Alpha" ; :released 1999 .
:m2 a :Movie ; :title "Beta" ; :released 2005 .
:m3 a :Movie ; :title "Gamma" ; :released 2010 .
:p1 a :Person ; :name "Tom" ; :actedIn :m1, :m3 .
:p2 a :Person ; :name "Eve" ; :actedIn :m2 .
"""


@pytest.fixture
def env(tmp_path):
    (tmp_path / "movies.ttl").write_text(TTL)
    ex = RDFLibExecutor(str(tmp_path))
    schema = schema_from_graph("movies", ex.graph("movies"), "http://ex.org/")
    return ex, schema


def test_schema_inference(env):
    _, s = env
    assert set(s.entities) == {"Movie", "Person"}
    assert [(r.type, r.source, r.target) for r in s.relations] == [("actedIn", "Person", "Movie")]


@pytest.mark.parametrize("plan,expected", [
    ('FROM Movie WHERE released > 2000 SELECT title ORDER BY released DESC', [["Gamma"], ["Beta"]]),
    ('FROM Person, Movie WHERE Person.name = "Tom" SELECT COUNT(*)', [[2]]),
    ('FROM Person, Movie GROUP BY Person.name HAVING COUNT(*) > 1 SELECT Person.name, COUNT(*)', [["Tom", 2]]),
    ('FROM Movie WHERE title CONTAINS "MM" SELECT title', [["Gamma"]]),
])
def test_render_and_execute(env, plan, expected):
    ex, schema = env
    a = get_adapter("sparql")
    q = a.render(parse_plan(plan), schema)
    a.parse(q)
    rows = ex.execute(q, "movies")
    assert [list(r.values()) for r in rows] == expected
    assert a.skeleton(q).startswith("SELECT")
    assert a.structural_kinds(q, schema) == ({"graph_step"} if "Person" in plan else {"flat"})
