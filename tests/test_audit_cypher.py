from nl2xq.data.audit_cypher import HARD, audit, clean, question_k
from nl2xq.data.examples import Example
from nl2xq.data.schema import from_neo4j_text

SCHEMA = from_neo4j_text("movies", """Node properties:
- **Movie**
  - `title`: STRING
  - `released`: INTEGER
- **Person**
  - `name`: STRING
The relationships:
(:Person)-[:ACTED_IN]->(:Movie)""")


def ex(i, q, c):
    return Example(str(i), q, c, "cypher", "movies")


def test_flags():
    exs = [
        ex(1, "Movies Tom Hanks acted in", "MATCH (p:Person {name: 'Tom Hanks'})-[:ACTED_IN]->(m:Movie) RETURN m.title"),
        ex(2, "Broken", "MATCH (p:Person RETURN p"),
        ex(3, "Movies acted by people", "MATCH (m:Movie)-[:ACTED_IN]->(p:Person) RETURN m.title"),
        ex(4, "Movie budgets", "MATCH (m:Movie) RETURN m.budget"),
        ex(5, "Movies of Keanu Reeves", "MATCH (p:Person {name: 'Tom Cruise'})-[:ACTED_IN]->(m) RETURN m.title"),
        ex(6, "Top 5 newest movies", "MATCH (m:Movie) RETURN m.title ORDER BY m.released DESC LIMIT 3"),
        ex(7, "Delete movies", "MATCH (m:Movie) DETACH DELETE m"),
        ex(8, "Movies Tom Hanks acted in", "MATCH (p:Person {name: 'Tom Hanks'})-[:ACTED_IN]->(m:Movie) RETURN count(m)"),
        ex(9, "Show directors", "MATCH (d:Director) RETURN d"),
    ]
    r = audit(exs, {"movies": SCHEMA})
    f = r.flags
    assert "parse_error" in f["2"]
    assert "wrong_direction" in f["3"]
    assert "unknown_property" in f["4"]
    assert "literal_not_in_question" in f["5"]
    assert "limit_mismatch" in f["6"]
    assert "write_clause" in f["7"]
    assert "conflicting_duplicate" in f["8"] and "conflicting_duplicate" in f["1"]
    assert "unknown_label" in f["9"]
    kept = clean(exs, r)
    assert all(not (set(e.meta["audit_flags"]) & HARD) for e in kept)
    assert {e.id for e in kept} == {"5", "6"}


def test_question_k():
    assert question_k("List the top 5 movies") == 5
    assert question_k("three most popular actors") == 3
    assert question_k("all movies") is None
