"""Query <-> plan extraction/rendering, cross-engine agreement and coverage."""
import pytest

from nl2xq.data.examples import Example
from nl2xq.data.schema import infer_from_documents
from nl2xq.data.validate_es import mongomock_client
from nl2xq.eval.execution import gold_is_ordered, results_match
from nl2xq.ir.coverage import coverage_report
from nl2xq.ir.grammar import parse_plan
from nl2xq.ir.plan import plans_equal
from nl2xq.langs.base import UnsupportedQuery, get_adapter
from nl2xq.langs.es_engine import InMemoryES, InMemoryESExecutor
from nl2xq.langs.mql import MongoExecutor

DOC_PLANS = [
    'FROM movies WHERE year > 2000 AND genres = "Drama" SELECT title ORDER BY year DESC LIMIT 5',
    'FROM movies WHERE awards.wins >= 1 GROUP BY director HAVING COUNT(*) > 1 SELECT director, COUNT(*) ORDER BY COUNT(*) DESC LIMIT 3',
    'FROM movies GROUP BY genres SELECT genres, AVG(rating) ORDER BY AVG(rating) DESC',
    'FROM movies WHERE cast.name = "Tom" AND cast.role = "lead" SELECT title',
    'FROM movies WHERE title CONTAINS "ray" SELECT COUNT(*)',
    'FROM movies SELECT COUNT(DISTINCT director)',
    'FROM movies GROUP BY cast.role SELECT cast.role, COUNT(*)',
    'FROM movies WHERE NOT title STARTS WITH "Fil" SELECT DISTINCT director',
    'FROM movies WHERE title = "Gamma Ray" OR year < 1982 SELECT title, year',
    'FROM movies SELECT AVG(rating), MAX(year)',
    'FROM movies WHERE director IN ["Ann Lee", "Bo Kim"] SELECT title ORDER BY rating ASC LIMIT 2 OFFSET 1',
    'FROM movies GROUP BY director SELECT director, SUM(awards.wins) ORDER BY SUM(awards.wins) DESC LIMIT 2',
]


@pytest.fixture
def engines(movie_data, es_schema):
    mschema = infer_from_documents("cine", movie_data["cine"])
    return (mschema, MongoExecutor(mongomock_client(movie_data)),
            es_schema, InMemoryESExecutor(InMemoryES(movie_data, {"cine": es_schema})))


@pytest.mark.parametrize("text", DOC_PLANS)
def test_mql_and_es_renderings_agree(text, engines):
    mschema, mx, eschema, ex = engines
    plan = parse_plan(text)
    qm = get_adapter("mql").render(plan, mschema)
    qe = get_adapter("es").render(plan, eschema)
    assert plans_equal(plan, get_adapter("mql").to_ir(qm, mschema))
    assert plans_equal(plan, get_adapter("es").to_ir(qe, eschema), implicit_count=True)
    assert results_match(mx.execute(qm, "cine"), ex.execute(qe, "cine"), gold_is_ordered("mql", qm))


CYPHER = [
    "MATCH (p:Person {name: 'Tom Hanks'})-[:ACTED_IN]->(m:Movie) WHERE m.released > 2000 RETURN m.title ORDER BY m.released DESC LIMIT 5",
    "MATCH (p:Person)-[:ACTED_IN]->(m:Movie) WITH p, count(m) AS c WHERE c > 3 RETURN p.name, c ORDER BY c DESC LIMIT 3",
    "MATCH (m:Movie) WHERE 'Drama' IN m.genres AND toLower(m.title) CONTAINS 'love' RETURN count(*)",
    "MATCH (m:Movie)-[:IN_GENRE]->(g) RETURN g.name AS genre, avg(m.released) AS y ORDER BY y DESC",
    "MATCH (p:Person)-[:ACTED_IN]->(m:Movie)-[:IN_GENRE]->(g:Genre {name: 'Comedy'}) RETURN DISTINCT p.name",
    "MATCH (n:Person) RETURN n.name ORDER BY n.born SKIP 2 LIMIT 3",
]


@pytest.mark.parametrize("q", CYPHER)
def test_cypher_roundtrip(q, graph_schema):
    c = get_adapter("cypher")
    plan = c.to_ir(q, graph_schema)
    assert plans_equal(plan, c.to_ir(c.render(plan, graph_schema), graph_schema))


@pytest.mark.parametrize("q", [
    "OPTIONAL MATCH (n:Person) RETURN n",
    "MATCH (a:Person)-[:ACTED_IN]->(m)<-[:ACTED_IN]-(b:Person) RETURN a.name, b.name",
    "MATCH (p:Person)-[:ACTED_IN*1..2]->(m) RETURN m.title",
])
def test_cypher_unsupported(q, graph_schema):
    with pytest.raises(UnsupportedQuery):
        get_adapter("cypher").to_ir(q, graph_schema)


def test_sql_to_ir_drops_joins():
    p = get_adapter("sql").to_ir(
        'SELECT T1.name, count(*) FROM singer AS T1 JOIN concert AS T2 ON T1.id = T2.singer_id '
        'WHERE T2.year > 2014 AND T1.country LIKE "%fra%" GROUP BY T1.name ORDER BY count(*) DESC LIMIT 1')
    assert p.to_text() == parse_plan(
        'FROM singer, concert WHERE concert.year > 2014 AND singer.country CONTAINS "fra" '
        'GROUP BY singer.name SELECT singer.name, COUNT(*) ORDER BY COUNT(*) DESC LIMIT 1').to_text()


def test_coverage_report(movie_data):
    mschema = infer_from_documents("cine", movie_data["cine"])
    exs = [Example(str(i), "q", q, "mql", "cine") for i, q in enumerate([
        'db.movies.find({year: {$gt: 2000}}, {title: 1, _id: 0})',
        'db.movies.aggregate([{$unwind: "$genres"}, {$group: {_id: "$genres", n: {$sum: 1}}}])',
        'db.movies.aggregate([{$project: {t: {$toUpper: "$title"}}}])',
    ])]
    rep = coverage_report(exs, {"cine": mschema}, MongoExecutor(mongomock_client(movie_data)))
    assert rep["overall"]["expressible"] == pytest.approx(2 / 3)
    assert rep["overall"]["faithful"] == pytest.approx(2 / 3)
    assert "computed $project" in rep["unsupported_reasons"]
