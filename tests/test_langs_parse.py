import pytest

from nl2xq.langs.base import QueryError, get_adapter


def test_mql_skeleton_masks_fields_and_values():
    m = get_adapter("mql")
    a = m.skeleton('db.movies.find({year: {$gt: 2000}}).sort({year: -1}).limit(5)')
    b = m.skeleton('db.books.find({"pages": {"$gt": 10}}).sort({"pages": -1}).limit(10)')
    assert a == b == "find{<f>:{$gt:<v>}}.sort{<f>:-1}.limit(<n>)"


def test_mql_parses_shell_literals():
    q = get_adapter("mql").parse(
        "db.getCollection('u').find({n: /ab/i, d: new Date('2020-01-01'), x: NumberInt(3),}, )")
    assert q.collection == "u" and q.filter["x"] == 3


def test_mql_invalid():
    with pytest.raises(QueryError):
        get_adapter("mql").parse("db.movies.find({year: })")


def test_cypher_skeleton_renames_variables():
    c = get_adapter("cypher")
    a = c.skeleton("MATCH (p:Person)-[:ACTED_IN]->(m:Movie) WHERE m.year > 2000 RETURN p.name LIMIT 3")
    b = c.skeleton("MATCH (x:User)-[:LIKES]->(y:Post) WHERE y.likes > 5 RETURN x.handle LIMIT 10")
    assert a == b


@pytest.mark.parametrize("q", [
    "MATCH (n:Movie) RETURN n.title ORDER BY n.year DESC LIMIT 3",
    "MATCH (a)-[:R*1..3]->(b) WHERE a.x =~ '(?i).*foo.*' RETURN DISTINCT b",
    "MATCH (n) WITH n, size([(n)--() | 1]) AS deg RETURN n, deg",
    "MATCH (n:A) WHERE EXISTS { MATCH (n)-[:R]->(:B) } RETURN count(*)",
    "MATCH (n:A) RETURN CASE WHEN n.x > 1 THEN 'a' ELSE 'b' END AS c",
    "MATCH (n:A)<-[:R]-(m) UNWIND m.tags AS t RETURN t, count(*) AS c ORDER BY c DESC",
])
def test_cypher_parses(q):
    get_adapter("cypher").parse(q)


@pytest.mark.parametrize("q", ["MATCH (n:Movie RETURN n", "MATCH (n) RETURN n.", "RETURN [1,2"])
def test_cypher_rejects(q):
    with pytest.raises(QueryError):
        get_adapter("cypher").parse(q)


def test_es_formats_equivalent():
    e = get_adapter("es")
    body = '{"query": {"term": {"genre": "x"}}, "size": 5}'
    a = e.skeleton("GET movies/_search\n" + body)
    b = e.skeleton('{"index": "movies", "body": ' + body + "}")
    assert a == b


def test_sql_skeleton_double_quotes():
    s = get_adapter("sql").skeleton('SELECT name FROM singer WHERE country = "France"')
    assert s == "SELECT <c> FROM <t> WHERE <c> = <v>"
