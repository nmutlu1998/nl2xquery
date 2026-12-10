from nl2xq.data.examples import Example
from nl2xq.data.schema import infer_from_documents
from nl2xq.data.validate_es import mongomock_client
from nl2xq.langs.mql import MongoExecutor
from nl2xq.llm.client import MockClient
from nl2xq.methods.baselines import QuestionSimFewShot, SQLPivot, ZeroShot
from nl2xq.methods.self_consistency import SelfConsistency, budget_samples


def test_sql_pivot_renders_target(movie_data):
    schema = infer_from_documents("cine", movie_data["cine"])
    client = MockClient(lambda m, i: '```sql\nSELECT title FROM movies WHERE "awards.wins" > 2 ORDER BY year DESC\n```')
    ex = Example("1", "Titles of movies with more than 2 wins, newest first", "", "mql", "cine")
    pred = SQLPivot("mql", client).predict([ex], {"cine": schema})[0]
    assert pred.query.startswith("db.movies.find(") and '"awards.wins": {"$gt": 2}' in pred.query
    rows = MongoExecutor(mongomock_client(movie_data)).execute(pred.query, "cine")
    assert [r["title"] for r in rows] == ["Gamma Ray", "Alpha Story"]


def test_sql_pivot_failure_is_recorded(movie_data):
    schema = infer_from_documents("cine", movie_data["cine"])
    client = MockClient(lambda m, i: "SELECT a FROM movies UNION SELECT b FROM movies")
    pred = SQLPivot("mql", client).predict([Example("1", "q", "", "mql", "cine")], {"cine": schema})[0]
    assert pred.query == "" and "UnsupportedQuery" in pred.extra["error"]


def test_fewshot_uses_similar_questions():
    pool = [Example("a", "movies released after 2000", "db.movies.find({year: {$gt: 2000}})", "mql", "d"),
            Example("b", "number of actors", "db.actors.countDocuments({})", "mql", "d")]
    seen = []
    client = MockClient(lambda m, i: seen.append(m) or "db.movies.find({})")
    QuestionSimFewShot("mql", client, pool, n_shots=1).predict(
        [Example("t", "movies released after 1990", "", "mql", "d")], {})
    assert "released after 2000" in seen[0][1]["content"]


def test_self_consistency_votes_by_result(movie_data):
    schema = infer_from_documents("cine", movie_data["cine"])
    answers = ['db.movies.countDocuments({year: {$gt: 2000}})',       # 3
               'db.movies.find({year: {$gt: 2000}}).count()',         # 3 (same result)
               'db.movies.countDocuments({year: {$gte: 2000}})',      # 3 too
               'db.movies.countDocuments({rating: {$gt: 8}})',        # 1
               'db.movies.find({year: })']                            # syntax error
    client = MockClient(lambda m, i: answers[i % len(answers)])
    sc = SelfConsistency(ZeroShot("mql", client), MongoExecutor(mongomock_client(movie_data)),
                         n_samples=5, include_greedy=False)
    pred = sc.predict([Example("1", "how many movies after 2000", "", "mql", "cine")], {"cine": schema})[0]
    assert pred.extra["votes"] == 3 and pred.extra["n_exec_errors"] == 1
    assert budget_samples(1000, 120) == 8
