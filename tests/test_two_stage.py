from nl2xq.data.examples import Example
from nl2xq.data.schema import infer_from_documents
from nl2xq.data.validate_es import mongomock_client
from nl2xq.langs.mql import MongoExecutor
from nl2xq.llm.client import MockClient
from nl2xq.methods.baselines import ZeroShot
from nl2xq.methods.customizer import RuleCustomizer, TemplateCustomizer
from nl2xq.methods.pipeline import TwoStage, attach_gold_plans
from nl2xq.methods.planner import Planner
from nl2xq.selection import coverage_of, select_k
from nl2xq.templates.library import TemplateLibrary

POOL = [
    "db.movies.find({year: {$gt: %d}}, {title: 1, _id: 0})",
    "db.movies.countDocuments({rating: {$gte: %d}})",
    "db.movies.aggregate([{$unwind: '$genres'}, {$group: {_id: '$genres', n: {$sum: 1}}}, {$limit: %d}])",
    "db.movies.find({cast: {$elemMatch: {name: 'Tom', role: 'lead'}}}).limit(%d)",
    "db.movies.find({}).sort({rating: -1}).limit(%d)",
    "db.movies.distinct('director', {year: {$lt: %d}})",
]


def _pool():
    return [Example(f"{i}-{j}", f"question {i} {j}", t % (j + 1), "mql", "cine")
            for i, t in enumerate(POOL) for j in range(8)]


def test_select_k_nested_and_diverse(movie_data):
    schemas = {"cine": infer_from_documents("cine", movie_data["cine"])}
    pool = _pool()
    big = select_k(pool, 12, schemas, "diverse", seed=3)
    small = select_k(pool, 6, schemas, "diverse", seed=3)
    assert [e.id for e in big[:6]] == [e.id for e in small]
    assert len({e.id.split("-")[0] for e in small}) == 6      # one per pattern
    assert coverage_of(small, pool, schemas) == 1.0
    assert len(select_k(pool, 6, schemas, "stratified", seed=1)) == 6


def test_two_stage_end_to_end(movie_data):
    schemas = {"cine": infer_from_documents("cine", movie_data["cine"])}
    ex = Example("t1", "Average rating per genre", 'db.movies.aggregate([{$unwind: "$genres"}, '
                 '{$group: {_id: "$genres", a: {$avg: "$rating"}}}])', "mql", "cine")
    planner = Planner(MockClient(lambda m, i: "PLAN:\nFROM movies\nGROUP BY genres\nSELECT genres, AVG(rating)"))
    mx = MongoExecutor(mongomock_client(movie_data))
    pred = TwoStage("mql", planner, RuleCustomizer("mql")).predict([ex], schemas)[0]
    assert "$unwind" in pred.query
    from nl2xq.eval.execution import results_match
    assert results_match(mx.execute(ex.query, "cine"), mx.execute(pred.query, "cine"))

    # template customizer gets the retrieved $unwind pattern in its prompt
    lib_pool = _pool()
    attach_gold_plans(lib_pool, schemas)
    lib = TemplateLibrary.build(lib_pool, schemas)
    seen = []
    cust = TemplateCustomizer("mql", MockClient(lambda m, i: seen.append(m) or "```\ndb.movies.find({})\n```"), lib, 2)
    pred = TwoStage("mql", planner, cust).predict([ex], schemas)[0]
    assert pred.query == "db.movies.find({})" and "$unwind" in seen[0][-1]["content"]
    assert pred.extra["plan_ok"] and pred.extra["gen_tokens"] > 0


def test_oracle_and_fallback(movie_data):
    schemas = {"cine": infer_from_documents("cine", movie_data["cine"])}
    ex = Example("t1", "q", "db.movies.countDocuments({year: {$gt: 2000}})", "mql", "cine")
    pred = TwoStage("mql", None, RuleCustomizer("mql"), oracle_plans=True).predict([ex], schemas)[0]
    assert pred.query == 'db.movies.countDocuments({"year": {"$gt": 2000}})'
    bad_planner = Planner(MockClient(lambda m, i: "no plan"), retries=0)
    fb = ZeroShot("mql", MockClient(lambda m, i: "db.movies.find({})"))
    pred = TwoStage("mql", bad_planner, RuleCustomizer("mql"), fallback=fb).predict([ex], schemas)[0]
    assert pred.extra["fallback"] and pred.query == "db.movies.find({})"
