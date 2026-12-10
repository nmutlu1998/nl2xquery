import pytest

from nl2xq.data.examples import Example
from nl2xq.data.schema import infer_from_documents
from nl2xq.data.validate_es import mongomock_client
from nl2xq.eval.error_analysis import analyse
from nl2xq.eval.metrics import evaluate, summarize
from nl2xq.eval.significance import holm, mcnemar_exact, paired_bootstrap, permutation_test, seed_stats
from nl2xq.langs.mql import MongoExecutor
from nl2xq.methods.base import Prediction


def test_mcnemar_and_holm():
    a = [True] * 10 + [False] * 10
    b = [True] * 10 + [True] * 9 + [False]
    r = mcnemar_exact(a, b)
    assert r["n01"] == 9 and r["n10"] == 0 and r["p"] == pytest.approx(2 / 2 ** 9)
    assert mcnemar_exact(a, a)["p"] == 1.0
    h = holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert h == {"x": 0.03, "z": 0.06, "y": 0.06}


def test_bootstrap_and_permutation():
    a = [0] * 50 + [1] * 50
    b = [1] * 80 + [0] * 20
    bs = paired_bootstrap(a, b, 2000)
    assert bs["diff"] == pytest.approx(0.3) and bs["ci_low"] > 0 and bs["p_one_sided"] < 0.01
    assert permutation_test(a, b, 2000) < 0.01
    s = seed_stats([0.5, 0.6, 0.7])
    assert s["mean"] == pytest.approx(0.6) and s["ci95"] == pytest.approx(4.303 * 0.1 / 3 ** 0.5)


def test_error_analysis_categories(movie_data):
    schemas = {"cine": infer_from_documents("cine", movie_data["cine"])}
    mx = MongoExecutor(mongomock_client(movie_data))
    gold = 'db.movies.aggregate([{$unwind: "$genres"}, {$group: {_id: "$genres", n: {$sum: 1}}}])'
    exs = [Example(str(i), "movies per genre", gold, "mql", "cine") for i in range(4)]
    plan_ok = "FROM movies\nGROUP BY genres\nSELECT genres, COUNT(*)"
    preds = [
        Prediction("0", gold, {"plan": plan_ok}),                                                  # correct
        Prediction("1", 'db.movies.aggregate([{$group: {_id: "$genres", n: {$sum: 1}}}])', {"plan": plan_ok}),  # missing $unwind
        Prediction("2", "db.movies.countDocuments({})", {"plan": "FROM movies\nSELECT COUNT(*)"}),  # plan wrong
        Prediction("3", "db.movies.find({", {"plan": plan_ok}),                                    # syntax
    ]
    recs = evaluate(exs, preds, mx, schemas)
    assert summarize(recs)["ex_acc"] == 0.25
    rep = analyse(exs, preds, recs, schemas)
    cats = {r["id"]: r["category"] for r in rep["rows"]}
    assert cats == {"0": "correct", "1": "grounding_access", "2": "plan_error", "3": "grounding_syntax"}
    assert rep["share_of_errors"]["grounding"] == pytest.approx(2 / 3)
