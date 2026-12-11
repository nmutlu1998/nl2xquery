from nl2xq.data.examples import Example
from nl2xq.data.refill import calibrate, llm_categorize, refill
from nl2xq.llm.client import make_client


def ex(i, cat=None, q=None, query=None, db="movies", **meta):
    m = dict(meta)
    if cat:
        m["category"] = cat
    return Example(f"x{i}", q or f"question number {i}", query or f"MATCH (n:L{i % 3}) RETURN n.p{i}",
                   "cypher", db, m)


def test_refill_tops_up_and_removes_moved_rows_from_pool():
    test = [ex(i, "filtering") for i in range(3)] + [ex(i, "grouping") for i in range(3, 4)]
    pool = ([ex(i, "grouping") for i in range(10, 16)]
            + [ex(20, "grouping", db="schema-abc")]                          # no database
            + [ex(21, "grouping", q="question number 3")]                    # same question as test
            + [ex(22, "grouping", schema_issues=["schema_fewshot"])]          # flagged
            + [ex(23, "grouping", audit_flags=["wrong_direction"])]           # flagged
            + [ex(24, "filtering")] + [ex(25)])                               # unlabelled
    new_test, rest, rep = refill(test, pool, target=3)
    cats = [e.meta["category"] for e in new_test]
    assert cats.count("filtering") == 3 and cats.count("grouping") == 3
    moved = {e.id for e in new_test} - {e.id for e in test}
    assert len(moved) == 2 and not moved & {e.id for e in rest}
    assert len(rest) == len(pool) - 2
    assert rep["categories"]["grouping"] == {"before": 1, "needed": 2, "candidates": 6,
                                             "added": 2, "after": 3, "short": 0}
    assert rep["skipped"] == {"no_database": 1, "duplicate_of_test": 1, "flagged": 2, "no_category": 1}
    # variety: two different skeletons preferred over repeating the test's
    assert all(e.meta.get("refilled_from") for e in new_test if e.id in moved)


def test_refill_reports_shortfall():
    test = [ex(0, "projection")]
    _, _, rep = refill(test, [ex(1, "projection")], target=5)
    assert rep["categories"]["projection"]["short"] == 3


def test_llm_categorize_and_calibrate_with_mock():
    labeled = ([ex(i, "aggregation", q=f"how many things {i}") for i in range(6)]
               + [ex(i, "filtering", q=f"which things have value {i}") for i in range(6, 12)])
    client = make_client({"backend": "mock",
                          "rules": [[r"Question: how many", "aggregation"], [r"Question: which", "Filtering."]],
                          "reply": "no idea"})
    out = llm_categorize([ex(50, q="how many movies"), ex(51, q="which movies"), ex(52, q="other")],
                         labeled, client)
    assert out == {"x50": "aggregation", "x51": "filtering", "x52": None}
    cal = calibrate(labeled, client, n_holdout=4)
    assert cal["n"] == 4 and cal["agreement"] == 1.0
