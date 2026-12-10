from nl2xq.data.examples import Example
from nl2xq.data.split import coarse_skeleton, group_split, leakage_report


def _ex(i, q):
    return Example(str(i), f"question {i}", q, "mql", "db")


def test_coarse_skeleton_collapses_repeats():
    assert coarse_skeleton("find{<f>:<v>,<f>:<v>,<f>:<v>}") == "find{<f>:<v>+}"
    assert coarse_skeleton("find{<f>:<v>}") == "find{<f>:<v>}"


def test_group_split_has_no_skeleton_leakage():
    templates = [
        "db.c.find({{a: {v}}})",
        "db.c.find({{a: {{$gt: {v}}}}})",
        "db.c.find({{a: {v}}}).limit(3)",
        "db.c.countDocuments({{a: {v}}})",
        "db.c.find({{}}).sort({{a: -1}}).limit({v})",
        "db.c.aggregate([{{$group: {{_id: '$a', n: {{$sum: 1}}}}}}, {{$limit: {v}}}])",
        "db.c.distinct('a', {{b: {v}}})",
        "db.c.find({{a: {{$in: [{v}]}}}})",
        "db.c.find({{a: {{$lt: {v}}}}})",
        "db.c.find({{a: {{$ne: {v}}}}})",
    ]
    exs = [_ex(i * 10 + j, t.format(v=j)) for i, t in enumerate(templates) for j in range(10)]
    res = group_split(exs, seed=1, max_group_frac=0.5)
    assert sum(res.sizes().values()) == len(exs)
    rep = leakage_report(res.splits)
    assert rep["test"]["skeleton_overlap"] == 0.0
    assert rep["dev"]["skeleton_overlap"] == 0.0
    assert res.sizes()["test"] > 0
