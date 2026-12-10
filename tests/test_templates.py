from nl2xq.data.examples import Example
from nl2xq.data.schema import infer_from_documents
from nl2xq.ir.grammar import parse_plan
from nl2xq.templates.library import TemplateLibrary, access_features, cluster_skeletons

QUERIES = [
    ('titles after 2000', 'db.movies.find({year: {$gt: 2000}}, {title: 1, _id: 0})'),
    ('titles after 1990', 'db.movies.find({year: {$gt: 1990}}, {title: 1, _id: 0})'),
    ('count per genre', 'db.movies.aggregate([{$unwind: "$genres"}, {$group: {_id: "$genres", n: {$sum: 1}}}])'),
    ('lead Tom', 'db.movies.find({cast: {$elemMatch: {name: "Tom", role: "lead"}}}, {title: 1, _id: 0})'),
    ('top director', 'db.movies.aggregate([{$group: {_id: "$director", n: {$sum: 1}}}, {$sort: {n: -1}}, {$limit: 1}])'),
]


def test_cluster_merges_near_duplicates():
    c = cluster_skeletons(["find{<f>:<v>}", "find{<f>:<v>}.limit(<n>)", "aggregate[{$group:{_id:$<f>}}]"], 0.5)
    assert c["find{<f>:<v>}"] == c["find{<f>:<v>}.limit(<n>)"]
    assert c["find{<f>:<v>}"] != c["aggregate[{$group:{_id:$<f>}}]"]


def test_library_retrieves_by_access_structure(movie_data, tmp_path):
    schema = infer_from_documents("cine", movie_data["cine"])
    exs = [Example(str(i), q, mql, "mql", "cine") for i, (q, mql) in enumerate(QUERIES)]
    lib = TemplateLibrary.build(exs, {"cine": schema})
    assert lib.stats()["n_examples"] == 5
    plan = parse_plan("FROM movies GROUP BY genres SELECT genres, AVG(rating)")
    assert "group@array" in access_features(plan, schema)
    top = lib.retrieve(plan, schema, k=1)
    assert "$unwind" in top[0][1].query
    plan2 = parse_plan('FROM movies WHERE cast.name = "Eve" AND cast.role = "support" SELECT title')
    assert "$elemMatch" in lib.retrieve(plan2, schema, k=1)[0][1].query
    lib.save(tmp_path / "lib.json")
    assert TemplateLibrary.load(tmp_path / "lib.json").stats() == lib.stats()
