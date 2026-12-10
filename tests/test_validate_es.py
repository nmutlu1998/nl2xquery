import pytest

from nl2xq.data.examples import Example
from nl2xq.data.validate_es import mongomock_client, validate
from nl2xq.eval.execution import results_match
from nl2xq.langs.es_engine import InMemoryES, InMemoryESExecutor
from nl2xq.langs.mql import MongoExecutor

PAIRS = [
    # (mql, es, expected status)
    ('db.movies.find({genres: "Drama"}, {title: 1, _id: 0})',
     'GET movies/_search\n{"query": {"term": {"genres": "Drama"}}, "_source": ["title"]}', "agree"),
    ('db.movies.find({year: {$gt: 2000}}, {title: 1, _id: 0}).sort({year: -1}).limit(2)',
     'GET movies/_search\n{"query": {"range": {"year": {"gt": 2000}}}, "sort": [{"year": "desc"}], "size": 2, "_source": ["title"]}', "agree"),
    ('db.movies.countDocuments({"awards.wins": {$gte: 1}})',
     'GET movies/_count\n{"query": {"range": {"awards.wins": {"gte": 1}}}}', "agree"),
    ('db.movies.aggregate([{$group: {_id: "$director", n: {$sum: 1}}}, {$sort: {n: -1, _id: 1}}, {$limit: 2}])',
     'GET movies/_search\n{"size": 0, "aggs": {"d": {"terms": {"field": "director", "size": 2}}}}', "agree"),
    ('db.movies.find({cast: {$elemMatch: {name: "Tom", role: "lead"}}}, {title: 1, _id: 0})',
     'GET movies/_search\n{"query": {"nested": {"path": "cast", "query": {"bool": {"filter": [{"term": {"cast.name": "Tom"}}, {"term": {"cast.role": "lead"}}]}}}}, "_source": ["title"]}', "agree"),
    # text field queried with term: real ES finds nothing -> mismatch caught
    ('db.movies.find({title: "Gamma Ray"}, {title: 1, _id: 0})',
     'GET movies/_search\n{"query": {"term": {"title": "Gamma Ray"}}, "_source": ["title"]}', "rowcount_mismatch"),
    # forgotten size -> default 10
    ('db.movies.find({}, {title: 1, _id: 0})',
     'GET movies/_search\n{"query": {"match_all": {}}, "_source": ["title"]}', "size_truncation"),
    ('db.movies.aggregate([{$group: {_id: "$director", avg: {$avg: "$rating"}}}])',
     'GET movies/_search\n{"size": 0, "aggs": {"d": {"terms": {"field": "title"}, "aggs": {"a": {"avg": {"field": "rating"}}}}}}', "es_error"),
]


def test_validation_statuses(movie_data, es_schema):
    mql_exec = MongoExecutor(mongomock_client(movie_data))
    es_exec = InMemoryESExecutor(InMemoryES(movie_data, {"cine": es_schema}))
    mql = {f"m{i}": Example(f"m{i}", "q", m, "mql", "cine") for i, (m, _, _) in enumerate(PAIRS)}
    es = [Example(f"e{i}", "q", e, "es", "cine", {"mql_id": f"m{i}"}) for i, (_, e, _) in enumerate(PAIRS)]
    rep = validate(es, mql, es_exec, mql_exec)
    got = [rep.status[f"e{i}"] for i in range(len(PAIRS))]
    assert got == [s for _, _, s in PAIRS], rep.detail


def test_results_match_column_permutation():
    assert results_match([{"a": 1, "b": "x"}], [{"q": "x", "p": 1.0, "extra": 3}])
    assert not results_match([{"a": 1, "b": "x"}], [{"q": "x", "p": 1.0, "extra": 3}], allow_extra_columns=False)
    assert not results_match([{"a": 1}, {"a": 2}], [{"a": 2}, {"a": 1}], ordered=True)
    assert results_match([{"a": 1}, {"a": 2}], [{"a": 2}, {"a": 1}], ordered=False)
