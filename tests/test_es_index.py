import datetime as dt
import sys
import types

import pytest

from nl2xq.data.es_index import index_documents, mapping_from_schema, to_es_doc
from nl2xq.data.schema import load_schemas
from nl2xq.experiments.runner import resolve_env

SCHEMA = load_schemas("resources/schemas/sample_mflix.json")["sample_mflix"]
DOCS = [
    {"_id": "a1", "title": "X", "year": 1999, "imdb": {"rating": 7.5, "votes": 10},
     "released": dt.datetime(1999, 1, 2), "cast": ["A", "B"], "plot": "p"},
    {"_id": "a2", "title": "Y", "year": "2012è", "imdb": {"rating": "", "votes": 3}},
]


def test_mapping_types():
    m = mapping_from_schema(SCHEMA, "movies", DOCS)
    p = m["properties"]
    assert m["dynamic"] is False
    assert p["title"]["type"] == "keyword" and p["cast"]["type"] == "keyword"
    assert p["plot"]["type"] == "text"
    assert p["year"]["type"] == "long" and p["year"]["ignore_malformed"]
    assert p["imdb"]["properties"]["rating"]["type"] == "double"
    assert p["imdb"]["properties"]["votes"]["type"] == "long"
    assert p["released"]["type"] == "date"
    assert p["tomatoes"]["properties"]["viewer"]["properties"]["rating"]["type"] == "double"


def test_to_es_doc():
    d = to_es_doc(DOCS[0])
    assert "_id" not in d and d["released"] == "1999-01-02T00:00:00"


def test_index_documents_with_fake_client(monkeypatch):
    calls = {}

    def bulk(es, actions, **kw):
        acts = list(actions)
        calls["actions"] = acts
        return len(acts), []
    helpers = types.SimpleNamespace(bulk=bulk)
    monkeypatch.setitem(sys.modules, "elasticsearch", types.SimpleNamespace(helpers=helpers))

    class Indices:
        def __init__(self): self.made = {}
        def exists(self, index): return index in self.made
        def delete(self, index): self.made.pop(index)
        def create(self, index, mappings): self.made[index] = mappings
        def refresh(self, index): pass
    es = types.SimpleNamespace(indices=Indices())
    m = mapping_from_schema(SCHEMA, "movies", DOCS)
    assert index_documents(es, DOCS, "movies", m) == {"indexed": 2, "failed": 0}
    assert calls["actions"][0]["_id"] == "a1" and calls["actions"][0]["_index"] == "movies"
    with pytest.raises(FileExistsError):
        index_documents(es, DOCS, "movies", m)
    assert index_documents(es, DOCS, "movies", m, recreate=True)["indexed"] == 2


def test_resolve_env(monkeypatch):
    monkeypatch.setenv("NL2XQ_T", "mongodb+srv://x")
    monkeypatch.delenv("NL2XQ_MISSING", raising=False)
    spec = {"uri": "env:NL2XQ_T", "h": ["env:NL2XQ_MISSING|http://d"], "n": 1}
    assert resolve_env(spec) == {"uri": "mongodb+srv://x", "h": ["http://d"], "n": 1}
    with pytest.raises(KeyError):
        resolve_env("env:NL2XQ_MISSING")
