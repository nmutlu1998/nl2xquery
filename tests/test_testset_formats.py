"""Formats found in the evaluation sets (M2Q2-style MQL CSV, bare-body ES CSV,
Text2Cypher CSV with heterogeneous schema texts)."""
import json

from nl2xq.data.examples import Example
from nl2xq.data.loaders import load_es_m2q2, load_m2q2, load_text2cypher, pair_by_question
from nl2xq.data.schema import Entity, Field, Schema, from_neo4j_text
from nl2xq.data.split import decontaminate
from nl2xq.data.validate_es import lint_es
from nl2xq.eval.metrics import EvalRecord, summarize
from nl2xq.ir.plan import plans_equal
from nl2xq.langs.base import get_adapter


def mflix() -> Schema:
    s = Schema("sample_mflix")
    e = Entity("movies")
    for p in ("title", "year", "runtime", "imdb.rating"):
        e.add(Field(p, "number" if p != "title" else "string", keyword=p == "title"))
    for p in ("cast", "directors", "writers", "genres"):
        e.add(Field(p, array=True, keyword=True))
    e.add(Field("plot", text=True))
    s.entities["movies"] = e
    return s


PAIRS = [
    ('db.movies.aggregate([{"$match": {"directors": "Eric Rohmer"}}, '
     '{"$group": {"_id": "null", "avgRating": {"$avg": "$imdb.rating"}}}])',
     '{"query":{"term":{"directors":"Eric Rohmer"}},"size":0,'
     '"aggregations":{"avgRating":{"avg":{"field":"imdb.rating"}}}}'),
    ('db.movies.aggregate([{"$match": {"directors": "Wes Anderson"}}, {"$unwind": "$cast"}, '
     '{"$group": {"_id": "$cast", "count": {"$sum": 1}}}, {"$sort": {"count": -1}}, {"$limit": 1}])',
     '{"query":{"term":{"directors":"Wes Anderson"}},"aggregations":{"group_by_cast":{"terms":'
     '{"field":"cast","order":{"_count":"desc"},"size":1},"aggregations":{}}}}'),
    ('db.movies.aggregate([{"$match": {"title": "City Streets"}}, {"$project": {"_id": 0, "writers": '
     '{"$filter": {"input": "$writers", "as": "w", "cond": {"$regexMatch": {"input": "$$w", '
     '"regex": "screenplay", "options": "i"}}}}}}])',
     '{"query":{"bool":{"must":[{"term":{"title":"City Streets"}},{"regexp":{"writers":'
     '{"value":".*screenplay.*","case_insensitive":true}}}]}},"_source":["writers"]}'),
]


def test_mql_and_bare_es_bodies_give_the_same_plan():
    s = mflix()
    for mql, es in PAIRS:
        pm = get_adapter("mql").to_ir(mql, s)
        pe = get_adapter("es").to_ir(es, s)
        assert plans_equal(pm, pe, implicit_count=True), (pm.to_text(), pe.to_text())
        # and both round-trip through their renderers
        for lang, p in (("mql", pm), ("es", pe)):
            ad = get_adapter(lang)
            assert plans_equal(p, ad.to_ir(ad.render(p, s), s), implicit_count=lang == "es")


def test_constant_group_key_is_a_global_aggregate():
    p = get_adapter("mql").to_ir(PAIRS[0][0], mflix())
    assert p.group_by == [] and "AVG" in p.to_text()


def test_lint_es_flags():
    def flags(q):
        return lint_es(Example("x", "q", q, "es", "sample_mflix"), mflix())
    assert "regexp_literal" in flags('{"query":{"regexp":{"writers":{"value":"screenplay"}}}}')
    assert "regexp_literal" not in flags('{"query":{"regexp":{"writers":{"value":".*screenplay.*"}}}}')
    assert "terms_default_size" in flags('{"size":0,"aggs":{"y":{"terms":{"field":"year"}}}}')
    assert "hits_with_aggs" in flags('{"aggs":{"y":{"terms":{"field":"year","size":5}}}}')
    assert "term_on_text" in flags('{"query":{"term":{"plot":"war"}}}')
    assert flags("{not json") == ["parse_error"]


def test_csv_loaders_categories_and_pairing(tmp_path):
    m = tmp_path / "m.csv"
    m.write_text("﻿category,question,query\n"
                 'filtering,Who directed Heat?,"db.movies.find({""title"": ""Heat""}, {""directors"": 1})"\n',
                 encoding="utf-8")
    e = tmp_path / "e.csv"
    e.write_text("﻿category,question,es_query\n"
                 'filtering,who directed heat,"{""query"":{""term"":{""title"":""Heat""}},""_source"":[""directors""]}"\n'
                 'grouping,Other?,"{""query"":{""match_all"":{}}}"\n', encoding="utf-8")
    mql = load_m2q2(m, "sample_mflix", prefix="mql-test-")
    assert mql[0].id == "mql-test-0" and mql[0].db_id == "sample_mflix"
    assert mql[0].meta["category"] == "filtering"
    es = load_es_m2q2(e, "sample_mflix", mql, prefix="es-test-")
    assert es[0].meta["mql_id"] == "mql-test-0" and "mql_id" not in es[1].meta
    assert pair_by_question(es, mql) == 0  # already paired


def test_text2cypher_alias_recovery(tmp_path):
    test = tmp_path / "t.csv"
    test.write_text("category,question,cypher,schema\n"
                    'filtering,How many movies?,MATCH (m:Movie) RETURN count(m),"Movie {title: STRING}"\n')
    orig = tmp_path / "orig.jsonl"
    orig.write_text(json.dumps({"question": "How many movies?", "cypher": "MATCH (m:Movie) RETURN count(m)",
                                "database_reference_alias": "neo4jlabs_demo_db_movies"}) + "\n")
    exs, _ = load_text2cypher(test, orig)
    assert exs[0].db_id == "neo4jlabs_demo_db_movies" and exs[0].meta["category"] == "filtering"
    exs, _ = load_text2cypher(test)
    assert exs[0].db_id.startswith("schema-")


def test_neo4j_schema_text_formats():
    s = from_neo4j_text("a", "Relevant node labels and their properties (with datatypes) are:\n"
                             "Article {article_id: INTEGER}\nJournal {}\n\nRelevant relationships are:\n"
                             "{'start': Article, 'type': PUBLISHED_IN, 'end': Journal }\n\n"
                             "Relevant relationship properties (with datatypes) are:\nPUBLISHED_IN {meta: STRING}")
    assert [(r.source, r.type, r.target) for r in s.relations] == [("Article", "PUBLISHED_IN", "Journal")]
    assert "meta" in s.relations[0].fields and "article_id" in s.entities["Article"].fields

    s = from_neo4j_text("b", "(:Person{label:'Person',id:string,role:string})-[:HAS_SKILL{}]->"
                             "(:Skill{label:'Skill',name:string})")
    assert set(s.entities) == {"Person", "Skill"} and "role" in s.entities["Person"].fields
    assert s.relations[0].type == "HAS_SKILL"

    s = from_neo4j_text("c", 'Node properties are the following: ":Entity {name: STRING, node_id: INTEGER},'
                             ':Officer {name: STRING}" Relationship properties are the following: '
                             '":officer_of {link: STRING}" The relationships are the following: '
                             '"(:Officer)-[:officer_of]->(:Entity)"')
    assert set(s.entities) == {"Entity", "Officer"}
    assert s.relations[0].fields.keys() == {"link"}

    s = from_neo4j_text("d", "Node properties:\n- **Movie**\n  - `title`: STRING\n"
                             "Relationship properties:\n- **RATED**\n  - `rating: FLOAT` Example: \"5.0\"\n"
                             "The relationships:\n(:User)-[:RATED]->(:Movie)")
    assert s.relations[0].fields["rating"].dtype == "number"

    meta = {"Enzyme": {"type": "node", "properties": {"name": {"type": "STRING"}},
                       "relationships": {"INTERACTS_WITH": {"direction": "in", "labels": ["Medicine"],
                                                            "properties": {}}}},
            "Medicine": {"type": "node", "properties": {"name": {"type": "STRING"}}, "relationships": {}}}
    s = from_neo4j_text("e", json.dumps(meta))
    assert [(r.source, r.type, r.target) for r in s.relations] == [("Medicine", "INTERACTS_WITH", "Enzyme")]


def test_decontaminate_levels():
    q = 'db.movies.find({"title": "%s"})'
    test = [Example("t0", "Plot of Heat?", q % "Heat", "mql")]
    train = [Example("a", "plot of heat", q % "Alien", "mql"),       # same question
             Example("b", "Year of Heat?", q % "Heat", "mql"),       # same query
             Example("c", "Plot of Alien?", q % "Alien", "mql"),     # same skeleton
             Example("d", "Count movies", 'db.movies.countDocuments({})', "mql")]
    kept, rep = decontaminate(train, test, "question")
    assert [e.id for e in kept] == ["b", "c", "d"]
    assert rep["kept_if"] == {"question": 3, "query": 2, "skeleton": 1, "coarse_skeleton": 1}
    kept, _ = decontaminate(train, test, "skeleton")
    assert [e.id for e in kept] == ["d"]


def test_summary_by_category():
    recs = [EvalRecord("1", "flat", [], True, True, True, True, category="filtering"),
            EvalRecord("2", "flat", [], False, False, True, True, category="filtering"),
            EvalRecord("3", "array", [], True, True, True, True, category="grouping")]
    s = summarize(recs)
    assert s["by_category"] == {"filtering": {"n": 2, "ex_acc": 0.5}, "grouping": {"n": 1, "ex_acc": 1.0}}


def test_schema_issue_flags_are_hard_and_dropped(tmp_path):
    from nl2xq.data.audit_cypher import audit, clean
    from nl2xq.data.loaders import schema_issues
    fewshot = ("Node properties:\n- **Person**\n  - `name`: STRING\n- **Fewshot**\n"
               "  - `Question`: STRING Available options: ['How is A connected to B?']\n")
    functional = "Graph schema: Relevant node labels and their properties (with datatypes) are:\nTopic {label: STRING}"
    assert schema_issues(fewshot) == ["schema_fewshot"]
    assert schema_issues(functional) == ["functional_partial_schema"]
    assert schema_issues("Movie {title: STRING}", "neo4jLabs_functional_cypher") == ["functional_partial_schema"]
    assert schema_issues("Node properties:\nMovie {title: STRING}") == []
    f = tmp_path / "t.csv"
    import csv as _csv
    with open(f, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["question", "cypher", "schema"])
        w.writerow(["Who is Ann?", "MATCH (p:Person {name: 'Ann'}) RETURN p.name", fewshot])
        w.writerow(["Labels of topics?", "MATCH (t:Topic) RETURN t.label", functional])
        w.writerow(["Titles?", "MATCH (m:Movie) RETURN m.title", "Node properties:\nMovie {title: STRING}"])
    exs, schemas = load_text2cypher(f)
    res = audit(exs, schemas)
    kept = clean(exs, res)
    assert [e.question for e in kept] == ["Titles?"]
    assert res.summary(3)["flag_counts"]["schema_fewshot"] == 1


def test_category_directory_loading(tmp_path):
    import pytest
    from nl2xq.data.loaders import read_category_dir
    d = tmp_path / "cypher_full"
    d.mkdir()
    (d / "filtering.csv").write_text(
        "question,cypher,schema\nMovies of 1999?,MATCH (m:Movie {year: 1999}) RETURN m.title,"
        "\"Movie {title: STRING, year: INTEGER}\"\n", encoding="utf-8-sig")
    (d / "grouping.csv").write_text(
        "category,question,cypher,schema\nfiltering,Movies per year?,"
        "\"MATCH (m:Movie) RETURN m.year, count(*)\",\"Movie {title: STRING, year: INTEGER}\"\n")
    exs, schemas = load_text2cypher(d, prefix="t2c-full-")
    assert [(e.id, e.meta["category"]) for e in exs] == [("t2c-full-filtering-0", "filtering"),
                                                          ("t2c-full-grouping-0", "grouping")]
    assert read_category_dir.conflicts == 1 and schemas
    m = tmp_path / "mql_full"
    m.mkdir()
    (m / "projection.csv").write_text('question,query\nTitles?,"db.movies.find({}, {""title"": 1})"\n')
    mql = load_m2q2(m, "sample_mflix", prefix="mql-full-")
    assert mql[0].id == "mql-full-projection-0" and mql[0].meta["category"] == "projection"
    (m / "notes.csv").write_text("x\n")
    with pytest.raises(ValueError, match="not categories"):
        load_m2q2(m)


def test_alias_fallbacks(tmp_path):
    import csv as _csv
    src_test, src_train = tmp_path / "orig_test.csv", tmp_path / "orig_train.csv"
    cols = ["question", "cypher", "schema", "database_reference_alias"]
    for path, rows in ((src_test, [["Q1", "MATCH (n) RETURN n", "S-movies", "movies"],
                                   ["Q2", "MATCH (m) RETURN m", "S-x", ""]]),
                       (src_train, [["Q3", "MATCH (p) RETURN p", "S-twitter", "twitter"]])):
        with open(path, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(cols)
            w.writerows(rows)
    test = tmp_path / "t.csv"
    with open(test, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["category", "question", "cypher", "schema"])
        w.writerows([["filtering", "Q1", "MATCH  (n) RETURN n", "S-movies"],      # exact
                     ["filtering", "Q3", "MATCH (p) RETURN p.name", "other"],     # question
                     ["filtering", "new q", "MATCH (z) RETURN z", "S-movies"],    # schema
                     ["filtering", "Q2", "MATCH (m) RETURN m", "S-x"],            # no alias in source
                     ["filtering", "Q9", "MATCH (k) RETURN k", "S-none"]])        # not found
    exs, _ = load_text2cypher(test, f"{src_test},{src_train}")
    assert [e.db_id for e in exs[:3]] == ["movies", "twitter", "movies"]
    assert all(e.db_id.startswith("schema-") for e in exs[3:])
    assert load_text2cypher.alias_stats == {"exact": 1, "question": 1, "schema": 1,
                                            "found_without_alias": 1, "not_found": 1}


def test_demo_alias_prefix_is_stripped(monkeypatch):
    import contextlib
    import sys
    import types
    seen = {}

    class Session:
        def run(self, q):
            return iter([])

    def driver(uri, auth):
        seen["auth"] = auth
        d = types.SimpleNamespace()

        @contextlib.contextmanager
        def session(database, default_access_mode):
            seen["database"] = database
            yield Session()
        d.session = session
        return d
    fake = types.SimpleNamespace(GraphDatabase=types.SimpleNamespace(driver=driver),
                                 READ_ACCESS="r", Query=lambda q, timeout: q)
    monkeypatch.setitem(sys.modules, "neo4j", fake)
    from nl2xq.langs.cypher import Neo4jExecutor
    ex = Neo4jExecutor("neo4j+s://demo", demo_aliases=True)
    ex.execute("MATCH (n) RETURN n", "neo4jlabs_demo_db_movies")
    assert seen == {"auth": ("movies", "movies"), "database": "movies"}


def test_cypher_relationship_variable_in_projection_is_unsupported():
    import pytest
    from nl2xq.data.schema import from_neo4j_text
    from nl2xq.langs.base import QueryError, get_adapter
    from nl2xq.methods.pipeline import attach_gold_plans
    from nl2xq.data.examples import Example
    sch = from_neo4j_text("movies", "Node properties:\nPerson {name: STRING}\nMovie {title: STRING}\n"
                                    "The relationships:\n(:Person)-[:ACTED_IN]->(:Movie)")
    q = "MATCH (p:Person)-[r:ACTED_IN]->(m:Movie) WITH r, m RETURN m.title ORDER BY r.since"
    with pytest.raises(QueryError):
        get_adapter("cypher").to_ir(q, sch)
    exs = [Example("a", "q", q, "cypher", "movies"),
           Example("b", "q", "MATCH (m:Movie) RETURN m.title", "cypher", "movies")]
    assert attach_gold_plans(exs, {"movies": sch})["with_plan"] == 0.5


def test_rows_without_schema_are_flagged_and_cleaned(tmp_path):
    import csv as _csv
    from nl2xq.data.audit_cypher import audit, clean
    d = tmp_path / "cy"
    d.mkdir()
    with open(d / "filtering.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["question", "cypher", "schema", "database_reference_alias"])
        w.writerow(["q1", "MATCH (m:Movie) RETURN m.title", "Node properties:\nMovie {title: STRING}", "movies"])
        w.writerow(["q2", "MATCH (m:Movie) RETURN count(m)", "", "movies"])          # schema from q1's row
        w.writerow(["q3", "MATCH (x:Thing) RETURN x.name", "", ""])                 # nothing at all
    exs, schemas = load_text2cypher(d)
    assert [e.db_id for e in exs] == ["movies", "movies", ""]
    assert [("no_schema" in e.meta["schema_issues"]) for e in exs] == [False, False, True]
    kept = clean(exs, audit(exs, schemas))
    assert [e.question for e in kept] == ["q1", "q2"]


def test_category_csv_without_schema_gets_it_by_instance_id(tmp_path):
    import csv as _csv
    rel = tmp_path / "release.csv"
    with open(rel, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["question", "cypher", "schema", "data_source", "instance_id", "database_reference_alias"])
        w.writerow(["q1", "MATCH (m:Movie) RETURN m.title", "Node properties:\nMovie {title: STRING}",
                    "src", "instance_id_1", "neo4jlabs_demo_db_movies"])
        w.writerow(["q2", "MATCH (t:Thing) RETURN t", "Node properties:\nThing {name: STRING}",
                    "synthetic", "instance_id_2", ""])
    d = tmp_path / "cy"
    d.mkdir()
    with open(d / "projection.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["question", "cypher", "data_source", "instance_id", "source"])
        w.writerow(["q1 reworded", "MATCH (m:Movie) RETURN m.title", "src", "instance_id_1", "x"])   # by id
        w.writerow(["q2", "MATCH (t:Thing) RETURN t", "synthetic", "", "x"])                       # by pair
        w.writerow(["q3", "MATCH (z) RETURN z", "synthetic", "instance_id_9", "x"])                # unknown
    exs, schemas = load_text2cypher(d, rel)
    assert exs[0].db_id == "neo4jlabs_demo_db_movies" and "Movie" in schemas[exs[0].db_id].entities
    assert exs[1].db_id.startswith("schema-") and "Thing" in schemas[exs[1].db_id].entities
    assert exs[2].db_id == "" and "no_schema" in exs[2].meta["schema_issues"]
    assert load_text2cypher.schema_stats == {"instance_id": 1, "exact": 1, "not_found": 1}
    assert [e.meta["category"] for e in exs] == ["projection"] * 3


def test_clean_cypher_test_keeps_executable_questions():
    from nl2xq.data.cypher_check import executable_test
    from nl2xq.langs.base import Executor, QueryError

    class Fake(Executor):
        def execute(self, query, db_id):
            if db_id == "neo4jlabs_demo_db_gone":
                raise QueryError("neo4j execution failed: Neo.ClientError.Security.Unauthorized")
            if "BAD" in query:
                raise QueryError("neo4j execution failed: SyntaxError")
            return [] if "EMPTY" in query else [{"n": 1}]

    test = [Example("a", "q", "MATCH (n) RETURN n", "cypher", "neo4jlabs_demo_db_movies", {"category": "x"}),
            Example("b", "q", "MATCH (n) RETURN n", "cypher", "neo4jlabs_demo_db_gone", {"category": "x"}),
            Example("c", "q", "MATCH (n) RETURN n", "cypher", "schema-abc", {"category": "y"}),
            Example("d", "q", "BAD", "cypher", "neo4jlabs_demo_db_movies", {"category": "y"}),
            Example("e", "q", "EMPTY", "cypher", "neo4jlabs_demo_db_movies", {"category": "y"})]
    kept, rep = executable_test(test, Fake())
    assert [e.id for e in kept] == ["a", "e"]
    assert rep["dropped"] == {"database refuses login (unauthorized)": 1, "no database alias": 1,
                              "gold syntax error": 1}
    assert rep["unusable_databases"] == {"neo4jlabs_demo_db_gone": "database refuses login (unauthorized)"}
    kept, rep = executable_test(test, Fake(), drop_empty=True)
    assert [e.id for e in kept] == ["a"] and rep["per_category"]["y"] == {"before": 3, "after": 0}
