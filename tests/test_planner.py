import json

from nl2xq.data.examples import Example
from nl2xq.data.sql_corpora import attach_plans, clean_cot, generate_cots, load_spider, wikisql_to_sql
from nl2xq.ir.grammar import parse_plan
from nl2xq.langs.sql_ir import sql_to_ir
from nl2xq.llm.client import MockClient
from nl2xq.methods.planner import Planner


def test_wikisql_conversion():
    sql = wikisql_to_sql({"sel": 1, "agg": 3, "conds": [[0, 0, "Butler CC (KS)"], [2, 1, 3]]},
                         ["School/Club Team", "Player", "No."])
    p = sql_to_ir(sql)
    assert p.to_text() == 'FROM t\nWHERE `School/Club Team` = "Butler CC (KS)" AND `No.` > 3\nSELECT COUNT(Player)'


def test_spider_plans_and_cot(tmp_path):
    (tmp_path / "tables.json").write_text(json.dumps([{
        "db_id": "concert", "table_names_original": ["singer", "concert"],
        "column_names_original": [[-1, "*"], [0, "id"], [0, "name"], [0, "age"], [1, "sid"], [1, "year"]],
        "column_types": ["text", "number", "text", "number", "number", "number"], "foreign_keys": [[4, 1]]}]))
    (tmp_path / "train_spider.json").write_text(json.dumps([
        {"db_id": "concert", "question": "Names of singers older than 30", "query": "SELECT name FROM singer WHERE age > 30"},
        {"db_id": "concert", "question": "x", "query": "SELECT name FROM singer UNION SELECT name FROM singer"}]))
    exs, schemas = load_spider(tmp_path)
    stats = attach_plans(exs, schemas)
    assert stats["covered"] == 0.5
    teacher = MockClient(lambda m, i: "The question asks for singers, so the entity is singer. "
                                      "'older than 30' is a filter age > 30. We return their names.")
    assert generate_cots(exs, schemas, teacher) == {"ok": 1}
    assert "age > 30" in exs[0].meta["cot"]
    assert clean_cot("We use a JOIN between tables and then filter the rows by age.") is None


def test_planner_votes_and_retries(graph_schema):
    outs = iter(["<think>count</think>\nPLAN:\nFROM Movie\nSELECT COUNT(*)",
                 "PLAN:\nFROM Movie\nSELECT COUNT(*)",
                 "PLAN:\nFROM Movie\nWHERE released > 2000\nSELECT COUNT(*)",
                 "PLAN:\nFROM Unknown\nSELECT *",          # invalid entity
                 "garbage",                               # unparseable
                 "PLAN:\nFROM Person\nSELECT name"])      # retry result
    client = MockClient(lambda m, i: next(outs))
    exs = [Example("1", "how many movies", "", "cypher", "movies")]
    res = Planner(client, n_samples=3).plan(exs, {"movies": graph_schema})
    assert res[0].plan == parse_plan("FROM Movie SELECT COUNT(*)") and res[0].n_parsed == 3
    res = Planner(client, n_samples=2).plan([Example("2", "names", "", "cypher", "movies")], {"movies": graph_schema})
    assert res[0].plan == parse_plan("FROM Person SELECT name")
