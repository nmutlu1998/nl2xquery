from nl2xq.llm.client import MockClient
from nl2xq.llm.prompts import (customizer_prompt, extract_plan_text, extract_query, planner_prompt,
                               sql_view)
from nl2xq.retrieval.bm25 import BM25


def test_extract_query_variants():
    assert extract_query("Sure!\n```javascript\ndb.m.find({})\n```\nDone", "mql") == "db.m.find({})"
    es = extract_query('```\nGET m/_search\n{"query": {"match_all": {}}}\n```\nThis returns all.', "es")
    assert es.endswith("}}}") and es.startswith("GET m/_search")
    assert extract_query("<think>hmm</think>MATCH (n) RETURN n;", "cypher") == "MATCH (n) RETURN n"


def test_extract_plan():
    t = "<think>need count</think>\nPLAN:\n```\nFROM m\nSELECT COUNT(*)\n```"
    assert extract_plan_text(t) == "FROM m\nSELECT COUNT(*)"


def test_prompts_and_mock(graph_schema):
    msgs = planner_prompt("How many movies?", graph_schema)
    assert "PLAN:" in msgs[0]["content"] and "Movie" in msgs[-1]["content"]
    c = customizer_prompt("q", graph_schema, "FROM Movie\nSELECT COUNT(*)", "cypher",
                          templates=[("MATCH(v1:<L>) RETURN COUNT(*)", "how many people", "FROM Person | SELECT COUNT(*)",
                                      "MATCH (p:Person) RETURN count(*)")])
    assert "pattern:" in c[-1]["content"]
    assert "join Person with Movie" in sql_view(graph_schema)
    m = MockClient(lambda msgs, i: f"answer {i}")
    out = m.generate([msgs], n=3, temperature=0.7)
    assert [g.text for g in out[0]] == ["answer 0", "answer 1", "answer 2"]
    assert m.usage.calls == 3 and m.usage.generated_tokens > 0


def test_bm25():
    b = BM25(["movies released after 2000", "actors born in Paris", "count of movies per genre"])
    assert b.top_k("which movies were released after 1990", 1) == [0]
    assert b.top_k("genre counts", 1, exclude={0}) == [2]
