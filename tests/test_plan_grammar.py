import pytest

from nl2xq.ir.grammar import PlanSyntaxError, parse_plan, print_plan
from nl2xq.ir.plan import Agg, FieldRef, canonical, plan_diff, plan_features, plans_equal

TEXTS = [
    "FROM movies\nWHERE year > 2000 AND genres = \"Drama\"\nSELECT title\nORDER BY year DESC\nLIMIT 5",
    "FROM movies\nWHERE awards.wins >= 3\nGROUP BY director\nHAVING COUNT(*) > 1\nSELECT director, COUNT(*)\nORDER BY COUNT(*) DESC\nLIMIT 3",
    "FROM Person, Movie\nWHERE Movie.released > 2000 AND (Person.name STARTS WITH \"T\" OR Person.name IS NULL)\nSELECT Person.name, COUNT(DISTINCT Movie.title)\nGROUP BY Person.name",
    "FROM users\nWHERE NOT status IN [\"a\", \"b\"]\nSELECT DISTINCT `full name`",
    "FROM t\nSELECT COUNT(*)",
]


@pytest.mark.parametrize("text", TEXTS)
def test_roundtrip(text):
    p = parse_plan(text)
    assert plans_equal(p, parse_plan(print_plan(p)))


def test_alias_resolution_and_entities():
    p = parse_plan("FROM Person, Movie SELECT Person.name AS n, COUNT(Movie.title) AS c "
                   "GROUP BY n ORDER BY c DESC LIMIT 3")
    assert p.group_by == [FieldRef("Person", "name")]
    assert p.order_by[0].expr == Agg("COUNT", FieldRef("Movie", "title"))
    assert p.intent == "group_topk"


def test_canonical_ignores_conjunct_order_and_not():
    a = parse_plan('FROM m WHERE a = 1 AND b > 2 SELECT x')
    b = parse_plan('FROM m WHERE NOT b <= 2 AND a IN [1] SELECT x')
    assert plans_equal(a, b)
    d = plan_diff(a, parse_plan('FROM m WHERE a = 1 SELECT x LIMIT 3'))
    assert not d["where"] and not d["limit"] and d["select"]


def test_tolerates_llm_wrapping():
    p = parse_plan("Here is the plan:\n```\nFROM m\nSELECT COUNT(*)\n```")
    assert p.intent == "count"


def test_errors():
    with pytest.raises(PlanSyntaxError):
        parse_plan("SELECT x")
    with pytest.raises(PlanSyntaxError):
        parse_plan("FROM m WHERE x >> 3")


def test_features():
    f = plan_features(parse_plan(TEXTS[1]))
    assert {"having", "agg:count", "order:agg", "limit", "filter:gte", "group:1"} <= f


def test_plan_diff_lenient_follows_execution_metric():
    from nl2xq.ir.grammar import parse_plan
    from nl2xq.ir.plan import plan_diff
    gold = parse_plan("FROM movies\nWHERE year > 2000\nSELECT title")
    whole = parse_plan("FROM movies\nWHERE year > 2000")                       # whole documents
    more = parse_plan("FROM movies\nWHERE year > 2000\nSELECT title, year\nORDER BY year")
    fewer = parse_plan("FROM movies\nWHERE year > 2000\nSELECT year")
    assert not plan_diff(gold, whole)["select"] and plan_diff(gold, whole, lenient=True)["select"]
    d = plan_diff(gold, more, lenient=True)
    assert d["select"] and d["order_by"]                       # extra column, order irrelevant
    assert not plan_diff(gold, fewer, lenient=True)["select"]
    top = parse_plan("FROM movies\nSELECT title\nORDER BY rating DESC\nLIMIT 2")
    assert not plan_diff(top, parse_plan("FROM movies\nSELECT title\nLIMIT 2"), lenient=True)["order_by"]
