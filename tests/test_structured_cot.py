import csv

import pytest

from nl2xq.data.examples import Example
from nl2xq.data.sql_corpora import (COT_SECTIONS, attach_structured_cots, cot_shards,
                                    format_structured_cot)
from nl2xq.llm.prompts import planner_target, strip_think


def _shard(path, rows, extra=("question", "db_id")):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(extra) + list(COT_SECTIONS))
        w.writeheader()
        w.writerows(rows)


def _row(q, db, **kw):
    r = {"question": q, "db_id": db}
    r.update({c: kw.get(c, "") for c in COT_SECTIONS})
    return r


def test_format_keeps_section_order_and_marks_empty():
    t = format_structured_cot({"entities": "singer", "filtering": "age > 30, from 'France'",
                               "projection": "name", "aggregation": "", "relationships": "N/A",
                               "ordering_limiting": "oldest first, top 3"})
    assert t.splitlines() == ["Entities: singer", "Filtering: age > 30, from 'France'", "Projection: name",
                              "Aggregation: none", "Relationships: none", "Ordering/limiting: oldest first, top 3"]
    assert format_structured_cot({c: "" for c in COT_SECTIONS}) is None


def test_shards_sorted_numerically_and_attached(tmp_path):
    exs = [Example("spider-train_spider-0", "How many singers are there?", "SELECT count(*) FROM singer",
                   "sql", "concert_singer"),
           Example("spider-train_spider-1", "List all song names.", "SELECT song_name FROM singer",
                   "sql", "concert_singer"),
           Example("spider-train_spider-2", "How many heads are older than 56?",
                   "SELECT count(*) FROM head WHERE age > 56", "sql", "department_management")]
    _shard(tmp_path / "structured_cot_train_spider.10.csv",
           [_row("How many heads are older than 56 ?", "department_management",
                 entities="head", filtering="age above 56", aggregation="count")])
    _shard(tmp_path / "structured_cot_train_spider.2.csv",
           [_row("How many singers are there?", "concert_singer", entities="singer", aggregation="count"),
            _row("List all song names", "concert_singer", entities="singer", projection="song name"),
            _row("Unknown question", "x", entities="y"),
            _row("Join it", "concert_singer", entities="a JOIN b")])
    (tmp_path / "other.csv").write_text("ignored")
    assert [f.name for f in cot_shards(tmp_path)] == ["structured_cot_train_spider.2.csv",
                                                       "structured_cot_train_spider.10.csv"]
    info = attach_structured_cots(exs, tmp_path)
    assert info["rows"] == 5 and info["attached"] == 3 and info["unmatched"] == 2
    assert exs[2].meta["cot"].startswith("Entities: head\nFiltering: age above 56")
    assert exs[0].meta["cot_source"] == "structured_cot_train_spider.2.csv:0"
    body, think = strip_think(planner_target("FROM singer\nSELECT COUNT(*)", exs[0].meta["cot"]))
    assert think.startswith("Entities: singer") and "PLAN:" in body


def test_id_column_glob_and_leak_rejection(tmp_path):
    exs = [Example("spider-train_spider-7", "Show names.", "SELECT name FROM t", "sql", "d")]
    with open(tmp_path / "structured_cot_train_spider.0.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id"] + list(COT_SECTIONS))
        w.writeheader()
        w.writerow({"id": "7", "entities": "t", "projection": "name", "relationships": "JOIN on x"})
    info = attach_structured_cots(exs, str(tmp_path / "structured_cot_train_spider.*.csv"), reject_leaks=True)
    assert info["with_sql_keywords"] == 1 and "cot" not in exs[0].meta
    info = attach_structured_cots(exs, str(tmp_path / "structured_cot_train_spider.*.csv"))
    assert info["attached"] == 1


def test_missing_columns_and_no_shards(tmp_path):
    (tmp_path / "structured_cot_train_spider.0.csv").write_text("question,entities\nq,e\n")
    with pytest.raises(ValueError, match="missing CoT columns"):
        attach_structured_cots([], tmp_path)
    with pytest.raises(FileNotFoundError):
        cot_shards(tmp_path / "nothing" / "structured_cot_train_spider.*.csv")
