"""SQL source corpora (Spider, WikiSQL) -> examples with gold intent plans and
teacher (DeepSeek) chain-of-thought traces for planner training."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from nl2xq.data.examples import Example, read_jsonl
from nl2xq.data.schema import Entity, Field, Schema, from_spider_tables
from nl2xq.langs.base import QueryError
from nl2xq.langs.sql_ir import sql_to_ir
from nl2xq.llm.client import LLMClient
from nl2xq.llm.prompts import cot_request, schema_text


# =================================================================== Spider
def load_spider(root: str | Path, files: tuple[str, ...] = ("train_spider.json", "train_others.json")
                ) -> tuple[list[Example], dict[str, Schema]]:
    root = Path(root)
    tables = json.loads((root / "tables.json").read_text(encoding="utf-8"))
    schemas = {t["db_id"]: from_spider_tables(t) for t in tables}
    exs: list[Example] = []
    for fn in files:
        p = root / fn
        if not p.exists():
            continue
        for i, d in enumerate(json.loads(p.read_text(encoding="utf-8"))):
            exs.append(Example(f"spider-{p.stem}-{i}", d["question"], d["query"], "sql", d["db_id"]))
    return exs, schemas


# ================================================================== WikiSQL
_AGG = ["", "MAX", "MIN", "COUNT", "SUM", "AVG"]
_OPS = ["=", ">", "<", "OP"]


def _qcol(c: str) -> str:
    return "`" + c.replace("`", "``") + "`"


def wikisql_to_sql(sql: dict[str, Any], header: list[str], table: str = "t") -> str:
    col = _qcol(header[sql["sel"]])
    agg = _AGG[sql["agg"]]
    sel = f"{agg}({col})" if agg else col
    conds = []
    for c, op, v in sql.get("conds", []):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            val = repr(v)
        else:
            sv = str(v)
            val = sv if re.fullmatch(r"-?\d+(\.\d+)?", sv) else "'" + sv.replace("'", "''") + "'"
        conds.append(f"{_qcol(header[c])} {_OPS[op]} {val}")
    q = f"SELECT {sel} FROM {table}"
    if conds:
        q += " WHERE " + " AND ".join(conds)
    return q


def load_wikisql(data_file: str | Path, tables_file: str | Path) -> tuple[list[Example], dict[str, Schema]]:
    tables = {t["id"]: t for t in read_jsonl(tables_file)}
    exs, schemas = [], {}
    for i, d in enumerate(read_jsonl(data_file)):
        t = tables[d["table_id"]]
        db = f"wikisql-{d['table_id']}"
        if db not in schemas:
            s = Schema(db)
            e = Entity("t")
            for h, ty in zip(t["header"], t.get("types", ["text"] * len(t["header"]))):
                e.add(Field(h, "number" if ty == "real" else "string"))
            s.entities["t"] = e
            schemas[db] = s
        exs.append(Example(f"wikisql-{i}", d["question"], wikisql_to_sql(d["sql"], t["header"]), "sql", db))
    return exs, schemas


# =========================================================== gold plans + CoT
def attach_plans(examples: list[Example], schemas: dict[str, Schema]) -> dict[str, Any]:
    """Adds ``meta['gold_plan']``; returns coverage statistics on the SQL corpus."""
    reasons: Counter[str] = Counter()
    ok = 0
    for e in examples:
        try:
            plan = sql_to_ir(e.query, schemas.get(e.db_id))
            e.meta["gold_plan"] = plan.to_text()
            ok += 1
        except QueryError as err:
            reasons[str(err).split(":", 1)[-1].strip()[:60]] += 1
    return {"n": len(examples), "covered": ok / max(len(examples), 1), "reasons": dict(reasons.most_common(15))}


_LEAK = re.compile(r"\b(SQL|JOIN|gold|SELECT\s|WHERE\s|GROUP BY|ORDER BY)\b")


def clean_cot(text: str) -> str | None:
    from nl2xq.llm.prompts import strip_think
    body, _ = strip_think(text)        # keep the final answer, not the teacher's own hidden reasoning
    body = body.strip()
    if not body or len(body) < 40 or len(body) > 2500:
        return None
    if _LEAK.search(body):
        return None
    return body


def generate_cots(examples: list[Example], schemas: dict[str, Schema], teacher: LLMClient,
                  batch: int = 64, max_new_tokens: int = 400) -> dict[str, int]:
    """Fills ``meta['cot']`` using a teacher model. Traces rationalise the gold
    plan; traces that leak SQL vocabulary are rejected (counted)."""
    todo = [e for e in examples if e.meta.get("gold_plan") and not e.meta.get("cot")]
    stats = Counter()
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        prompts = [cot_request(e.question, schema_text(schemas.get(e.db_id), False), e.query, e.meta["gold_plan"])
                   for e in chunk]
        for e, gs in zip(chunk, teacher.generate(prompts, max_new_tokens=max_new_tokens)):
            c = clean_cot(gs[0].text)
            if c:
                e.meta["cot"] = c
                stats["ok"] += 1
            else:
                stats["rejected"] += 1
    return dict(stats)
