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

COT_GLOB = "structured_cot_train_spider.*.csv"
# columns of the structured trace, in the order they are concatenated
COT_SECTIONS = ("entities", "filtering", "projection", "aggregation", "relationships", "ordering_limiting")
_SECTION_TITLE = {"entities": "Entities", "filtering": "Filtering", "projection": "Projection",
                  "aggregation": "Aggregation", "relationships": "Relationships",
                  "ordering_limiting": "Ordering/limiting"}
_EMPTY = {"", "none", "n/a", "na", "null", "nan", "-", "[]", "{}"}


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


# ===================================================== pre-computed CoT shards
def cot_shards(path: str | Path) -> list[Path]:
    """``path`` is a directory (searched for ``structured_cot_train_spider.*.csv``),
    a glob pattern or a single file. Shards are returned in numeric order."""
    p = Path(path)
    if p.is_dir():
        files = list(p.glob(COT_GLOB))
    elif any(ch in str(path) for ch in "*?["):
        import glob
        files = [Path(f) for f in glob.glob(str(path))]
    else:
        files = [p]

    def key(f: Path) -> tuple:
        return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", f.name))
    files = sorted(files, key=key)
    if not files:
        raise FileNotFoundError(f"no CoT shards found at {path}")
    return files


def format_structured_cot(row: dict[str, Any]) -> str | None:
    """Join the six section columns into one trace. Empty sections are kept as
    ``none`` so every trace has the same layout; a row whose sections are all
    empty yields ``None``."""
    parts, filled = [], 0
    for col in COT_SECTIONS:
        v = row.get(col)
        v = "" if v is None else " ".join(str(v).split())
        if v.lower() in _EMPTY:
            v = "none"
        else:
            filled += 1
        parts.append(f"{_SECTION_TITLE[col]}: {v}")
    return "\n".join(parts) if filled else None


def read_cot_shards(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read comma-separated shards; returns rows (with ``_shard``/``_row``) and
    per-shard counts. Missing section columns are an error."""
    import csv
    csv.field_size_limit(1 << 30)
    rows, info = [], {"shards": {}}
    for f in cot_shards(path):
        with open(f, encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=",")
            cols = [c.strip() for c in (reader.fieldnames or [])]
            reader.fieldnames = cols
            missing = [c for c in COT_SECTIONS if c not in cols]
            if missing:
                raise ValueError(f"{f.name}: missing CoT columns {missing} (has {cols})")
            n = 0
            for i, r in enumerate(reader):
                r["_shard"], r["_row"] = f.name, i
                rows.append(r)
                n += 1
        info["shards"][f.name] = n
    info["rows"] = len(rows)
    return rows, info


def _nq(q: str) -> str:
    return " ".join(re.findall(r"\w+", q.lower()))


_ID_COLS = ("id", "example_id", "qid", "index", "idx")


def attach_structured_cots(examples: list[Example], path: str | Path, *, reject_leaks: bool = False,
                           max_len: int = 8000, overwrite: bool = False) -> dict[str, Any]:
    """Attach traces from ``structured_cot_train_spider.*.csv`` shards to Spider
    examples as ``meta['cot']``.

    Rows are matched to examples by, in order: an id column equal to the example
    id (``spider-train_spider-<i>``) or to ``<i>``; ``(db_id, question)``; the
    question alone when it is unique. SQL keywords in a trace are counted
    (``with_sql_keywords``) and the trace is dropped only if ``reject_leaks``.
    """
    rows, info = read_cot_shards(path)
    by_id = {e.id: e for e in examples}
    by_dbq: dict[tuple[str, str], list[Example]] = {}
    by_q: dict[str, list[Example]] = {}
    for e in examples:
        by_dbq.setdefault((e.db_id, _nq(e.question)), []).append(e)
        by_q.setdefault(_nq(e.question), []).append(e)
    stats: Counter[str] = Counter()
    for r in rows:
        target: list[Example] = []
        for c in _ID_COLS:
            v = str(r.get(c) or "").strip()
            if not v:
                continue
            e = by_id.get(v) or by_id.get(f"spider-train_spider-{v}")
            if e is not None and (not r.get("question") or _nq(r["question"]) == _nq(e.question)):
                target = [e]
                break
        q = _nq(str(r.get("question") or ""))
        if not target and q:
            db = str(r.get("db_id") or "").strip()
            if db:
                target = by_dbq.get((db, q), [])
            if not target and len({x.db_id for x in by_q.get(q, [])}) == 1:
                target = by_q[q]
        if not target:
            stats["unmatched"] += 1
            continue
        cot = format_structured_cot(r)
        if cot is None:
            stats["empty"] += 1
            continue
        if len(cot) > max_len:
            stats["too_long"] += 1
            continue
        if _LEAK.search(cot):
            stats["with_sql_keywords"] += 1
            if reject_leaks:
                continue
        for e in target:   # Spider repeats some (db, question) pairs with equivalent SQL
            if e.meta.get("cot") and not overwrite:
                stats["already_had_cot"] += 1
                continue
            e.meta["cot"] = cot
            e.meta["cot_source"] = f"{r['_shard']}:{r['_row']}"
            stats["attached"] += 1
    info.update(dict(stats))
    info["examples_with_cot"] = sum(1 for e in examples if e.meta.get("cot"))
    return info
