"""Execution accuracy with structural-bucket breakdown."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from nl2xq.data.examples import Example
from nl2xq.data.schema import Schema
from nl2xq.eval.execution import ExecOutcome, gold_is_ordered, results_match, safe_execute
from nl2xq.ir.coverage import primary_bucket
from nl2xq.langs.base import Executor, QueryError, get_adapter
from nl2xq.methods.base import Prediction


@dataclass
class EvalRecord:
    id: str
    bucket: str
    kinds: list[str]
    correct: bool                # lenient: extra predicted columns allowed
    correct_strict: bool         # exact column count
    pred_exec_ok: bool
    gold_exec_ok: bool
    error: str = ""
    category: str = ""           # dataset-provided category (meta["category"])


def structural_kinds(ex: Example, schema: Schema | None) -> set[str]:
    try:
        return get_adapter(ex.language).structural_kinds(ex.query, schema)
    except QueryError:
        return set()


class GoldCache:
    """Gold results are executed once per (db, query)."""

    def __init__(self, executor: Executor):
        self.executor = executor
        self.cache: dict[tuple[str, str], ExecOutcome] = {}

    def get(self, ex: Example) -> ExecOutcome:
        key = (ex.db_id, ex.query)
        if key not in self.cache:
            self.cache[key] = safe_execute(self.executor, ex.query, ex.db_id)
        return self.cache[key]


def evaluate(examples: list[Example], preds: Iterable[Prediction], executor: Executor,
             schemas: dict[str, Schema] | None = None, gold_cache: GoldCache | None = None) -> list[EvalRecord]:
    schemas = schemas or {}
    by_id = {p.id: p for p in preds}
    gc = gold_cache or GoldCache(executor)
    from nl2xq.progress import Progress
    prog = Progress(len(examples), "execute gold + predicted queries", unit="examples")
    out = []
    for ex in examples:
        prog.update(1)
        kinds = structural_kinds(ex, schemas.get(ex.db_id))
        bucket = primary_bucket(kinds)
        g = gc.get(ex)
        p = by_id.get(ex.id)
        if p is None or not p.query:
            out.append(EvalRecord(ex.id, bucket, sorted(kinds), False, False, False, g.ok,
                                  "no prediction" if p is None else p.extra.get("error", "empty query")))
            continue
        r = safe_execute(executor, p.query, ex.db_id)
        if not g.ok:
            out.append(EvalRecord(ex.id, bucket, sorted(kinds), False, False, r.ok, False, "gold failed: " + (g.error or "")))
            continue
        if not r.ok:
            out.append(EvalRecord(ex.id, bucket, sorted(kinds), False, False, False, True, (r.error or "")[:300]))
            continue
        ordered = gold_is_ordered(ex.language, ex.query)
        lenient = results_match(g.rows, r.rows, ordered, True)
        strict = lenient and results_match(g.rows, r.rows, ordered, False)
        out.append(EvalRecord(ex.id, bucket, sorted(kinds), lenient, strict, True, True))
    for rec, ex in zip(out, examples):
        rec.category = str(ex.meta.get("category") or "")
    return out


def summarize(records: list[EvalRecord]) -> dict[str, Any]:
    def acc(rs: list[EvalRecord], key: str = "correct") -> float:
        return sum(getattr(r, key) for r in rs) / max(len(rs), 1)

    by_b: dict[str, list[EvalRecord]] = defaultdict(list)
    by_k: dict[str, list[EvalRecord]] = defaultdict(list)
    by_c: dict[str, list[EvalRecord]] = defaultdict(list)
    for r in records:
        by_b[r.bucket].append(r)
        if r.category:
            by_c[r.category].append(r)
        for k in r.kinds:
            by_k[k].append(r)
    valid = [r for r in records if r.gold_exec_ok]
    return {
        "n": len(records), "n_gold_ok": len(valid),
        "ex_acc": acc(valid), "ex_acc_strict": acc(valid, "correct_strict"),
        "exec_rate": acc(valid, "pred_exec_ok"),
        "by_bucket": {b: {"n": len(rs), "ex_acc": acc([r for r in rs if r.gold_exec_ok])}
                      for b, rs in sorted(by_b.items())},
        "by_kind": {k: {"n": len(rs), "ex_acc": acc([r for r in rs if r.gold_exec_ok])}
                    for k, rs in sorted(by_k.items())},
        "by_category": {c: {"n": len(rs), "ex_acc": acc([r for r in rs if r.gold_exec_ok])}
                        for c, rs in sorted(by_c.items())},
    }


def records_to_dicts(records: list[EvalRecord]) -> list[dict[str, Any]]:
    return [asdict(r) for r in records]
