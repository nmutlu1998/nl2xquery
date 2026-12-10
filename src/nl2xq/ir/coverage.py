"""Plan-grammar coverage of a target dataset.

Three nested levels are reported per language (and per structural bucket):
  * expressible -- the gold query can be mapped to a plan (``to_ir`` succeeds)
  * round-trip  -- rendering that plan and extracting again gives the same plan
  * faithful    -- executing the rendered plan returns the gold result
                   (requires an executor; measures how much the plan alone
                   determines the answer, i.e. the upper bound of a perfect
                   planner + deterministic customizer)
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from nl2xq.data.examples import Example
from nl2xq.data.schema import BUCKET_ORDER, FLAT, Schema
from nl2xq.eval.execution import gold_is_ordered, results_match, safe_execute
from nl2xq.ir.plan import plans_equal
from nl2xq.langs.base import Executor, QueryError, UnsupportedQuery, get_adapter


@dataclass
class CoverageRecord:
    id: str
    bucket: str
    expressible: bool
    reason: str = ""
    plan: str = ""
    roundtrip: bool = False
    rendered: str = ""
    faithful: bool | None = None
    category: str = ""


def primary_bucket(kinds: set[str]) -> str:
    for b in BUCKET_ORDER:
        if b in kinds:
            return b
    return FLAT


def _reason(e: Exception) -> str:
    msg = str(e)
    return msg.split(":", 1)[1].strip() if ":" in msg else msg


def coverage_record(ex: Example, schema: Schema | None, executor: Executor | None = None) -> CoverageRecord:
    ad = get_adapter(ex.language)
    try:
        bucket = primary_bucket(ad.structural_kinds(ex.query, schema))
    except QueryError:
        bucket = "unparsable"
    rec = CoverageRecord(ex.id, bucket, False, category=str(ex.meta.get("category") or ""))
    try:
        plan = ad.to_ir(ex.query, schema)
    except UnsupportedQuery as e:
        rec.reason = _reason(e)
        return rec
    except QueryError as e:
        rec.reason = "parse error: " + str(e)[:80]
        return rec
    rec.expressible, rec.plan = True, plan.to_text()
    try:
        rendered = ad.render(plan, schema) if schema is not None else ad.render(plan, Schema(ex.db_id))
        rec.rendered = rendered
        rec.roundtrip = plans_equal(plan, ad.to_ir(rendered, schema), implicit_count=ex.language == "es")
    except QueryError as e:
        rec.reason = "render: " + _reason(e)
        return rec
    if executor is not None:
        g = safe_execute(executor, ex.query, ex.db_id)
        p = safe_execute(executor, rendered, ex.db_id)
        rec.faithful = bool(g.ok and p.ok and results_match(
            g.rows, p.rows, gold_is_ordered(ex.language, ex.query)))
    return rec


def coverage_report(examples: list[Example], schemas: dict[str, Schema] | None = None,
                    executor: Executor | None = None) -> dict[str, Any]:
    schemas = schemas or {}
    recs = [coverage_record(ex, schemas.get(ex.db_id), executor) for ex in examples]
    return summarize(recs)


def summarize(recs: list[CoverageRecord]) -> dict[str, Any]:
    def stats(rs: list[CoverageRecord]) -> dict[str, Any]:
        n = len(rs)
        out = {"n": n,
               "expressible": sum(r.expressible for r in rs) / max(n, 1),
               "roundtrip": sum(r.roundtrip for r in rs) / max(n, 1)}
        fr = [r for r in rs if r.faithful is not None]
        if fr:
            out["faithful"] = sum(bool(r.faithful) for r in fr) / n
        return out

    by_bucket: dict[str, list[CoverageRecord]] = defaultdict(list)
    for r in recs:
        by_bucket[r.bucket].append(r)
    by_cat: dict[str, list[CoverageRecord]] = defaultdict(list)
    for r in recs:
        if r.category:
            by_cat[r.category].append(r)
    reasons = Counter(r.reason for r in recs if r.reason)
    return {"overall": stats(recs),
            "by_bucket": {b: stats(rs) for b, rs in sorted(by_bucket.items())},
            "by_category": {c: stats(rs) for c, rs in sorted(by_cat.items())},
            "unsupported_reasons": dict(reasons.most_common(30)),
            "records": [asdict(r) for r in recs]}
