"""Plan vs. grounding error analysis for the two-stage method.

For every example, the predicted plan is compared with the gold plan (extracted
from the gold target query) and the predicted query is mapped back to a plan:

  correct / lucky_plan_wrong         execution-correct (plan right / plan wrong)

Plans are compared as leniently as results are (extra predicted columns allowed,
row order ignored unless the gold query sorts or limits); ``plan_exact`` counts
predicted plans that are also identical to the gold plan.
  plan_unparseable                   planner produced no valid plan
  plan_error[<components>]           predicted plan != gold plan (where, group_by, ...)
  grounding_syntax                   plan right, query does not parse
  grounding_exec                     plan right, query fails at run time
  grounding_unfaithful               plan right, query's own plan differs (customizer changed intent)
  grounding_access                   plan right, query encodes the same plan but returns
                                     a different result -> access-structure mistake
                                     ($unwind / nested / keyword / relationship direction ...)
  grounding_unverifiable             plan right, predicted query outside the plan grammar
  gold_outside_grammar               no gold plan (the example is not expressible)
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from nl2xq.data.examples import Example
from nl2xq.data.schema import Schema
from nl2xq.eval.metrics import EvalRecord
from nl2xq.ir.grammar import try_parse_plan
from nl2xq.ir.plan import plan_diff
from nl2xq.langs.base import QueryError, UnsupportedQuery, get_adapter
from nl2xq.methods.base import Prediction
from nl2xq.methods.pipeline import attach_gold_plans


def classify(ex: Example, pred: Prediction | None, rec: EvalRecord, schema: Schema | None) -> tuple[str, list[str]]:
    implicit = ex.language == "es"
    gold_plan = try_parse_plan(ex.meta.get("gold_plan", ""))
    pplan = try_parse_plan(pred.extra.get("plan", "")) if pred is not None else None
    if rec.correct:
        if gold_plan is not None and pplan is not None:
            d = plan_diff(gold_plan, pplan, implicit, lenient=True)
            if not all(d.values()):
                return "lucky_plan_wrong", [k for k, v in d.items() if not v]
        return "correct", []
    if gold_plan is None:
        return "gold_outside_grammar", []
    if pred is None or pplan is None:
        return "plan_unparseable", []
    d = plan_diff(gold_plan, pplan, implicit, lenient=True)
    wrong = [k for k, v in d.items() if not v]
    if wrong:
        return "plan_error", wrong
    ad = get_adapter(ex.language)
    try:
        ad.parse(pred.query)
    except QueryError:
        return "grounding_syntax", []
    if not rec.pred_exec_ok:
        return "grounding_exec", []
    try:
        qplan = ad.to_ir(pred.query, schema)
    except UnsupportedQuery:
        return "grounding_unverifiable", []
    except QueryError:
        return "grounding_syntax", []
    d2 = plan_diff(pplan, qplan, implicit, lenient=True)
    wrong2 = [k for k, v in d2.items() if not v]
    if wrong2:
        return "grounding_unfaithful", wrong2
    return "grounding_access", []


def _plan_exact(ex: Example, pred: Prediction | None) -> int:
    g = try_parse_plan(ex.meta.get("gold_plan", ""))
    p = try_parse_plan(pred.extra.get("plan", "")) if pred is not None else None
    if g is None or p is None:
        return 0
    return int(all(plan_diff(g, p, ex.language == "es").values()))


def analyse(examples: list[Example], preds: list[Prediction], records: list[EvalRecord],
            schemas: dict[str, Schema]) -> dict[str, Any]:
    attach_gold_plans(examples, schemas)
    by_pred = {p.id: p for p in preds}
    by_rec = {r.id: r for r in records}
    cats: Counter[str] = Counter()
    comps: Counter[str] = Counter()
    exact = 0
    by_bucket: dict[str, Counter[str]] = defaultdict(Counter)
    rows = []
    for ex in examples:
        rec = by_rec[ex.id]
        cat, detail = classify(ex, by_pred.get(ex.id), rec, schemas.get(ex.db_id))
        exact += _plan_exact(ex, by_pred.get(ex.id))
        cats[cat] += 1
        by_bucket[rec.bucket][cat] += 1
        if cat in ("plan_error", "lucky_plan_wrong"):
            comps.update(detail)
        rows.append({"id": ex.id, "bucket": rec.bucket, "category": cat, "detail": detail})
    n = len(examples)
    wrong = n - cats["correct"] - cats["lucky_plan_wrong"]
    plan_side = cats["plan_error"] + cats["plan_unparseable"]
    ground_side = sum(v for k, v in cats.items() if k.startswith("grounding_"))
    return {
        "n": n,
        "categories": dict(cats.most_common()),
        "share_of_errors": {"plan": plan_side / max(wrong, 1), "grounding": ground_side / max(wrong, 1),
                            "outside_grammar": cats["gold_outside_grammar"] / max(wrong, 1)},
        "plan_error_components": dict(comps.most_common()),
        "plan_exact": exact,
        "by_bucket": {b: dict(c.most_common()) for b, c in sorted(by_bucket.items())},
        "rows": rows,
    }
