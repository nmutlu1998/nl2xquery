"""Two-stage method: SQL-expert planner -> language customizer."""
from __future__ import annotations

from nl2xq.data.examples import Example
from nl2xq.data.schema import Schema
from nl2xq.ir.grammar import try_parse_plan
from nl2xq.langs.base import Executor, QueryError, get_adapter
from nl2xq.llm.client import Usage
from nl2xq.methods.base import Method, Prediction, PromptMethod
from nl2xq.methods.customizer import Customizer
from nl2xq.methods.planner import Planner
from nl2xq.methods.self_consistency import vote


def attach_gold_plans(examples: list[Example], schemas: dict[str, Schema]) -> dict[str, float]:
    """``meta['gold_plan']`` from the gold target query (customizer training data /
    oracle-plan ablation / plan-error analysis)."""
    ok = 0
    for e in examples:
        if e.meta.get("gold_plan"):
            ok += 1
            continue
        try:
            e.meta["gold_plan"] = get_adapter(e.language).to_ir(e.query, schemas.get(e.db_id)).to_text()
            ok += 1
        except Exception:   # QueryError, or a converter bug: no plan, but keep going
            pass
    return {"n": len(examples), "with_plan": ok / max(len(examples), 1)}


class TwoStage(Method):
    """``oracle_plans``: use gold plans (isolates the customizer).
    ``fallback``: method used when no valid plan is produced (default: customize
    the raw, unparsed plan text). ``n_custom`` > 1 with an executor gives
    customizer-level execution voting."""

    name = "two_stage"

    def __init__(self, language: str, planner: Planner | None, customizer: Customizer,
                 oracle_plans: bool = False, fallback: PromptMethod | None = None,
                 n_custom: int = 1, temperature: float = 0.7, executor: Executor | None = None,
                 cached_plans: dict[str, dict] | None = None):
        super().__init__(language)
        self.cached_plans = cached_plans or {}
        if planner is None and not oracle_plans:
            raise ValueError("planner required unless oracle_plans=True")
        self.planner, self.customizer = planner, customizer
        self.oracle_plans, self.fallback = oracle_plans, fallback
        self.n_custom, self.temperature, self.executor = n_custom, temperature, executor

    def predict(self, examples: list[Example], schemas: dict[str, Schema]) -> list[Prediction]:
        if self.oracle_plans:
            attach_gold_plans(examples, schemas)
            plans = [(e.meta.get("gold_plan", ""), try_parse_plan(e.meta.get("gold_plan", ""))) for e in examples]
            plan_info = [{"plan": pt, "plan_ok": p is not None, "plan_tokens": 0} for pt, p in plans]
        else:
            plans = [("", None)] * len(examples)
            plan_info: list[dict] = [{}] * len(examples)
            todo = []
            for i, e in enumerate(examples):
                c = self.cached_plans.get(e.id)
                if c is None:
                    todo.append(i)
                    continue
                plans[i] = (c["plan"], try_parse_plan(c["plan"]))
                plan_info[i] = {"plan": c["plan"], "plan_ok": plans[i][1] is not None, "cot": c.get("cot", ""),
                                "plan_tokens": c.get("plan_tokens", 0), "plan_reused": True}
            if todo:
                if self.planner is None:
                    raise ValueError("no planner and no saved plan for some questions")
                outs = self.planner.plan([examples[i] for i in todo], schemas)
                for i, o in zip(todo, outs):
                    plans[i] = (o.text, o.plan)
                    plan_info[i] = {"plan": o.text, "plan_ok": o.plan is not None, "cot": o.cot,
                                    "plan_tokens": o.gen_tokens}
        preds: list[Prediction | None] = [None] * len(examples)
        # fallback for examples without a valid plan
        if self.fallback is not None:
            bad = [i for i, (_, p) in enumerate(plans) if p is None]
            if bad:
                fb = self.fallback.predict([examples[i] for i in bad], schemas)
                for i, pr in zip(bad, fb):
                    pr.extra.update(plan_info[i], fallback=True)
                    preds[i] = pr
        idx = [i for i in range(len(examples)) if preds[i] is None]
        if idx:
            n = self.n_custom if self.executor is not None else 1
            cands = self.customizer.customize([examples[i] for i in idx], [plans[i] for i in idx], schemas,
                                              n=n, temperature=self.temperature if n > 1 else 0.0)
            for i, cs in zip(idx, cands):
                info = dict(plan_info[i])
                info["custom_tokens"] = sum(t for _, t in cs)
                if len(cs) > 1:
                    q, v = vote([q for q, _ in cs], self.executor, examples[i].db_id)  # type: ignore[arg-type]
                    info.update(v)
                else:
                    q = cs[0][0]
                info["gen_tokens"] = info.get("plan_tokens", 0) + info["custom_tokens"]
                preds[i] = Prediction(examples[i].id, q, info)
        return [p for p in preds if p is not None]

    def usage(self) -> Usage:
        u = Usage()
        if self.planner is not None:
            u.add(self.planner.client.usage)
        c = getattr(self.customizer, "client", None)
        if c is not None and c is not getattr(self.planner, "client", None):
            u.add(c.usage)
        return u

