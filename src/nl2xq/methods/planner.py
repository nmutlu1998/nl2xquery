"""SQL-expert planner: question (+ target schema, *without* access-structure
types) -> intent plan.

The planner is a model fine-tuned on Spider/WikiSQL plans (optionally with
DeepSeek CoT) -- it never sees target-language queries.  Optional plan-level
self-consistency votes over canonicalised plans (no execution needed).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from nl2xq.data.examples import Example
from nl2xq.data.schema import Schema
from nl2xq.ir.grammar import PlanSyntaxError, parse_plan
from nl2xq.ir.plan import Plan, canonical
from nl2xq.llm.client import LLMClient
from nl2xq.llm.prompts import extract_plan_text, planner_prompt, strip_think


@dataclass
class PlanOutput:
    text: str                  # plan text (as generated, normalised by re-printing if parseable)
    plan: Plan | None
    cot: str = ""
    gen_tokens: int = 0
    n_parsed: int = 0          # parseable samples (when voting)


def _validate(plan: Plan, schema: Schema | None) -> bool:
    """Entities must exist in the target schema (fields are not checked: the
    planner may legitimately use logical names the customizer grounds)."""
    if schema is None or not schema.entities:
        return True
    return all(schema.entity(e) is not None for e in plan.entities)


class Planner:
    def __init__(self, client: LLMClient, cot: bool = True, n_samples: int = 1, temperature: float = 0.6,
                 max_new_tokens: int = 768, retries: int = 2, shots: list[tuple[str, str]] | None = None):
        self.client, self.cot = client, cot
        self.n_samples, self.temperature = n_samples, temperature
        self.max_new_tokens, self.retries = max_new_tokens, retries
        self.shots = shots or []

    def _parse(self, text: str) -> tuple[Plan | None, str, str]:
        pt = extract_plan_text(text)
        _, cot = strip_think(text)
        try:
            return parse_plan(pt), pt, cot
        except PlanSyntaxError:
            return None, pt, cot

    def plan(self, examples: list[Example], schemas: dict[str, Schema]) -> list[PlanOutput]:
        prompts = [planner_prompt(e.question, schemas.get(e.db_id), self.cot, self.shots) for e in examples]
        if self.n_samples > 1:
            gens = self.client.generate(prompts, n=self.n_samples, temperature=self.temperature,
                                        max_new_tokens=self.max_new_tokens)
        else:
            gens = self.client.generate(prompts, max_new_tokens=self.max_new_tokens)
        outs: list[PlanOutput] = []
        for e, gs in zip(examples, gens):
            parsed = [(self._parse(g.text), g.n_tokens) for g in gs]
            tokens = sum(t for _, t in parsed)
            good = [(p, pt, cot) for (p, pt, cot), _ in parsed
                    if p is not None and _validate(p, schemas.get(e.db_id))]
            if good:
                votes = Counter(repr(canonical(p)) for p, _, _ in good)
                best = max(good, key=lambda x: votes[repr(canonical(x[0]))])
                outs.append(PlanOutput(best[0].to_text(), best[0], best[2], tokens, len(good)))
            else:
                (p, pt, cot), _ = parsed[0]
                outs.append(PlanOutput(pt, None, cot, tokens, 0))
        # retries for unparseable plans (sampling)
        for r in range(self.retries):
            bad = [i for i, o in enumerate(outs) if o.plan is None]
            if not bad:
                break
            gens = self.client.generate([prompts[i] for i in bad], n=1, temperature=self.temperature,
                                        max_new_tokens=self.max_new_tokens, seed=r + 1)
            for i, gs in zip(bad, gens):
                p, pt, cot = self._parse(gs[0].text)
                outs[i].gen_tokens += gs[0].n_tokens
                if p is not None and _validate(p, schemas.get(examples[i].db_id)):
                    outs[i] = PlanOutput(p.to_text(), p, cot, outs[i].gen_tokens, 1)
        return outs
