"""Execution-based self-consistency at a matched compute budget.

N candidates are sampled from a base prompt method, executed, and the answer
whose *result* is most frequent wins (candidates that fail to execute do not
vote).  ``budget_samples`` picks N so that the generated-token budget equals
that of the two-stage method on the same examples.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from nl2xq.data.examples import Example
from nl2xq.eval.execution import safe_execute, to_table
from nl2xq.langs.base import Executor
from nl2xq.methods.base import Method, Prediction, PromptMethod


def result_signature(rows: list[Any]) -> str:
    """Column-name-agnostic, order-agnostic signature of a result table."""
    _, table = to_table(rows)
    return repr(sorted(repr(sorted(map(repr, r))) for r in table))


def budget_samples(target_tokens_per_example: float, tokens_per_sample: float, max_n: int = 32) -> int:
    return max(1, min(max_n, math.floor(target_tokens_per_example / max(tokens_per_sample, 1.0) + 0.5)))


def vote(candidates: list[str], executor: Executor, db_id: str) -> tuple[str, dict[str, Any]]:
    groups: dict[str, list[int]] = defaultdict(list)
    errors = 0
    for i, q in enumerate(candidates):
        r = safe_execute(executor, q, db_id)
        if not r.ok:
            errors += 1
            continue
        groups[result_signature(r.rows)].append(i)
    if not groups:
        # nothing executes: fall back to the most frequent string
        best = Counter(candidates).most_common(1)[0][0] if candidates else ""
        return best, {"n_groups": 0, "n_exec_errors": errors}
    best_sig = max(groups, key=lambda s: (len(groups[s]), -groups[s][0]))
    return candidates[groups[best_sig][0]], {"n_groups": len(groups), "n_exec_errors": errors,
                                             "votes": len(groups[best_sig])}


class SelfConsistency(Method):
    name = "self_consistency"

    def __init__(self, base: PromptMethod, executor: Executor, n_samples: int = 8,
                 temperature: float = 0.7, include_greedy: bool = True, seed: int | None = None):
        super().__init__(base.language)
        self.base, self.executor = base, executor
        self.n_samples, self.temperature = n_samples, temperature
        self.include_greedy, self.seed = include_greedy, seed

    def predict(self, examples: list[Example], schemas) -> list[Prediction]:
        n_sampled = self.n_samples - (1 if self.include_greedy else 0)
        samples = self.base.sample(examples, schemas, n=n_sampled, temperature=self.temperature,
                                   seed=self.seed) if n_sampled > 0 else [[] for _ in examples]
        greedy = self.base.sample(examples, schemas) if self.include_greedy else [[] for _ in examples]
        out = []
        for e, s, g in zip(examples, samples, greedy):
            cands = [q for q, _ in g + s]
            q, info = vote(cands, self.executor, e.db_id)
            info["gen_tokens"] = sum(t for _, t in g + s)
            info["n_candidates"] = len(cands)
            out.append(Prediction(e.id, q, info))
        return out

    def usage(self):
        return self.base.usage()
