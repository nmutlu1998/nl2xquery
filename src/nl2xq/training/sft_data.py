"""Build chat-format SFT records (``{"messages": [...]}``) for every trainable role.

roles
  direct      NL (+schema) -> target query          (direct LoRA baselines)
  sql         NL (+schema) -> SQL                   (stage 1 of SQL->target sequential FT)
  planner     NL (+schema) -> [<think>CoT</think>] PLAN
  customizer  NL + schema + plan [+ templates] -> target query
"""
from __future__ import annotations

from typing import Any, Callable, Iterable

from nl2xq.data.examples import Example
from nl2xq.data.schema import Schema
from nl2xq.llm.prompts import (customizer_prompt, direct_prompt, fence, planner_prompt,
                               planner_target)


def _rec(msgs: list[dict], target: str, meta: dict[str, Any]) -> dict[str, Any]:
    return {"messages": msgs + [{"role": "assistant", "content": target}], "meta": meta}


def direct_records(examples: Iterable[Example], schemas: dict[str, Schema]) -> list[dict]:
    return [_rec(direct_prompt(e.question, schemas.get(e.db_id), e.language), fence(e.query),
                 {"id": e.id, "role": "direct"}) for e in examples]


def sql_records(examples: Iterable[Example], schemas: dict[str, Schema]) -> list[dict]:
    return [_rec(direct_prompt(e.question, schemas.get(e.db_id), "sql"), fence(e.query, "sql"),
                 {"id": e.id, "role": "sql"}) for e in examples]


def planner_records(examples: Iterable[Example], schemas: dict[str, Schema], use_cot: bool = True) -> list[dict]:
    """Examples must carry ``meta['gold_plan']`` (and ``meta['cot']`` if ``use_cot``)."""
    out = []
    for e in examples:
        plan = e.meta.get("gold_plan")
        if not plan:
            continue
        cot = e.meta.get("cot") if use_cot else None
        out.append(_rec(planner_prompt(e.question, schemas.get(e.db_id), cot=use_cot),
                        planner_target(plan, cot), {"id": e.id, "role": "planner"}))
    return out


def customizer_records(examples: Iterable[Example], schemas: dict[str, Schema],
                       templates_for: Callable[[Example], list[tuple[str, str, str, str]]] | None = None
                       ) -> list[dict]:
    """``templates_for`` lets training prompts include retrieved templates
    (with the example itself excluded) so train/test prompts match."""
    out = []
    for e in examples:
        plan = e.meta.get("gold_plan")
        if not plan:
            continue
        tpl = templates_for(e) if templates_for else []
        out.append(_rec(customizer_prompt(e.question, schemas.get(e.db_id), plan, e.language, tpl),
                        fence(e.query), {"id": e.id, "role": "customizer"}))
    return out
