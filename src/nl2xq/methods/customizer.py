"""Per-language customizers: plan (+question, typed schema) -> target query.

* ``LoRACustomizer``          model fine-tuned on k diverse (question, plan, query)
                              triples of the target language
* ``TemplateCustomizer``      few-shot, prompt carries templates retrieved by
                              plan intent + field types (array / nested /
                              keyword-text / relation) from the template library
* ``RuleCustomizer``          deterministic renderer (ablation: no LLM in stage 2)
LoRA and template retrieval can be combined (``LoRACustomizer(library=...)``).
"""
from __future__ import annotations

from typing import Callable

from nl2xq.data.examples import Example
from nl2xq.data.schema import Schema
from nl2xq.ir.plan import Plan
from nl2xq.langs.base import QueryError, get_adapter
from nl2xq.llm.client import LLMClient, Message
from nl2xq.llm.prompts import customizer_prompt, extract_query
from nl2xq.templates.library import TemplateLibrary


class Customizer:
    name = "customizer"
    uses_llm = True

    def __init__(self, language: str):
        self.language = language

    def build_prompt(self, ex: Example, schema: Schema | None, plan_text: str, plan: Plan | None) -> list[Message]:
        raise NotImplementedError

    def customize(self, examples: list[Example], plans: list[tuple[str, Plan | None]],
                  schemas: dict[str, Schema], n: int = 1, temperature: float = 0.0
                  ) -> list[list[tuple[str, int]]]:
        raise NotImplementedError


class _LLMCustomizer(Customizer):
    """``retrieve_by``: how the ``n_templates`` examples are chosen -- ``"plan"``
    (template library: plan intent + field types, the method's default) or
    ``"question"`` (BM25 over the questions of ``pool``, like the few-shot
    baseline). ``show_plan=False`` leaves the plan out of the prompt (examples
    become question -> query): the plan-vs-examples ablations."""

    def __init__(self, language: str, client: LLMClient, library: TemplateLibrary | None = None,
                 n_templates: int = 4, max_new_tokens: int = 512, retrieve_by: str = "plan",
                 pool: list[Example] | None = None, show_plan: bool = True):
        super().__init__(language)
        self.client, self.library = client, library
        self.n_templates, self.max_new_tokens = n_templates, max_new_tokens
        if retrieve_by not in ("plan", "question"):
            raise ValueError(f"retrieve_by must be 'plan' or 'question', not {retrieve_by!r}")
        self.retrieve_by, self.pool, self.show_plan = retrieve_by, list(pool or []), show_plan
        self._bm25 = None
        if retrieve_by == "question" and self.pool:
            from nl2xq.retrieval.bm25 import BM25
            self._bm25 = BM25([e.question for e in self.pool])

    def templates(self, ex: Example, schema: Schema | None, plan: Plan | None) -> list[tuple[str, str, str, str]]:
        if self.n_templates == 0:
            return []
        if self.retrieve_by == "question":
            if self._bm25 is None:
                return []
            excl = {i for i, e in enumerate(self.pool) if e.id == ex.id}
            idx = self._bm25.top_k(ex.question, self.n_templates, excl)
            # most similar last, closest to the question
            return [("", self.pool[i].question, self.pool[i].meta.get("gold_plan", ""), self.pool[i].query)
                    for i in reversed(idx)]
        if self.library is None:
            return []
        hits = self.library.retrieve(plan, schema, self.n_templates, exclude_ids={ex.id}, question=ex.question)
        # most relevant last, closest to the question
        return [(t.skeleton, e.question, e.plan or "", e.query) for t, e, _ in reversed(hits)]

    def build_prompt(self, ex, schema, plan_text, plan):
        return customizer_prompt(ex.question, schema, plan_text, self.language, self.templates(ex, schema, plan),
                                 show_plan=self.show_plan)

    def customize(self, examples, plans, schemas, n=1, temperature=0.0):
        prompts = [self.build_prompt(e, schemas.get(e.db_id), pt, p) for e, (pt, p) in zip(examples, plans)]
        gens = self.client.generate(prompts, n=n, temperature=temperature, max_new_tokens=self.max_new_tokens)
        return [[(extract_query(g.text, self.language), g.n_tokens) for g in gs] for gs in gens]


class LoRACustomizer(_LLMCustomizer):
    name = "lora_customizer"

    def __init__(self, language: str, client: LLMClient, library: TemplateLibrary | None = None,
                 n_templates: int = 0, **kw):
        super().__init__(language, client, library, n_templates, **kw)


class TemplateCustomizer(_LLMCustomizer):
    name = "template_customizer"


class RuleCustomizer(Customizer):
    name = "rule_customizer"
    uses_llm = False

    def customize(self, examples, plans, schemas, n=1, temperature=0.0):
        ad = get_adapter(self.language)
        out = []
        for e, (_, p) in zip(examples, plans):
            try:
                q = ad.render(p, schemas.get(e.db_id) or Schema(e.db_id)) if p is not None else ""
            except QueryError:
                q = ""
            out.append([(q, 0)] * n)
        return out


def templates_for_training(library: TemplateLibrary, schemas: dict[str, Schema], n_templates: int
                           ) -> Callable[[Example], list[tuple[str, str, str, str]]]:
    """Template retrieval for customizer SFT prompts (example itself excluded)."""
    from nl2xq.ir.grammar import try_parse_plan

    def fn(ex: Example):
        plan = try_parse_plan(ex.meta.get("gold_plan", ""))
        hits = library.retrieve(plan, schemas.get(ex.db_id), n_templates, exclude_ids={ex.id}, question=ex.question)
        return [(t.skeleton, e.question, e.plan or "", e.query) for t, e, _ in reversed(hits)]
    return fn
