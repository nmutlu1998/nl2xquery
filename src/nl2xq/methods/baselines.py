"""Baselines.

* ``ZeroShot``               direct NL->query, no examples
* ``QuestionSimFewShot``     BM25-retrieved (question, query) shots from the pool
* ``DirectLoRA``             ZeroShot prompt with a client carrying a LoRA adapter
                             trained on k target examples or on the full train set
* ``SeqFT``                  same, with an adapter trained NL->SQL (Spider) first and
                             then on k target examples (see ``training.lora.init_adapter``)
* ``SQLPivot``               NL->SQL over a relational view of the target schema, then
                             deterministic SQL->plan->target rendering
Self-consistency lives in :mod:`nl2xq.methods.self_consistency`.
"""
from __future__ import annotations

from nl2xq.data.examples import Example
from nl2xq.data.schema import Schema
from nl2xq.llm.client import LLMClient, Message
from nl2xq.llm.prompts import direct_prompt, extract_query, sql_pivot_prompt
from nl2xq.langs.base import QueryError, get_adapter
from nl2xq.langs.sql_ir import sql_to_ir
from nl2xq.methods.base import Method, Prediction, PromptMethod
from nl2xq.retrieval.bm25 import BM25


class ZeroShot(PromptMethod):
    name = "zero_shot"

    def build_prompt(self, ex: Example, schema: Schema | None) -> list[Message]:
        return direct_prompt(ex.question, schema, self.language)


class DirectLoRA(ZeroShot):
    name = "direct_lora"


class SeqFT(ZeroShot):
    name = "seq_ft"


class QuestionSimFewShot(PromptMethod):
    name = "fewshot_qsim"

    def __init__(self, language: str, client: LLMClient, pool: list[Example], n_shots: int = 5,
                 same_db_first: bool = False, **kw):
        super().__init__(language, client, **kw)
        self.pool = pool
        self.n_shots = n_shots
        self.same_db_first = same_db_first
        self.bm25 = BM25([e.question for e in pool])

    def shots(self, ex: Example) -> list[Example]:
        excl = {i for i, p in enumerate(self.pool) if p.id == ex.id}
        idx = self.bm25.top_k(ex.question, self.n_shots * 4 if self.same_db_first else self.n_shots, excl)
        cands = [self.pool[i] for i in idx]
        if self.same_db_first:
            cands = sorted(cands, key=lambda p: p.db_id != ex.db_id)
        # most similar last (closest to the question)
        return list(reversed(cands[: self.n_shots]))

    def build_prompt(self, ex: Example, schema: Schema | None) -> list[Message]:
        return direct_prompt(ex.question, schema, self.language, [(s.question, s.query) for s in self.shots(ex)])


class SQLPivot(Method):
    """NL -> SQL with an SQL-capable model, then SQL -> plan -> target query with the
    deterministic renderer. ``sql_pool`` (Spider) provides BM25 few-shot examples
    as (question, tables text, sql) triples."""

    name = "sql_pivot"

    def __init__(self, language: str, client: LLMClient, sql_pool: list[tuple[str, str, str]] | None = None,
                 n_shots: int = 3, max_new_tokens: int = 384):
        super().__init__(language)
        self.client = client
        self.sql_pool = sql_pool or []
        self.n_shots = n_shots
        self.bm25 = BM25([q for q, _, _ in self.sql_pool]) if self.sql_pool else None
        self.max_new_tokens = max_new_tokens

    def build_prompt(self, ex: Example, schema: Schema) -> list[Message]:
        shots = []
        if self.bm25 is not None and self.n_shots:
            shots = [self.sql_pool[i] for i in reversed(self.bm25.top_k(ex.question, self.n_shots))]
        return sql_pivot_prompt(ex.question, schema, shots)

    def convert(self, sql: str, schema: Schema) -> tuple[str, str]:
        plan = sql_to_ir(sql, schema)
        return get_adapter(self.language).render(plan, schema), plan.to_text()

    def predict(self, examples, schemas):
        prompts = [self.build_prompt(e, schemas.get(e.db_id) or Schema(e.db_id)) for e in examples]
        gens = self.client.generate(prompts, max_new_tokens=self.max_new_tokens)
        out = []
        for e, gs in zip(examples, gens):
            sql = extract_query(gs[0].text, "sql")
            extra = {"sql": sql, "gen_tokens": gs[0].n_tokens}
            try:
                q, plan = self.convert(sql, schemas.get(e.db_id) or Schema(e.db_id))
                extra["plan"] = plan
            except QueryError as err:
                q, extra["error"] = "", f"{type(err).__name__}: {err}"
            out.append(Prediction(e.id, q, extra))
        return out

    def usage(self):
        return self.client.usage
