"""Common method interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

from nl2xq.data.examples import Example
from nl2xq.data.schema import Schema
from nl2xq.llm.client import LLMClient, Message, Usage
from nl2xq.llm.prompts import extract_query


@dataclass
class Prediction:
    id: str
    query: str
    extra: dict[str, Any] = field(default_factory=dict)   # plan, candidates, errors, tokens ...

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Method(ABC):
    name = "method"

    def __init__(self, language: str):
        self.language = language

    @abstractmethod
    def predict(self, examples: list[Example], schemas: dict[str, Schema]) -> list[Prediction]:
        ...

    def usage(self) -> Usage:
        return Usage()


class PromptMethod(Method):
    """Single LLM call per example: ``build_prompt`` -> generate -> ``extract_query``.
    Subclasses only define the prompt. Sampling (n>1) is used by self-consistency."""

    def __init__(self, language: str, client: LLMClient, max_new_tokens: int = 512):
        super().__init__(language)
        self.client = client
        self.max_new_tokens = max_new_tokens

    @abstractmethod
    def build_prompt(self, ex: Example, schema: Schema | None) -> list[Message]:
        ...

    def postprocess(self, text: str, ex: Example) -> str:
        return extract_query(text, self.language)

    def sample(self, examples: list[Example], schemas: dict[str, Schema], n: int = 1,
               temperature: float = 0.0, seed: int | None = None) -> list[list[tuple[str, int]]]:
        prompts = [self.build_prompt(e, schemas.get(e.db_id)) for e in examples]
        gens = self.client.generate(prompts, n=n, temperature=temperature,
                                    max_new_tokens=self.max_new_tokens, seed=seed)
        return [[(self.postprocess(g.text, e), g.n_tokens) for g in gs] for e, gs in zip(examples, gens)]

    def predict(self, examples, schemas):
        out = []
        for e, cands in zip(examples, self.sample(examples, schemas)):
            q, ntok = cands[0]
            out.append(Prediction(e.id, q, {"gen_tokens": ntok}))
        return out

    def usage(self) -> Usage:
        return self.client.usage
