"""Common example record and JSONL helpers."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


@dataclass
class Example:
    """One NL -> query pair in a given target language.

    ``language`` is one of ``sql``, ``mql``, ``cypher``, ``es``, ``sparql``.
    ``meta`` holds anything dataset specific (original ids, gold plan, flags ...).
    """

    id: str
    question: str
    query: str
    language: str
    db_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Example":
        return cls(
            id=str(d["id"]),
            question=d["question"],
            query=d["query"],
            language=d["language"],
            db_id=d.get("db_id", ""),
            meta=dict(d.get("meta", {})),
        )


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[Any]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            if hasattr(r, "to_dict"):
                r = r.to_dict()
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            n += 1
    return n


def load_examples(path: str | Path) -> list[Example]:
    return [Example.from_dict(d) for d in read_jsonl(path)]


def save_examples(path: str | Path, examples: Iterable[Example]) -> int:
    return write_jsonl(path, examples)
