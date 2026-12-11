"""Top a cleaned test set back up to a fixed number of examples per category
with rows taken from the training pool.

Cleaning (``audit-cypher``) removes rows unevenly across the dataset's seven
categories. :func:`refill` moves rows from the (also cleaned) training pool into
the test set until each category has ``target`` rows again, and returns the
training pool *without* the moved rows, so nothing is in both.

Training rows usually carry no category. They are labelled either from a
``category`` field already in ``meta`` or by an LLM (:func:`llm_categorize`)
prompted with the category names (optional definitions) and labelled test rows
as examples. :func:`calibrate` measures that labeller's agreement with the
existing test labels on held-out rows before it is trusted.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from typing import Any

from nl2xq.data.examples import Example
from nl2xq.data.split import skeleton_of
from nl2xq.llm.client import LLMClient

_DROP_FLAGS = {"parse_error", "write_clause", "unknown_label", "unknown_rel_type", "wrong_direction",
               "unknown_property", "exec_error", "conflicting_duplicate",
               "schema_fewshot", "functional_partial_schema"}


def _nq(s: str) -> str:
    return " ".join(re.findall(r"\w+", s.lower()))


def _nquery(s: str) -> str:
    return " ".join(s.split())


# ------------------------------------------------------------- LLM labelling
def _prompt(ex: Example, categories: list[str], shots: list[Example],
            definitions: dict[str, str] | None) -> list[dict[str, str]]:
    cats = "\n".join(f"- {c}" + (f": {definitions[c]}" if definitions and c in definitions else "")
                     for c in categories)
    sys = ("You assign a text-to-query example to exactly one category.\nCategories:\n" + cats +
           "\nAnswer with the category name only.")
    msgs = [{"role": "system", "content": sys}]
    for s in shots:
        msgs.append({"role": "user", "content": f"Question: {s.question}\nQuery: {s.query}"})
        msgs.append({"role": "assistant", "content": s.meta["category"]})
    msgs.append({"role": "user", "content": f"Question: {ex.question}\nQuery: {ex.query}"})
    return msgs


def _parse_label(text: str, categories: list[str]) -> str | None:
    t = text.strip().lower()
    for c in sorted(categories, key=len, reverse=True):
        if t.startswith(c.lower()):
            return c
    hits = [c for c in categories if re.search(rf"\b{re.escape(c.lower())}\b", t)]
    return hits[0] if len(hits) == 1 else None


def _shots(labeled: list[Example], per_category: int, rng: random.Random) -> list[Example]:
    by = defaultdict(list)
    for e in labeled:
        by[e.meta["category"]].append(e)
    out = []
    for c in sorted(by):
        out += rng.sample(by[c], min(per_category, len(by[c])))
    rng.shuffle(out)
    return out


def llm_categorize(examples: list[Example], labeled: list[Example], client: LLMClient,
                   shots_per_category: int = 3, definitions: dict[str, str] | None = None,
                   seed: int = 0, batch: int = 64) -> dict[str, str | None]:
    """Label ``examples`` (id -> category, ``None`` if the answer is unusable)."""
    categories = sorted({e.meta["category"] for e in labeled})
    shots = _shots(labeled, shots_per_category, random.Random(seed))
    out: dict[str, str | None] = {}
    for i in range(0, len(examples), batch):
        chunk = examples[i:i + batch]
        gens = client.generate([_prompt(e, categories, shots, definitions) for e in chunk], max_new_tokens=12)
        for e, g in zip(chunk, gens):
            out[e.id] = _parse_label(g[0].text, categories)
    return out


def calibrate(labeled: list[Example], client: LLMClient, n_holdout: int = 140, seed: int = 0,
              **kw: Any) -> dict[str, Any]:
    """Agreement of :func:`llm_categorize` with existing labels on a stratified
    held-out part of ``labeled`` (shots come from the rest)."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for e in labeled:
        by[e.meta["category"]].append(e)
    per = max(1, n_holdout // max(len(by), 1))
    hold = [e for c in sorted(by) for e in rng.sample(by[c], min(per, len(by[c]) - 1))]
    hold_ids = {e.id for e in hold}
    pred = llm_categorize(hold, [e for e in labeled if e.id not in hold_ids], client, seed=seed, **kw)
    conf: dict[str, Counter] = defaultdict(Counter)
    for e in hold:
        conf[e.meta["category"]][pred[e.id] or "<none>"] += 1
    agree = sum(pred[e.id] == e.meta["category"] for e in hold)
    return {"n": len(hold), "agreement": agree / max(len(hold), 1),
            "per_category": {c: conf[c][c] / sum(conf[c].values()) for c in sorted(conf)},
            "confusion": {c: dict(v) for c, v in sorted(conf.items())}}


# ------------------------------------------------------------------- refill
def eligible(test: list[Example], pool: list[Example], require_db: bool = True
             ) -> tuple[list[Example], Counter]:
    """Pool rows that may enter the test set (category not checked)."""
    used_q = {_nq(e.question) for e in test}
    used_query = {_nquery(e.query) for e in test}
    why: Counter[str] = Counter()
    out = []
    for e in pool:
        if set(e.meta.get("audit_flags") or []) & _DROP_FLAGS or e.meta.get("schema_issues"):
            why["flagged"] += 1
        elif require_db and (not e.db_id or e.db_id.startswith("schema-")):
            why["no_database"] += 1
        elif _nq(e.question) in used_q or _nquery(e.query) in used_query:
            why["duplicate_of_test"] += 1
        else:
            out.append(e)
    return out, why


def refill(test: list[Example], pool: list[Example], target: int = 100, seed: int = 0,
           require_db: bool = True, categories: list[str] | None = None
           ) -> tuple[list[Example], list[Example], dict[str, Any]]:
    """Return (new_test, remaining_pool, report).

    Candidates: pool rows with a category in ``meta``, no hard audit flag or
    schema issue, not duplicating a test question/query and, with
    ``require_db``, a real database alias (needed for execution). Within a
    category rows are picked greedily for variety: query skeletons not yet in
    the test set first, then databases with fewest rows so far.
    """
    rng = random.Random(seed)
    categories = categories or sorted({e.meta.get("category") for e in test if e.meta.get("category")})
    have = Counter(e.meta.get("category") for e in test)
    used_q = {_nq(e.question) for e in test}
    used_query = {_nquery(e.query) for e in test}
    sk_count = Counter(skeleton_of(e) for e in test)
    db_count = Counter(e.db_id for e in test)

    skipped: Counter[str] = Counter()
    cands: dict[str, list[Example]] = defaultdict(list)
    ok, why = eligible(test, pool, require_db)
    skipped.update(why)
    for e in ok:
        c = e.meta.get("category")
        if c in categories:
            cands[c].append(e)
        else:
            skipped["no_category"] += 1
    sk = {e.id: skeleton_of(e) for es in cands.values() for e in es}

    chosen: list[Example] = []
    report: dict[str, Any] = {"target": target, "categories": {}, "skipped": dict(skipped)}
    for c in categories:
        need = max(0, target - have[c])
        pool_c = cands[c][:]
        rng.shuffle(pool_c)
        picked: list[Example] = []
        while len(picked) < need and pool_c:
            best = min(range(len(pool_c)),
                       key=lambda i: (sk_count[sk[pool_c[i].id]], db_count[pool_c[i].db_id]))
            e = pool_c.pop(best)
            if _nq(e.question) in used_q or _nquery(e.query) in used_query:
                continue   # duplicates inside the pool
            picked.append(e)
            used_q.add(_nq(e.question))
            used_query.add(_nquery(e.query))
            sk_count[sk[e.id]] += 1
            db_count[e.db_id] += 1
        for e in picked:
            e.meta["refilled_from"] = e.id
        chosen += picked
        report["categories"][c] = {"before": have[c], "needed": need, "candidates": len(cands[c]),
                                   "added": len(picked), "after": have[c] + len(picked),
                                   "short": need - len(picked)}
    moved = {e.id for e in chosen}
    remaining = [e for e in pool if e.id not in moved]
    report["moved"] = len(moved)
    report["test_size"] = len(test) + len(chosen)
    report["pool_size_after"] = len(remaining)
    return test + chosen, remaining, report
