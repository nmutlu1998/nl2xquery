"""Skeleton clustering and the language-specific template library.

A *template* is a cluster of training queries with near-identical skeletons. It
is indexed by
  * intent features of its plans (``intent:topk``, ``agg:avg``, ``having`` ...)
  * access features: operator x field-type pairs such as ``eq@array``,
    ``group@nested``, ``contains@text``, ``rel:2hop`` -- exactly the situations
    where a language needs a special construct ($unwind, nested query,
    .keyword, multi-hop MATCH ...).
At inference time the planner's plan + the target schema give the same feature
set, and the best-matching templates (one exemplar each) are put in the
customizer prompt.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from nl2xq.data.examples import Example
from nl2xq.data.schema import ARRAY, NESTED, Schema
from nl2xq.data.split import coarse_skeleton, skeleton_of
from nl2xq.ir.grammar import try_parse_plan
from nl2xq.ir.plan import Agg, FieldRef, Plan, iter_preds, plan_features
from nl2xq.langs.base import QueryError, get_adapter


# =============================================================== features
def field_kinds(ref: FieldRef, plan: Plan, schema: Schema | None) -> set[str]:
    ent = ref.entity or plan.source
    kinds: set[str] = set()
    if schema is None:
        if "." in ref.path:
            kinds.add(NESTED)
        return kinds
    f = schema.field(ent, ref.path)
    if f is None:
        return {NESTED} if "." in ref.path else set()
    if f.array:
        kinds.add(ARRAY)
    if f.es_nested or f.is_nested_path:
        kinds.add(NESTED)
    if f.text:
        kinds.add("text")
    elif f.keyword:
        kinds.add("keyword")
    return kinds


def access_features(plan: Plan, schema: Schema | None) -> set[str]:
    out: set[str] = set()

    def add(role: str, ref: FieldRef | None) -> None:
        if ref is None:
            return
        for k in field_kinds(ref, plan, schema) or {"flat"}:
            out.add(f"{role}@{k}")

    for p in iter_preds(plan.where):
        if isinstance(p.left, FieldRef):
            add(p.op, p.left)
    for g in plan.group_by:
        add("group", g)
    for a in plan.aggregates():
        add("agg", a.field)
    for o in plan.order_by:
        add("order", o.expr if isinstance(o.expr, FieldRef) else o.expr.field)
    for e in plan.select:
        if isinstance(e, FieldRef):
            ks = field_kinds(e, plan, schema)
            out.update(f"select@{k}" for k in ks if k in (ARRAY, NESTED))
    # same-element semantics (several predicates under one array/nested prefix)
    prefixes = Counter(p.left.path.rsplit(".", 1)[0] for p in iter_preds(plan.where)
                       if isinstance(p.left, FieldRef) and "." in p.left.path
                       and ARRAY in field_kinds(p.left, plan, schema))
    if any(c > 1 for c in prefixes.values()):
        out.add("elem_match")
    if len(plan.entities) > 1:
        hops = 0
        if schema is not None and schema.relations:
            for e in plan.entities[1:]:
                path = schema.relation_path(plan.entities[0], e)
                hops = max(hops, len(path) if path else 0)
            out.add(f"rel:{min(hops, 3)}hop")
        else:
            out.add("rel:lookup")
    return out


def plan_signature(plan: Plan, schema: Schema | None) -> set[str]:
    return plan_features(plan) | access_features(plan, schema)


# =============================================================== clustering
def _tokens(sk: str) -> list[str]:
    return re.findall(r"<[^>]+>|\$?\w+|[^\s\w]", sk)


def _bigrams(toks: list[str]) -> set[tuple[str, str]]:
    return set(zip(toks, toks[1:])) or {(t, "") for t in toks}


def cluster_skeletons(skeletons: Iterable[str], threshold: float = 0.8) -> dict[str, int]:
    """Single-link clustering of (coarse) skeletons by token-bigram Jaccard.
    Blocking on the first 2 tokens keeps it near-linear on real datasets."""
    uniq = sorted(set(skeletons))
    parent = list(range(len(uniq)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    grams = [_bigrams(_tokens(s)) for s in uniq]
    blocks: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(uniq):
        blocks[tuple(_tokens(s)[:2])].append(i)
    for ids in blocks.values():
        for a_i, a in enumerate(ids):
            for b in ids[a_i + 1:]:
                ga, gb = grams[a], grams[b]
                if len(ga & gb) / max(len(ga | gb), 1) >= threshold:
                    parent[find(a)] = find(b)
    roots: dict[int, int] = {}
    return {s: roots.setdefault(find(i), len(roots)) for i, s in enumerate(uniq)}


# ================================================================ library
@dataclass
class Exemplar:
    id: str
    question: str
    query: str
    plan: str | None
    signature: list[str]


@dataclass
class Template:
    cluster: int
    skeleton: str                 # most frequent concrete skeleton in the cluster
    size: int
    features: list[str]           # union of exemplar signatures
    exemplars: list[Exemplar] = field(default_factory=list)


class TemplateLibrary:
    def __init__(self, language: str, templates: list[Template]):
        self.language = language
        self.templates = templates

    # --------------------------------------------------------------- build
    @classmethod
    def build(cls, examples: list[Example], schemas: dict[str, Schema], threshold: float = 0.8,
              max_exemplars: int = 3) -> "TemplateLibrary":
        if not examples:
            return cls("", [])
        lang = examples[0].language
        ad = get_adapter(lang)
        recs = []
        for ex in examples:
            sk = skeleton_of(ex)
            if sk.startswith("<unparsable>"):
                continue
            plan = None
            pt = ex.meta.get("gold_plan")
            if pt:
                plan = try_parse_plan(pt)
            if plan is None:
                try:
                    plan = ad.to_ir(ex.query, schemas.get(ex.db_id))
                except QueryError:
                    plan = None
            sig = sorted(plan_signature(plan, schemas.get(ex.db_id))) if plan else []
            recs.append((ex, sk, coarse_skeleton(sk), plan, sig))
        cid = cluster_skeletons((r[2] for r in recs), threshold)
        members: dict[int, list] = defaultdict(list)
        for r in recs:
            members[cid[r[2]]].append(r)
        templates = []
        for c, rs in sorted(members.items()):
            sk = Counter(r[1] for r in rs).most_common(1)[0][0]
            feats = sorted({f for r in rs for f in r[4]})
            # exemplars: greedily cover the cluster's feature variety
            chosen, covered = [], set()
            pool = sorted(rs, key=lambda r: (-len(r[4]), r[0].id))
            while pool and len(chosen) < max_exemplars:
                best = max(pool, key=lambda r: (len(set(r[4]) - covered), -len(r[0].query)))
                pool.remove(best)
                if chosen and not set(best[4]) - covered:
                    break
                chosen.append(best)
                covered |= set(best[4])
            exs = [Exemplar(r[0].id, r[0].question, r[0].query, r[3].to_text() if r[3] else None, r[4])
                   for r in chosen]
            templates.append(Template(c, sk, len(rs), feats, exs))
        return cls(lang, templates)

    # ------------------------------------------------------------ retrieve
    def retrieve(self, plan: Plan | None, schema: Schema | None, k: int = 4,
                 exclude_ids: set[str] | None = None, question: str | None = None
                 ) -> list[tuple[Template, Exemplar, float]]:
        """Top-``k`` templates by weighted feature overlap with the plan; one
        exemplar (closest signature) per template.  ``question`` adds a small
        lexical-similarity term (the only signal when exemplars have no plans,
        e.g. SPARQL)."""
        qtok = set(re.findall(r"\w+", question.lower())) if question else set()
        if plan is None:
            want: set[str] = set()
        else:
            want = plan_signature(plan, schema)
        access = {f for f in want if "@" in f or f.startswith("rel:") or f == "elem_match"}
        intent = want - access
        scored = []
        for t in self.templates:
            ex_pool = [e for e in t.exemplars if not exclude_ids or e.id not in exclude_ids]
            if not ex_pool:
                continue
            best_e, best_s = None, -1.0
            for e in ex_pool:
                es = set(e.signature)
                ea = {f for f in es if "@" in f or f.startswith("rel:") or f == "elem_match"}
                ei = es - ea
                s = 2.0 * _jac(access, ea) + 1.0 * _jac(intent, ei)
                if plan is not None and f"intent:{plan.intent}" in es:
                    s += 0.5
                if qtok:
                    s += 0.5 * _jac(qtok, set(re.findall(r"\w+", e.question.lower())))
                s += 0.01 * min(t.size, 50) / 50   # prefer well-populated templates on ties
                if s > best_s:
                    best_e, best_s = e, s
            scored.append((t, best_e, best_s))
        scored.sort(key=lambda x: -x[2])
        return [(t, e, s) for t, e, s in scored[:k] if e is not None]

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"language": self.language, "templates": [asdict(t) for t in self.templates]},
                      f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str | Path) -> "TemplateLibrary":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        ts = []
        for t in d["templates"]:
            exs = [Exemplar(**e) for e in t.pop("exemplars")]
            ts.append(Template(**t, exemplars=exs))
        return cls(d["language"], ts)

    def stats(self) -> dict[str, Any]:
        sizes = [t.size for t in self.templates]
        return {"language": self.language, "n_templates": len(sizes),
                "n_examples": sum(sizes), "singletons": sum(1 for s in sizes if s == 1),
                "largest": sorted(sizes, reverse=True)[:10]}


def _jac(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a | b), 1)
