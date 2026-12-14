"""Noise audit for Neo4j Text2Cypher.

Automatic checks (per example):
  hard flags (dropped by :func:`clean`):
    parse_error, write_clause, unknown_label, unknown_rel_type, wrong_direction,
    unknown_property, exec_error, conflicting_duplicate,
    schema_fewshot (schema holds a ``Fewshot`` label with example queries),
    functional_partial_schema (synthetic "functional cypher" rows whose schema
    lists only the properties the query uses)
  soft flags (reported, kept):
    literal_not_in_question, limit_mismatch, empty_result, exact_duplicate

A stratified sample can be exported for manual annotation so that the noise
rate of each flag (precision of the heuristic) is estimated in the thesis.
"""
from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from nl2xq.data.examples import Example
from nl2xq.data.schema import Schema
from nl2xq.langs.base import Executor, QueryError
from nl2xq.langs.cypher import (CLAUSE_START, Match, NodePat, Path, Projection, RawClause,
                                RelPat, Unwind, cypher_skeleton, parse_cypher, walk_expr)

HARD = {"parse_error", "write_clause", "unknown_label", "unknown_rel_type", "wrong_direction",
        "unknown_property", "exec_error", "conflicting_duplicate",
        "schema_fewshot", "functional_partial_schema", "no_schema"}
SCHEMA_FLAGS = ("schema_fewshot", "functional_partial_schema", "no_schema")
SOFT = {"literal_not_in_question", "limit_mismatch", "empty_result", "exact_duplicate"}
WRITE = {"CREATE", "MERGE", "SET", "DELETE", "DETACH", "REMOVE", "FOREACH", "LOAD"}

_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10, "twenty": 20, "fifteen": 15, "a dozen": 12}
_TOPK = re.compile(r"\b(?:top|first|last|bottom|(?:the )?\w+est)\s+(\d+|" + "|".join(_NUM_WORDS) + r")\b", re.I)
_NK = re.compile(r"\b(\d+|" + "|".join(_NUM_WORDS) + r")\s+(?:most|least|highest|lowest|largest|smallest|top|best|latest|oldest|newest)\b", re.I)


@dataclass
class AuditResult:
    flags: dict[str, list[str]] = field(default_factory=dict)   # example id -> flags
    details: dict[str, list[str]] = field(default_factory=dict)

    def summary(self, n: int) -> dict[str, Any]:
        c = Counter(f for fl in self.flags.values() for f in fl)
        hard = sum(1 for fl in self.flags.values() if HARD & set(fl))
        return {"n": n, "flag_counts": dict(c.most_common()),
                "n_hard": hard, "hard_rate": hard / max(n, 1),
                "n_any": sum(1 for fl in self.flags.values() if fl)}


# ------------------------------------------------------------ helpers
def _collect(clauses: list[Any]):
    """Yield (labels-by-var, node patterns, rel patterns with endpoints, prop accesses, literals)."""
    var_labels: dict[str, set[str]] = defaultdict(set)
    nodes: list[NodePat] = []
    rels: list[tuple[NodePat, RelPat, NodePat]] = []
    props: list[tuple[str | None, str]] = []
    literals: list[Any] = []
    limits: list[Any] = []

    def visit_path(p: Path) -> None:
        els = p.elements
        for n in p.nodes:
            nodes.append(n)
            if n.var:
                var_labels[n.var].update(n.labels)
            for k, v in n.props.items():
                if not k.startswith("$"):
                    props.append((n.var or f"#anon{id(n)}", k))
                    anon_labels[f"#anon{id(n)}"] = set(n.labels)
                visit_expr(v)
        for i in range(1, len(els), 2):
            r = els[i]
            rels.append((els[i - 1], r, els[i + 1]))
            for v in r.props.values():
                visit_expr(v)

    anon_labels: dict[str, set[str]] = {}

    def visit_expr(e: Any) -> None:
        for node in walk_expr(e):
            if node[0] == "prop" and node[1][0] == "var":
                props.append((node[1][1], node[2]))
            elif node[0] == "lit":
                literals.append(node[1])
            elif node[0] == "pattern":
                visit_path(node[1])
            elif node[0] in ("exists_sub", "count_sub"):
                visit_clauses(node[1])
            elif node[0] == "patcomp":
                visit_path(node[1])

    def visit_clauses(cs: list[Any]) -> None:
        for c in cs:
            if isinstance(c, Match):
                for p in c.patterns:
                    visit_path(p)
                visit_expr(c.where)
            elif isinstance(c, Projection):
                visit_expr([i for i, _ in c.items])
                visit_expr([o for o, _ in c.order])
                visit_expr(c.where)
                if c.limit is not None:
                    limits.append(c.limit)
            elif isinstance(c, Unwind):
                visit_expr(c.expr)

    visit_clauses(clauses)
    for k, v in anon_labels.items():
        var_labels[k].update(v)
    return var_labels, nodes, rels, props, literals, limits


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.@-]", " ", s.lower())).strip()


def literal_in_question(lit: Any, question: str) -> bool:
    qn = _norm(question)
    if isinstance(lit, bool) or lit is None:
        return True
    if isinstance(lit, (int, float)):
        if lit in (0, 1, -1):
            return True
        s = str(int(lit)) if float(lit).is_integer() else str(lit)
        return s in question.replace(",", "") or any(
            w in qn.split() for w, v in _NUM_WORDS.items() if v == lit)
    s = _norm(str(lit))
    if not s or len(s) <= 2:
        return True
    if s in qn:
        return True
    toks = [t for t in s.split() if len(t) > 2]
    return bool(toks) and sum(t in qn for t in toks) / len(toks) >= 0.6


def question_k(question: str) -> int | None:
    for rx in (_TOPK, _NK):
        m = rx.search(question)
        if m:
            g = m.group(1).lower()
            return int(g) if g.isdigit() else _NUM_WORDS.get(g)
    return None


# ------------------------------------------------------------------ audit
def audit_example(ex: Example, schema: Schema | None) -> tuple[list[str], list[str]]:
    flags: list[str] = [f for f in ex.meta.get("schema_issues") or [] if f in SCHEMA_FLAGS]
    if schema is not None and schema.entity("Fewshot") is not None and "schema_fewshot" not in flags:
        flags.append("schema_fewshot")   # examples loaded before schema_issues existed
    det: list[str] = []
    try:
        clauses = parse_cypher(ex.query)
    except QueryError as e:
        return flags + ["parse_error"], [str(e)]
    if any(isinstance(c, RawClause) and c.name in WRITE for c in clauses):
        flags.append("write_clause")
    if any(isinstance(c, RawClause) and c.name not in WRITE and c.name in CLAUSE_START for c in clauses):
        det.append("raw clause: " + ",".join(c.name for c in clauses if isinstance(c, RawClause)))
    var_labels, nodes, rels, props, literals, limits = _collect(clauses)

    if schema is not None and schema.entities:
        known_labels = set(schema.entities)
        known_rels = {r.type for r in schema.relations}
        for n in nodes:
            for lab in n.labels:
                if lab not in known_labels:
                    flags.append("unknown_label")
                    det.append(f"label {lab}")
        for a, r, b in rels:
            for t in r.types:
                if known_rels and t not in known_rels:
                    flags.append("unknown_rel_type")
                    det.append(f"rel {t}")
                    continue
                if r.direction == "-":
                    continue
                src = a if r.direction == "->" else b
                dst = b if r.direction == "->" else a
                sl = set(src.labels) | var_labels.get(src.var or "", set())
                dl = set(dst.labels) | var_labels.get(dst.var or "", set())
                ok = any(rr.type == t and (not sl or rr.source in sl) and (not dl or rr.target in dl)
                         for rr in schema.relations)
                rev = any(rr.type == t and (not dl or rr.source in dl) and (not sl or rr.target in sl)
                          for rr in schema.relations)
                if not ok and rev:
                    flags.append("wrong_direction")
                    det.append(f"{sorted(sl)}-[:{t}]->{sorted(dl)}")
        all_props = {p for e in schema.entities.values() for p in e.fields}
        all_props |= {p for r in schema.relations for p in r.fields}
        rel_vars = {r.var: r for _, r, _ in rels if r.var}
        for var, p in props:
            labs = var_labels.get(var or "", set())
            if var in rel_vars:
                cand = {f for r in schema.relations if r.type in rel_vars[var].types or not rel_vars[var].types
                        for f in r.fields}
            elif labs:
                cand = {f for lab in labs if schema.entity(lab) for f in schema.entity(lab).fields}  # type: ignore[union-attr]
            else:
                cand = all_props
            if cand and p not in cand:
                flags.append("unknown_property")
                det.append(f"{var}.{p}")

    lit_strs = [x for x in literals if isinstance(x, (str, int, float)) and not isinstance(x, bool)]
    lim_vals = {lv[1] for lv in limits if isinstance(lv, tuple) and lv[0] == "lit"}
    missing = [x for x in lit_strs if x not in lim_vals and not literal_in_question(x, ex.question)]
    if missing:
        flags.append("literal_not_in_question")
        det.append("literals " + repr(missing[:5]))
    k = question_k(ex.question)
    if k is not None and k != 1:
        if not lim_vals or k not in lim_vals:
            flags.append("limit_mismatch")
            det.append(f"question k={k}, LIMIT={sorted(lim_vals)}")
    return sorted(set(flags)), det


def audit(examples: list[Example], schemas: dict[str, Schema] | None = None,
          executor: Executor | None = None, flag_empty: bool = True) -> AuditResult:
    schemas = schemas or {}
    res = AuditResult()
    for ex in examples:
        fl, det = audit_example(ex, schemas.get(ex.db_id))
        if executor is not None and "parse_error" not in fl and "write_clause" not in fl:
            try:
                rows = executor.execute(ex.query, ex.db_id)
                if flag_empty and not rows:
                    fl.append("empty_result")
                ex.meta["n_rows"] = len(rows)
            except QueryError as e:
                fl.append("exec_error")
                det.append(str(e)[:200])
        res.flags[ex.id] = fl
        res.details[ex.id] = det

    # duplicates: same db + normalised question
    by_q: dict[tuple[str, str], list[Example]] = defaultdict(list)
    for ex in examples:
        by_q[(ex.db_id, _norm(ex.question))].append(ex)
    for group in by_q.values():
        if len(group) < 2:
            continue
        sks = set()
        for ex in group:
            try:
                sks.add(cypher_skeleton(ex.query))
            except QueryError:
                sks.add(ex.query)
        queries = {re.sub(r"\s+", " ", ex.query) for ex in group}
        tag = "conflicting_duplicate" if len(sks) > 1 else "exact_duplicate"
        if tag == "exact_duplicate" and len(queries) > 1:
            tag = "conflicting_duplicate" if len({e.meta.get("n_rows") for e in group}) > 1 else "exact_duplicate"
        # keep the first occurrence un-flagged for exact duplicates
        for j, ex in enumerate(group):
            if tag == "exact_duplicate" and j == 0:
                continue
            res.flags[ex.id] = sorted(set(res.flags[ex.id]) | {tag})
    return res


def clean(examples: list[Example], result: AuditResult, drop: set[str] = HARD) -> list[Example]:
    out = []
    for ex in examples:
        fl = set(result.flags.get(ex.id, []))
        ex.meta["audit_flags"] = sorted(fl)
        if not fl & drop:
            out.append(ex)
    return out


def export_manual_sample(path: str, examples: list[Example], result: AuditResult,
                         per_flag: int = 30, n_unflagged: int = 50, seed: int = 0) -> int:
    """Stratified sample (per flag + unflagged control) for manual labelling.
    Annotators fill ``is_noise`` (1/0) and ``note``; the resulting precision per
    flag and the unflagged noise rate give the dataset noise estimate."""
    rng = random.Random(seed)
    by_flag: dict[str, list[Example]] = defaultdict(list)
    clean_ = []
    for ex in examples:
        fl = result.flags.get(ex.id, [])
        for f in fl:
            by_flag[f].append(ex)
        if not fl:
            clean_.append(ex)
    rows, seen = [], set()
    for f, exs in sorted(by_flag.items()):
        for ex in rng.sample(exs, min(per_flag, len(exs))):
            if ex.id not in seen:
                seen.add(ex.id)
                rows.append((f, ex))
    for ex in rng.sample(clean_, min(n_unflagged, len(clean_))):
        rows.append(("<none>", ex))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "stratum", "flags", "details", "db_id", "question", "cypher", "is_noise", "note"])
        for f, ex in rows:
            w.writerow([ex.id, f, ";".join(result.flags.get(ex.id, [])),
                        " | ".join(result.details.get(ex.id, [])), ex.db_id, ex.question, ex.query, "", ""])
    return len(rows)


def manual_noise_estimate(path: str) -> dict[str, Any]:
    """Read an annotated sample and report per-stratum noise rate."""
    agg: dict[str, list[int]] = defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("is_noise", "").strip() in ("0", "1"):
                agg[row["stratum"]].append(int(row["is_noise"]))
    return {k: {"n": len(v), "noise_rate": sum(v) / len(v)} for k, v in agg.items() if v}
