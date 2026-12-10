"""Skeleton-grouped (leakage-free) train/dev/test splits.

All examples whose query shares a skeleton (masked structure) land in the same
split, so test skeletons are never seen during training/few-shot selection.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Iterable

from nl2xq.data.examples import Example
from nl2xq.langs.base import QueryError, get_adapter


def coarse_skeleton(sk: str) -> str:
    """Collapse repeated sibling items (``<f>:<v>,<f>:<v>`` -> ``<f>:<v>+``) and
    repeated AND/OR chains, so that queries differing only in the number of
    conjuncts share a group (stricter leakage control)."""
    prev = None
    while prev != sk:
        prev = sk
        sk = re.sub(r"([^,\[\]{}]+?)(?:,\1)+(?=[,\]}])", r"\1+", sk)
        sk = re.sub(r"(\S+ (?:AND|OR) )(\1)+", r"\1", sk)
    return sk


def skeleton_of(ex: Example, coarse: bool = False) -> str:
    try:
        sk = get_adapter(ex.language).skeleton(ex.query)
    except QueryError:
        sk = "<unparsable>:" + ex.id  # unparsable queries form singleton groups
    return coarse_skeleton(sk) if coarse else sk


def group_key_fn(mode: str = "skeleton", coarse: bool = False) -> Callable[[Example], str]:
    if mode == "skeleton":
        return lambda e: skeleton_of(e, coarse)
    if mode == "skeleton+db":
        return lambda e: f"{e.db_id}||{skeleton_of(e, coarse)}"
    if mode == "db":
        return lambda e: e.db_id
    raise ValueError(mode)


@dataclass
class SplitResult:
    splits: dict[str, list[Example]]
    groups: dict[str, set[str]] = field(default_factory=dict)  # split -> group keys

    def sizes(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.splits.items()}


def group_split(examples: list[Example], ratios: dict[str, float] | None = None, seed: int = 0,
                key: Callable[[Example], str] | None = None,
                max_group_frac: float = 0.02) -> SplitResult:
    """Assign whole groups to splits, greedily filling the split with the largest
    relative deficit. Groups larger than ``max_group_frac`` of the data are
    forced into ``train`` (very frequent skeletons would otherwise dominate a
    small test set)."""
    ratios = ratios or {"train": 0.7, "dev": 0.1, "test": 0.2}
    key = key or group_key_fn()
    groups: dict[str, list[Example]] = defaultdict(list)
    for ex in examples:
        g = key(ex)
        ex.meta["skeleton_group"] = g
        groups[g].append(ex)
    rng = random.Random(seed)
    names = list(groups)
    rng.shuffle(names)
    n = len(examples)
    target = {s: r * n for s, r in ratios.items()}
    filled = {s: 0 for s in ratios}
    out = SplitResult({s: [] for s in ratios}, {s: set() for s in ratios})
    big = [g for g in names if len(groups[g]) > max_group_frac * n and "train" in ratios]
    rest = [g for g in names if g not in set(big)]
    # big groups first (to train), then the rest by decreasing size so that the
    # greedy filling stays balanced; ties keep the shuffled order.
    order = big + sorted(rest, key=lambda g: -len(groups[g]))
    for g in order:
        if g in big:
            s = "train"
        else:
            s = max(ratios, key=lambda k: (target[k] - filled[k]) / max(target[k], 1e-9))
        out.splits[s].extend(groups[g])
        out.groups[s].add(g)
        filled[s] += len(groups[g])
    for s in out.splits:
        out.splits[s].sort(key=lambda e: e.id)
        for e in out.splits[s]:
            e.meta["split"] = s
    return out


def _norm_q(q: str) -> str:
    return " ".join(re.findall(r"\w+", q.lower()))


def leakage_report(splits: dict[str, list[Example]], coarse: bool = True,
                   eval_splits: Iterable[str] = ("dev", "test")) -> dict:
    """Overlap statistics of evaluation splits against ``train``."""
    train = splits.get("train", [])
    tr_sk = Counter(skeleton_of(e) for e in train)
    tr_csk = Counter(skeleton_of(e, True) for e in train) if coarse else Counter()
    tr_q = {_norm_q(e.question) for e in train}
    tr_query = {re.sub(r"\s+", " ", e.query) for e in train}
    rep = {}
    for s in eval_splits:
        exs = splits.get(s, [])
        if not exs:
            continue
        n = len(exs)
        rep[s] = {
            "n": n,
            "skeleton_overlap": sum(skeleton_of(e) in tr_sk for e in exs) / n,
            "coarse_skeleton_overlap": (sum(skeleton_of(e, True) in tr_csk for e in exs) / n) if coarse else None,
            "question_overlap": sum(_norm_q(e.question) in tr_q for e in exs) / n,
            "query_overlap": sum(re.sub(r"\s+", " ", e.query) in tr_query for e in exs) / n,
            "n_skeletons": len({skeleton_of(e) for e in exs}),
        }
    rep["train"] = {"n": len(train), "n_skeletons": len(tr_sk)}
    return rep


DECON_LEVELS = ("question", "query", "skeleton", "coarse_skeleton")


def decontaminate(train: list[Example], test: list[Example], level: str = "question"
                  ) -> tuple[list[Example], dict]:
    """Drop training examples that overlap a *fixed* test set.

    Levels are cumulative: ``question`` removes identical questions (after
    normalisation); ``query`` also identical gold queries; ``skeleton`` also any
    query skeleton seen in test; ``coarse_skeleton`` also coarse skeletons.
    The report lists how much of train each level would keep, so the choice
    can be made with the numbers in view.
    """
    if level not in DECON_LEVELS:
        raise ValueError(f"level must be one of {DECON_LEVELS}")
    te_q = {_norm_q(e.question) for e in test}
    te_query = {re.sub(r"\s+", " ", e.query) for e in test}

    def safe_sk(e: Example, coarse: bool) -> str | None:
        try:
            return skeleton_of(e, coarse)
        except Exception:  # unparsable gold
            return None

    te_sk = {safe_sk(e, False) for e in test} - {None}
    te_csk = {safe_sk(e, True) for e in test} - {None}
    hits = {
        "question": lambda e: _norm_q(e.question) in te_q,
        "query": lambda e: re.sub(r"\s+", " ", e.query) in te_query,
        "skeleton": lambda e: safe_sk(e, False) in te_sk,
        "coarse_skeleton": lambda e: safe_sk(e, True) in te_csk,
    }
    report: dict = {"n_train": len(train), "n_test": len(test), "level": level, "kept_if": {}}
    removed: set[str] = set()
    kept = list(train)
    for lv in DECON_LEVELS:
        removed |= {e.id for e in train if hits[lv](e)}
        report["kept_if"][lv] = len(train) - len(removed)
        if lv == level:
            kept = [e for e in train if e.id not in removed]
    report["n_kept"] = len(kept)
    return kept, report
