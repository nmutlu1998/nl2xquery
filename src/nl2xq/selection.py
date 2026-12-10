"""Choosing the k training examples for the customizer (and the k-shot baselines).

Strategies
  random     uniform sample (control)
  stratified round-robin over skeleton clusters
  diverse    lazy-greedy maximisation of a coverage objective over intent features,
             access features (op@field-type), skeleton cluster and structural bucket:
             gain(e) = sum_{f unseen} w_f + 0.1 * sum_{f seen} w_f / (1 + covered[f]),
             w_f = sqrt(N / df_f)
All strategies are *nested*: the first 50 of a k=200 selection equal the k=50
selection with the same seed, which keeps learning curves comparable.
"""
from __future__ import annotations

import heapq
import random
from collections import Counter, defaultdict

from nl2xq.data.examples import Example
from nl2xq.data.schema import Schema
from nl2xq.data.split import coarse_skeleton, skeleton_of
from nl2xq.ir.coverage import primary_bucket
from nl2xq.ir.grammar import try_parse_plan
from nl2xq.langs.base import QueryError, get_adapter
from nl2xq.templates.library import cluster_skeletons, plan_signature


def example_features(examples: list[Example], schemas: dict[str, Schema]) -> list[set[str]]:
    sks = [coarse_skeleton(skeleton_of(e)) for e in examples]
    cid = cluster_skeletons(sks)
    feats = []
    for e, sk in zip(examples, sks):
        ad = get_adapter(e.language)
        schema = schemas.get(e.db_id)
        f = {f"cluster:{cid[sk]}"}
        try:
            f.add("bucket:" + primary_bucket(ad.structural_kinds(e.query, schema)))
        except QueryError:
            pass
        plan = try_parse_plan(e.meta["gold_plan"]) if e.meta.get("gold_plan") else None
        if plan is None:
            try:
                plan = ad.to_ir(e.query, schema)
            except QueryError:
                plan = None
        if plan is not None:
            f |= plan_signature(plan, schema)
        else:
            f.add("plan:none")
        feats.append(f)
    return feats


def select_k(examples: list[Example], k: int, schemas: dict[str, Schema] | None = None,
             strategy: str = "diverse", seed: int = 0) -> list[Example]:
    if k >= len(examples):
        return list(examples)
    rng = random.Random(seed)
    if strategy == "random":
        order = list(range(len(examples)))
        rng.shuffle(order)
        return [examples[i] for i in order[:k]]
    feats = example_features(examples, schemas or {})
    if strategy == "stratified":
        by_c: dict[str, list[int]] = defaultdict(list)
        for i, f in enumerate(feats):
            by_c[next(x for x in f if x.startswith("cluster:"))].append(i)
        clusters = list(by_c.values())
        for c in clusters:
            rng.shuffle(c)
        rng.shuffle(clusters)
        clusters.sort(key=len, reverse=True)
        out: list[int] = []
        while len(out) < k:
            for c in clusters:
                if c and len(out) < k:
                    out.append(c.pop())
        return [examples[i] for i in out]
    if strategy != "diverse":
        raise ValueError(strategy)
    # weights: rarer features matter more, but not overwhelmingly (sqrt idf)
    df = Counter(f for fs in feats for f in fs)
    n = len(examples)
    w = {f: (n / c) ** 0.5 for f, c in df.items()}
    covered: Counter[str] = Counter()
    tie = [rng.random() for _ in range(n)]

    def gain(i: int) -> float:
        # unseen features dominate; already-covered ones add a small diminishing bonus
        return sum(w[f] if not covered[f] else 0.1 * w[f] / (1 + covered[f]) for f in feats[i])

    heap = [(-gain(i), tie[i], i) for i in range(n)]
    heapq.heapify(heap)
    chosen: list[int] = []
    while heap and len(chosen) < k:
        g, t, i = heapq.heappop(heap)
        cur = gain(i)
        if heap and -heap[0][0] > cur + 1e-12:     # stale bound: re-insert (lazy greedy)
            heapq.heappush(heap, (-cur, t, i))
            continue
        chosen.append(i)
        covered.update(feats[i])
    return [examples[i] for i in chosen]


def coverage_of(selected: list[Example], pool: list[Example], schemas: dict[str, Schema]) -> float:
    """Share of the pool's distinct features present in the selection."""
    pf = set().union(*example_features(pool, schemas)) if pool else set()
    sf = set().union(*example_features(selected, schemas)) if selected else set()
    return len(pf & sf) / max(len(pf), 1)
