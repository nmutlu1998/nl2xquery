"""Significance testing for paired per-example correctness.

* McNemar exact test (two-sided binomial on discordant pairs)
* paired bootstrap CI / p-value for the accuracy difference
* paired approximate randomisation (sign-flip permutation) test
* Holm-Bonferroni correction
* mean / std / t-based 95% CI across seeds
"""
from __future__ import annotations

import math
import random
from typing import Sequence

# two-sided 97.5% t quantiles for small df (seeds)
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict[str, float]:
    assert len(a) == len(b)
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n = n01 + n10
    if n == 0:
        return {"n01": 0, "n10": 0, "p": 1.0}
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"n01": n01, "n10": n10, "p": min(1.0, 2 * p)}


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10000, seed: int = 0
                     ) -> dict[str, float]:
    """Difference mean(b) - mean(a): estimate, 95% CI, one-sided p (b <= a)."""
    assert len(a) == len(b) and a
    rng = random.Random(seed)
    d = [float(y) - float(x) for x, y in zip(a, b)]
    n = len(d)
    est = sum(d) / n
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += d[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    p = sum(1 for x in boots if x <= 0) / n_boot
    return {"diff": est, "ci_low": lo, "ci_high": hi, "p_one_sided": p}


def permutation_test(a: Sequence[float], b: Sequence[float], n_perm: int = 10000, seed: int = 0) -> float:
    """Two-sided paired approximate randomisation p-value."""
    rng = random.Random(seed)
    d = [float(y) - float(x) for x, y in zip(a, b)]
    obs = abs(sum(d))
    hits = 0
    for _ in range(n_perm):
        s = sum(x if rng.random() < 0.5 else -x for x in d)
        hits += abs(s) >= obs - 1e-12
    return (hits + 1) / (n_perm + 1)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def seed_stats(values: Sequence[float]) -> dict[str, float]:
    n = len(values)
    mean = sum(values) / n if n else float("nan")
    if n < 2:
        return {"mean": mean, "std": 0.0, "ci95": 0.0, "n": n}
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    std = math.sqrt(var)
    t = _T975.get(n - 1, 1.96)
    return {"mean": mean, "std": std, "ci95": t * std / math.sqrt(n), "n": n}
