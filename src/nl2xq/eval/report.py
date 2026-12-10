"""Aggregate a runs directory: learning curves (k = 0/50/200/full), structural
buckets, seed statistics, significance of a reference method vs. the others,
and plan/grounding error shares."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from nl2xq.data.examples import read_jsonl
from nl2xq.eval.significance import holm, mcnemar_exact, paired_bootstrap, seed_stats


def _k_order(k: str) -> tuple[int, int]:
    return (1, 0) if k in ("full", "all") else (0, int(k))


def load_runs(root: str | Path) -> dict[str, dict[str, dict[int, dict[str, Any]]]]:
    """method -> k -> seed -> {metrics, correct(by id), errors}"""
    root = Path(root)
    out: dict = defaultdict(lambda: defaultdict(dict))
    for m in sorted(root.glob("*/k*/s*/metrics.json")):
        seed_dir = m.parent
        method, k, seed = seed_dir.parent.parent.name, seed_dir.parent.name[1:], int(seed_dir.name[1:])
        ev = {r["id"]: r for r in read_jsonl(seed_dir / "eval.jsonl")}
        err = json.loads((seed_dir / "errors.json").read_text()) if (seed_dir / "errors.json").exists() else None
        out[method][k][seed] = {"metrics": json.loads(m.read_text()), "eval": ev, "errors": err}
    return out


def learning_curves(runs) -> dict[str, dict[str, dict[str, float]]]:
    return {m: {k: seed_stats([s["metrics"]["ex_acc"] for s in seeds.values()])
                for k, seeds in sorted(ks.items(), key=lambda kv: _k_order(kv[0]))}
            for m, ks in runs.items()}


def bucket_table(runs, key: str = "by_bucket") -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Per-method, per-k accuracy over structural buckets (or ``key="by_category"``)."""
    out: dict = defaultdict(dict)
    for m, ks in runs.items():
        for k, seeds in ks.items():
            buckets: dict[str, list[float]] = defaultdict(list)
            for s in seeds.values():
                for b, v in s["metrics"].get(key, {}).items():
                    buckets[b].append(v["ex_acc"])
            out[m][k] = {b: seed_stats(v) for b, v in buckets.items()}
    return out


def significance(runs, reference: str, n_boot: int = 5000) -> dict[str, Any]:
    """Reference vs every other method at each shared k (zero-shot style methods
    with only k=0 are compared at every k of the reference)."""
    if reference not in runs:
        return {}
    res, pvals = {}, {}
    for k, ref_seeds in runs[reference].items():
        for m, ks in runs.items():
            if m == reference:
                continue
            other = ks.get(k) or (ks.get("0") if list(ks) == ["0"] else None)
            if not other:
                continue
            seeds = sorted(set(ref_seeds) & set(other)) or sorted(ref_seeds)
            per_seed = []
            ids = None
            ref_avg: dict[str, float] = defaultdict(float)
            oth_avg: dict[str, float] = defaultdict(float)
            for sd in seeds:
                r = ref_seeds[sd]["eval"]
                o = other.get(sd, next(iter(other.values())))["eval"]
                ids = sorted(set(r) & set(o))
                a = [o[i]["correct"] for i in ids]
                b = [r[i]["correct"] for i in ids]
                per_seed.append(mcnemar_exact(a, b)["p"])
                for i in ids:
                    ref_avg[i] += r[i]["correct"] / len(seeds)
                    oth_avg[i] += o[i]["correct"] / len(seeds)
            if not ids:
                continue
            bs = paired_bootstrap([oth_avg[i] for i in ids], [ref_avg[i] for i in ids], n_boot)
            key = f"{m}@k{k}"
            res[key] = {"diff": bs["diff"], "ci95": [bs["ci_low"], bs["ci_high"]],
                        "bootstrap_p_one_sided": bs["p_one_sided"], "mcnemar_p_per_seed": per_seed}
            pvals[key] = max(per_seed)          # conservative: worst seed
    for key, p in holm(pvals).items():
        res[key]["mcnemar_p_holm"] = p
    return res


def error_shares(runs) -> dict[str, dict[str, Any]]:
    out: dict = defaultdict(dict)
    for m, ks in runs.items():
        for k, seeds in ks.items():
            errs = [s["errors"] for s in seeds.values() if s["errors"]]
            if not errs:
                continue
            keys = errs[0]["share_of_errors"].keys()
            out[m][k] = {kk: sum(e["share_of_errors"][kk] for e in errs) / len(errs) for kk in keys}
    return out


def fmt_pct(s: dict[str, float]) -> str:
    return f"{100 * s['mean']:.1f} ± {100 * s['std']:.1f}"


def markdown(root: str | Path, reference: str | None = None) -> str:
    runs = load_runs(root)
    if not runs:
        return "(no runs found)"
    curves = learning_curves(runs)
    all_k = sorted({k for m in curves.values() for k in m}, key=_k_order)
    lines = ["## Execution accuracy (mean ± std over seeds)", "",
             "| method | " + " | ".join(f"k={k}" for k in all_k) + " |",
             "|---|" + "---|" * len(all_k)]
    for m, ks in curves.items():
        lines.append(f"| {m} | " + " | ".join(fmt_pct(ks[k]) if k in ks else "–" for k in all_k) + " |")
    for key, title in (("by_bucket", "Structural buckets"), ("by_category", "Dataset categories")):
        bt = bucket_table(runs, key)
        buckets = sorted({b for m in bt.values() for k in m.values() for b in k})
        if not buckets:
            continue
        for k in all_k:
            lines += ["", f"## {title}, k={k}", "",
                      "| method | " + " | ".join(buckets) + " |", "|---|" + "---|" * len(buckets)]
            for m in bt:
                if k in bt[m]:
                    lines.append(f"| {m} | " + " | ".join(fmt_pct(bt[m][k][b]) if b in bt[m][k] else "–"
                                                         for b in buckets) + " |")
    if reference:
        sig = significance(runs, reference)
        lines += ["", f"## {reference} vs. others", "",
                  "| comparison | Δ acc | 95% CI | McNemar p (Holm) | bootstrap p |", "|---|---|---|---|---|"]
        for key, v in sorted(sig.items()):
            lines.append(f"| {key} | {100 * v['diff']:+.1f} | [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}] "
                         f"| {v.get('mcnemar_p_holm', float('nan')):.3g} | {v['bootstrap_p_one_sided']:.3g} |")
    es = error_shares(runs)
    if es:
        lines += ["", "## Error shares (two-stage / pivot methods)", "", "| method | k | plan | grounding | outside grammar |",
                  "|---|---|---|---|---|"]
        for m, ks in es.items():
            for k, v in sorted(ks.items(), key=lambda kv: _k_order(kv[0])):
                lines.append(f"| {m} | {k} | {100 * v['plan']:.0f}% | {100 * v['grounding']:.0f}% | "
                             f"{100 * v['outside_grammar']:.0f}% |")
    return "\n".join(lines)


def plot_curves(root: str | Path, out_png: str | Path) -> None:  # pragma: no cover - optional dependency
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curves = learning_curves(load_runs(root))
    all_k = sorted({k for m in curves.values() for k in m}, key=_k_order)
    xs = list(range(len(all_k)))
    fig, ax = plt.subplots(figsize=(6, 4))
    for m, ks in curves.items():
        pts = [(xs[all_k.index(k)], v["mean"], v["std"]) for k, v in ks.items()]
        if len(pts) == 1:
            ax.axhline(pts[0][1], ls="--", lw=1, label=m)
            continue
        ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], marker="o", capsize=3, label=m)
    ax.set_xticks(xs, [str(k) for k in all_k])
    ax.set_xlabel("k (target-language training examples)")
    ax.set_ylabel("execution accuracy")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
