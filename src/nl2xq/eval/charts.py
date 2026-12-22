"""Evaluation charts (static PNGs) from one or more ``runs/<experiment>`` folders.

``nl2xq charts --runs runs/mql_main [runs/es_main ...] --out outputs/charts``

Per experiment folder:

* ``learning_curves.png``   accuracy over k for every method (mean, band = ±1 std over seeds)
* ``families.png``          the same, split into panels of comparable methods
* ``category_k<K>.png``     heatmap: method x dataset category at one k
* ``structure_k<K>.png``    heatmap: method x structure bucket (flat / array / nested / graph)
* ``gain_vs_<ref>_k<K>.png`` diverging heatmap: each method minus the reference, per category
* ``significance_vs_<ref>.png`` reference minus each method, 95% bootstrap CI, per k
* ``ranking_k<K>.png``      every method at one k, best first (smoke tests, ablations)
* ``errors.png``            two-stage methods: correct / plan error / grounding error shares
* ``plan_vs_grounding.png`` two-stage: plan accuracy (stage 1) vs query accuracy given a right plan
* ``plan_components.png``   two-stage: which plan parts (where, group_by, ...) are wrong
* ``plan_vs_examples_k<K>.png`` plan shown / hidden x no / question-picked / plan-picked examples

With several folders also ``languages_k<K>.png`` (method x language at one k).

Colours follow the method, never its rank (one fixed slot per method); values
are printed on heatmaps and bars, so colour is never the only channel.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from nl2xq.eval.report import _k_order, bucket_table, error_shares, learning_curves, load_runs, significance

# ----------------------------------------------------------------- palette
# validated categorical order (adjacent pairs CVD-safe), light surface
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#9a9a9a"
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]   # blue, light->dark
DIV_NEG, DIV_MID, DIV_POS = "#ec4647", "#efefef", "#257de0"                          # red <- gray -> blue

# one colour per method, whatever subset is plotted
METHOD_ORDER = ["two_stage_lora", "direct_lora", "seq_ft", "two_stage_template",
                "fewshot_qsim", "sql_pivot", "self_consistency", "zero_shot"]
LABELS = {"two_stage_lora": "two-stage (LoRA customizer)", "two_stage_template": "two-stage (template)",
          "direct_lora": "direct LoRA", "seq_ft": "SQL→target seq. FT", "sql_pivot": "SQL pivot",
          "fewshot_qsim": "few-shot (similar q.)", "self_consistency": "self-consistency",
          "zero_shot": "zero-shot", "plan+ex_by_plan": "plan + examples by plan",
          "plan_only": "plan only", "ex_by_plan": "examples by plan, plan hidden",
          "plan+ex_by_question": "plan + examples by question", "ex_by_question": "examples by question, no plan"}

# panels of methods that answer one question each
FAMILIES = [
    ("Same k target examples, fine-tuned", ["direct_lora", "seq_ft", "two_stage_lora"]),
    ("No target fine-tuning (prompting)", ["zero_shot", "fewshot_qsim", "self_consistency", "two_stage_template"]),
    ("Routes for SQL knowledge", ["sql_pivot", "seq_ft", "two_stage_template", "two_stage_lora"]),
]

ERROR_GROUPS = [   # (label, error categories of error_analysis.classify)
    ("correct", ["correct"]),
    ("correct, plan differs from gold", ["lucky_plan_wrong"]),
    ("plan error", ["plan_error", "plan_unparseable"]),
    ("grounding: syntax / runtime", ["grounding_syntax", "grounding_exec"]),
    ("grounding: access structure", ["grounding_access"]),
    ("grounding: other", ["grounding_unfaithful", "grounding_unverifiable"]),
    ("gold outside plan grammar", ["gold_outside_grammar"]),
]


def method_colors(methods: list[str]) -> dict[str, str]:
    known = [m for m in METHOD_ORDER if m in methods]
    rest = [m for m in sorted(methods) if m not in METHOD_ORDER]
    out = {m: SLOTS[METHOD_ORDER.index(m)] for m in known}
    free = [c for i, c in enumerate(SLOTS) if METHOD_ORDER[i] not in methods]
    for m in rest:                                   # ablation names etc.: unused slots, then gray
        out[m] = free.pop(0) if free else OTHER
    return out


def _label(m: str) -> str:
    return LABELS.get(m, m)


def _sorted_methods(methods) -> list[str]:
    return sorted(methods, key=lambda m: (METHOD_ORDER.index(m) if m in METHOD_ORDER else 99, m))


# ----------------------------------------------------------------- styling
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8, "savefig.dpi": 200, "savefig.bbox": "tight",
    })
    return plt


def _grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _pct(ax, axis: str = "y") -> None:
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: f"{100 * v:.0f}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def _ink_on(hex_color: str) -> str:
    """Text colour readable on a fill."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return INK if lum > 0.55 else "#ffffff"


def _ks(curves) -> list[str]:
    return sorted({k for m in curves.values() for k in m}, key=_k_order)


def default_k(runs) -> str | None:
    ks = sorted({k for m in runs.values() for k in m if k != "0"}, key=_k_order)
    return "50" if "50" in ks else (ks[0] if ks else ("0" if any(runs.values()) else None))


def _at_k(per_k: dict, k: str):
    """Value of a method at k; methods without k (only k=0) count at every k."""
    if k in per_k:
        return per_k[k]
    if list(per_k) == ["0"]:
        return per_k["0"]
    return None


# ----------------------------------------------------------------- charts
def _curve_axes(ax, curves, methods, colors, all_k, end_labels: bool = True) -> None:
    xs = list(range(len(all_k)))
    ends = []
    for m in methods:
        ks = curves.get(m)
        if not ks:
            continue
        c = colors[m]
        if list(ks) == ["0"]:                       # k-independent: horizontal reference line
            v = ks["0"]["mean"]
            ax.hlines(v, 0, len(all_k) - 1, color=c, lw=2, ls=(0, (4, 3)), label=f"{_label(m)} (no k)")
            ends.append((v, m, c))
            continue
        pts = [(xs[all_k.index(k)], v["mean"], v["std"]) for k, v in ks.items()]
        x, y, s = zip(*pts)
        ax.fill_between(x, [a - b for a, b in zip(y, s)], [a + b for a, b in zip(y, s)], color=c, alpha=0.12, lw=0)
        ax.plot(x, y, color=c, lw=2, marker="o", ms=5, mec=SURFACE, mew=1.2, label=_label(m))
        ends.append((y[-1], m, c))
    ax.set_xticks(xs, [("full" if k in ("full", "all") else f"k={k}") for k in all_k])
    ax.set_xlim(-0.2, len(all_k) - 1 + (0.9 if end_labels else 0.2))
    ax.set_ylim(0, 1)
    _pct(ax)
    _grid(ax)
    if end_labels and len(ends) <= 4:               # direct labels, nudged apart
        ends.sort()
        last = -1.0
        for v, m, c in ends:
            y = max(v, last + 0.045)
            last = y
            ax.annotate(_label(m), (len(all_k) - 1, v), xytext=(len(all_k) - 1 + 0.08, y),
                        color=INK2, fontsize=7.5, va="center",
                        arrowprops=dict(arrowstyle="-", color=c, lw=0.8) if abs(y - v) > 0.01 else None)


def chart_learning_curves(runs, out: Path, title: str) -> Path:
    plt = _plt()
    curves = learning_curves(runs)
    methods = _sorted_methods(curves)
    colors = method_colors(methods)
    all_k = _ks(curves)
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    _curve_axes(ax, curves, methods, colors, all_k, end_labels=False)
    ax.set_xlim(-0.2, len(all_k) - 0.8)
    ax.set_title(f"{title}: execution accuracy by number of target examples (k)", loc="left")
    ax.set_ylabel("execution accuracy (mean over seeds; band = ±1 std)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), handlelength=2.5)
    p = out / "learning_curves.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def chart_families(runs, out: Path, title: str) -> Path | None:
    plt = _plt()
    curves = learning_curves(runs)
    colors = method_colors(_sorted_methods(curves))
    panels = [(t, [m for m in ms if m in curves]) for t, ms in FAMILIES]
    panels = [(t, ms) for t, ms in panels if len(ms) >= 2]
    if not panels:
        return None
    all_k = _ks(curves)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4), sharey=True, squeeze=False)
    for ax, (t, ms) in zip(axes[0], panels):
        _curve_axes(ax, curves, ms, colors, all_k)
        ax.set_title(t, loc="left", fontsize=9)
        if len(ms) > 4:                             # otherwise lines are named at their ends
            ax.legend(loc="lower right", fontsize=7)
    axes[0][0].set_ylabel("execution accuracy")
    fig.suptitle(f"{title}: comparable methods side by side", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    p = out / "families.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def _heatmap(ax, rows: list[str], cols: list[str], vals: dict[tuple[str, str], float],
             cmap, vmin: float, vmax: float, fmt) -> Any:
    import numpy as np
    m = np.full((len(rows), len(cols)), np.nan)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            if (r, c) in vals:
                m[i, j] = vals[(r, c)]
    im = ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    from matplotlib.colors import to_hex
    for i in range(len(rows)):
        for j in range(len(cols)):
            if not np.isnan(m[i, j]):
                fill = to_hex(im.cmap(im.norm(m[i, j])))
                ax.text(j, i, fmt(m[i, j]), ha="center", va="center", fontsize=8, color=_ink_on(fill))
            else:
                ax.text(j, i, "–", ha="center", va="center", fontsize=8, color=INK2)
    ax.set_xticks(range(len(cols)), [c.replace("_", " ") for c in cols], rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), [_label(r) for r in rows])
    ax.set_xticks([x - 0.5 for x in range(1, len(cols))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color=SURFACE, lw=2)        # 2px surface gap between cells
    ax.tick_params(which="minor", length=0)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def chart_breakdown(runs, out: Path, title: str, k: str, key: str, name: str, what: str) -> Path | None:
    from matplotlib.colors import LinearSegmentedColormap
    plt = _plt()
    bt = bucket_table(runs, key)
    rows = [m for m in _sorted_methods(bt) if _at_k(bt[m], k) is not None]
    cols = sorted({b for m in rows for b in _at_k(bt[m], k)})
    if not rows or not cols:
        return None
    vals = {(m, b): v["mean"] for m in rows for b, v in _at_k(bt[m], k).items()}
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(1.2 * len(cols) + 2.6, 0.42 * len(rows) + 1.6))
    _heatmap(ax, rows, cols, vals, cmap, 0, 1, lambda v: f"{100 * v:.0f}")
    ax.set_title(f"{title}: execution accuracy (%) by {what}, k={k}", loc="left")
    p = out / f"{name}_k{k}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def chart_gain(runs, out: Path, title: str, k: str, reference: str) -> Path | None:
    from matplotlib.colors import LinearSegmentedColormap
    plt = _plt()
    bt = bucket_table(runs, "by_category")
    ref = _at_k(bt.get(reference, {}), k)
    if not ref:
        return None
    rows = [m for m in _sorted_methods(bt) if m != reference and _at_k(bt[m], k) is not None]
    cols = sorted(ref)
    if not rows:
        return None
    vals = {(m, c): ref[c]["mean"] - v["mean"] for m in rows for c, v in _at_k(bt[m], k).items() if c in ref}
    lim = max(0.1, max((abs(v) for v in vals.values()), default=0.1))
    cmap = LinearSegmentedColormap.from_list("div", [DIV_NEG, DIV_MID, DIV_POS])
    fig, ax = plt.subplots(figsize=(1.2 * len(cols) + 2.6, 0.42 * len(rows) + 1.8))
    _heatmap(ax, rows, cols, vals, cmap, -lim, lim, lambda v: f"{100 * v:+.0f}")
    ax.set_title(f"{title}: {_label(reference)} minus each method (points), k={k}\n"
                 f"blue = {_label(reference)} better, red = the other method better", loc="left")
    p = out / f"gain_vs_{reference}_k{k}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def chart_significance(runs, out: Path, title: str, reference: str) -> Path | None:
    plt = _plt()
    sig = significance(runs, reference)
    if not sig:
        return None
    by_k: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for key, v in sig.items():
        m, k = key.rsplit("@k", 1)
        by_k[k].append((m, v))
    ks = sorted(by_k, key=_k_order)
    colors = method_colors(_sorted_methods(runs))
    fig, axes = plt.subplots(1, len(ks), figsize=(4.2 * len(ks), 0.45 * max(len(v) for v in by_k.values()) + 1.8),
                             sharey=False, squeeze=False)
    for ax, k in zip(axes[0], ks):
        items = sorted(by_k[k], key=lambda mv: _sorted_methods([mv[0]] + METHOD_ORDER).index(mv[0]))
        for i, (m, v) in enumerate(items):
            lo, hi = v["ci95"]
            sigf = v.get("mcnemar_p_holm", 1) < 0.05
            ax.plot([lo, hi], [i, i], color=colors.get(m, OTHER), lw=2, solid_capstyle="round")
            ax.plot([v["diff"]], [i], "o", ms=7, color=colors.get(m, OTHER), mec=SURFACE, mew=1.2)
            ax.text(hi, i, f"  {100 * v['diff']:+.1f}{' *' if sigf else ''}", va="center", fontsize=7.5, color=INK2)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_yticks(range(len(items)), [_label(m) for m, _ in items])
        ax.invert_yaxis()
        _pct(ax, "x")
        _grid(ax, "x")
        ax.set_title("full" if k in ("full", "all") else f"k={k}", loc="left", fontsize=9)
        ax.set_xlabel("reference − method (points); right of 0 = reference better")
    fig.suptitle(f"{title}: each method vs. {_label(reference)}, with 95% bootstrap CI "
                 "(* = McNemar p<0.05 after Holm)", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    p = out / f"significance_vs_{reference}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def chart_errors(runs, out: Path, title: str) -> Path | None:
    plt = _plt()
    rows = []
    for m in _sorted_methods(runs):
        for k in sorted(runs[m], key=_k_order):
            errs = [s["errors"] for s in runs[m][k].values() if s.get("errors")]
            if not errs:
                continue
            shares = []
            for _, cats in ERROR_GROUPS:
                shares.append(sum(sum(e["categories"].get(c, 0) for c in cats) / max(e["n"], 1)
                                  for e in errs) / len(errs))
            rows.append((f"{_label(m)}, {'full' if k in ('full', 'all') else 'k=' + k}", shares))
    if not rows:
        return None
    colors = SLOTS[:len(ERROR_GROUPS) - 1] + [OTHER]
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(rows) + 1.9))
    for i, (_, shares) in enumerate(rows):
        left = 0.0
        for (lab, _), s, c in zip(ERROR_GROUPS, shares, colors):
            if s <= 0:
                continue
            ax.barh(i, s, left=left, color=c, height=0.62, edgecolor=SURFACE, linewidth=1.5,
                    label=lab if i == 0 else None)
            if s >= 0.06:
                ax.text(left + s / 2, i, f"{100 * s:.0f}", ha="center", va="center", fontsize=7.5,
                        color=_ink_on(c))
            left += s
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    _pct(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"{title}: where two-stage answers go wrong (share of test questions, mean over seeds)",
                 loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=lab) for (lab, _), c in zip(ERROR_GROUPS, colors)],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    p = out / "errors.png"
    fig.savefig(p)
    plt.close(fig)
    return p

# ----------------------------------------------------------------- plan side
GROUNDING = ("grounding_syntax", "grounding_exec", "grounding_unfaithful", "grounding_access",
             "grounding_unverifiable")


def _plan_rows(runs) -> list[tuple[str, str, float, float, int]]:
    """(method, k, plan accuracy, grounding accuracy, n) for runs with errors.json.

    plan accuracy     = predicted plan == gold plan (compared as leniently as results),
                        over questions the plan grammar covers
    grounding accuracy = query executes correctly, over questions whose plan was right
    """
    rows = []
    for m in _sorted_methods(runs):
        for k in sorted(runs[m], key=_k_order):
            errs = [s["errors"] for s in runs[m][k].values() if s.get("errors")]
            if not errs:
                continue
            pa, ga = [], []
            for e in errs:
                c = e["categories"]
                plan_ok = c.get("correct", 0) + sum(c.get(g, 0) for g in GROUNDING)
                covered = e["n"] - c.get("gold_outside_grammar", 0)
                pa.append(plan_ok / max(covered, 1))
                ga.append(c.get("correct", 0) / max(plan_ok, 1))
            rows.append((m, k, sum(pa) / len(pa), sum(ga) / len(ga), errs[0]["n"]))
    return rows


def chart_plan_vs_grounding(runs, out: Path, title: str) -> Path | None:
    """Is the plan right (stage 1, transferred from SQL), and when it is, does the
    customizer write a correct query (stage 2)?"""
    plt = _plt()
    import numpy as np
    rows = _plan_rows(runs)
    if not rows:
        return None
    labels = [f"{_label(m)}, {'full' if k in ('full', 'all') else 'k=' + k}" for m, k, *_ in rows]
    y = np.arange(len(rows))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(rows) + 1.9))
    series = [("plan correct (stage 1: intent)", 2, SLOTS[0], -h / 2),
              ("query correct when plan correct (stage 2: grounding)", 3, SLOTS[1], h / 2)]
    for lab, idx, c, off in series:
        vals = [r[idx] for r in rows]
        ax.barh(y + off, vals, h * 0.92, color=c, label=lab)
        for yi, v in zip(y, vals):
            ax.text(v + 0.01, yi + off, f"{100 * v:.0f}%", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    _pct(ax, "x")
    _grid(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"{title}: plan accuracy vs. grounding accuracy (mean over seeds)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    p = out / "plan_vs_grounding.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def chart_plan_components(runs, out: Path, title: str) -> Path | None:
    """Which parts of the plan the planner gets wrong (share of wrong plans that
    differ from the gold plan in that component; one plan can miss several)."""
    from matplotlib.colors import LinearSegmentedColormap
    plt = _plt()
    vals: dict[tuple[str, str], float] = {}
    rows = []
    for m in _sorted_methods(runs):
        comp: dict[str, float] = defaultdict(float)
        n_wrong = 0
        for ks in runs[m].values():
            for sd in ks.values():
                e = sd.get("errors")
                if not e:
                    continue
                c = e["categories"]
                n_wrong += c.get("plan_error", 0) + c.get("lucky_plan_wrong", 0)
                for key, v in e.get("plan_error_components", {}).items():
                    comp[key] += v
        if n_wrong:
            rows.append(m)
            for key, v in comp.items():
                vals[(m, key)] = v / n_wrong
    if not rows:
        return None
    cols = sorted({c for _, c in vals}, key=lambda c: -sum(v for (r, cc), v in vals.items() if cc == c))
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 2.8, 0.45 * len(rows) + 1.8))
    _heatmap(ax, rows, cols, vals, cmap, 0, 1, lambda v: f"{100 * v:.0f}")
    ax.set_title(f"{title}: which plan parts are wrong (% of wrong plans, all k and seeds)", loc="left")
    p = out / "plan_components.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def chart_ranking(runs, out: Path, title: str, k: str) -> Path | None:
    """Every method at one k, best first: the quickest read of a smoke test or an
    ablation config (methods without k are shown at k=0)."""
    plt = _plt()
    curves = learning_curves(runs)
    items = [(m, _at_k(v, k)) for m, v in curves.items()]
    items = sorted([(m, v) for m, v in items if v], key=lambda mv: -mv[1]["mean"])
    if not items:
        return None
    colors = method_colors(_sorted_methods(curves))
    fig, ax = plt.subplots(figsize=(7.5, 0.4 * len(items) + 1.4))
    for i, (m, v) in enumerate(items):
        ax.barh(i, v["mean"], 0.62, color=colors.get(m, OTHER),
                xerr=v["std"] if v["std"] > 0 else None, error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
        ax.text(v["mean"] + v["std"] + 0.01, i, f"{100 * v['mean']:.1f}%", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(items)), [_label(m) for m, _ in items])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    _pct(ax, "x")
    _grid(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"{title}: execution accuracy at k={k}, best first", loc="left")
    p = out / f"ranking_k{k}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# rows: plan hidden / shown; columns: no examples / picked by question / picked by plan
PLAN_EXAMPLE_GRID = [["zero_shot", "ex_by_question", "ex_by_plan"],
                     ["plan_only", "plan+ex_by_question", "plan+ex_by_plan"]]


def chart_plan_vs_examples(runs, out: Path, title: str, k: str) -> Path | None:
    """Does the gain come from the plan or from the examples? (mql_plan_vs_examples)"""
    from matplotlib.colors import LinearSegmentedColormap
    plt = _plt()
    curves = learning_curves(runs)
    rows, cols = ["plan hidden", "plan shown"], ["no examples", "examples picked\nby question",
                                                  "examples picked\nby plan"]
    vals = {}
    for r, names in zip(rows, PLAN_EXAMPLE_GRID):
        for c, m in zip(cols, names):
            v = _at_k(curves.get(m, {}), k)
            if v:
                vals[(r, c)] = v["mean"]
    if len(vals) < 4:
        return None
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    _heatmap(ax, rows, cols, vals, cmap, 0, 1, lambda v: f"{100 * v:.1f}%")
    ax.set_xticks(range(len(cols)), cols, rotation=0, ha="center")
    ax.set_title(f"{title}: plan vs. examples, k={k}\n"
                 "columns: which examples are shown; rows: is the plan in the prompt", loc="left")
    p = out / f"plan_vs_examples_k{k}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def chart_languages(all_runs: dict[str, Any], out: Path, k: str) -> Path | None:
    plt = _plt()
    import numpy as np
    langs = list(all_runs)
    curves = {lang: learning_curves(r) for lang, r in all_runs.items()}
    methods = _sorted_methods({m for c in curves.values() for m in c})
    methods = [m for m in methods if any(_at_k(curves[lang].get(m, {}), k) for lang in langs)]
    if not methods or len(langs) < 2:
        return None
    lang_colors = SLOTS[:3] if len(langs) <= 3 else SLOTS[:len(langs)]
    w = 0.8 / len(langs)
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(methods) + 2), 4.2))
    x = np.arange(len(methods))
    for j, lang in enumerate(langs):
        ys = [(_at_k(curves[lang].get(m, {}), k) or {}).get("mean", np.nan) for m in methods]
        es = [(_at_k(curves[lang].get(m, {}), k) or {}).get("std", 0) for m in methods]
        es = [e if e > 0 else np.nan for e in es]          # no whisker for single-seed methods
        ax.bar(x + (j - (len(langs) - 1) / 2) * w, ys, w * 0.92, yerr=es, color=lang_colors[j], label=lang,
               edgecolor=SURFACE, linewidth=1, error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
    ax.set_xticks(x, [_label(m) for m in methods], rotation=25, ha="right")
    ax.set_ylim(0, 1)
    _pct(ax)
    _grid(ax)
    ax.set_title(f"Execution accuracy by target language, k={k} (error bar = ±1 std over seeds)", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    p = out / f"languages_k{k}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# ----------------------------------------------------------------- entry
def make_charts(run_dirs: list[str], out_dir: str, k: str | None = None,
                reference: str | None = "two_stage_lora") -> list[Path]:
    out = Path(out_dir)
    made: list[Path] = []
    all_runs: dict[str, Any] = {}
    for rd in run_dirs:
        runs = load_runs(rd)
        if not runs:
            continue
        name = Path(rd).name
        all_runs[re.sub(r"_(main|limit\d+)", "", name)] = runs
        d = out / name if len(run_dirs) > 1 else out
        d.mkdir(parents=True, exist_ok=True)
        kk = k or default_k(runs)
        title = name.replace("_main", "").replace("_limit", " smoke, n=").upper()
        if kk:
            made.append(chart_ranking(runs, d, title, kk))
        if len(runs) <= len(SLOTS):             # beyond 8 lines a curve chart is unreadable
            made.append(chart_learning_curves(runs, d, title))
        made.append(chart_families(runs, d, title))
        if kk:
            made.append(chart_breakdown(runs, d, title, kk, "by_category", "category", "dataset category"))
            made.append(chart_breakdown(runs, d, title, kk, "by_bucket", "structure", "structure type"))
        ref = reference if reference in runs else None
        if ref:
            if kk:
                made.append(chart_gain(runs, d, title, kk, ref))
            made.append(chart_significance(runs, d, title, ref))
        made.append(chart_errors(runs, d, title))
        made.append(chart_plan_vs_grounding(runs, d, title))
        made.append(chart_plan_components(runs, d, title))
        if kk:
            made.append(chart_plan_vs_examples(runs, d, title, kk))
    if len(all_runs) > 1:
        out.mkdir(parents=True, exist_ok=True)
        kk = k or default_k(next(iter(all_runs.values())))
        if kk:
            made.append(chart_languages(all_runs, out, kk))
    return [p for p in made if p]
