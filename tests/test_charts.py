import json
import random

import pytest

pytest.importorskip("matplotlib")

from nl2xq.eval.charts import make_charts, method_colors  # noqa: E402

CATS = ["simple", "aggregation", "join", "nested"]
BUCKETS = ["flat", "array", "nested"]


def _write_runs(root, lang_bias=0.0, seed=0):
    rnd = random.Random(seed)
    base = {"zero_shot": 0.2, "fewshot_qsim": 0.35, "sql_pivot": 0.3, "self_consistency": 0.3,
            "two_stage_template": 0.4, "direct_lora": 0.45, "seq_ft": 0.5, "two_stage_lora": 0.55}
    for m, b in base.items():
        ks = ["0"] if m in ("zero_shot", "fewshot_qsim", "sql_pivot", "self_consistency") else ["0", "50", "200", "full"]
        for k in ks:
            for s in ([0] if ks == ["0"] else [0, 1, 2]):
                d = root / m / f"k{k}" / f"s{s}"
                d.mkdir(parents=True)
                lift = {"0": 0, "50": .1, "200": .15, "full": .2}[k]
                ev = []
                for i in range(60):
                    p = min(.95, b + lift + lang_bias + rnd.uniform(-.03, .03))
                    ev.append({"id": f"q{i}", "correct": rnd.random() < p, "category": CATS[i % 4],
                               "bucket": BUCKETS[i % 3]})
                acc = sum(e["correct"] for e in ev) / len(ev)

                def grp(key, names):
                    return {n: {"ex_acc": sum(e["correct"] for e in ev if e[key] == n) /
                                max(1, sum(e[key] == n for e in ev))} for n in names}
                (d / "metrics.json").write_text(json.dumps({
                    "ex_acc": acc, "by_category": grp("category", CATS), "by_bucket": grp("bucket", BUCKETS)}))
                (d / "eval.jsonl").write_text("\n".join(json.dumps(e) for e in ev))
                if m.startswith("two_stage"):
                    n_ok = sum(e["correct"] for e in ev)
                    rest = len(ev) - n_ok
                    cats = {"correct": n_ok, "plan_error": rest // 2, "grounding_exec": rest // 4,
                            "grounding_access": rest - rest // 2 - rest // 4}
                    (d / "errors.json").write_text(json.dumps({"n": len(ev), "categories": cats,
                                                               "share_of_errors": {"plan": .5, "grounding": .5},
                                                               "plan_error_components": {"where": rest // 3,
                                                                                         "group_by": rest // 5,
                                                                                         "sort": 1}}))


def test_charts_single_and_multi(tmp_path):
    for i, lang in enumerate(["mql_main", "es_main", "cypher_main"]):
        _write_runs(tmp_path / "runs" / lang, lang_bias=-0.05 * i, seed=i)
    made = make_charts([str(tmp_path / "runs" / "mql_main")], str(tmp_path / "one"))
    names = {p.name for p in made}
    assert {"learning_curves.png", "families.png", "category_k50.png", "structure_k50.png",
            "gain_vs_two_stage_lora_k50.png", "significance_vs_two_stage_lora.png", "errors.png",
            "ranking_k50.png", "plan_vs_grounding.png", "plan_components.png"} <= names
    made = make_charts([str(tmp_path / "runs" / n) for n in ["mql_main", "es_main", "cypher_main"]],
                       str(tmp_path / "all"), k="200", reference="direct_lora")
    assert (tmp_path / "all" / "languages_k200.png").exists()
    assert (tmp_path / "all" / "es_main" / "gain_vs_direct_lora_k200.png").exists()
    assert all(p.stat().st_size > 1000 for p in made)


def test_charts_smoke_folder(tmp_path):
    """A --limit run folder (one k, one seed) still gets its charts."""
    _write_runs(tmp_path / "mql_main_limit100")
    for d in (tmp_path / "mql_main_limit100").glob("*/k*"):
        if d.name not in ("k0", "k50"):
            import shutil
            shutil.rmtree(d)
    made = make_charts([str(tmp_path / "mql_main_limit100")], str(tmp_path / "out"))
    assert {"ranking_k50.png", "plan_vs_grounding.png"} <= {p.name for p in made}


def test_method_colors_stable():
    assert method_colors(["zero_shot"])["zero_shot"] == method_colors(
        ["zero_shot", "direct_lora", "two_stage_lora"])["zero_shot"]


def test_plan_vs_examples_chart(tmp_path):
    root = tmp_path / "mql_plan_vs_examples"
    acc = {"zero_shot": "0", "ex_by_question": "50", "ex_by_plan": "50", "plan_only": "0",
           "plan+ex_by_question": "50", "plan+ex_by_plan": "50"}
    for i, (m, k) in enumerate(acc.items()):
        d = root / m / f"k{k}" / "s0"
        d.mkdir(parents=True)
        ev = [{"id": f"q{j}", "correct": j % (i + 2) == 0} for j in range(20)]
        (d / "metrics.json").write_text(json.dumps({"ex_acc": sum(e["correct"] for e in ev) / 20}))
        (d / "eval.jsonl").write_text("\n".join(json.dumps(e) for e in ev))
    made = make_charts([str(root)], str(tmp_path / "out"), k="50", reference="plan+ex_by_plan")
    assert "plan_vs_examples_k50.png" in {p.name for p in made}
