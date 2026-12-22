import json

from conftest import MOVIES

from nl2xq.data.examples import Example, save_examples
from nl2xq.data.schema import infer_from_documents
from nl2xq.eval.report import load_runs, markdown
from nl2xq.experiments.runner import prepare, run

TRAIN = [
    ("titles after 2000", "db.movies.find({year: {$gt: 2000}}, {title: 1, _id: 0})"),
    ("count good movies", "db.movies.countDocuments({rating: {$gte: 7}})"),
    ("movies per genre", "db.movies.aggregate([{$unwind: '$genres'}, {$group: {_id: '$genres', n: {$sum: 1}}}])"),
    ("best movie", "db.movies.find({}, {title: 1, _id: 0}).sort({rating: -1}).limit(1)"),
]
TEST = [
    ("How many movies were released after 2000?", "db.movies.countDocuments({year: {$gt: 2000}})"),
    ("Average rating per genre", "db.movies.aggregate([{$unwind: '$genres'}, {$group: {_id: '$genres', a: {$avg: '$rating'}}}])"),
    ("Top 2 movies by rating", "db.movies.find({}, {title: 1, _id: 0}).sort({rating: -1}).limit(2)"),
]


def setup(tmp_path):
    docs = tmp_path / "docs" / "cine"
    docs.mkdir(parents=True)
    (docs / "movies.json").write_text(json.dumps(MOVIES))
    save_examples(tmp_path / "train.jsonl", [Example(f"tr{i}", q, m, "mql", "cine") for i, (q, m) in enumerate(TRAIN)])
    save_examples(tmp_path / "test.jsonl", [Example(f"te{i}", q, m, "mql", "cine") for i, (q, m) in enumerate(TEST)])
    (tmp_path / "schemas.json").write_text(json.dumps(
        {"cine": infer_from_documents("cine", {"movies": MOVIES}).to_dict()}))
    planner = {"backend": "mock", "rules": [
        ["How many", "<think>count</think>\nPLAN:\nFROM movies\nWHERE year > 2000\nSELECT COUNT(*)"],
        ["Average", "PLAN:\nFROM movies\nGROUP BY genres\nSELECT genres, AVG(rating)"],
        ["Top 2", "PLAN:\nFROM movies\nSELECT title\nORDER BY rating DESC\nLIMIT 2"]]}
    direct = {"backend": "mock", "rules": [
        ["How many", "```\ndb.movies.countDocuments({year: {$gt: 2000}})\n```"],
        ["Average", "```\ndb.movies.aggregate([{$group: {_id: '$genres', a: {$avg: '$rating'}}}])\n```"]],
        "reply": "db.movies.find({}).limit(2)"}
    cfg = {
        "name": "toy", "language": "mql", "base_dir": str(tmp_path), "seeds": [0, 1], "ks": [0, 2, "full"],
        "data": {"train": "train.jsonl", "test": "test.jsonl", "schemas": "schemas.json"},
        "executor": {"type": "mongomock", "docs": "docs"},
        "methods": [
            {"name": "zero_shot", "type": "zero_shot", "client": direct},
            {"name": "fewshot", "type": "fewshot_qsim", "n_shots": 2, "client": direct},
            {"name": "two_stage_rule", "type": "two_stage", "planner": {"client": planner},
             "customizer": {"type": "rule", "n_templates": 0}},
            {"name": "sc", "type": "self_consistency", "n_samples": "match:two_stage_rule", "ks": [0],
             "base": {"type": "zero_shot", "client": direct}},
            {"name": "direct_lora", "type": "direct_lora", "ks": [2],
             "client": {"backend": "mock", "reply": "db.movies.find({})", "model": "base-model",
                        "adapter": "adapters/direct_{lang}_k{k}_s{seed}"}},
        ],
        "training": {"lora": {"epochs": 3}},
    }
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    return tmp_path / "cfg.json"


def test_run_report_prepare(tmp_path):
    cfg = setup(tmp_path)
    root = run(cfg)
    runs = load_runs(root)
    assert set(runs) == {"zero_shot", "fewshot", "two_stage_rule", "sc", "direct_lora"}
    assert set(runs["fewshot"]) == {"2", "full"} and set(runs["zero_shot"]) == {"0"}
    ts = runs["two_stage_rule"]["0"][0]["metrics"]
    assert ts["ex_acc"] == 1.0 and set(ts["by_bucket"]) == {"flat", "array"}
    assert runs["zero_shot"]["0"][0]["metrics"]["ex_acc"] == 1 / 3
    assert runs["two_stage_rule"]["0"][0]["errors"]["categories"] == {"correct": 3}
    md = markdown(root, reference="two_stage_rule")
    assert "zero_shot@k0" in md and "Structural buckets" in md
    script = prepare(cfg)
    lines = script.read_text().splitlines()
    assert sum("nl2xq.training.lora" in l for l in lines) == 2        # k=2 x 2 seeds
    lora_cfg = json.loads((script.parent / "mql_direct_mql_k2_s1.lora.json").read_text())
    assert lora_cfg["output_dir"] == "adapters/direct_mql_k2_s1" and lora_cfg["epochs"] == 3


def test_find_job_builds_one_adapter(tmp_path):
    import pytest
    from nl2xq.experiments.runner import adapter_jobs, find_job
    cfg = setup(tmp_path)
    d = json.loads(cfg.read_text())
    d["methods"].append({"name": "seq_ft", "type": "seq_ft", "ks": [2],
                         "client": {"backend": "mock", "reply": "x", "model": "base-model",
                                    "adapter": "adapters/seqft_{lang}_k{k}_s{seed}"}})
    d["training"]["sql_adapter"] = "adapters/sql_stage1"
    cfg.write_text(json.dumps(d))
    roles = sorted((j.role, str(j.k), j.seed) for j in adapter_jobs(cfg))
    assert roles == [("direct", "2", 0), ("direct", "2", 1), ("seq_ft", "2", 0), ("seq_ft", "2", 1)]
    job = find_job(cfg, "seq_ft", 2, 1)
    assert job.lora["init_adapter"] == "adapters/sql_stage1" and not job.train_file.exists()
    assert job.build() == 2 and job.train_file.exists()
    assert json.loads(job.train_file.with_suffix(".lora.json").read_text())["output_dir"] == "adapters/seqft_mql_k2_s1"
    direct = find_job(cfg, "direct", 2, 1)
    assert direct.train_file != job.train_file             # no clash between the two configs
    with pytest.raises(KeyError, match="available"):
        find_job(cfg, "direct", 50, 0)


def test_planner_adapter_named_only_by_a_method(tmp_path):
    """The no-CoT planner of the ablations is trainable through find_job."""
    from nl2xq.experiments.runner import find_job
    cfg = setup(tmp_path)
    d = json.loads(cfg.read_text())
    plans = tmp_path / "plans.jsonl"
    plans.write_text(json.dumps({"id": "spider-0", "question": "How many heads?", "query": "SELECT count(*) FROM head",
                                 "language": "sql", "db_id": "d", "meta": {"gold_plan": "FROM head\nSELECT COUNT(*)",
                                                                           "cot": "Entities: head"}}) + "\n")
    d["training"].update({"planner_data": str(plans), "planner_adapter": "adapters/planner_cot"})
    d["methods"].append({"name": "planner_nocot+rule", "type": "two_stage", "ks": [0],
                         "planner": {"client": {"backend": "mock", "reply": "x", "model": "m",
                                                "adapter": "adapters/planner_nocot"}, "cot": False},
                         "customizer": {"type": "rule", "n_templates": 0}})
    cfg.write_text(json.dumps(d))
    main = find_job(cfg, "planner")
    nocot = find_job(cfg, "planner", method="planner_nocot+rule")
    assert main.adapter == "adapters/planner_cot" and nocot.adapter == "adapters/planner_nocot"
    assert nocot.build() == 1
    rec = json.loads(nocot.train_file.read_text())
    assert "<think>" not in rec["messages"][-1]["content"]
    assert main.build() == 1 and "<think>" in json.loads(main.train_file.read_text())["messages"][-1]["content"]


def test_interrupted_run_resumes(tmp_path, monkeypatch):
    """A run stopped mid-way keeps its saved predictions and only predicts the rest."""
    import pytest
    from nl2xq.experiments import runner
    cfg = setup(tmp_path)
    d = json.loads(cfg.read_text())
    d["checkpoint_every"] = 1
    cfg.write_text(json.dumps(d))
    seen: list[str] = []
    real = runner.build_method

    class Stop(Exception):
        pass

    def build(*a, fail_after=None, **kw):
        m = real(*a, **kw)
        orig = m.predict

        def predict(exs, schemas):
            if fail_after is not None and len(seen) >= fail_after:
                raise Stop()
            seen.extend(e.id for e in exs)
            return orig(exs, schemas)
        m.predict = predict
        return m

    monkeypatch.setattr(runner, "build_method", lambda *a, **kw: build(*a, fail_after=2, **kw))
    with pytest.raises(Stop):
        run(cfg, only=["zero_shot"])
    rd = tmp_path / "runs" / "toy" / "zero_shot" / "k0" / "s0"
    assert seen == ["te0", "te1"] and not (rd / "metrics.json").exists()
    assert len((rd / "preds.partial.jsonl").read_text().splitlines()) == 2
    used_before = json.loads((rd / "usage.partial.json").read_text())["calls"]
    assert used_before == 2

    seen.clear()
    monkeypatch.setattr(runner, "build_method", lambda *a, **kw: build(*a, **kw))
    run(cfg, only=["zero_shot"])
    assert seen[:1] == ["te2"]                       # seed 0 resumed with the last question only
    assert (rd / "metrics.json").exists() and not (rd / "preds.partial.jsonl").exists()
    assert len((rd / "preds.jsonl").read_text().splitlines()) == 3
    assert json.loads((rd / "usage.json").read_text())["calls"] == 3   # 2 saved + 1 new, not cumulative
    u1 = json.loads((tmp_path / "runs/toy/zero_shot/k0/s1/usage.json").read_text())
    assert u1["calls"] == 3                          # seed 1 counts only its own calls


def test_missing_schemas_fail_loudly(tmp_path):
    import pytest
    from nl2xq.experiments.runner import Context
    cfg = setup(tmp_path)
    d = json.loads(cfg.read_text())
    (tmp_path / "other_schemas.json").write_text(json.dumps({}))
    d["data"]["schemas"] = "other_schemas.json"
    with pytest.raises(ValueError, match="have no schema"):
        Context(d, tmp_path)
    Context(json.loads(cfg.read_text()), tmp_path)        # complete schema file: fine


def test_run_selected_k_seed_and_limit(tmp_path):
    from nl2xq.experiments.runner import balanced_subset
    cfg = setup(tmp_path)
    run(cfg, only=["zero_shot", "fewshot"], ks=["2"], seeds=[1])
    root = tmp_path / "runs" / "toy"
    runs = sorted(str(p.parent.relative_to(root)) for p in root.rglob("metrics.json"))
    assert runs == ["fewshot/k2/s1", "zero_shot/k0/s1"]     # zero_shot has no k: runs at k=0

    run(cfg, only=["zero_shot"], seeds=[0], limit=2)
    quick = tmp_path / "runs" / "toy_limit2" / "zero_shot" / "k0" / "s0"
    assert json.loads((quick / "metrics.json").read_text())["n"] == 2
    assert not (root / "zero_shot" / "k0" / "s0").exists()  # full results untouched

    exs = [Example(f"e{i}", "q", "db.m.find({})", "mql", "d", {"category": c})
           for i, c in enumerate(["a", "a", "a", "b", "b", "c"])]
    sub = balanced_subset(exs, 4)
    assert sorted(e.meta["category"] for e in sub) == ["a", "a", "b", "c"]


def test_reanalyse_rewrites_errors_json(tmp_path):
    from nl2xq.experiments.runner import reanalyse
    cfg = setup(tmp_path)
    root = run(cfg, only=["two_stage_rule"])
    f = root / "two_stage_rule" / "k0" / "s0" / "errors.json"
    f.unlink()
    assert f in reanalyse(cfg, root)
    e = json.loads(f.read_text())
    assert e["categories"] == {"correct": 3} and e["plan_exact"] == 3


def test_plan_vs_examples_ablations(tmp_path):
    """Plan hidden / examples by question reuse the reference plans; k=0 has no examples."""
    cfg_path = setup(tmp_path)
    cfg = json.loads(cfg_path.read_text())
    planner = cfg["methods"][2]["planner"]
    cust = {"type": "template", "n_templates": 2, "client": {"backend": "mock", "rules": [
        ["Plan:", "```\ndb.movies.countDocuments({year: {$gt: 2000}})\n```"]],
        "reply": "```\ndb.movies.find({})\n```"}}
    cfg["methods"] = [
        {"name": "ref", "type": "two_stage", "ks": [2], "planner": planner, "customizer": cust},
        {"name": "plan_only", "type": "two_stage", "planner": planner, "plans_from": "ref",
         "customizer": {**cust, "n_templates": 0}},
        {"name": "ex_by_question", "type": "two_stage", "ks": [2], "planner": planner, "plans_from": "ref",
         "customizer": {**cust, "retrieve_by": "question", "show_plan": False}},
        {"name": "tpl_k0", "type": "two_stage", "ks": [0], "planner": planner, "plans_from": "ref",
         "customizer": cust},
    ]
    cfg["seeds"] = [0]
    cfg_path.write_text(json.dumps(cfg))
    root = run(cfg_path)
    preds = {m: [json.loads(l) for l in (root / m / k / "s0" / "preds.jsonl").read_text().splitlines()]
             for m, k in [("ref", "k2"), ("plan_only", "k0"), ("ex_by_question", "k2"), ("tpl_k0", "k0")]}
    assert not any(p["extra"].get("plan_reused") for p in preds["ref"])
    for m in ("plan_only", "ex_by_question", "tpl_k0"):
        assert all(p["extra"].get("plan_reused") for p in preds[m])
        assert [p["extra"]["plan"] for p in preds[m]] == [p["extra"]["plan"] for p in preds["ref"]]
    # the plan-hidden prompt has no "Plan:", so the mock gives its default answer
    assert all(p["query"] == "db.movies.find({})" for p in preds["ex_by_question"])


def test_customizer_prompt_variants():
    from nl2xq.data.examples import Example
    from nl2xq.llm.client import MockClient
    from nl2xq.methods.customizer import TemplateCustomizer
    pool = [Example("a", "titles of drama movies", "db.movies.find({genres: 'Drama'}, {title: 1})", "mql", "cine",
                    {"gold_plan": "FROM movies\nWHERE genres = 'Drama'\nSELECT title"}),
            Example("b", "count all users", "db.users.countDocuments({})", "mql", "cine")]
    ex = Example("t", "titles of comedy movies", "", "mql", "cine")
    c = TemplateCustomizer("mql", MockClient(lambda m, i: ""), None, 1, retrieve_by="question", pool=pool)
    user = c.build_prompt(ex, None, "FROM movies", None)[-1]["content"]
    assert "drama movies" in user and "Plan:\nFROM movies" in user and "plan: FROM movies" in user
    c.show_plan = False
    user = c.build_prompt(ex, None, "FROM movies", None)[-1]["content"]
    assert "drama movies" in user and "Plan" not in user and "plan:" not in user


def test_template_customizer_has_no_examples_at_k0(tmp_path):
    """k=0 means no target examples: the template library is not filled from the training set."""
    from nl2xq.experiments.runner import Context, build_method
    cfg = json.loads(setup(tmp_path).read_text())
    ctx = Context(cfg, tmp_path)
    spec = {"type": "two_stage", "planner": cfg["methods"][2]["planner"],
            "customizer": {"type": "template", "n_templates": 4, "client": {"backend": "mock", "reply": ""}}}
    assert build_method(spec, ctx, 0, 0, tmp_path / "r").customizer.library is None
    assert build_method(spec, ctx, 2, 0, tmp_path / "r").customizer.library is not None
    full = {**spec, "customizer": {**spec["customizer"], "library_from": "full"}}
    assert build_method(full, ctx, 0, 0, tmp_path / "r").customizer.library is not None
