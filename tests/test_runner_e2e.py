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
    lora_cfg = json.loads((script.parent / "direct_mql_diverse_k2_s1.lora.json").read_text())
    assert lora_cfg["output_dir"] == "adapters/direct_mql_k2_s1" and lora_cfg["epochs"] == 3
