import json
from pathlib import Path

import pytest

from nl2xq.experiments.runner import _needs_k

KNOWN = {"zero_shot", "fewshot_qsim", "direct_lora", "seq_ft", "sql_pivot", "self_consistency", "two_stage"}


@pytest.mark.parametrize("path", sorted(Path(__file__).parent.parent.glob("configs/*.json")))
def test_config_shape(path):
    cfg = json.loads(path.read_text())
    assert {"name", "language", "data", "executor", "methods"} <= set(cfg)
    names = [m["name"] for m in cfg["methods"]]
    assert len(names) == len(set(names))
    for m in cfg["methods"]:
        assert m["type"] in KNOWN
        _needs_k(m)
        if m.get("n_samples", "").__str__().startswith("match:"):
            assert m["n_samples"].split(":", 1)[1] in names
