import logging

from nl2xq import progress


def test_progress_lines(caplog, monkeypatch):
    t = [1000.0]
    monkeypatch.setattr(progress.time, "time", lambda: t[0])
    monkeypatch.setattr(progress.log, "propagate", True)
    with caplog.at_level(logging.INFO, logger="nl2xq"):
        p = progress.Progress(700, "generate [planner_cot]", every=60)
        for _ in range(10):          # 10 prompts in 30 s: below the interval, no line
            t[0] += 3
            p.update(1)
        t[0] += 40                   # 70 s after start: one line with an ETA
        p.update(10, "25 tokens/s")
        t[0] += 1
        p.update(680)                # finished: final line regardless of the interval
    msgs = [r.getMessage() for r in caplog.records]
    assert msgs[0] == "generate [planner_cot]: 700 prompts"
    assert msgs[1].startswith("generate [planner_cot]: 20/700 prompts, 1m10s elapsed, ~") and "25 tokens/s" in msgs[1]
    assert msgs[2] == "generate [planner_cot]: 700/700 prompts, 1m11s elapsed"
    assert len(msgs) == 3


def test_setup_logging_is_idempotent():
    progress.setup_logging()
    progress.setup_logging()
    assert sum(getattr(h, "_nl2xq", False) for h in progress.log.handlers) == 1
