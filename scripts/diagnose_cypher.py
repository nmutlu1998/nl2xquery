"""Why are Cypher scores low? One report to paste back.

    python scripts/diagnose_cypher.py                       # zero_shot, first finished run
    python scripts/diagnose_cypher.py --method direct_lora --show 8
    python scripts/diagnose_cypher.py --no-exec             # only read the saved results

Reads ``runs/cypher_main/<method>/k*/s0/eval.jsonl`` and ``preds.jsonl`` and prints:

1. where questions are lost: gold query fails / prediction fails / both run but
   the results differ / correct, overall and per database
2. the most common error messages (gold and prediction separately)
3. per database: can the demo server be reached, how long does a query take
4. a few "ran but wrong" cases with both queries and their first result rows,
   live from the server, to see whether the comparison or the model is at fault

Also written to ``outputs/cypher_diagnosis.txt``.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cypher_main.json")
    ap.add_argument("--runs", default="runs/cypher_main")
    ap.add_argument("--method", default="zero_shot")
    ap.add_argument("--show", type=int, default=5, help="ran-but-wrong cases to print")
    ap.add_argument("--no-exec", action="store_true", help="do not contact the database")
    a = ap.parse_args()

    buf = io.StringIO()
    with redirect_stdout(Tee(sys.stdout, buf)):
        report(a)
    out = Path("outputs/cypher_diagnosis.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(buf.getvalue())
    print(f"\n(saved to {out})")


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)


def report(a) -> None:
    from nl2xq.data.examples import load_examples, read_jsonl
    from nl2xq.eval.execution import gold_is_ordered, results_match, safe_execute, to_table
    from nl2xq.experiments.runner import build_executor
    from nl2xq.data.schema import load_schemas

    cfg = json.loads(Path(a.config).read_text())
    runs = sorted(Path(a.runs).glob(f"{a.method}/k*/s0/eval.jsonl"))
    if not runs:
        print(f"no finished run for {a.method} under {a.runs}: try --method with one of",
              sorted({p.parent.parent.parent.name for p in Path(a.runs).glob('*/k*/s0/eval.jsonl')}))
        return
    d = runs[0].parent
    test = {e.id: e for e in load_examples(cfg["data"]["test"])}
    ev = list(read_jsonl(d / "eval.jsonl"))
    preds = {r["id"]: r for r in read_jsonl(d / "preds.jsonl")}
    print(f"=== {d}  ({len(ev)} questions)")

    def bucket(r):
        if not r["gold_exec_ok"]:
            return "gold fails"
        if not r["pred_exec_ok"]:
            return "prediction fails"
        return "correct" if r["correct"] else "ran, results differ"

    tot = collections.Counter(bucket(r) for r in ev)
    print("\n--- 1. where questions are lost")
    for k in ("correct", "ran, results differ", "prediction fails", "gold fails"):
        print(f"  {k:22s} {tot[k]:5d}  ({100 * tot[k] / max(len(ev), 1):.0f}%)")
    empty_pred = sum(1 for r in ev if not (preds.get(r["id"], {}).get("query") or "").strip())
    print(f"  (empty predictions: {empty_pred})")

    by_db: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in ev:
        by_db[test[r["id"]].db_id if r["id"] in test else "?"][bucket(r)] += 1
    print("\n  per database: n  correct  differ  pred-fails  gold-fails")
    for db, c in sorted(by_db.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"  {db[:40]:40s} {sum(c.values()):4d} {c['correct']:7d} {c['ran, results differ']:7d}"
              f" {c['prediction fails']:10d} {c['gold fails']:10d}")

    print("\n--- 2. most common error messages")
    for label, pick in (("gold", lambda r: not r["gold_exec_ok"]),
                        ("prediction", lambda r: r["gold_exec_ok"] and not r["pred_exec_ok"])):
        msgs = collections.Counter(_short(r.get("error", "")) for r in ev if pick(r))
        print(f"  {label}:")
        for m, n in msgs.most_common(6):
            print(f"    {n:4d}  {m}")

    if a.no_exec:
        return
    schemas = load_schemas(cfg["data"]["schemas"]) if cfg["data"].get("schemas") else {}
    ex = build_executor(cfg["executor"], schemas)

    print("\n--- 3. database reachability (RETURN 1)")
    for db in sorted(by_db):
        t0 = time.time()
        o = safe_execute(ex, "RETURN 1 AS ok", db)
        print(f"  {db[:40]:40s} {'ok ' if o.ok else 'FAIL'} {1000 * (time.time() - t0):6.0f} ms"
              + ("" if o.ok else f"  {_short(o.error)}"))

    print(f"\n--- 4. ran but wrong: {a.show} cases, live results (first 3 rows)")
    wrong = [r for r in ev if bucket(r) == "ran, results differ" and r["id"] in test][: a.show]
    for r in wrong:
        e = test[r["id"]]
        pq = preds.get(r["id"], {}).get("query", "")
        g, p = safe_execute(ex, e.query, e.db_id), safe_execute(ex, pq, e.db_id)
        print(f"\n  [{e.db_id}] {e.question}")
        print(f"  GOLD: {_one(e.query)}")
        print(f"  PRED: {_one(pq)}")
        for lab, o in (("gold", g), ("pred", p)):
            if not o.ok:
                print(f"    {lab} rows: ERROR {_short(o.error)}")
                continue
            cols, rows = to_table(o.rows)
            print(f"    {lab} rows: {len(rows)}  columns {cols[:6]}  first {rows[:3]}")
        if g.ok and p.ok:
            ordered = gold_is_ordered("cypher", e.query)
            print(f"    match now: {results_match(g.rows, p.rows, ordered, True)} (ordered={ordered})")


def _short(s: str, n: int = 110) -> str:
    s = " ".join(str(s).split())
    for cut in ("{code:", "neo4j execution failed: "):
        s = s.replace(cut, "")
    return s[:n]


def _one(q: str, n: int = 220) -> str:
    return " ".join(q.split())[:n]


if __name__ == "__main__":
    main()
