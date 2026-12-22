"""Config-driven experiment runner.

    nl2xq prepare --config configs/mql_main.json   # SFT data + LoRA configs + train script
    nl2xq run     --config configs/mql_main.json   # predictions + evaluation
    nl2xq report  --runs runs/mql_main              # learning curves, buckets, significance

Layout: ``runs/<exp>/<method>/k<k>/s<seed>/{preds,eval}.jsonl, metrics.json,
errors.json, usage.json``.  Every string in a method spec may use ``{k}``,
``{seed}``, ``{lang}``, ``{exp}`` placeholders (e.g. adapter paths).
See ``configs/`` for complete examples and the README for the schema.
"""
from __future__ import annotations

import copy
import json
import shlex
import time
from pathlib import Path
from typing import Any

from nl2xq.data.examples import Example, load_examples, read_jsonl, write_jsonl
from nl2xq.data.schema import Schema, load_schemas
from nl2xq.eval.error_analysis import analyse
from nl2xq.eval.metrics import GoldCache, evaluate, records_to_dicts, summarize
from nl2xq.langs.base import Executor
from nl2xq.llm.client import AdapterMissing, LLMClient, make_client
from nl2xq.methods.base import Method, Prediction
from nl2xq.methods.baselines import DirectLoRA, QuestionSimFewShot, SeqFT, SQLPivot, ZeroShot
from nl2xq.methods.customizer import (LoRACustomizer, RuleCustomizer, TemplateCustomizer,
                                      templates_for_training)
from nl2xq.methods.pipeline import TwoStage, attach_gold_plans
from nl2xq.methods.planner import Planner
from nl2xq.methods.self_consistency import SelfConsistency, budget_samples
from nl2xq.progress import log
from nl2xq.selection import select_k
from nl2xq.templates.library import TemplateLibrary
from nl2xq.training.sft_data import customizer_records, direct_records, planner_records, sql_records

LORA_TYPES = {"direct_lora", "seq_ft"}


# ================================================================ factories
def resolve_env(v: Any) -> Any:
    """``"env:NAME"`` or ``"env:NAME|default"`` -> value of the environment
    variable (so passwords and hosts stay out of the config files)."""
    import os
    if isinstance(v, dict):
        return {k: resolve_env(x) for k, x in v.items()}
    if isinstance(v, list):
        return [resolve_env(x) for x in v]
    if isinstance(v, str) and v.startswith("env:"):
        name, _, default = v[4:].partition("|")
        val = os.environ.get(name, default if "|" in v else None)
        if val is None:
            raise KeyError(f"environment variable {name} is not set (config value {v!r})")
        return val
    return v


def build_executor(spec: dict[str, Any], schemas: dict[str, Schema]) -> Executor:
    spec = resolve_env(spec)
    t = spec["type"]
    if t == "mongo":
        import pymongo
        from nl2xq.langs.mql import MongoExecutor
        return MongoExecutor(pymongo.MongoClient(spec.get("uri", "mongodb://localhost:27017")), spec.get("db_map"))
    if t == "mongomock":
        from nl2xq.data.validate_es import load_documents, mongomock_client
        from nl2xq.langs.mql import MongoExecutor
        return MongoExecutor(mongomock_client(load_documents(spec["docs"])))
    if t == "es":
        from elasticsearch import Elasticsearch
        from nl2xq.langs.es import ElasticsearchExecutor
        kw = {k: spec[k] for k in ("api_key", "verify_certs", "request_timeout") if k in spec}
        if spec.get("basic_auth"):
            kw["basic_auth"] = tuple(spec["basic_auth"])
        return ElasticsearchExecutor(Elasticsearch(spec.get("hosts", "http://localhost:9200"), **kw),
                                     spec.get("prefix_db", False),
                                     default_index=spec.get("default_index"))
    if t == "es_memory":
        from nl2xq.data.validate_es import load_documents
        from nl2xq.langs.es_engine import InMemoryES, InMemoryESExecutor
        return InMemoryESExecutor(InMemoryES(load_documents(spec["docs"]), schemas),
                                  spec.get("default_index"))
    if t == "neo4j":
        from nl2xq.langs.cypher import Neo4jExecutor
        db_map = {k: tuple(v) for k, v in spec.get("db_map", {}).items()}
        auth = tuple(spec["auth"]) if spec.get("auth") else None
        return Neo4jExecutor(spec.get("uri"), auth, db_map,  # type: ignore[arg-type]
                             demo_aliases=spec.get("demo_aliases", False))
    if t == "sqlite":
        from nl2xq.langs.sql import SQLiteExecutor
        return SQLiteExecutor(spec["db_dir"])
    if t == "sparql":
        from nl2xq.langs.sparql import RDFLibExecutor
        return RDFLibExecutor(spec["graphs"])
    raise ValueError(f"unknown executor {t}")


def _fmt(obj: Any, **kw: Any) -> Any:
    if isinstance(obj, str):
        try:
            return obj.format(**kw)
        except (KeyError, IndexError):
            return obj
    if isinstance(obj, dict):
        return {k: _fmt(v, **kw) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_fmt(v, **kw) for v in obj]
    return obj


class Context:
    def __init__(self, cfg: dict[str, Any], base_dir: Path):
        self.cfg = cfg
        self.base = base_dir
        d = cfg["data"]
        self.language = cfg["language"]
        self.train = load_examples(self._p(d["train"]))
        self.test = load_examples(self._p(d["test"]))
        if cfg.get("limit_test"):
            self.test = self.test[: cfg["limit_test"]]
        self.schemas = load_schemas(str(self._p(d["schemas"]))) if d.get("schemas") else {}
        self.sql_pool: list[tuple[str, str, str]] = []
        if d.get("sql_pool"):     # jsonl rows {question, tables, sql}
            self.sql_pool = [(r["question"], r["tables"], r["sql"]) for r in read_jsonl(self._p(d["sql_pool"]))]
        self._executor: Executor | None = None
        self._clients: dict[str, LLMClient] = {}
        self._libs: dict[str, TemplateLibrary] = {}
        self._check_schemas(d.get("schemas"), cfg.get("max_missing_schema", 0.05))
        attach_gold_plans(self.train, self.schemas)

    def _check_schemas(self, path: str | None, max_missing: float) -> None:
        """Prompts of examples whose database has no schema read "(schema not
        available)"; training or evaluating on many of those is wasted GPU time."""
        if not path:
            return
        for split, exs in (("train", self.train), ("test", self.test)):
            miss = [e for e in exs if e.db_id not in self.schemas]
            if not miss:
                continue
            share = len(miss) / len(exs)
            dbs = sorted({e.db_id or "(empty database name)" for e in miss})
            msg = (f"{len(miss)}/{len(exs)} {split} examples have no schema in {path} "
                   f"(databases: {', '.join(dbs[:5])}{' ...' if len(dbs) > 5 else ''}). "
                   "The schema file must cover the databases of both train and test files "
                   "(for Cypher: merge the --schemas-out files of both loads).")
            if share > max_missing:
                raise ValueError(msg + f" Over max_missing_schema={max_missing}; fix the data or raise "
                                       "that config value.")
            log.warning(msg)

    def _local(self, spec: dict[str, Any]) -> dict[str, Any]:
        """``"backend_override": "hf"`` in the config runs every OpenAI-compatible
        client that names a ``base_model`` (a self-hosted server) in-process instead: the base model is
        ``base_model`` and the LoRA adapter is ``adapter`` (resolved against the
        config directory). External APIs (e.g. DeepSeek) are left alone."""
        target = self.cfg.get("backend_override")
        if not target or spec.get("backend") != "openai" or "base_model" not in spec:
            return spec
        out: dict[str, Any] = {"backend": target, "model": spec["base_model"]}
        if spec.get("adapter"):
            out["adapter"] = str(self._p(spec["adapter"]))
        out.update(self.cfg.get("backend_options", {}))
        return out

    def _p(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else self.base / q

    @property
    def executor(self) -> Executor:
        if self._executor is None:
            spec = dict(self.cfg["executor"])
            for key in ("docs", "db_dir", "graphs"):
                if isinstance(spec.get(key), str):
                    spec[key] = str(self._p(spec[key]))
            self._executor = build_executor(spec, self.schemas)
        return self._executor

    def client(self, spec: dict[str, Any]) -> LLMClient:
        spec = self._local(spec)
        key = json.dumps(spec, sort_keys=True)
        if key not in self._clients:
            self._clients[key] = make_client(spec)
        return self._clients[key]

    def pool(self, k: int | str, seed: int, strategy: str) -> list[Example]:
        if k in ("full", "all"):
            return list(self.train)
        if int(k) == 0:
            return []
        return select_k(self.train, int(k), self.schemas, strategy, seed)

    def library(self, examples: list[Example], key: str) -> TemplateLibrary:
        if key not in self._libs:
            self._libs[key] = TemplateLibrary.build(examples, self.schemas)
        return self._libs[key]


def build_method(spec: dict[str, Any], ctx: Context, k: int | str, seed: int, run_dir: Path) -> Method:
    lang = ctx.language
    t = spec["type"]
    strategy = spec.get("selection", ctx.cfg.get("selection", "diverse"))
    pool = ctx.pool(k, seed, strategy)
    if t in ("zero_shot", "direct_lora", "seq_ft"):
        cls = {"zero_shot": ZeroShot, "direct_lora": DirectLoRA, "seq_ft": SeqFT}[t]
        return cls(lang, ctx.client(spec["client"]))
    if t == "fewshot_qsim":
        return QuestionSimFewShot(lang, ctx.client(spec["client"]), pool,
                                  n_shots=spec.get("n_shots", 5), same_db_first=spec.get("same_db_first", False))
    if t == "sql_pivot":
        return SQLPivot(lang, ctx.client(spec["client"]), ctx.sql_pool, n_shots=spec.get("n_shots", 3))
    if t == "self_consistency":
        base = build_method(spec["base"], ctx, k, seed, run_dir)
        n = spec.get("n_samples", 8)
        if isinstance(n, str) and n.startswith("match:"):
            ref = run_dir.parent.parent.parent / n.split(":", 1)[1] / f"k{k}" / f"s{seed}" / "preds.jsonl"
            if not ref.exists():
                raise FileNotFoundError(f"budget reference {ref} missing: run that method first")
            tgt = [r["extra"].get("gen_tokens", 0) for r in read_jsonl(ref)]
            probe = base.sample(ctx.test[: min(50, len(ctx.test))], ctx.schemas)   # type: ignore[attr-defined]
            per = sum(t for c in probe for _, t in c) / max(len(probe), 1)
            n = budget_samples(sum(tgt) / max(len(tgt), 1), per, spec.get("max_samples", 32))
        return SelfConsistency(base, ctx.executor, n_samples=int(n), temperature=spec.get("temperature", 0.7),
                               seed=seed)  # type: ignore[arg-type]
    if t == "two_stage":
        planner = None
        if not spec.get("oracle_plans"):
            ps = spec["planner"]
            planner = Planner(ctx.client(ps["client"]), cot=ps.get("cot", True), n_samples=ps.get("n_samples", 1),
                              temperature=ps.get("temperature", 0.6))
        cs = spec["customizer"]
        ctype = cs["type"]
        lib = None
        n_tpl = cs.get("n_templates", 4 if ctype == "template" else 0)
        # examples come from the k-example pool only: at k=0 there are none
        # ("library_from": "full" is the explicit all-training-data ablation)
        src = ctx.train if cs.get("library_from", "pool") == "full" else pool
        if n_tpl and src and cs.get("retrieve_by", "plan") == "plan":
            lib = ctx.library(src, f"{cs.get('library_from', 'pool')}-{k}-{seed}-{strategy}")
        extra = {"retrieve_by": cs.get("retrieve_by", "plan"), "pool": src, "show_plan": cs.get("show_plan", True)}
        if ctype == "template":
            cust = TemplateCustomizer(lang, ctx.client(cs["client"]), lib, n_tpl, **extra)
        elif ctype == "lora":
            cust = LoRACustomizer(lang, ctx.client(cs["client"]), lib, n_tpl, **extra)
        elif ctype == "rule":
            cust = RuleCustomizer(lang)
        else:
            raise ValueError(ctype)
        fb = build_method(spec["fallback"], ctx, k, seed, run_dir) if spec.get("fallback") else None
        cached = _reuse_plans(spec["plans_from"], run_dir, k, seed) if spec.get("plans_from") else None
        return TwoStage(lang, planner, cust, oracle_plans=spec.get("oracle_plans", False),
                        fallback=fb, n_custom=spec.get("n_custom", 1),  # type: ignore[arg-type]
                        executor=ctx.executor if spec.get("n_custom", 1) > 1 else None, cached_plans=cached)
    raise ValueError(f"unknown method type {t}")


def _reuse_plans(method: str, run_dir: Path, k: Any, seed: int) -> dict[str, dict[str, Any]]:
    """Planner outputs of another method of the same experiment (same seed; the
    planner does not depend on k), so ablations that only change stage 2 see
    exactly the same plans and the planner runs once. Questions without a saved
    plan are planned again."""
    root = run_dir.parent.parent.parent / method
    dirs = [root / f"k{k}" / f"s{seed}"] + sorted(p for p in root.glob(f"k*/s{seed}") if p.parent.name != f"k{k}")
    out: dict[str, dict[str, Any]] = {}
    for d in dirs:
        for f in (d / "preds.jsonl", d / PARTIAL_PREDS):
            if f.exists():
                for r in read_jsonl(f):
                    ex = r.get("extra") or {}
                    if "plan" in ex and r["id"] not in out:
                        out[r["id"]] = ex
    if out:
        log.info(f"reusing {len(out)} plans of {method} (seed {seed})")
    else:
        log.warning(f"no saved plans of {method} for seed {seed}: the planner runs for this method")
    return out


def _needs_k(spec: dict[str, Any]) -> bool:
    t = spec["type"]
    if t == "self_consistency":
        return _needs_k(spec["base"])
    if t == "two_stage":
        cs = spec["customizer"]
        return cs["type"] == "lora" or bool(cs.get("n_templates", 4 if cs["type"] == "template" else 0))
    return t in LORA_TYPES or t == "fewshot_qsim"


# ===================================================================== run
def balanced_subset(examples: list[Example], n: int) -> list[Example]:
    """``n`` test examples spread evenly over categories (round robin in file
    order), so a quick run sees every category."""
    by_cat: dict[str, list[Example]] = {}
    for e in examples:
        by_cat.setdefault(str(e.meta.get("category") or ""), []).append(e)
    queues = [list(v) for _, v in sorted(by_cat.items())]
    out: list[Example] = []
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop(0))
    keep = {e.id for e in out}
    return [e for e in examples if e.id in keep]


def _k_arg(v: Any) -> Any:
    return int(v) if str(v).isdigit() else str(v)


def run(config: str | Path, only: list[str] | None = None, overwrite: bool = False,
        ks: list[Any] | None = None, seeds: list[int] | None = None, limit: int | None = None) -> Path:
    """Run the config's methods. ``ks`` / ``seeds`` restrict which k and seed
    values run (methods without k always run at k=0); ``limit`` evaluates a
    category-balanced subset of the test set and writes to ``<name>_limit<N>``
    so quick results never mix with full ones."""
    cfg_path = Path(config)
    cfg = json.loads(cfg_path.read_text())
    base = Path(cfg.get("base_dir", "."))
    ctx = Context(cfg, base)
    out_name = cfg["name"]
    if limit:
        ctx.test = balanced_subset(ctx.test, limit)
        out_name += f"_limit{limit}"
        log.info(f"quick run: {len(ctx.test)} test questions, results in runs/{out_name}")
    out_root = base / cfg.get("out_dir", "runs") / out_name
    want_k = {str(_k_arg(k)) for k in ks} if ks else None
    want_seed = set(seeds) if seeds else None
    gold = GoldCache(ctx.executor)
    missing: list[str] = []
    for spec in cfg["methods"]:
        name = spec["name"]
        if only and name not in only:
            continue
        ks = spec.get("ks", cfg.get("ks", [0])) if _needs_k(spec) else [0]
        inner_t = spec["base"]["type"] if spec["type"] == "self_consistency" else spec["type"]
        if inner_t in LORA_TYPES or inner_t == "fewshot_qsim" or (
                inner_t == "two_stage" and (spec.get("base", spec))["customizer"]["type"] == "lora"):
            ks = [k for k in ks if k != 0]
        if want_k is not None and _needs_k(spec):
            ks = [k for k in ks if str(k) in want_k]
        seeds = spec.get("seeds", cfg.get("seeds", [0]))
        if want_seed is not None:
            seeds = [x for x in seeds if x in want_seed]
        for k in ks:
            for seed in seeds:
                d = out_root / name / f"k{k}" / f"s{seed}"
                if (d / "metrics.json").exists() and not overwrite:
                    continue
                d.mkdir(parents=True, exist_ok=True)
                t_run = time.time()
                s = _fmt(copy.deepcopy(spec), k=k, seed=seed, lang=ctx.language, exp=cfg["name"])
                try:
                    preds, usage = _predict_resumable(f"{name} k={k} seed={seed}", s, ctx, k, seed, d,
                                                      overwrite, cfg.get("checkpoint_every", 25))
                except AdapterMissing as e:          # train it, then run the same command again
                    log.warning(f"skipping {name} k={k} seed={seed}: {e}")
                    missing.append(f"{name} k={k} seed={seed}: {e}")
                    continue
                write_jsonl(d / "preds.jsonl", preds)
                recs = evaluate(ctx.test, preds, ctx.executor, ctx.schemas, gold)
                write_jsonl(d / "eval.jsonl", records_to_dicts(recs))
                m = summarize(recs)
                m.update({"method": name, "type": spec["type"], "k": k, "seed": seed})
                (d / "metrics.json").write_text(json.dumps(m, indent=2))
                (d / "usage.json").write_text(json.dumps(
                    {**usage, "gen_tokens_per_example":
                     sum(p.extra.get("gen_tokens", 0) for p in preds) / max(len(preds), 1)}, indent=2))
                if any("plan" in p.extra for p in preds):
                    ea = analyse(ctx.test, preds, recs, ctx.schemas)
                    (d / "errors.json").write_text(json.dumps(ea, indent=2))
                for f in (PARTIAL_PREDS, PARTIAL_USAGE):        # the run is complete
                    (d / f).unlink(missing_ok=True)
                print(f"[{name} k={k} seed={seed}] ex_acc={m['ex_acc']:.3f} (n={m['n_gold_ok']}) "
                      f"in {(time.time() - t_run) / 60:.1f} min", flush=True)
    if missing:
        log.warning(f"{len(missing)} run(s) skipped because their adapter is not trained:\n  "
                    + "\n  ".join(missing))
    return out_root


def reanalyse(config: str | Path, runs_dir: str | Path) -> list[Path]:
    """Recompute ``errors.json`` (plan vs grounding analysis) of finished runs from
    their saved ``preds.jsonl`` and ``eval.jsonl``: no model, no database."""
    from dataclasses import fields

    from nl2xq.eval.metrics import EvalRecord
    cfg = json.loads(Path(config).read_text())
    ctx = Context(cfg, Path(cfg.get("base_dir", ".")))
    by_id = {e.id: e for e in ctx.test}
    names = {f.name for f in fields(EvalRecord)}
    out = []
    for ev in sorted(Path(runs_dir).glob("*/k*/s*/eval.jsonl")):
        d = ev.parent
        preds = [Prediction(r["id"], r.get("query", ""), r.get("extra") or {}) for r in read_jsonl(d / "preds.jsonl")]
        if not any("plan" in p.extra for p in preds):
            continue
        recs = [EvalRecord(**{k: v for k, v in r.items() if k in names}) for r in read_jsonl(ev)]
        exs = [by_id[r.id] for r in recs if r.id in by_id]
        if len(exs) < len(recs):
            log.warning(f"{d}: {len(recs) - len(exs)} questions not in this config's test set, left out")
        keep = {e.id for e in exs}
        ea = analyse(exs, [p for p in preds if p.id in keep], [r for r in recs if r.id in keep], ctx.schemas)
        (d / "errors.json").write_text(json.dumps(ea, indent=2))
        c = ea["categories"]
        log.info(f"{d}: correct {c.get('correct', 0)}, correct but plan differs {c.get('lucky_plan_wrong', 0)}, "
                 f"plan error {c.get('plan_error', 0) + c.get('plan_unparseable', 0)} (n={ea['n']})")
        out.append(d / "errors.json")
    return out


PARTIAL_PREDS, PARTIAL_USAGE = "preds.partial.jsonl", "usage.partial.json"


def _usage_dict(u: Any) -> dict[str, int]:
    return {"calls": u.calls, "prompt_tokens": u.prompt_tokens, "generated_tokens": u.generated_tokens}


def _predict_resumable(label: str, s: dict[str, Any], ctx: Context, k: Any, seed: int, d: Path,
                       overwrite: bool, every: int) -> tuple[list[Prediction], dict[str, int]]:
    """Predict the test set ``every`` questions at a time, appending each chunk
    to ``preds.partial.jsonl``. A run that was stopped continues with the
    questions it has no prediction for yet. Token usage is this run's own
    (clients are shared between runs), saved alongside."""
    from nl2xq.progress import Progress
    part, upath = d / PARTIAL_PREDS, d / PARTIAL_USAGE
    if overwrite:
        part.unlink(missing_ok=True)
        upath.unlink(missing_ok=True)
    test_ids = {e.id for e in ctx.test}
    done: dict[str, Prediction] = {}
    if part.exists():
        for r in read_jsonl(part):
            if r["id"] in test_ids:
                done[r["id"]] = Prediction(r["id"], r.get("query", ""), r.get("extra") or {})
    prev = json.loads(upath.read_text()) if done and upath.exists() else {}
    todo = [e for e in ctx.test if e.id not in done]
    if done:
        log.info(f"=== {label}: resuming, {len(done)} questions already done, {len(todo)} left")
    else:
        log.info(f"=== {label}: start ({len(todo)} test questions)")
    method = build_method(s, ctx, k, seed, d)
    u0 = _usage_dict(method.usage())
    prog = Progress(len(ctx.test), label, every=0, unit="questions", initial=len(done),
                    announce=False)
    t0 = time.time()
    usage = dict(prev)
    with open(part, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), max(1, every)):
            chunk = todo[i:i + every]
            for p in method.predict(chunk, ctx.schemas):
                f.write(json.dumps(p.to_dict(), ensure_ascii=False, default=str) + "\n")
                done[p.id] = p
            f.flush()
            cur = _usage_dict(method.usage())
            usage = {key: prev.get(key, 0) + cur[key] - u0[key] for key in cur}
            upath.write_text(json.dumps(usage))
            rate = (cur["generated_tokens"] - u0["generated_tokens"]) / max(time.time() - t0, 1e-6)
            prog.update(len(chunk), f"{rate:.0f} tokens/s")
    return [done[e.id] for e in ctx.test if e.id in done], usage


# ================================================================= prepare
ROLES = ("sql", "planner", "direct", "seq_ft", "customizer")


class AdapterJob:
    """One LoRA adapter to train: where its data goes, how to build it, and the
    LoRA config (``nl2xq.training.lora.LoRAConfig`` fields)."""

    def __init__(self, role: str, train_file: Path, lora: dict[str, Any], build, k: Any = None,
                 seed: int = 0, served_name: str | None = None, method: str | None = None):
        self.role, self.train_file, self.lora, self._build = role, train_file, lora, build
        self.k, self.seed, self.served_name, self.method = k, seed, served_name, method

    @property
    def adapter(self) -> str:
        return self.lora["output_dir"]

    def build(self) -> int:
        """Write the SFT jsonl; returns the number of records."""
        self.train_file.parent.mkdir(parents=True, exist_ok=True)
        recs = self._build()
        write_jsonl(self.train_file, recs)
        cfile = self.train_file.with_suffix(".lora.json")
        cfile.write_text(json.dumps(self.lora, indent=2))
        return len(recs)

    def __repr__(self) -> str:
        return (f"AdapterJob({self.role}, method={self.method}, k={self.k}, seed={self.seed}, "
                f"adapter={self.adapter})")


def adapter_jobs(config: str | Path | dict[str, Any]) -> list[AdapterJob]:
    """Every adapter referenced by an experiment config (nothing is written)."""
    cfg = config if isinstance(config, dict) else json.loads(Path(config).read_text())
    base = Path(cfg.get("base_dir", "."))
    ctx = Context(cfg, base)
    tr = cfg.get("training", {})
    out = base / tr.get("data_dir", f"runs/{cfg['name']}/sft")
    lora_defaults = tr.get("lora", {})
    jobs: list[AdapterJob] = []
    written: set[str] = set()

    def lora(train_file: Path, out_dir: str, init: str | None, seed: int, model: str) -> dict[str, Any]:
        c = {"base_model": model, "train_file": str(train_file), "output_dir": out_dir, "seed": seed,
             **lora_defaults}
        if init:
            c["init_adapter"] = init
        return c

    for key, role in (("sql_data", "sql"), ("planner_data", "planner")):
        target = tr.get(f"{role}_adapter")
        if tr.get(key) and target:
            def build(role=role, key=key):
                exs = load_examples(base / tr[key])
                sch = load_schemas(str(base / tr["sql_schemas"])) if tr.get("sql_schemas") else {}
                return (planner_records(exs, sch, tr.get("planner_cot", True)) if role == "planner"
                        else sql_records(exs, sch))
            f = out / f"{role}.jsonl"
            model = tr.get(f"{role}_model", lora_defaults.get("base_model", ""))
            jobs.append(AdapterJob(role, f, lora(f, target, None, 0, model), build,
                                   served_name=Path(target).name))
            written.add(target)

    # planners named by a method but not by the training block (e.g. the
    # no-CoT planner of the ablations); trained on the same SQL corpus
    for spec in cfg["methods"]:
        inner = spec["base"] if spec["type"] == "self_consistency" else spec
        ps = inner.get("planner") if inner["type"] == "two_stage" else None
        adapter = ((ps or {}).get("client") or {}).get("adapter")
        if not adapter or adapter in written or not tr.get("planner_data"):
            continue
        written.add(adapter)
        use_cot = ps.get("cot", True)

        def build_planner(use_cot=use_cot):
            exs = load_examples(base / tr["planner_data"])
            sch = load_schemas(str(base / tr["sql_schemas"])) if tr.get("sql_schemas") else {}
            return planner_records(exs, sch, use_cot)
        f = out / f"planner_{Path(adapter).name}.jsonl"
        model = ps["client"].get("base_model") or ps["client"].get("model")
        jobs.append(AdapterJob("planner", f, lora(f, adapter, None, 0, model), build_planner,
                               served_name=Path(adapter).name, method=spec["name"]))

    for spec in cfg["methods"]:
        t = spec["type"]
        inner = spec["base"] if t == "self_consistency" else spec
        it = inner["type"]
        role = ("seq_ft" if it == "seq_ft" else "direct" if it in LORA_TYPES else
                "customizer" if it == "two_stage" and inner["customizer"]["type"] == "lora" else None)
        if role is None:
            continue
        ks = [k for k in inner.get("ks", cfg.get("ks", [])) if k != 0]
        for k in ks:
            for seed in inner.get("seeds", cfg.get("seeds", [0])):
                s = _fmt(copy.deepcopy(inner), k=k, seed=seed, lang=ctx.language, exp=cfg["name"])
                client = s["client"] if role in ("direct", "seq_ft") else s["customizer"]["client"]
                adapter = client.get("adapter")
                if not adapter or adapter in written:
                    continue
                written.add(adapter)
                strategy = s.get("selection", cfg.get("selection", "diverse"))
                model = client.get("base_model") or client.get("model")
                init = None
                if role == "seq_ft":
                    init = tr.get("sql_adapter")
                    if not init:
                        raise ValueError("seq_ft needs training.sql_adapter (stage-1 NL->SQL adapter)")
                # seq-FT stage 2 trains on the same records as direct LoRA, under its own file
                # name so the two .lora.json configs do not overwrite each other
                f = out / f"{ctx.language}_{Path(adapter).name}.jsonl"   # unique per adapter

                def build(role=role, k=k, seed=seed, strategy=strategy, s=s):
                    pool = ctx.pool(k, seed, strategy)
                    if role in ("direct", "seq_ft"):
                        return direct_records(pool, ctx.schemas)
                    nt = s["customizer"].get("n_templates", 0)
                    tf = templates_for_training(ctx.library(pool, f"pool-{k}-{seed}-{strategy}"),
                                                ctx.schemas, nt) if nt else None
                    return customizer_records(pool, ctx.schemas, tf)
                jobs.append(AdapterJob(role, f, lora(f, adapter, init, seed, model), build, k, seed,
                                       client.get("model"), spec["name"]))
    return jobs


def find_job(config: str | Path | dict[str, Any], role: str, k: Any = None, seed: int = 0,
             method: str | None = None) -> AdapterJob:
    """The adapter of ``role`` (sql | planner | direct | seq_ft | customizer) for
    k/seed; ``method`` (the method name in the config) picks between several
    adapters of the same role, e.g. in the ablation config."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    jobs = adapter_jobs(config)
    for j in jobs:
        if j.role == role and (role in ("sql", "planner") or (str(j.k) == str(k) and j.seed == seed)) \
                and (method is None or j.method == method):
            return j
    have = sorted({(j.role, str(j.method), str(j.k), j.seed) for j in jobs})
    raise KeyError(f"no {role} adapter for k={k}, seed={seed} in this config; available: {have}")


def prepare(config: str | Path) -> Path:
    """Write SFT jsonl files, LoRA configs and ``train_all.sh`` for every adapter
    referenced by the config (direct LoRA / sequential FT / LoRA customizer,
    plus the stage-1 SQL and planner adapters). The SQL adapter comes first
    because sequential FT starts from it."""
    cfg = json.loads(Path(config).read_text())
    base = Path(cfg.get("base_dir", "."))
    out = base / cfg.get("training", {}).get("data_dir", f"runs/{cfg['name']}/sft")
    out.mkdir(parents=True, exist_ok=True)
    cmds = []
    for j in adapter_jobs(cfg):
        j.build()
        cmds.append(f"python -m nl2xq.training.lora --config "
                    f"{shlex.quote(str(j.train_file.with_suffix('.lora.json')))}")
    script = out / "train_all.sh"
    script.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + "\n".join(cmds) + "\n")
    script.chmod(0o755)
    return script
