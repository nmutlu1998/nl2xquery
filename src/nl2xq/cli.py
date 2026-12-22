"""Command-line entry point: ``nl2xq <command> ...`` (or ``python -m nl2xq.cli``)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _dump(obj, path: str | None) -> None:
    txt = json.dumps(obj, indent=2, ensure_ascii=False, default=str)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(txt)
    else:
        print(txt)


def cmd_load(a):
    from nl2xq.data.examples import save_examples
    from nl2xq.data.loaders import load_es_m2q2, load_m2q2, load_text2cypher
    from nl2xq.data.examples import load_examples
    if a.dataset == "m2q2":
        exs, schemas = load_m2q2(a.input, a.db_id, a.id_prefix or "m2q2-"), {}
    elif a.dataset == "es":
        mql = load_examples(a.pair_with) if a.pair_with else None
        exs, schemas = load_es_m2q2(a.input, a.db_id, mql, a.id_prefix or "es-"), {}
        if mql:
            print(f"paired with MQL by question: {sum(1 for e in exs if e.meta.get('mql_id'))}/{len(exs)}")
    else:
        exs, schemas = load_text2cypher(a.input, a.alias_source, a.id_prefix or "t2c-")
        ss = getattr(load_text2cypher, "schema_stats", {})
        if ss:
            print(f"schema text taken from --alias-source for rows without one: {ss}")
        st = dict(getattr(load_text2cypher, "alias_stats", {}))
        if st.get("no_schema"):
            print(f"{st['no_schema']}/{len(exs)} rows have no schema text (flagged no_schema; "
                  "audit-cypher removes them)")
        st.pop("no_schema", None)
        if st:
            n_db = sum(1 for e in exs if e.db_id and not e.db_id.startswith("schema-"))
            print(f"database alias: {n_db}/{len(exs)} rows; how matched: {st}")
    save_examples(a.output, exs)
    if Path(a.input).is_dir():
        from collections import Counter
        from nl2xq.data.loaders import read_category_dir
        print("per category:", dict(sorted(Counter(e.meta.get("category") for e in exs).items())))
        if getattr(read_category_dir, "conflicts", 0):
            print(f"note: {read_category_dir.conflicts} rows had a category column that differs "
                  "from their file name; the file name was used")
    if schemas and a.schemas_out:
        _dump({k: v.to_dict() for k, v in schemas.items()}, a.schemas_out)
    print(f"{len(exs)} examples -> {a.output}")


def cmd_infer_schema(a):
    from nl2xq.data.schema import from_es_mapping, infer_from_documents
    from nl2xq.data.validate_es import load_documents
    if a.es_mappings:
        maps = json.loads(Path(a.es_mappings).read_text())     # {db_id: {index: mapping}}
        out = {db: from_es_mapping(db, m).to_dict() for db, m in maps.items()}
    else:
        docs = load_documents(a.docs)
        out = {db: infer_from_documents(db, colls).to_dict() for db, colls in docs.items()}
    _dump(out, a.output)


def cmd_split(a):
    from nl2xq.data.examples import load_examples, save_examples
    from nl2xq.data.split import group_key_fn, group_split, leakage_report
    exs = load_examples(a.input)
    ratios = dict(zip(("train", "dev", "test"), map(float, a.ratios.split(","))))
    res = group_split(exs, ratios, a.seed, group_key_fn(a.group_by, a.coarse), a.max_group_frac)
    out = Path(a.out_dir)
    for s, rows in res.splits.items():
        save_examples(out / f"{s}.jsonl", rows)
    rep = {"sizes": res.sizes(), "leakage": leakage_report(res.splits)}
    _dump(rep, str(out / "split_report.json"))
    print(json.dumps(rep, indent=2))


def cmd_decontaminate(a):
    from nl2xq.data.examples import load_examples, save_examples
    from nl2xq.data.split import decontaminate, leakage_report
    train, test = load_examples(a.train), load_examples(a.test)
    kept, rep = decontaminate(train, test, a.level)
    save_examples(a.output, kept)
    rep["leakage_after"] = leakage_report({"train": kept, "test": test})
    _dump(rep, a.report)
    print(json.dumps(rep, indent=2))


def cmd_audit(a):
    from nl2xq.data.audit_cypher import audit, clean, export_manual_sample
    from nl2xq.data.examples import load_examples, save_examples
    from nl2xq.data.schema import load_schemas
    exs = load_examples(a.input)
    schemas = load_schemas(a.schemas) if a.schemas else {}
    ex = None
    if a.neo4j_uri:
        from nl2xq.langs.cypher import Neo4jExecutor
        ex = Neo4jExecutor(a.neo4j_uri, tuple(a.neo4j_auth.split(":", 1)) if a.neo4j_auth else None)
    res = audit(exs, schemas, ex)
    save_examples(a.clean_out, clean(exs, res))
    if a.sample_out:
        export_manual_sample(a.sample_out, exs, res, a.per_flag, a.n_unflagged, a.seed)
    _dump(res.summary(len(exs)), a.report)


def cmd_refill_test(a):
    import random
    from nl2xq.data.examples import load_examples, save_examples
    from nl2xq.data.refill import calibrate, eligible, llm_categorize, refill
    test, pool = load_examples(a.test), load_examples(a.pool)
    labeled = [e for e in test if e.meta.get("category")]
    rep: dict = {}
    if a.categorizer == "llm":
        from nl2xq.llm.client import make_client
        client = make_client(json.loads(a.client))
        defs = json.loads(Path(a.definitions).read_text()) if a.definitions else None
        kw = {"shots_per_category": a.shots, "definitions": defs}
        if a.calibrate:
            rep["calibration"] = calibrate(labeled, client, a.calibrate, a.seed, **kw)
            print("labeller agreement with existing test labels:",
                  json.dumps({k: rep["calibration"][k] for k in ("n", "agreement", "per_category")}, indent=2))
        todo, _ = eligible(test, [e for e in pool if not e.meta.get("category")], not a.allow_no_db)
        random.Random(a.seed).shuffle(todo)
        todo = todo[: a.label_max]
        labels = llm_categorize(todo, labeled, client, seed=a.seed, **kw)
        for e in todo:
            if labels.get(e.id):
                e.meta["category"] = labels[e.id]
                e.meta["category_source"] = "llm"
        rep["labelled"] = {"n": len(todo), "usable": sum(1 for v in labels.values() if v)}
    new_test, rest, r = refill(test, pool, a.target, a.seed, not a.allow_no_db)
    rep.update(r)
    save_examples(a.test_out, new_test)
    save_examples(a.train_out, rest)
    _dump(rep, a.report)
    print(json.dumps({k: rep[k] for k in ("categories", "skipped", "moved", "test_size")}, indent=2))


def cmd_lint_es(a):
    from nl2xq.data.examples import load_examples
    from nl2xq.data.schema import load_schemas
    from nl2xq.data.validate_es import lint_report
    rep = lint_report(load_examples(a.input), load_schemas(a.schemas) if a.schemas else {})
    _dump(rep, a.report)
    print(json.dumps(rep["flag_counts"], indent=2))


def cmd_index_es(a):
    import os
    from nl2xq.data.es_index import index_documents, mapping_from_schema
    from nl2xq.data.schema import load_schemas
    from nl2xq.experiments.runner import resolve_env
    path = Path(a.schemas)
    if not path.exists() and not path.is_absolute():
        # default path is relative to the repository; allow running from elsewhere
        repo_path = Path(__file__).resolve().parents[2] / path
        path = repo_path if repo_path.exists() else path
    schema = load_schemas(str(path))[a.db_id]
    if a.docs:
        from nl2xq.data.validate_es import load_documents
        docs = load_documents(a.docs)[a.db_id][a.collection]
    else:
        import pymongo
        uri = a.mongo_uri or os.environ.get("MONGO_URI", "mongodb://localhost:27017")
        docs = list(pymongo.MongoClient(uri)[a.db_id][a.collection].find())
    print(f"{len(docs)} documents from {a.db_id}.{a.collection}")
    from elasticsearch import Elasticsearch
    hosts = a.hosts or resolve_env("env:ES_HOSTS|http://localhost:9200")
    kw = {}
    if os.environ.get("ES_API_KEY"):
        kw["api_key"] = os.environ["ES_API_KEY"]
    es = Elasticsearch(hosts, **kw)
    mapping = mapping_from_schema(schema, a.collection, docs)
    index = a.index or a.collection
    res = index_documents(es, docs, index, mapping, recreate=a.recreate)
    print(f"index {index!r}: {res['indexed']} indexed, {res['failed']} failed")


def cmd_validate_es(a):
    from nl2xq.data.examples import load_examples
    from nl2xq.data.schema import load_schemas
    from nl2xq.data.validate_es import load_documents, mongomock_client, validate
    from nl2xq.langs.mql import MongoExecutor
    es_exs, mql_exs = load_examples(a.es), load_examples(a.mql)
    schemas = load_schemas(a.es_schemas) if a.es_schemas else {}
    if a.es_host:
        from elasticsearch import Elasticsearch
        from nl2xq.langs.es import ElasticsearchExecutor
        es_exec = ElasticsearchExecutor(Elasticsearch(a.es_host), a.prefix_db,
                                        default_index=a.default_index)
    else:
        if not a.docs:
            raise SystemExit("validate-es: give --es-host (a running Elasticsearch) or --docs "
                             "(documents for the in-memory engine)")
        from nl2xq.langs.es_engine import InMemoryES, InMemoryESExecutor
        es_exec = InMemoryESExecutor(InMemoryES(load_documents(a.docs), schemas), a.default_index)
    from nl2xq.data.loaders import pair_by_question
    n = pair_by_question(es_exs, mql_exs)
    if n:
        print(f"paired {n} ES examples with MQL by question text")
    if a.docs and not a.mongo_uri:
        mql_exec = MongoExecutor(mongomock_client(load_documents(a.docs)))
    else:
        import os
        import pymongo
        uri = a.mongo_uri or os.environ.get("MONGO_URI") or "mongodb://localhost:27017"
        print(f"MongoDB: {uri.split('@')[-1]}")           # no password in the output
        mql_exec = MongoExecutor(pymongo.MongoClient(uri))
    rep = validate(es_exs, {e.id: e for e in mql_exs}, es_exec, mql_exec)
    _dump({"summary": rep.summary(), "status": rep.status, "detail": rep.detail}, a.report)
    print(json.dumps(rep.summary(), indent=2))


def cmd_coverage(a):
    from nl2xq.data.examples import load_examples
    from nl2xq.data.schema import load_schemas
    from nl2xq.experiments.runner import build_executor
    from nl2xq.ir.coverage import coverage_report
    exs = load_examples(a.input)
    schemas = load_schemas(a.schemas) if a.schemas else {}
    ex = build_executor(json.loads(a.executor), schemas) if a.executor else None
    rep = coverage_report(exs, schemas, ex)
    _dump(rep, a.report)
    print(json.dumps({k: v for k, v in rep.items() if k != "records"}, indent=2))


def cmd_templates(a):
    from nl2xq.data.examples import load_examples
    from nl2xq.data.schema import load_schemas
    from nl2xq.templates.library import TemplateLibrary
    lib = TemplateLibrary.build(load_examples(a.input), load_schemas(a.schemas) if a.schemas else {},
                                a.threshold, a.max_exemplars)
    lib.save(a.output)
    print(json.dumps(lib.stats(), indent=2))


def cmd_select(a):
    from nl2xq.data.examples import load_examples, save_examples
    from nl2xq.data.schema import load_schemas
    from nl2xq.selection import coverage_of, select_k
    exs = load_examples(a.input)
    schemas = load_schemas(a.schemas) if a.schemas else {}
    sel = select_k(exs, a.k, schemas, a.strategy, a.seed)
    save_examples(a.output, sel)
    print(json.dumps({"k": len(sel), "feature_coverage": coverage_of(sel, exs, schemas)}, indent=2))


def cmd_sql_corpus(a):
    from nl2xq.data.examples import save_examples
    from nl2xq.data.sql_corpora import (attach_plans, attach_structured_cots, generate_cots,
                                        load_spider, load_wikisql)
    exs, schemas = [], {}
    if a.spider:
        e, s = load_spider(a.spider)
        exs += e
        schemas.update(s)
    if a.wikisql:
        data, tables = a.wikisql.split(",")
        e, s = load_wikisql(data, tables)
        exs += e
        schemas.update(s)
    stats = {"plans": attach_plans(exs, schemas)}
    if a.cot_files:
        stats["cot_files"] = attach_structured_cots(exs, a.cot_files, reject_leaks=a.reject_sql_cots)
    if a.teacher:   # fills only examples still without a trace
        from nl2xq.llm.client import make_client
        stats["cot"] = generate_cots(exs, schemas, make_client(json.loads(a.teacher)))
    save_examples(a.output, [e for e in exs if e.meta.get("gold_plan")])
    _dump({k: v.to_dict() for k, v in schemas.items()}, a.schemas_out)
    if a.pool_out:   # BM25 few-shot pool for the SQL-pivot baseline
        from nl2xq.data.examples import write_jsonl
        from nl2xq.llm.prompts import sql_view
        write_jsonl(a.pool_out, [{"question": e.question, "tables": sql_view(schemas[e.db_id]), "sql": e.query}
                                 for e in exs if e.db_id in schemas and e.id.startswith("spider-")])
    print(json.dumps(stats, indent=2))


def cmd_prepare(a):
    from nl2xq.experiments.runner import prepare
    print(prepare(a.config))


def cmd_run(a):
    from nl2xq.experiments.runner import run
    print(run(a.config, a.only, a.overwrite, ks=a.ks, seeds=a.seeds, limit=a.limit))


def cmd_report(a):
    from nl2xq.eval.report import markdown, plot_curves
    md = markdown(a.runs, a.reference)
    if a.output:
        Path(a.output).write_text(md)
    print(md)
    if a.plot:
        plot_curves(a.runs, a.plot)


def cmd_clean_cypher_test(a):
    from nl2xq.data.cypher_check import executable_test
    from nl2xq.data.examples import load_examples, save_examples
    from nl2xq.data.schema import load_schemas
    from nl2xq.experiments.runner import build_executor
    from nl2xq.progress import Progress
    cfg = json.loads(Path(a.config).read_text())
    test = load_examples(a.test or cfg["data"]["test"])
    schemas = load_schemas(cfg["data"]["schemas"]) if cfg["data"].get("schemas") else {}
    ex = build_executor(cfg["executor"], schemas)
    kept, rep = executable_test(test, ex, a.drop_empty, Progress(len(test), "gold queries", unit="questions"))
    save_examples(a.out, kept)
    _dump(rep, a.report)
    print(json.dumps({k: rep[k] for k in ("n_before", "n_after", "dropped", "unusable_databases",
                                          "per_category")}, indent=2))
    print(f"wrote {a.out}")


def cmd_reanalyse(a):
    from nl2xq.experiments.runner import reanalyse
    files = reanalyse(a.config, a.runs)
    print(f"rewrote {len(files)} errors.json file(s)")


def cmd_charts(a):
    from nl2xq.eval.charts import make_charts
    for p in make_charts(a.runs, a.out, a.k, a.reference):
        print("wrote", p)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="nl2xq")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("load", help="normalise a raw dataset to examples jsonl")
    p.add_argument("dataset", choices=["m2q2", "es", "text2cypher"])
    p.add_argument("input", help="a file, or a directory with one file per category "
                                 "(aggregation.csv, filtering.csv, ...)")
    p.add_argument("output")
    p.add_argument("--schemas-out")
    p.add_argument("--id-prefix", help="example id prefix (use distinct ones for train/test files)")
    p.add_argument("--db-id", help="database id for rows without one (e.g. sample_mflix)")
    p.add_argument("--pair-with", help="es: MQL examples jsonl to pair with by question text")
    p.add_argument("--alias-source", help="text2cypher: original release file(s) with "
                   "database_reference_alias, comma-separated (e.g. the test and train parquet); "
                   "matched by (question, cypher), then question, then schema text")
    p.set_defaults(fn=cmd_load)

    p = sub.add_parser("infer-schema", help="schema from documents dir or ES mappings")
    p.add_argument("--docs")
    p.add_argument("--es-mappings")
    p.add_argument("--output", required=True)
    p.set_defaults(fn=cmd_infer_schema)

    p = sub.add_parser("split", help="skeleton-grouped train/dev/test split")
    p.add_argument("input")
    p.add_argument("out_dir")
    p.add_argument("--ratios", default="0.7,0.1,0.2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--group-by", default="skeleton", choices=["skeleton", "skeleton+db", "db"])
    p.add_argument("--coarse", action="store_true")
    p.add_argument("--max-group-frac", type=float, default=0.02)
    p.set_defaults(fn=cmd_split)

    p = sub.add_parser("audit-cypher", help="Text2Cypher noise audit")
    p.add_argument("input")
    p.add_argument("--schemas")
    p.add_argument("--neo4j-uri")
    p.add_argument("--neo4j-auth", help="user:password")
    p.add_argument("--clean-out", required=True)
    p.add_argument("--report")
    p.add_argument("--sample-out")
    p.add_argument("--per-flag", type=int, default=30)
    p.add_argument("--n-unflagged", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser("decontaminate", help="drop train examples overlapping a fixed test set")
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--level", default="skeleton",
                   choices=["question", "query", "skeleton", "coarse_skeleton"])
    p.add_argument("--report")
    p.set_defaults(fn=cmd_decontaminate)

    p = sub.add_parser("refill-test", help="top a cleaned test set up to N rows per category "
                                           "with rows moved out of the training pool")
    p.add_argument("--test", required=True, help="cleaned test set (rows carry meta.category)")
    p.add_argument("--pool", required=True, help="cleaned training pool (audit-cypher --clean-out)")
    p.add_argument("--target", type=int, default=100)
    p.add_argument("--test-out", required=True)
    p.add_argument("--train-out", required=True, help="training pool without the moved rows")
    p.add_argument("--report")
    p.add_argument("--categorizer", choices=["column", "llm"], default="column",
                   help="column: pool rows already have a category; llm: label them with --client")
    p.add_argument("--client", help="LLM client JSON (as in the configs)")
    p.add_argument("--definitions", help="JSON {category: one-line definition} for the labeller")
    p.add_argument("--shots", type=int, default=3, help="labelled test examples per category in the prompt")
    p.add_argument("--calibrate", type=int, default=140,
                   help="held-out labelled test rows used to measure labeller agreement (0 = skip)")
    p.add_argument("--label-max", type=int, default=3000, help="max pool rows sent to the labeller")
    p.add_argument("--allow-no-db", action="store_true", help="also take rows without a database alias")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_refill_test)

    p = sub.add_parser("lint-es", help="static checks of ES gold queries (no cluster needed)")
    p.add_argument("input")
    p.add_argument("--schemas")
    p.add_argument("--report")
    p.set_defaults(fn=cmd_lint_es)

    p = sub.add_parser("index-es", help="copy a MongoDB collection (e.g. sample_mflix.movies) "
                       "into Elasticsearch with a mapping built from the schema")
    p.add_argument("--schemas", default="resources/schemas/sample_mflix.json")
    p.add_argument("--db-id", default="sample_mflix")
    p.add_argument("--collection", default="movies")
    p.add_argument("--index", help="ES index name (default: the collection name)")
    p.add_argument("--mongo-uri", help="default: $MONGO_URI or mongodb://localhost:27017")
    p.add_argument("--docs", help="read <db_id>/<collection>.json(l) from this dir instead of MongoDB")
    p.add_argument("--hosts", help="default: $ES_HOSTS or http://localhost:9200")
    p.add_argument("--recreate", action="store_true", help="drop the index first if it exists")
    p.set_defaults(fn=cmd_index_es)

    p = sub.add_parser("validate-es", help="ES vs MQL execution agreement")
    p.add_argument("--es", required=True)
    p.add_argument("--mql", required=True)
    p.add_argument("--docs", help="documents dir (for in-memory engines)")
    p.add_argument("--es-schemas")
    p.add_argument("--es-host")
    p.add_argument("--prefix-db", action="store_true")
    p.add_argument("--mongo-uri")
    p.add_argument("--report")
    p.add_argument("--default-index", help="index for bare request bodies (e.g. movies)")
    p.set_defaults(fn=cmd_validate_es)

    p = sub.add_parser("coverage", help="plan-grammar coverage")
    p.add_argument("input")
    p.add_argument("--schemas")
    p.add_argument("--executor", help='JSON executor spec, e.g. {"type": "mongomock", "docs": "..."}')
    p.add_argument("--report")
    p.set_defaults(fn=cmd_coverage)

    p = sub.add_parser("templates", help="build template library")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--schemas")
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--max-exemplars", type=int, default=3)
    p.set_defaults(fn=cmd_templates)

    p = sub.add_parser("select", help="choose k training examples")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--strategy", default="diverse", choices=["diverse", "random", "stratified"])
    p.add_argument("--schemas")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_select)

    p = sub.add_parser("sql-corpus", help="Spider/WikiSQL -> plans (+ teacher CoT)")
    p.add_argument("--spider")
    p.add_argument("--wikisql", help="data.jsonl,tables.jsonl")
    p.add_argument("--teacher", help='client JSON, e.g. {"backend": "openai", "model": "deepseek-reasoner", '
                                     '"base_url": "https://api.deepseek.com", "api_key_env": "DEEPSEEK_API_KEY", '
                                     '"cache_dir": "data/cache/cot"}')
    p.add_argument("--cot-files", help="directory or glob of pre-computed structured CoT shards "
                                        "(structured_cot_train_spider.*.csv, comma separated)")
    p.add_argument("--pool-out", help="also write the Spider few-shot pool for sql_pivot "
                                       "(e.g. data/sql/spider_pool.jsonl)")
    p.add_argument("--reject-sql-cots", action="store_true",
                   help="drop shard traces that contain SQL keywords (default: keep and count)")
    p.add_argument("--output", required=True)
    p.add_argument("--schemas-out", required=True)
    p.set_defaults(fn=cmd_sql_corpus)

    p = sub.add_parser("prepare", help="write SFT data + LoRA configs for an experiment")
    p.add_argument("--config", required=True)
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("run", help="run an experiment config")
    p.add_argument("--config", required=True)
    p.add_argument("--only", nargs="*")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--ks", nargs="*", help="only these k values, e.g. --ks 50 (methods without k "
                                           "still run once)")
    p.add_argument("--seeds", nargs="*", type=int, help="only these seeds, e.g. --seeds 0")
    p.add_argument("--limit", type=int, help="quick run on N test questions balanced over "
                                             "categories; results go to runs/<name>_limit<N>")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("report", help="aggregate runs into tables")
    p.add_argument("--runs", required=True)
    p.add_argument("--reference")
    p.add_argument("--output")
    p.add_argument("--plot")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("clean-cypher-test", help="keep only Cypher test questions whose gold query runs")
    p.add_argument("--config", default="configs/cypher_main.json", help="config with the executor")
    p.add_argument("--test", help="test file (default: the config's data.test)")
    p.add_argument("--out", required=True, help="cleaned test file")
    p.add_argument("--report", help="JSON report (what was dropped, per database / category)")
    p.add_argument("--drop-empty", action="store_true", help="also drop questions whose gold result is empty")
    p.set_defaults(fn=cmd_clean_cypher_test)

    p = sub.add_parser("reanalyse", help="recompute errors.json of finished two-stage runs (no model, no database)")
    p.add_argument("--config", required=True, help="the experiment config the runs were made with")
    p.add_argument("--runs", required=True, help="runs/<experiment> folder, e.g. runs/mql_main_limit100")
    p.set_defaults(fn=cmd_reanalyse)

    p = sub.add_parser("charts", help="evaluation charts (PNG) from runs folders")
    p.add_argument("--runs", nargs="+", required=True, help="one or more runs/<experiment> folders")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--k", help="k for the per-category / per-structure charts (default 50)")
    p.add_argument("--reference", default="two_stage_lora",
                   help="method the gain and significance charts compare against")
    p.set_defaults(fn=cmd_charts)

    a = ap.parse_args(argv)
    from nl2xq.progress import setup_logging
    setup_logging()
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
