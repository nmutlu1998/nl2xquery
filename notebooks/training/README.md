# Training notebooks: one per adapter

Each notebook trains **one** LoRA adapter on Qwen2.5-Coder-7B-Instruct, step by step
(build data → look at a record → tokenize → load model → train → save → quick check).
Set `K` / `SEED` in the first code cell, run all cells, then change them and
*Restart & Run All* for the next adapter. Nothing else (no `train_all.sh`) is needed.

| Order | Notebook | Adapter(s) | Runs | Needs first |
|---|---|---|---|---|
| 1 | `01_sql_stage1.ipynb` | `adapters/sql_stage1` (NL→SQL, Spider) | 1 | `nl2xq sql-corpus` |
| 2 | `02_planner_cot.ipynb` | `adapters/planner_cot` (question → reasoning → plan) | 1 | `nl2xq sql-corpus --cot-files ...` |
| 3 | `10_mql_direct_lora.ipynb` | `adapters/mql/direct_k{K}_s{SEED}` | 9 | MQL train/test files |
| 4 | `11_mql_seq_ft.ipynb` | `adapters/mql/seqft_k{K}_s{SEED}` | 9 | notebook 01 |
| 5 | `12_mql_customizer_lora.ipynb` | `adapters/mql/cust_k{K}_s{SEED}` | 9 | MQL train/test files |
| 6 | `20_es_*`, `21_es_*`, `22_es_*` | same three for Elasticsearch | 9 each | as above |
| 7 | `30_cypher_*`, `31_cypher_*`, `32_cypher_*` | same three for Cypher | 9 each | as above |
| opt. | `40_mql_ablation_customizers.ipynb` | random-k / with-templates customizers | 6 each | as above |
| opt. | `02_planner_cot.ipynb` with `CONFIG = "configs/mql_ablations.json"`, `METHOD = "planner_nocot+template"` | `adapters/planner_nocot` (planner without `<think>`) | 1 | `nl2xq sql-corpus` |

`K` is `50`, `200` or `"full"`; `SEED` is `0`, `1` or `2` (the values of the config).
Notebooks 01 and 02 are shared by all three languages: train them once.

Tips:
* GPU under ~40 GB (e.g. 20 or 24 GB): train with a 4-bit base (QLoRA),
  `OVERRIDES = {"load_in_4bit": True, "batch_size": 1, "grad_accum": 16}`, or put the same
  keys in the config's `training.lora` block so every notebook uses them (docs/RUNPOD.md).
* Out of GPU memory: `OVERRIDES = {"batch_size": 1, "grad_accum": 16}` (same effective batch),
  or a lower `max_len` if step 5 shows few long records.
* `REBUILD_DATA = False` reuses the training file of a previous run of the same adapter.
* Each adapter folder gets `nl2xq_train_config.json` with the exact settings and the
  number of training records, which is useful for the thesis tables.
* Run from Jupyter anywhere inside the repository; the first cell finds the repository root.
