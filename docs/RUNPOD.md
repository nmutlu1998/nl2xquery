# Running NL2XQuery on RunPod

A GPU pod is a Docker container. Three things follow from that:

* **Only `/workspace` survives a stop.** Everything else (pip packages outside
  `/workspace`, `/root`, `/tmp`, running processes) is gone when the pod restarts.
  Keep the repository, data, adapters, the Hugging Face cache, the databases and
  a virtual environment under `/workspace`.
* **No systemd and no Docker inside the pod.** MongoDB and Elasticsearch run as
  plain background processes (`mongod --fork`, `elasticsearch -d`). Start them again
  after every pod restart (section 5).
* **You pay while the pod runs.** Train in batches of notebooks, then stop the pod.

These steps were written for this repository but not run on a real pod; versions
in download links may have moved on (use the current 7.x/8.x release if one 404s).

## 1. Pod choice

| | |
|---|---|
| Template | RunPod PyTorch (CUDA 12.x, Ubuntu 22.04, JupyterLab on port 8888) |
| GPU | 48 GB (A40, L40S, RTX 6000 Ada) is comfortable for 7B LoRA in bf16; 80 GB (A100/H100) is faster. 20–24 GB cards work with 4-bit training (QLoRA), see "Small GPUs" below. Avoid T4/V100: no bf16. |
| Volume | Network volume (or pod volume) mounted at `/workspace`, at least 100 GB: base model ~15 GB, ~70 adapters ~40 MB each, Elasticsearch + MongoDB ~3 GB, the rest is data and runs. |
| Container disk | 30 GB is enough. |
| Ports | 8888 (Jupyter) is enough; use the pod's SSH for terminals. |

### Small GPUs (20–24 GB)

The 7B base takes ~15 GB in bf16. That leaves room for inference but not for
training, so train with a 4-bit base (QLoRA, needs `bitsandbytes`, part of `[train]`).
Set it once in the `training.lora` block of each config so every notebook picks it up:

```json
"lora": { ..., "batch_size": 1, "grad_accum": 16, "load_in_4bit": true }
```

(`batch_size 1 × grad_accum 16` is the same effective batch as `4 × 4`.) For
evaluation keep the bf16 base and lower the clients' `"batch_size"` from 8 to 2; if
`nl2xq run` still runs out of memory, add `"load_in_4bit": true` to the clients too.
Use the same training setting for every adapter, and state it in the thesis.

## 2. One-time setup (on the pod)

```bash
cd /workspace
git clone -b claude/brave-hopper-bw4m4t https://github.com/nmutlu1998/nl2xquery.git
cd nl2xquery
```

**Quickest:** `bash scripts/setup_pod.sh` does everything below (venv, install,
Jupyter kernel, `/workspace/env.sh`) and then checks every import and runs the tests.
Run it again after a pod restart or whenever imports fail; `FRESH=1 bash
scripts/setup_pod.sh` rebuilds the venv from scratch.

A virtual environment in `/workspace` that sees the template's PyTorch, so torch is
not downloaded again and nothing has to be reinstalled after a restart:

```bash
python -m venv --system-site-packages /workspace/venv
source /workspace/venv/bin/activate
pip install -e ".[exec,train,infer,stats,dev]"
python -m ipykernel install --user --name nl2xq --display-name "nl2xq (venv)"
pytest -q
```

Add to `/workspace/env.sh` (and `source` it in every new terminal):

```bash
source /workspace/venv/bin/activate
export HF_HOME=/workspace/hf_cache          # base model downloaded once, kept across restarts
export MONGO_URI=mongodb://localhost:27017
export ES_HOSTS=http://localhost:9200
export DEEPSEEK_API_KEY=...                 # only if you generate CoT / refill with the LLM categorizer
cd /workspace/nl2xquery
```

If the Hugging Face model is gated for you, also run `huggingface-cli login` once
(the token is stored in `HF_HOME`). Qwen2.5-Coder-7B-Instruct is not gated.

The Jupyter kernel spec lives in `/root/.local`, which is wiped on restart: re-run the
`ipykernel install` line after a restart (or pick the kernel by path).

## 3. Data

`data/` is not in git. Copy your raw files from the dataset machine to the pod,
for example with `runpodctl` (preinstalled on pods; install it on Windows from
RunPod's GitHub releases):

```bash
# on the dataset machine
runpodctl send data_raw.zip
# on the pod, with the code the first command printed
cd /workspace/nl2xquery && runpodctl receive <code> && unzip data_raw.zip -d data/
```

Dragging files into the JupyterLab file browser or `scp` over the pod's SSH port also
works. Then run the data preparation commands of the README on the pod (`nl2xq load`,
`audit-cypher`, `decontaminate`, `refill-test`, `sql-corpus`, ...); they are CPU-only
and quick. Copying a finished `data/processed/` works just as well.

## 4. Databases (only needed for execution accuracy)

Training needs no database. `nl2xq run` executes gold and predicted queries, so it
needs MongoDB (MQL), Elasticsearch (ES) and the Neo4j demo server (Cypher).

### MongoDB with `sample_mflix`

**Option A, local (recommended: fast, nothing leaves the pod).**

```bash
cd /workspace
apt-get update && apt-get install -y libcurl4 libgssapi-krb5-2 openssl
wget https://fastdl.mongodb.org/linux/mongodb-linux-x86_64-ubuntu2204-7.0.14.tgz
wget https://fastdl.mongodb.org/tools/db/mongodb-database-tools-ubuntu2204-x86_64-100.10.0.tgz
tar xzf mongodb-linux-x86_64-ubuntu2204-7.0.14.tgz && mv mongodb-linux-x86_64-ubuntu2204-7.0.14 mongodb
tar xzf mongodb-database-tools-ubuntu2204-x86_64-100.10.0.tgz && mv mongodb-database-tools-ubuntu2204-x86_64-100.10.0 mongotools
mkdir -p /workspace/mongo-data
/workspace/mongodb/bin/mongod --dbpath /workspace/mongo-data --fork --logpath /workspace/mongod.log

# MongoDB's public sample datasets archive (the same data Atlas loads)
wget https://atlas-education.s3.amazonaws.com/sampledata.archive
/workspace/mongotools/bin/mongorestore --archive=sampledata.archive --nsInclude 'sample_mflix.*'
```

The `apt-get` line installs into the container disk; run it again after a restart
if `mongod` complains about a missing library.

**Option B, MongoDB Atlas free tier.** Create an M0 cluster, *Load Sample Dataset*,
create a database user, allow network access from `0.0.0.0/0` (pod IPs change),
then `export MONGO_URI='mongodb+srv://user:password@cluster.xxxx.mongodb.net'`.
The configs read `MONGO_URI`, so the password never goes into a config file.

### Elasticsearch with the `movies` index

Elasticsearch refuses to run as root, so it gets its own user. Use an 8.x server
(the Python client in `[exec]` is pinned to 8.x: a 9.x client sends headers an 8.x server rejects with `BadRequestError(400, None)`; keep client and server on the
same major version).

```bash
cd /workspace
wget https://artifacts.elastic.co/downloads/elasticsearch/elasticsearch-8.15.3-linux-x86_64.tar.gz
tar xzf elasticsearch-8.15.3-linux-x86_64.tar.gz && mv elasticsearch-8.15.3 elasticsearch
cat >> elasticsearch/config/elasticsearch.yml <<'EOF'
discovery.type: single-node
xpack.security.enabled: false
path.data: /workspace/es-data
path.logs: /workspace/es-logs
EOF
mkdir -p es-data es-logs
useradd -m es 2>/dev/null; chown -R es:es elasticsearch es-data es-logs
su es -c "ES_JAVA_OPTS='-Xms2g -Xmx2g' /workspace/elasticsearch/bin/elasticsearch -d -p /workspace/es-logs/es.pid"
sleep 30 && curl -s localhost:9200 | head -5
```

Then copy the movies from MongoDB into Elasticsearch (mapping from
`resources/schemas/sample_mflix.json`: keyword strings, `plot`/`fullplot` as text,
numbers and dates with `ignore_malformed`):

```bash
nl2xq index-es                    # sample_mflix.movies -> index "movies"; --recreate to reload
```

Check that the index answers like MongoDB on the paired questions:

```bash
nl2xq validate-es --es data/processed/es_test.jsonl --mql data/processed/mql_test.jsonl \
    --es-host http://localhost:9200 --mongo-uri "$MONGO_URI" --default-index movies \
    --report outputs/validate_es.json
```

Low agreement on string filters would mean your ES data was originally indexed
with a different mapping (for example `text` + `.keyword`); in that case build the
schema from that mapping with `nl2xq infer-schema --es-mappings` and index again.

### Neo4j

`configs/cypher_main.json` uses the public demo server
(`neo4j+s://demo.neo4jlabs.com:7687`); pods have internet access, nothing to install.

### Config values from the environment

Any string in an executor spec may be `"env:NAME"` or `"env:NAME|default"`. The
shipped configs use `"env:MONGO_URI|mongodb://localhost:27017"` and
`"env:ES_HOSTS|http://localhost:9200"`. For Elastic Cloud add
`"api_key": "env:ES_API_KEY"` to the `es` executor.

## 5. After every pod restart

```bash
source /workspace/env.sh
/workspace/mongodb/bin/mongod --dbpath /workspace/mongo-data --fork --logpath /workspace/mongod.log
su es -c "ES_JAVA_OPTS='-Xms2g -Xmx2g' /workspace/elasticsearch/bin/elasticsearch -d -p /workspace/es-logs/es.pid"
python -m ipykernel install --user --name nl2xq --display-name "nl2xq (venv)"
```

(Data, indexes, adapters and the model cache are all still in `/workspace`.)

## 6. Training and evaluation

1. Open JupyterLab (port 8888), select the `nl2xq (venv)` kernel and run the notebooks in
   the order of `notebooks/training/README.md`. Every adapter is saved under
   `/workspace/nl2xquery/adapters/`. The notebooks build their own training files; no
   `nl2xq prepare` is needed.
2. Evaluation runs for a long time; run it in `tmux` so it survives a closed browser tab
   or SSH session:

   ```bash
   tmux new -s run
   source /workspace/env.sh
   nl2xq run --config configs/mql_main.json 2>&1 | tee outputs/run_mql.log
   # Ctrl-b d to detach; `tmux attach -t run` to come back
   ```

   `nl2xq run` skips finished runs (use `--overwrite` to redo them), so after an
   interruption run the same command again.
3. `nl2xq report --runs runs/mql_main --output outputs/mql_main.md --plot outputs/mql_main.png`
4. Charts (PNG) for every language at once, plus a cross-language comparison:

   ```bash
   nl2xq charts --runs runs/mql_main runs/es_main runs/cypher_main --out outputs/charts --k 50
   ```

   Per language (`outputs/charts/<experiment>/`): `learning_curves.png`, `families.png`
   (fine-tuned / prompting / SQL-route methods side by side), `category_k50.png`,
   `structure_k50.png`, `gain_vs_two_stage_lora_k50.png`, `significance_vs_two_stage_lora.png`,
   `errors.png`; and `outputs/charts/languages_k50.png`. `--reference direct_lora` compares
   against another method. Works on partial results too (only finished runs are drawn).
   Two-stage runs also get `plan_vs_grounding.png` (plan right? query right given a right
   plan?) and `plan_components.png` (which plan parts are wrong); every folder gets
   `ranking_k50.png` (all methods at one k, best first).

   After a code update that changes the error analysis, refresh `errors.json` of finished
   runs without the model or the databases, then redraw the charts:
   `nl2xq reanalyse --config configs/mql_main.json --runs runs/mql_main_limit100`.

   Smoke test of the planner (CoT) part, one k and one seed on a category-balanced subset
   (writes to `runs/<name>_limit100`, next to the baseline smoke runs). Methods whose
   adapter is not trained yet are skipped with a warning; train it and rerun the command.

   All of it in one go (runs in order, logs to `outputs/smoke_plan/`, charts to
   `outputs/charts_smoke_k50_n100/`): `bash scripts/smoke_plan.sh`. Or step by step:

   ```bash
   nl2xq run --config configs/mql_main.json --only two_stage_template two_stage_lora self_consistency --ks 50 --seeds 0 --limit 100
   nl2xq run --config configs/mql_ablations.json --ks 50 --seeds 0 --limit 100
   nl2xq charts --runs runs/mql_main_limit100 runs/es_main_limit100 runs/cypher_main_limit100 --out outputs/charts_smoke --k 50
   nl2xq charts --runs runs/mql_ablations_limit100 --out outputs/charts_smoke/ablations --k 50 --reference oracle_plan+template
   ```

### Plan vs. examples (MQL ablation)

Does the two-stage gain come from the plan or from the examples? `configs/mql_plan_vs_examples.json`
crosses *plan shown / hidden* with *no examples / examples picked by question / examples picked by
plan*, in the same stage-2 prompt; the planner runs once and every cell reuses its plans.

```bash
bash scripts/smoke_plan_vs_examples.sh             # k=0 and 50, seed 0, 100 questions
LIMIT=0 bash scripts/smoke_plan_vs_examples.sh     # full test set
```

Charts (`plan_vs_examples_k50.png` is the main one) and significance reports against the
two-stage method and few-shot land in `outputs/plan_vs_examples[_limitN]/`.

## 7. Getting results off the pod

`runpodctl send outputs/` (or `runs/`, `adapters/`), or download from JupyterLab.
Adapters are small (tens of MB each), so keeping a copy off the pod is cheap.
