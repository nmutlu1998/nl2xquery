# NL2XQuery

SQL bilgisinin MQL, Cypher ve Elasticsearch Query DSL'e aktarımı (ODTÜ yüksek lisans tezi).

**Temel iddia:** SQL bilgisi sorgunun *niyeti* düzeyinde aktarılır (filtre, toplama, sıralama, top-k),
*erişim yapısı* düzeyinde aktarılmaz (join, gömülü belge, graf gezintisi). Yöntem iki aşamalıdır:
Spider/WikiSQL (+ DeepSeek CoT) ile eğitilmiş SQL-uzmanı **planlayıcı** hedef dilden bağımsız bir
niyet planı (IR) üretir; her dil için bir **customizer** planı dile özgü sorguya çevirir.

Kod görevleri ve plan maddeleriyle eşleşmesi: [`docs/TASKS.md`](docs/TASKS.md).

## Kurulum

```bash
pip install -e ".[dev]"            # çekirdek + testler (mongomock, scipy)
pip install -e ".[exec,train,infer,stats]"   # gerçek veritabanları, LoRA eğitimi, vLLM/OpenAI istemcisi, grafikler
```

```bash
pytest -q
```

## Modüller

| Modül | İçerik |
|---|---|
| `nl2xq/data/schema.py` | Şema modeli: düz / dizi / gömülü yol / ES `nested` / `text`-`keyword` / ilişki. Mongo belgelerinden, ES mapping'den, Neo4j metin şemasından, Spider `tables.json`'dan, RDF grafiğinden şema çıkarımı |
| `nl2xq/langs/` | Dil adaptörleri: ayrıştırma, iskelet (skeleton), sorgu→IR, IR→sorgu, yürütücüler (pymongo/mongomock, Neo4j, Elasticsearch, bellek-içi ES emülatörü, SQLite, rdflib) |
| `nl2xq/ir/` | Plan IR'ı, metin grameri (`FROM / WHERE / GROUP BY / HAVING / SELECT / ORDER BY / LIMIT`), kanonikleştirme, plan farkı, kapsama raporu |
| `nl2xq/data/split.py` | İskelete göre sızıntısız bölme + sızıntı raporu |
| `nl2xq/data/audit_cypher.py` | Text2Cypher gürültü denetimi + manuel etiketleme örneklemi |
| `nl2xq/data/validate_es.py` | ES çevirisinin MQL ile execution uyumu üzerinden doğrulanması |
| `nl2xq/templates/library.py` | İskelet kümeleme, plan-niyeti + alan-tipi (`eq@array`, `group@nested`, `contains@text`, `rel:2hop` …) imzalı şablon kütüphanesi |
| `nl2xq/selection.py` | k örnek seçimi: `diverse` (özellik kapsama, iç içe/nested seçim), `random`, `stratified` |
| `nl2xq/llm/` | HF+PEFT, vLLM, OpenAI-uyumlu (DeepSeek / `vllm serve`) ve mock istemciler; tüm promptlar |
| `nl2xq/training/` | SFT kayıtları (direct / sql / planner / customizer) ve LoRA eğitimi (ardışık SQL→hedef dahil) |
| `nl2xq/methods/` | Baselineler, self-consistency, planlayıcı, customizer'lar, iki aşamalı boru hattı |
| `nl2xq/eval/` | Execution accuracy (gevşek/katı), yapısal kovalar, McNemar/bootstrap/permütasyon/Holm, plan-vs-grounding hata analizi, rapor |
| `nl2xq/experiments/runner.py` | Config tabanlı deney koşucusu (`prepare` / `run`) |

## Veri biçimleri

Tüm veri setleri ortak `Example` JSONL biçimine dönüştürülür:
`{"id", "question", "query", "language", "db_id", "meta"}`. `nl2xq load` ham dosyalardaki
yaygın kolon adlarını (`question`/`nl`, `mql`/`query`, `cypher`, `db_id`/`database_reference_alias` …) tanır.

* **M2Q2 (MQL):** mongo-shell sözdizimi (`db.movies.find(...)`, `aggregate([...])`, `countDocuments`, `distinct`).
  Belgeler: `data/docs/<db_id>/<collection>.json(l)`.
* **ES (M2Q2 çevirisi):** Kibana konsol biçimi (`GET movies/_search\n{...}`) ya da
  `{"index": ..., "body": ...}`. Her satır kaynak MQL örneğinin id'sini `mql_id` olarak taşımalı.
* **Text2Cypher:** HF sürümündeki `question, schema, cypher, database_reference_alias` kolonları; şema metni otomatik ayrıştırılır.
* **Spider/WikiSQL:** orijinal dağıtım dosyaları.

## İş akışı (plan maddelerine göre)

### 1. Veri hazırlığı

```bash
nl2xq load m2q2 data/raw/m2q2.json data/mql/all.jsonl
```

```bash
nl2xq infer-schema --docs data/docs --output data/schemas/mql.json
```

```bash
nl2xq split data/mql/all.jsonl data/splits/mql --ratios 0.7,0.1,0.2 --coarse
```

```bash
nl2xq load text2cypher data/raw/text2cypher.parquet data/cypher/all.jsonl --schemas-out data/schemas/cypher.json
```

```bash
nl2xq audit-cypher data/cypher/all.jsonl --schemas data/schemas/cypher.json --clean-out data/cypher/clean.jsonl --report data/cypher/audit.json --sample-out data/cypher/manual_sample.csv
```

Manuel etiketlenen örneklem (`is_noise` sütunu) `audit_cypher.manual_noise_estimate` ile gürültü oranına çevrilir.

```bash
nl2xq validate-es --es data/es/all.jsonl --mql data/mql/all.jsonl --docs data/docs --es-schemas data/schemas/es.json --report data/es/validation.json
```

Gerçek kümeler için `--es-host http://localhost:9200 --mongo-uri mongodb://localhost:27017`.
Bellek-içi ES emülatörü gerçek ES davranışlarını taklit eder (dinamik `text`+`.keyword`, `nested` olmayan
nesne dizilerinin düzleşmesi, varsayılan `size=10`, `text` alanında `terms` agregasyonu hatası), böylece
çevirideki tipik hatalar (`size_truncation`, `value_mismatch` …) kategorilere ayrılır.

### 2. Plan grameri, kapsama ve şablonlar

```bash
nl2xq coverage data/splits/mql/train.jsonl --schemas data/schemas/mql.json --executor '{"type": "mongomock", "docs": "data/docs"}' --report data/mql/coverage.json
```

Rapor üç düzey verir: *expressible* (altın sorgu plana çevrilebiliyor), *round-trip* (plan→sorgu→plan aynı),
*faithful* (deterministik çeviricinin sorgusu altın sonucu veriyor); kovalara göre kırılım ve kapsam dışı
nedenlerin histogramıyla.

```bash
nl2xq templates data/splits/mql/train.jsonl data/templates/mql.json --schemas data/schemas/mql.json
```

### 3–4. Planlayıcı, customizer'lar ve baselineler

```bash
nl2xq sql-corpus --spider data/raw/spider --wikisql data/raw/wikisql/train.jsonl,data/raw/wikisql/train.tables.jsonl --teacher '{"backend": "openai", "model": "deepseek-reasoner", "base_url": "https://api.deepseek.com", "api_key_env": "DEEPSEEK_API_KEY", "cache_dir": "data/cache/cot"}' --output data/sql/plans.jsonl --schemas-out data/sql/schemas.json
```

```bash
nl2xq prepare --config configs/mql_main.json
```

`prepare`, config'te geçen her adaptör (doğrudan LoRA k/tam, ardışık SQL→hedef, LoRA customizer,
planlayıcı, aşama-1 SQL) için SFT verisini, LoRA config'ini ve `train_all.sh` betiğini yazar (GPU'da çalıştırılır).
Config'ler LLM'lere `vllm serve <base> --enable-lora --lora-modules <ad>=<yol> ...` ile açılan
OpenAI-uyumlu sunucu üzerinden erişir; `model` alanı sunulan LoRA'nın adıdır.

```bash
nl2xq run --config configs/mql_main.json
```

`self_consistency` örneği `"n_samples": "match:two_stage_template"` ile aynı k/seed'deki iki aşamalı
yöntemin örnek başına ürettiği token sayısına eşitlenir (o yöntem önce koşulmalı).

### 5. Değerlendirme, ablasyonlar, anlamlılık

```bash
nl2xq run --config configs/mql_ablations.json
```

```bash
nl2xq report --runs runs/mql_main --reference two_stage_template --output runs/mql_main/report.md --plot runs/mql_main/curves.png
```

Rapor: k = 0/50/200/tam öğrenme eğrileri (3 seed ortalama ± std), yapısal kovalar (düz alan, dizi,
iç içe yol, graf adımı), referans yönteme karşı seed başına McNemar (Holm düzeltmeli) ve eşleştirilmiş
bootstrap güven aralığı, iki aşamalı yöntemler için plan / grounding / gramer-dışı hata payları
(`errors.json` içinde ayrıntılı kategoriler: `plan_error[where,…]`, `grounding_access`,
`grounding_unfaithful`, `grounding_syntax` …).

### 6. (Opsiyonel) SPARQL

`configs/sparql_k50.json`: 50 örnekli eğitim seti, `data/rdf/<db_id>.ttl` grafikleri, rdflib ile yürütme.

## Notlar / bilinçli tasarım kararları

* Plan IR'ında alan yolları mantıksaldır (`cast.name`, `Person.name`); dizi/nested/ilişki bilgisi yalnızca
  şemadadır. Çoklu varlıklı planlarda bağlantı yolunu (hangi ilişki tipi) customizer seçer — deterministik
  çevirici en kısa şema yolunu kullanır, bu nedenle *faithful* oranı erişim-yapısı belirsizliğinin bir ölçüsüdür.
* `CONTAINS / STARTS WITH / ENDS WITH` niyet düzeyinde büyük/küçük harf duyarsızdır.
* Execution eşleşmesi kolon adından bağımsızdır; gevşek sürüm fazladan tahmin kolonuna izin verir
  (ES `doc_count`, projeksiyonsuz `find`), katı sürüm (`ex_acc_strict`) izin vermez; ikisi de raporlanır.
* ES'te `terms` kovaları `doc_count`'u her zaman döndürdüğünden, plan karşılaştırmasında gruplu
  `COUNT(*)` projeksiyonu ES için örtük kabul edilir.
