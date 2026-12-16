# NL2XQuery

SQL bilgisinin MQL, Cypher ve Elasticsearch Query DSL'e aktarımı .

**Temel iddia:** SQL bilgisi sorgunun *niyeti* düzeyinde aktarılır (filtre, toplama, sıralama, top-k),
*erişim yapısı* düzeyinde aktarılmaz (join, gömülü belge, graf gezintisi). Yöntem iki aşamalıdır:
Spider/WikiSQL (+ DeepSeek CoT) ile eğitilmiş SQL-uzmanı **planlayıcı** hedef dilden bağımsız bir
niyet planı (IR) üretir; her dil için bir **customizer** planı dile özgü sorguya çevirir.

Kod görevleri ve plan maddeleriyle eşleşmesi: [`docs/TASKS.md`](docs/TASKS.md).

## Kurulum

```bash
pip install -e ".[dev]"            # çekirdek + testler (mongomock, scipy)
pip install -e ".[exec,train,infer,stats]"   # gerçek veritabanları, LoRA eğitimi + çıkarım (PyTorch), DeepSeek istemcisi, grafikler
```

```bash
pytest -q
```

RunPod (veya başka bir uzak GPU makinesi) için kurulum, MongoDB/Elasticsearch
başlatma ve `nl2xq index-es`: [`docs/RUNPOD.md`](docs/RUNPOD.md).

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
| `nl2xq/llm/` | HF+PEFT (süreç içi, ortak temel model + değiştirilebilir LoRA), OpenAI-uyumlu (DeepSeek) ve mock istemciler; tüm promptlar |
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

CoT izleri önceden hazırlandıysa (DeepSeek ile, Spider için) `--teacher` yerine
parçalı CSV dosyaları verilir. Dosya adları `structured_cot_train_spider.*.csv`,
ayraç virgüldür ve izi oluşturan altı kolon şunlardır: `entities, filtering,
projection, aggregation, relationships, ordering_limiting`. Kolonlar bu sırayla
başlıklı satırlar halinde birleştirilir (`Entities: ...`, `Filtering: ...`, ...,
`Ordering/limiting: ...`); boş olanlar `none` yazılır. Satırlar Spider örnekleriyle
önce `id`/`index` kolonu (varsa), sonra `(db_id, question)`, son olarak tekil
`question` üzerinden eşleştirilir. SQL anahtar kelimesi içeren izler sayılır;
`--reject-sql-cots` ile atılır. İkisi birlikte verilirse `--teacher` yalnızca izi
olmayan örnekleri doldurur.

```bash
nl2xq sql-corpus --spider data/raw/spider --cot-files data/raw/cot \
    --output data/sql/plans.jsonl --schemas-out data/sql/schemas.json \
    --pool-out data/sql/spider_pool.jsonl   # SQL-pivot baseline'in few-shot havuzu
```

```bash
nl2xq prepare --config configs/mql_main.json
```

`prepare`, config'te geçen her adaptör (doğrudan LoRA k/tam, ardışık SQL→hedef, LoRA customizer,
planlayıcı, aşama-1 SQL) için SFT verisini, LoRA config'ini ve `train_all.sh` betiğini yazar (GPU'da çalıştırılır).
Config'lerde Qwen istemcileri `"backend": "hf"` ile süreç içinde (transformers + PEFT) çalışır;
`adapter` alanı eğitilmiş LoRA klasörüdür. Sunucu gerekmez.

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
nl2xq charts --runs runs/mql_main runs/es_main runs/cypher_main --out outputs/charts --k 50
```

`nl2xq charts`: öğrenme eğrileri, karşılaştırılabilir yöntem aileleri, kategori / yapı ısı haritaları,
referansa göre kazanç haritası, %95 GA'lı anlamlılık grafiği, iki aşamalı hata dağılımı ve diller arası
karşılaştırma (PNG; `docs/RUNPOD.md` §6).

Rapor: k = 0/50/200/tam öğrenme eğrileri (3 seed ortalama ± std), yapısal kovalar (düz alan, dizi,
iç içe yol, graf adımı), referans yönteme karşı seed başına McNemar (Holm düzeltmeli) ve eşleştirilmiş
bootstrap güven aralığı, iki aşamalı yöntemler için plan / grounding / gramer-dışı hata payları
(`errors.json` içinde ayrıntılı kategoriler: `plan_error[where,…]`, `grounding_access`,
`grounding_unfaithful`, `grounding_syntax` …).

### 6. (Opsiyonel) SPARQL

`configs/sparql_k50.json`: 50 örnekli eğitim seti, `data/rdf/<db_id>.ttl` grafikleri, rdflib ile yürütme.

## Değerlendirme test setleri (MQL / ES / Cypher, 700'er örnek)

Test setleri `category,question,<sorgu>` biçiminde CSV'dir (Cypher'da ek olarak
`schema`). Her birinde 7 kategori × 100 örnek vardır; kategori her örneğin
`meta.category` alanına taşınır ve hem kapsama hem execution accuracy raporlarında
ayrı tablo olarak verilir. Model: Qwen2.5-Coder-7B-Instruct (`configs/*_main.json`).

```bash
nl2xq load m2q2 data/raw/mql_test_set.csv data/processed/mql_test.jsonl \
    --db-id sample_mflix --id-prefix mql-test-
nl2xq load es data/raw/es_test_set.csv data/processed/es_test.jsonl \
    --db-id sample_mflix --id-prefix es-test- --pair-with data/processed/mql_test.jsonl
nl2xq load text2cypher data/raw/cypher_test_set.csv data/processed/cypher_test.jsonl \
    --id-prefix t2c-test- --schemas-out data/processed/cypher_schemas.json \
    --alias-source <orijinal Text2Cypher test parquet>   # Neo4j demo veritabanı adları için

# eğitim verisini sabit test setine karşı temizle (rapor her seviyede kalan örnek sayısını verir)
nl2xq decontaminate --train data/processed/mql_train_raw.jsonl --test data/processed/mql_test.jsonl \
    --output data/processed/mql_train.jsonl --level skeleton --report outputs/decon_mql.json

nl2xq coverage data/processed/mql_test.jsonl --schemas resources/schemas/sample_mflix.json
nl2xq lint-es data/processed/es_test.jsonl --schemas resources/schemas/sample_mflix.json
nl2xq audit-cypher data/processed/cypher_test.jsonl --schemas data/processed/cypher_schemas.json \
    --clean-out outputs/audit/cypher_test_clean.jsonl --report outputs/audit/cypher_test_audit.json
```

Notlar:

* `resources/schemas/sample_mflix.json`: `movies` koleksiyonunun şeması (diziler:
  `cast, directors, writers, genres, countries, languages`; gömülü yollar:
  `imdb.*, tomatoes.*, awards.*`). ES tarafında string alanlar `keyword` kabul
  edilir (gold sorgular `title`/`directors` üzerinde `term` kullanıyor), `plot` ve
  `fullplot` `text`. Kendi ES mapping'in farklıysa `nl2xq infer-schema --es-mappings`
  ile üret.
* ES gold sorguları index içermeyen çıplak gövdelerdir: şemada tek entity varsa o
  index varsayılır, yürütücülere `"default_index": "movies"` verilir.
* MQL ve ES test setleri aynı örnekler değildir; soru metni üzerinden 221 çift
  eşleşir. Eşleşen ve ayrıştırılabilen 220 çiftin hepsinde iki dilin gold sorgusu
  aynı plana çevrilir.
* `audit-cypher` iki şema sorununu da sert işaret sayıp temiz setten çıkarır:
  `schema_fewshot` (şirketler veritabanı — Person, Organization, ... — şemasında örnek
  soru/Cypher içeren `Fewshot` etiketi var; prompta çözüm sızdırır) ve
  `functional_partial_schema` ("functional cypher" sentetik satırları: şema yalnızca
  sorgunun kullandığı bir iki özelliği listeler, çalıştırılacak veritabanı yoktur).
  Test setinde sırasıyla 46 ve 174 satır.
* Tam veri her hedef dil için bir klasördür: kategori başına bir dosya
  (`aggregation.csv, filtering.csv, grouping.csv, multi_operation.csv,
  projection.csv, relationship_joins.csv, sorting_limits.csv`, DeepSeek ile
  etiketlenmiş). `nl2xq load` dosya yerine bu klasörü alır; kategori dosya adından
  gelir, id'ler `<önek><kategori>-<satır>` biçimindedir.
* Temizlik kategorileri eşit olmayan biçimde küçültür. `nl2xq refill-test` her
  kategoriyi eğitim havuzundan taşınan satırlarla yeniden `--target` (100) satıra
  tamamlar ve taşınan satırları eğitim havuzundan çıkarır. Eğitim satırlarında
  kategori yoksa `--categorizer llm --client '<istemci JSON>'` ile etiketlenir;
  önce etiketli test satırlarının bir kısmında uyum ölçülür (`--calibrate`).
  Yalnızca veritabanı adı olan (çalıştırılabilir), işaretsiz ve testte tekrarı
  olmayan satırlar alınır; sorgu kalıbı ve veritabanı çeşitliliği gözetilir.
* Cypher setinde veritabanı adı (`database_reference_alias`) yok; execution için
  `--alias-source` ile orijinal Text2Cypher dosyasından eşleştirilir. Yürütücü
  `"demo_aliases": true` ile demo sunucusundaki her veritabanına kendi adıyla bağlanır.

### Adapter'ları tek tek eğitmek (notebook)

`notebooks/training/` altında her adapter türü için bir notebook var (Spider NL→SQL,
planlayıcı, ve her dil için direct LoRA / sequential FT / LoRA customizer). İlk hücrede
`K` ve `SEED` seçilir, hücreler sırayla çalıştırılır; `train_all.sh` gerekmez. Sıra ve
adapter sayıları: [`notebooks/training/README.md`](notebooks/training/README.md).

### Çıkarım (PyTorch)

Qwen istemcileri süreç içinde çalışır: temel model GPU'ya bir kez yüklenir, LoRA
adapter'ları ona adla eklenip çağrı başına değiştirilir; çok sayıda adapter tek bir
7B modelin belleğine sığar. `batch_size` her istemcide ayarlanabilir (bellek yetmezse
düşür). DeepSeek gibi dış API istemcileri (`"backend": "openai"`) olduğu gibi kalır.

## Notlar / bilinçli tasarım kararları

* Plan IR'ında alan yolları mantıksaldır (`cast.name`, `Person.name`); dizi/nested/ilişki bilgisi yalnızca
  şemadadır. Çoklu varlıklı planlarda bağlantı yolunu (hangi ilişki tipi) customizer seçer — deterministik
  çevirici en kısa şema yolunu kullanır, bu nedenle *faithful* oranı erişim-yapısı belirsizliğinin bir ölçüsüdür.
* `CONTAINS / STARTS WITH / ENDS WITH` niyet düzeyinde büyük/küçük harf duyarsızdır.
* Execution eşleşmesi kolon adından bağımsızdır; gevşek sürüm fazladan tahmin kolonuna izin verir
  (ES `doc_count`, projeksiyonsuz `find`), katı sürüm (`ex_acc_strict`) izin vermez; ikisi de raporlanır.
* ES'te `terms` kovaları `doc_count`'u her zaman döndürdüğünden, plan karşılaştırmasında gruplu
  `COUNT(*)` projeksiyonu ES için örtük kabul edilir.
