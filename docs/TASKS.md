# NL2XQuery — Kod Görevleri (Task Planı)

Tez planındaki kod gerektiren kısımlar aşağıdaki görevlere bölündü. Her görev
ayrı bir commit olarak uygulanır; numaralar tez planındaki maddelerle eşleşir.

| # | Görev | Plan maddesi | Modüller |
|---|-------|--------------|----------|
| T0 | Altyapı: ortak veri modeli (`Example`), şema modeli (alan tipleri: düz / dizi / nested / keyword-text / ilişki), JSONL G/Ç, dil adaptörü arayüzü | — | `nl2xq/data/{examples,schema}.py`, `nl2xq/langs/base.py` |
| T1a | Dil ayrıştırıcıları + sorgu iskeleti (skeleton) çıkarımı: MQL (mongo shell), Cypher, ES Query DSL, SQL | 1 | `nl2xq/langs/{jsobj,mql,cypher,es,sql}.py` |
| T1b | İskelete göre sızıntısız bölme (group split) + sızıntı denetimi | 1 | `nl2xq/data/split.py` |
| T1c | Text2Cypher gürültü denetimi (ayrıştırma, şema ihlali, literal uyumsuzluğu, çelişen kopyalar, boş sonuç) | 1 | `nl2xq/data/audit_cypher.py` |
| T1d | ES setinin MQL ile execution uyumu üzerinden doğrulanması (gerçek ES/Mongo ya da bellek-içi motorlar) | 1 | `nl2xq/data/validate_es.py`, `nl2xq/langs/es_engine.py`, `nl2xq/eval/execution.py` |
| T2a | Plan (IR) veri yapısı + metin grameri (yazıcı/ayrıştırıcı), kanonikleştirme, plan farkı | 2 | `nl2xq/ir/{plan,grammar}.py` |
| T2b | Sorgu→IR çıkarıcılar (SQL, MQL, Cypher, ES) ve IR→sorgu deterministik çeviriciler; kapsama oranı raporu | 2 | `nl2xq/langs/*`, `nl2xq/ir/coverage.py` |
| T2c | İskelet kümeleme + plan/alan-tipi imzasına göre şablon kütüphanesi ve getirme | 2 | `nl2xq/templates/library.py` |
| T3a | LLM istemcileri (HF+PEFT, vLLM, OpenAI-uyumlu/DeepSeek, mock), prompt kurucular, BM25 | 3 | `nl2xq/llm/*`, `nl2xq/retrieval/bm25.py` |
| T3b | LoRA SFT eğitim betiği (k örnek / tam veri / ardışık SQL→hedef) | 3, 4 | `nl2xq/training/*` |
| T3c | Baselineler: zero-shot, soru-benzerliği few-shot, doğrudan LoRA (k/tam), SQL-pivot, SQL→hedef ardışık FT, eşit bütçeli self-consistency | 3 | `nl2xq/methods/baselines.py`, `nl2xq/methods/self_consistency.py` |
| T4a | Planlayıcı: Spider/WikiSQL → IR eğitim verisi, DeepSeek CoT izleri (önbellekli), planlayıcı çıkarımı | 4 | `nl2xq/methods/planner.py`, `nl2xq/data/sql_corpora.py` |
| T4b | Customizer'lar: çeşitlilik için k-örnek seçimi + LoRA; plan/alan-tipi ile şablon getiren few-shot; iki aşamalı boru hattı | 4 | `nl2xq/selection.py`, `nl2xq/methods/{customizer,pipeline}.py` |
| T5 | Değerlendirme: execution accuracy, öğrenme eğrileri (k=0/50/200/tam), yapısal kovalar, 3 seed, McNemar/bootstrap/Holm, plan-vs-grounding hata analizi, ablasyon koşucusu | 5 | `nl2xq/eval/*`, `nl2xq/experiments/runner.py`, `configs/` |
| T6 | (Opsiyonel) SPARQL adaptörü: IR→SPARQL, rdflib ile yürütme, 50 örnekli deney yapılandırması | 6 | `nl2xq/langs/sparql.py` |

Veri setlerinin `data/raw/` altında bulunduğu varsayılır; beklenen biçimler `README.md`'de.

## Durum

Tüm görevler (T0–T6) uygulandı; her biri ayrı commit. `pytest -q` ile 86 test: ayrıştırıcılar,
iskelet bölme, gürültü denetimi, ES doğrulaması (bellek-içi ES + mongomock), IR round-trip ve MQL↔ES
çapraz execution uyumu, şablon getirme, seçim, baselineler, planlayıcı, iki aşamalı boru hattı,
istatistik testleri, hata analizi ve mock LLM'lerle uçtan uca koşucu. GPU gerektiren kısımlar
(LoRA eğitimi, gerçek model çıkarımı) ve canlı veritabanı yürütücüleri burada çalıştırılmadı.
