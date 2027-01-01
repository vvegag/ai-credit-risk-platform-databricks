# 🏗️ Architecture — AI Credit Risk Platform

## 📐 Overview

End-to-end Machine Learning system for delinquency prediction and cashflow forecasting, built on
Databricks with a Medallion architecture and a PySpark-native pipeline.

```
┌─────────────────────────────────────────────────────────────────┐
│                       DATA SOURCES                              │
│  Synthetic generator (02_ingestion/01_)  │  Manual CSVs (02_)   │
└───────────┬───────────────────────────────┴───────────┬─────────┘
            ▼                                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  🥉 BRONZE — credit_risk.bronze.*                                │
│  clientes, faturas (partitioned by ano_mes_emissao), pagamentos  │
│  Raw data, no transformation                                     │
└───────────┬───────────────────────────────────────────────────────┘
            │ PySpark DataFrame API (03_feature_engineering/01_)
            ▼
┌─────────────────────────────────────────────────────────────────┐
│  🥈 SILVER — credit_risk.silver.*                                 │
│  clientes, faturas_enriquecidas (joins with payments, dias_atraso,│
│  valor_em_aberto, pago_flag)                                      │
└───────────┬───────────────────────────────────────────────────────┘
            │ Feature engineering (03_feature_engineering/02_–04_)
            ▼
┌─────────────────────────────────────────────────────────────────┐
│  🥇 GOLD — credit_risk.gold.*                                     │
│  features_agregadas → features_rfm → features_ml (final ML table) │
│  model_predictions, model_metrics, model_alerts, model_versions,  │
│  forecast_cashflow, previsao_valor_inadimplente,                  │
│  validacao_notas_fiscais, monitoring_logs                         │
└─────────────────────────────────────────────────────────────────┘
```

The ASCII diagram above shows the Medallion data flow; the Mermaid diagram below complements it
with the full component graph (ingestion → modeling → registry → MLOps/monitoring → RAG), matching
the numbered components described in the next section. GitHub renders this natively, no extra tooling
needed.

```mermaid
flowchart TD
    subgraph ING["1️⃣ Ingestion — 02_ingestion/"]
        SRC1[Synthetic generator]
        SRC2[Manual CSVs]
    end

    subgraph BRZ["🥉 Bronze"]
        B1[(clientes)]
        B2[(faturas)]
        B3[(pagamentos)]
    end

    subgraph SLV["2️⃣ Silver — 03_feature_engineering/01_"]
        S1[(clientes)]
        S2[(faturas_enriquecidas)]
    end

    subgraph GLD["3️⃣ Gold / Feature Store — 03_feature_engineering/02_-04_"]
        G1[(features_agregadas)]
        G2[(features_rfm)]
        G3[(features_ml)]
    end

    subgraph MOD["4️⃣ Modeling — 04_modeling/"]
        M1[Classifier XGBoost+SHAP]
        M2[Regressor XGBoost]
        M3[Forecast Prophet]
        M4[AutoML/LightGBM comparison]
    end

    subgraph REG["5️⃣ UC Model Registry — Champion/Challenger"]
        R1[(credit_risk_classifier)]
        R2[(credit_risk_regressor)]
        R3[(credit_risk_forecast)]
    end

    subgraph OPS["6️⃣ MLOps & Monitoring — 05_mlops/, 07_monitoring/"]
        OP1[Retrain + Drift + Promote]
        OP2[Model Serving + Inference Tables]
        OP3[Standalone Drift Detection]
    end

    subgraph OUT["🥇 Gold Outputs"]
        O1[(model_predictions)]
        O2[(model_metrics / alerts / versions)]
    end

    subgraph RAGX["7️⃣ RAG — 06_rag_validation/, 10_rag_agent/"]
        RAG1[Prototype: local FAISS]
        RAG2[Production: Vector Search + LangChain]
    end

    SRC1 --> B1
    SRC1 --> B2
    SRC1 --> B3
    SRC2 --> B2
    SRC2 --> B3
    B1 --> S1
    B2 --> S2
    B3 --> S2
    S1 --> G1
    S2 --> G1
    G1 --> G2
    G2 --> G3
    G3 --> M1
    G3 --> M2
    G3 --> M3
    G3 --> M4
    M1 --> R1
    M2 --> R2
    M3 --> R3
    R1 --> OP1
    OP1 --> O1
    OP1 --> O2
    R1 --> OP2
    OP2 --> O1
    O1 --> OP3
```

> **Nota**: o bloco RAG (7️⃣) é intencionalmente desconectado do fluxo principal — ele indexa
> documentos (contratos, PDFs) de forma independente do pipeline de features/modelagem, não consome
> nem alimenta `gold.features_ml`.

---

## 🧱 Components

### 1. Data Ingestion (`02_ingestion/`)
Synthetic Bronze data generation and a CSV Auto Loader path — both PySpark-native (`spark.createDataFrame`,
`readStream`/`writeStream`), no `toPandas()` round-trips.

### 2. Silver Transformation (`03_feature_engineering/01_transformacao_silver.py`)
Cleans and types Bronze data, joins `faturas` with `pagamentos`, and derives `valor_em_aberto` /
`pago_flag`. 100% PySpark DataFrame API.

### 3. Gold / Feature Store (`03_feature_engineering/02_`–`04_`)
- **02_transformacao_gold**: temporal aggregates (90/180/365d), payment/delinquency rates
- **03_feature_store_rfm**: Recency/Frequency/Monetary scoring
- **04_clustering_features_ml**: `VectorAssembler` → `StandardScaler` → `KMeans(k=4)` behavioral profiles

`credit_risk.gold.features_ml` is the single feature table consumed by every model in `04_modeling/`.

### 4. Modeling (`04_modeling/`)
| Notebook | Model | Library |
|---|---|---|
| `01_modelo_classificacao_risco` | Delinquency classifier | XGBoost + SHAP |
| `02_modelo_regressao` | Monetary value at risk | XGBoost Regressor |
| `03_modelo_forecast_cashflow` | 90-day cashflow forecast | Prophet |

### 5. Model Registry (Unity Catalog)
Both `04_modeling/01_modelo_classificacao_risco.py` and `05_mlops/01_mlops_pipeline.py` register
to the **same** Unity Catalog Model Registry entry (`credit_risk.gold.credit_risk_classifier`) —
via `mlflow.xgboost.log_model(..., registered_model_name=...)`, not a legacy workspace registry
and not a loose pickle file. Promotion uses `Champion`/`Challenger` **aliases**
(`MlflowClient.set_registered_model_alias`), not raw version numbers:
- `04_modeling/01_` bootstraps the **first** Champion on a fresh catalog (no-op if one already exists).
- `05_mlops/01_mlops_pipeline.py` owns retraining and promotion: it compares the new model's metrics
  against the *current Champion's* real metrics (pulled from the registry, not hardcoded), and on
  approval promotes the new version to Champion while the previous Champion steps down to Challenger
  — a one-step rollback path, not a full A/B framework.
- Both notebooks score `credit_risk.gold.model_predictions` by loading `models:/.../@Champion`, so the
  predictions table always reflects whichever model is actually promoted, not whatever was last trained
  in memory.

`04_modeling/02_modelo_regressao.py` registers to its own entry (`credit_risk.gold.credit_risk_regressor`)
using the same log-model-with-`registered_model_name` + Volume-UC-fallback pattern, and bootstraps a first
Champion the same way. Unlike the classifier, there is no dedicated retraining/promotion pipeline for the
regressor yet — the Champion alias is set once (bootstrap) and not compared/re-promoted on later runs.
`04_modeling/03_modelo_forecast_cashflow.py` follows the same pattern for its own entry
(`credit_risk.gold.credit_risk_forecast`).

**`04_modeling/04_automl_lightgbm_comparacao.py` deliberately does *not* register to the Model
Registry.** Unlike the regressor and forecast notebooks, which solve different business problems
and therefore warrant their own registry entries, the LightGBM model there targets the *same*
problem as `credit_risk_classifier` (delinquency classification) — a problem that already has a
governed Champion/Challenger owner in `05_mlops/01_mlops_pipeline.py`. Registering it separately
would create a second, ungoverned candidate for the same problem with no comparison/promotion
process pointing at it. The run is still fully tracked in the MLflow Experiment (comparable,
reproducible) — what's intentionally missing is a registry entry, not tracking. If LightGBM ever
becomes a real production candidate, it should enter as a Challenger in
`05_mlops/01_mlops_pipeline.py`'s existing comparison flow, not gain a parallel registry entry.

### 6. MLOps (`05_mlops/01_mlops_pipeline.py`) and Monitoring (`07_monitoring/`)
Two complementary layers: a fuller MLOps pipeline that retrains, checks drift, and logs
metrics/alerts/versions to dedicated Gold tables on every run; and a lightweight, standalone
KS-test drift/health-check notebook for quick, ad-hoc inspection. Production metrics in the MLOps
pipeline are computed from the **real** `gold.model_predictions` table (which already carries the
ground-truth label `perfil_real`) — not simulated with `np.random`.

### 7. RAG (`06_rag_validation/` and `10_rag_agent/`)
Two implementations at different maturity levels, kept side by side on purpose:
- `06_rag_validation/01_rag_notas_fiscais.py` — **prototype**: simulated invoice text written to
  `.txt` files, local FAISS index.
- `10_rag_agent/` — **real Databricks Vector Search**: generates actual PDFs (`reportlab`), extracts/
  chunks text (`pypdf`), embeds, and syncs to a managed Vector Search index
  (`credit_risk.documentos.credit_docs_vector_index`) via Change Data Feed on the underlying Delta
  table. Includes a LangChain agent (`src/rag_agent.py`) for conversational retrieval and a Model
  Serving deploy script (`deploy/model_serving.py`).

---

## 🐍 PySpark-first convention

All ETL, joins, aggregations, and filtering over Bronze/Silver/Gold tables must use the Spark
DataFrame API or Spark SQL — not pandas. `.toPandas()` is only acceptable:

1. **Immediately before** a `.fit()` call for a library with no Spark-native equivalent, on an
   already-small, already-aggregated table (one row per client): XGBoost's sklearn API, SHAP's
   `TreeExplainer`, Prophet.
2. For **synthetic data generation** with numpy/random distributions in `02_ingestion` (small,
   one-off, not part of the recurring pipeline).

Anywhere a `.apply(axis=1)` or `.iterrows()` shows up on a Spark-sourced DataFrame is a bug —
replace it with vectorized pandas (`np.select`, `str.contains`, boolean masks) or push the logic
back into Spark. `06_rag_validation/01_rag_notas_fiscais.py` documents a worked example of this
(validation rules implemented with `np.select` instead of row-wise `.apply`).

**Known exceptions to this policy (acknowledged, not fixed)**: `06_rag_validation/01_rag_notas_fiscais.py`
and `10_rag_agent/notebooks/01_gerar_documentos_credito.py` both call `.toPandas()` on
invoice/payment-grain tables (not the one-row-per-client tables the two exceptions above cover) to
generate document text/PDFs row by row. This is acceptable at the synthetic data volume used today
(a few thousand invoices) but would **not** scale to real production invoice volume — at that point
these notebooks would need the document-generation logic rewritten with `mapInPandas`/`pandas_udf`
(keeps the per-row Python logic but runs it distributed across the Spark cluster instead of
collecting everything to the driver first).

`.cache()`/`.persist()` are avoided on Spark DataFrames project-wide: on serverless compute they
compile down to a `PERSIST TABLE` RPC, which raises `NOT_SUPPORTED_WITH_SERVERLESS`
(see `04_modeling/01_modelo_classificacao_risco.py`, `07_monitoring/01_drift_detection.py`, both hit
this in practice and were fixed by dropping the cache call).

---

## ⚡ Performance & Delta maintenance

- **Partitioning**: `bronze.faturas` and `silver.faturas_enriquecidas` are partitioned by
  `ano_mes_emissao` (year-month), matching the temporal filters used across feature engineering and
  monitoring.
- **OPTIMIZE + ZORDER**: `01_setup/03_manutencao_delta.py` runs `OPTIMIZE ... ZORDER BY` on the most
  frequently joined/filtered Gold tables (`id_cliente`), and on `silver.faturas_enriquecidas`
  (`id_cliente, data_vencimento`).
- **VACUUM**: same notebook, default 7-day retention. Wired into `databricks.yml` as the
  `manutencao_delta` task, which runs after every branch of the weekly scheduled Job finishes
  writing — it's a maintenance step, not part of the data-producing critical path, but it does run
  automatically now (previously manual-only).
- **Photon**: recommended (cluster/warehouse setting, not code) — the workload is dominated by
  SQL/DataFrame aggregations (feature engineering, drift detection), which benefit directly from
  Photon's vectorized engine.

---

## 🔐 Governance

- **Catalog**: `credit_risk` (parameterized via a `catalog` widget in every notebook — never
  hardcoded, so the same code runs against any catalog name/workspace)
- **Schemas**: `bronze`, `silver`, `gold`
- **Permissions**: `01_setup/02_configurar_permissoes.py` — data engineers (full access),
  data scientists (read bronze/silver, full gold), business users (read gold only)
- **Auditability**: Delta Time Travel, MLflow experiment tracking, Unity Catalog lineage (see
  "Lineage" subsection below for how to actually generate/read it for `gold.features_ml`)

### Cost governance (cluster/warehouse sizing, budget)

- **Compute model**: `databricks.yml` defines no `job_clusters` — every task in `credit_risk_pipeline`
  runs on **Serverless Compute** (matches the README prerequisite: "Serverless Compute, or a cluster
  with ML Runtime 14+"). This removes most of the traditional cluster-sizing decision (worker count,
  instance type, autoscaling min/max): there's no fixed cluster to size, Databricks scales the
  serverless compute plane per task automatically. Photon (see Performance section above) is a
  cluster/warehouse-level setting, not something this repo's code controls.
- **Schedule as the primary cost lever**: with serverless pay-per-use compute, the real budget control
  is *how often* the Job runs, not cluster size. `credit_risk_pipeline`'s schedule
  (`quartz_cron_expression: "0 0 6 ? * MON"`, weekly) ships with `pause_status: PAUSED` — it never
  incurs scheduled spend until a human explicitly activates it after validating a first manual run.
- **Blast-radius limits per task**: every task caps `timeout_seconds: 3600` and `max_retries: 1`
  (`min_retry_interval_millis: 120000`), so a stuck or looping task burns at most ~1h of compute plus
  one retry, not an unbounded runaway. `email_notifications.on_failure` alerts same-day on any task
  failure, so a broken (and wastefully re-running) pipeline doesn't go unnoticed until the next
  manual check.
- **SQL Warehouse (dashboards, `08_dashboards/`)**: the Lakeview dashboards query Gold tables through
  a SQL Warehouse, not a notebook cluster. Given this project's data volume (synthetic, low-hundreds-
  of-MB Gold tables) and query pattern (simple aggregations, not concurrent BI load), the recommended
  sizing is the smallest **Serverless SQL Warehouse** (2X-Small/X-Small) with a short auto-stop window
  (e.g. 10 minutes) — there's no workload here that benefits from a larger warehouse.
- **Budget note**: nothing in this repo reserves capacity ahead of time — Job tasks and the SQL
  Warehouse are both pay-per-use serverless, so actual monthly cost tracks usage frequency, not a
  fixed allocation. No standing capacity-planning exercise is needed beyond keeping the schedule
  paused/manual until a real usage pattern (not just this portfolio demo) justifies enabling it.

### Lineage (UC Lineage Graph)

Unity Catalog captures table-level (and column-level) lineage automatically from every Spark
read/write it can observe — no extra instrumentation needed in this repo's notebooks. For
`credit_risk.gold.features_ml`, the upstream chain that UC lineage will show is:

```
bronze.clientes ─┐
                 ├─(01_transformacao_silver.py)─► silver.clientes ─┐
bronze.faturas ──┼─(01_transformacao_silver.py)─► silver.faturas_enriquecidas ─┤
                 │                                                 ├─(02_transformacao_gold.py)─► gold.features_agregadas
bronze.pagamentos┘                                                 │
                                                                    │
bronze.faturas ─────────────────────────────────────(03_feature_store_rfm.py)─► gold.features_rfm
                                                                                        │
                                                                        (04_clustering_features_ml.py)
                                                                                        ▼
                                                                                gold.features_ml
```

**How to generate it**: nothing to run — lineage is captured the first time each notebook
executes a read+write in the same job/session (i.e. after the first successful run of
`02_ingestion/01_popular_dados_completos.py` → `03_feature_engineering/01_transformacao_silver.py`
→ `02_transformacao_gold.py` → `03_feature_store_rfm.py` → `04_clustering_features_ml.py`, or
after one run of the `credit_risk_pipeline` Job). Lineage accumulates incrementally with every
subsequent run; there's no backfill needed and no separate "enable lineage" step beyond having
Unity Catalog enabled on the metastore (already a prerequisite for this whole project).

**How to read it** (either works, no admin privilege required — any user with `SELECT` on the
table can view its lineage):

1. **Catalog Explorer (UI)** — Databricks workspace → **Catalog** → navigate to
   `credit_risk` → `gold` → `features_ml` → **Lineage** tab. Shows upstream tables
   (`features_rfm`, `features_agregadas`, `silver.faturas_enriquecidas`, `silver.clientes`,
   the three `bronze` tables) and downstream consumers (the notebooks/jobs in
   `04_modeling/` that read `features_ml`, plus any registered models or dashboards built on
   it). Click a node to expand further upstream/downstream, or switch to the **Columns** sub-tab
   for column-level lineage (e.g. tracing `perfil_comportamental` back to the `KMeans` clustering
   step in `04_clustering_features_ml.py`).
2. **System tables (SQL, for programmatic/auditable queries)** — query
   `system.access.table_lineage` directly, e.g.:
   ```sql
   SELECT source_table_full_name, target_table_full_name, source_type, entity_run_id, event_time
   FROM system.access.table_lineage
   WHERE target_table_full_name = 'credit_risk.gold.features_ml'
   ORDER BY event_time DESC;
   ```
   (requires the `system` catalog to be enabled on the metastore, which is a one-time
   metastore-admin action — if `system.access.table_lineage` isn't queryable, that's the gap to
   close, not a lineage bug). `system.access.column_lineage` gives the column-level equivalent.
3. **REST API** — `GET /api/2.0/lineage-tracking/table-lineage` with
   `{"table_name": "credit_risk.gold.features_ml"}` returns the same upstream/downstream graph as
   the UI, useful for scripting a lineage export/audit outside the workspace.

### Sensitive data (known gap, documented design — not implemented)

`bronze.clientes.cnpj` is stored as plaintext today (a Brazilian legal-entity ID, same
sensitivity class as an individual's CPF), with no column-level masking, classification tag, or
row-level security, and no LGPD-specific documentation elsewhere in this repo. This wasn't
implemented because Unity Catalog row filters/column masks require workspace-admin privileges
that aren't reliably available on the trial/academic accounts this project has been validated
against — not because it's out of scope for a real deployment. The intended design, if/when a
workspace with the right privileges is available:

1. **Column mask** on `cnpj` (`ALTER TABLE ... ALTER COLUMN cnpj SET MASK ...`) — a SQL function
   that returns the full value to `data_engineers`/`data_scientists` (need it for joins/dedup) and
   a redacted form (e.g. only the first 2 and last 2 digits) to `business_users`.
2. **Column tag** (`SET TAGS ('sensitivity' = 'pii')`) on `cnpj`, so it shows up in Unity Catalog's
   built-in classification/lineage UI instead of being indistinguishable from any other string
   column.
3. Document the masking rule in `DICIONARIO_DADOS.md` next to the column definition, so the data
   contract and the actual enforcement don't drift apart.

---

## ⚖️ Design Trade-offs

Performance tuning decisions (partitioning, `OPTIMIZE`/`ZORDER`, serverless sizing) are covered
above. This section collects the broader "why this, not that" design decisions made across the
project — each with the alternative considered and why it was rejected for this repo's context.
Decisions already justified in detail elsewhere are referenced, not repeated.

1. **Medallion (Bronze/Silver/Gold) vs. a single flat table** — extra storage and write
   amplification (the same record persisted 2-3 times) in exchange for debuggability,
   reprocessability (re-running Silver/Gold without re-ingesting Bronze) and a clear contract per
   stage. At this repo's scale (low-hundreds-of-MB tables) the storage cost is negligible, so the
   trade favors Medallion with no real downside here — it would need re-evaluating only at a scale
   where duplicate storage/write-amplification becomes material.
2. **Delta Lake vs. plain Parquet** — ACID writes, Time Travel (used for auditability, see
   Governance below) and declared constraints (Fase F's `ALTER TABLE ... ADD CONSTRAINT`) cost the
   periodic `OPTIMIZE`/`VACUUM` maintenance described above, which plain Parquet wouldn't need.
   Accepted because those governance/audit requirements are a harder requirement for a credit-risk
   system than saving that maintenance cost.
3. **Champion/Challenger aliases vs. a full A/B testing framework** — `05_mlops/01_mlops_pipeline.py`
   implements a one-step rollback (current Champion ↔ new Challenger, see "Model Registry" above)
   rather than routing live traffic across multiple model versions at once. Simpler to reason about
   and operate, at the cost of not measuring real-world A/B performance before promotion — acceptable
   here because promotion is decided from held-out test metrics, and there is no live production
   traffic to split in a portfolio project.
4. **XGBoost (not LightGBM) as the governed classifier** — `04_automl_lightgbm_comparacao.py` exists
   purely as a tracked comparison baseline (see "Model Registry" above), not a candidate swap.
   XGBoost stays the governed model because changing the Champion's algorithm is a product decision
   with retraining/monitoring-pipeline implications, not something to change on a single comparison
   run.
5. **Prophet for cashflow forecasting** — chosen over a custom ARIMA/deep-learning forecaster for
   interpretability (trend/seasonality decomposition out of the box) and low maintenance. The
   trade-off is a weaker fit on non-additive seasonality, accepted given the project's 90-day
   horizon and the synthetic data's simple seasonal pattern.
6. **No `.cache()`/`.persist()` on Spark DataFrames** (mechanism described in "PySpark-first
   convention" above) — forced by serverless compute, not chosen for performance: some DataFrames
   are recomputed from source on every reference instead of cached once. Accepted because Databricks
   serverless doesn't support `PERSIST TABLE`, and moving those notebooks to a non-serverless cluster
   just to enable caching would undercut the "Serverless Compute" prerequisite in the README.
7. **Serverless compute vs. a sized interactive/job cluster** (expanded in "Cost governance" above)
   — trades per-task cold-start latency and no control over instance type for zero cluster-sizing
   decisions and pay-per-use billing. Accepted given this project's low, bursty (weekly) usage
   pattern: an always-on cluster would cost more for idle time than the cold-start latency costs in
   wall-clock time here.
8. **Synthetic data generation instead of a real/anonymized dataset** — makes the project runnable
   by anyone without access to real credit data or an NDA, at the cost of the limitations already
   tracked in the classifier's Model Card (`limitacoes_conhecidas`: no real temporal drift, KS
   possibly inflated) and the discarded temporal-split analysis (Fase J). Accepted because a
   portfolio/demo project's reproducibility requirement outweighs realism here; a real deployment
   would need to revisit every metric currently validated only against synthetic data.

---

## 🚀 Roadmap

See the [README](../README.md#-roadmap) for the current split between what's implemented in this
repo and what's documented as future work.
