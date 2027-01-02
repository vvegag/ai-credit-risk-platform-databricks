# 📖 Usage Guide — AI Credit Risk Platform

See the [README](../README.md#-quick-start) for full setup instructions (Asset Bundle or manual).
This guide covers day-to-day usage once the pipeline has been run at least once.

## 🔍 Querying the Data

```sql
-- Highest-risk invoices still open
SELECT id_fatura, id_cliente, valor_total, dias_atraso, valor_em_aberto
FROM credit_risk.silver.faturas_enriquecidas
WHERE pago_flag = 0 AND dias_atraso > 30
ORDER BY valor_em_aberto DESC;

-- Clients with the highest predicted delinquency probability
SELECT id_cliente, perfil_comportamental, probabilidade_inadimplencia
FROM credit_risk.gold.model_predictions
WHERE predicao_inadimplente = 1
ORDER BY probabilidade_inadimplencia DESC
LIMIT 20;
```

---

## 🔬 Using the Trained Model

### Load from MLflow

```python
import mlflow

run_id = "<run_id_from_mlflow_experiment>"
model = mlflow.xgboost.load_model(f"runs:/{run_id}/model")
```

### Batch scoring

```python
CATALOG = "credit_risk"
df = spark.table(f"{CATALOG}.gold.features_ml").toPandas()
# Apply the same feature selection / one-hot encoding used in
# 04_modeling/01_modelo_classificacao_risco.py before predicting.
```

`05_mlops/01_mlops_pipeline.py` already implements a full retraining + validation + versioning
flow — prefer extending that notebook over writing a new scoring script from scratch.

---

## 📈 KS and Decile Table

`04_modeling/01_modelo_classificacao_risco.py` evaluates the classifier with **KS
(Kolmogorov-Smirnov)** and a **decile table**, alongside the AUC-ROC/precision/recall metrics
already there. This isn't a random addition — KS is the market-standard metric for risk
separation in credit and propensity models specifically (used more than AUC-ROC in this
domain).

### What KS measures

KS is the maximum distance between the cumulative distributions of the model's score for the
two classes (adimplente vs. inadimplente) — computed with `scipy.stats.ks_2samp`, not a manual
CDF implementation. A higher KS means the model separates the two populations further apart at
their best-discriminating threshold. As a rule of thumb in credit risk: KS < 0.20 is weak,
0.20–0.40 reasonable, 0.40–0.60 good, and above ~0.60–0.70 starts being **unusually high** for
a real-world risk/propensity model — worth double-checking rather than celebrating.

### How to read the decile table

The test set is split into 10 groups by predicted score (`pd.qcut`), decile 1 = highest risk.
For a model that's actually separating risk well, the delinquency rate should **decrease
monotonically** from decile 1 to decile 10 — that's the same shape used in real credit scoring
reports to sanity-check a score before deploying it. The notebook prints a warning (not a hard
failure) if it finds inversions, since small per-decile samples can produce 1–2 non-monotonic
steps without indicating a real problem.

### Interpreting a suspiciously high test-set KS

If test-set KS goes above `KS_TESTE_LIMIAR_SUSPEITO` (0.70, defined as a named constant in the
notebook cell, not a magic number), the notebook prints an explicit alert. **This is not a new,
disconnected check** — it's a second lens on the exact same risk the notebook's existing
"Análise de Target Leakage" section (correlation > 0.95 against the target) already looks for.
A test-set KS that's implausibly good is one of the most common real-world signals of target
leakage or a proxy variable that only exists because of/after the outcome you're trying to
predict — the same reasoning used to diagnose it applies regardless of which signal (raw
correlation or KS) surfaced it first. On this project's synthetic data, a high KS can be
expected (synthetic separation tends to be cleaner than real data) — the alert is a prompt to
check, not a claim that something is broken.

---

## 📊 Dashboards and Genie Space

Dashboard exports live in `08_dashboards/exports/` (`.lvdash.json`) — import them via
**Dashboards → Import** in the Databricks UI, then point the datasets at `credit_risk.gold.*`.

For a **Genie Space** (documented as future work — not built in this repo), point it at
`credit_risk.gold.model_predictions` and `credit_risk.gold.features_ml`. Example questions:
- "Which clients have more than R$100k in `valor_em_aberto`?"
- "What's the delinquency rate by `perfil_comportamental`?"

---

## 🚀 Deploy: dev → staging → prod

`databricks.yml` define três targets do Asset Bundle — `dev` (default), `staging` e `prod`. Os
três deployam **exatamente o mesmo Job/DAG** (`credit_risk_pipeline`, definido uma única vez em
`resources.jobs`); o que muda entre eles é só a variável `catalog`, que cada target sobrescreve:

| Target | Catálogo Unity Catalog | `mode` |
|---|---|---|
| `dev` | `credit_risk` | `development` (prefixa recursos com o usuário, pausa schedules) |
| `staging` | `credit_risk_staging` | `production` |
| `prod` | `credit_risk_prod` | `production` |

Isso dá isolamento total de dados entre ambientes — cada catálogo tem seus próprios schemas
`bronze`/`silver`/`gold`, sem risco de um deploy de teste escrever em cima de dados de produção.

### Passo a passo de promoção

```bash
# 1. Validar em dev primeiro (catálogo credit_risk)
databricks bundle deploy -t dev
databricks bundle run credit_risk_pipeline -t dev

# 2. Depois que o código já está mergeado em main (fluxo dev -> main deste repo),
#    deployar o mesmo código pra staging (catálogo credit_risk_staging)
databricks bundle deploy -t staging
databricks bundle run credit_risk_pipeline -t staging

# 3. Só depois de validar staging, promover pra prod (catálogo credit_risk_prod)
databricks bundle deploy -t prod
databricks bundle run credit_risk_pipeline -t prod
```

Não existe cópia/migração de dados entre catálogos — cada ambiente roda a ingestão sintética e o
pipeline completo de forma independente (mesma lógica descrita em
[🔀 Switching Databricks Accounts/Workspaces](#-switching-databricks-accountsworkspaces) acima,
aplicada agora entre catálogos do mesmo workspace em vez de entre workspaces).

### Limitações conhecidas (documentadas, não implementadas)

- **`run_as` de service principal**: os targets `staging`/`prod` não definem `run_as` — isso
  exige um privilégio de admin de workspace que não está garantido nas contas trial/acadêmicas
  usadas para validar este projeto. Sem isso, `bundle deploy -t staging`/`-t prod` roda com a
  identidade de quem executa o comando, não com uma identidade de serviço dedicada. Ver o item
  correspondente `[blocked: ...]` na Fase D de `09_docs/ROADMAP_TECNICO.md`.
- **`schedule`/`email_notifications` compartilhados**: como os três targets reusam a mesma
  definição de Job em `resources.jobs`, o cron semanal (`MON 6h`, hoje `PAUSED`) e o alerta por
  e-mail em caso de falha valem igualmente para dev/staging/prod. Ativar o schedule só em `prod`
  (por exemplo) exigiria um override de recurso por target, não feito aqui pra manter a mudança
  pequena — reative manualmente por ambiente via `pause_status` na UI do Job, se precisar.

---

## 🔄 Retraining

`05_mlops/01_mlops_pipeline.py` implements the retraining workflow: load current data, retrain,
compare metrics against the previous version, and decide whether to promote the new model — logging
the decision to `credit_risk.gold.model_versions` and `model_alerts`. Trigger it manually, or wire it
into the scheduled Job defined in `databricks.yml`.

---

## 📧 E-mail Alerts for Drift/Performance

`check_alerts()` in `05_mlops/01_mlops_pipeline.py` always logs every alert to
`credit_risk.gold.model_alerts`, regardless of severity. For `high`/`critical` severity, it also
calls `enviar_alertas_por_email()`, which sends a notification e-mail — a separate channel from the
Job-level `email_notifications.on_failure` already configured in `databricks.yml` (that one fires
only when a task *fails to run*; this one fires when a task runs fine but the **model itself**
degrades — drift, AUC-ROC drop, F1 drop, volume anomaly).

### One-time setup: SMTP Secret Scope

The sender's SMTP credentials are never hardcoded — they're read from a Databricks Secret Scope
named `credit_risk_alerts` (see `SECRET_SCOPE_SMTP` in the notebook). Create it once per workspace:

```bash
databricks secrets create-scope credit_risk_alerts
databricks secrets put-secret credit_risk_alerts smtp_host --string-value smtp.gmail.com
databricks secrets put-secret credit_risk_alerts smtp_port --string-value 587
databricks secrets put-secret credit_risk_alerts smtp_user --string-value "<sender-email>"
databricks secrets put-secret credit_risk_alerts smtp_password --string-value "<app-password>"
```

For Gmail, `smtp_password` must be an
[App Password](https://myaccount.google.com/apppasswords) (2-Step Verification enabled on the
sender account), not the account's login password. Any SMTP provider works the same way — just
change `smtp_host`/`smtp_port`.

The recipient is fixed to `EMAIL_ALERTA` in the notebook (currently
`valdomiro.vega@alumni.usp.br`, the same address already used for Job-failure notifications in
`databricks.yml`) — change that constant, not the secret scope, to redirect alerts.

**If the scope doesn't exist** (e.g. a fresh dev workspace), `enviar_alertas_por_email()` catches
the exception, prints a warning, and returns — the alert is still recorded in `model_alerts`
either way; e-mail is an additional notification channel, not the source of truth.

---

## 🔀 Switching Databricks Accounts/Workspaces

The project was built to be account-agnostic on purpose — every table reference is parameterized
via the `catalog` widget, there are no hardcoded personal paths, and `databricks.yml` deploys the
whole pipeline as a single Job. This matters in practice if you study/experiment across multiple
Databricks accounts (e.g. a Free Edition workspace and a student/trial workspace with separate
compute limits) and need to move between them when one runs out of credits.

**GitHub is the source of truth, not any single Databricks account.** Nothing important should
live only inside a workspace:

1. Before switching accounts, make sure your latest code is committed and pushed (`git push`).
   Anything uncommitted is the only thing you can actually lose.
2. On the new account: clone/pull the repo into a Databricks Repo, then run:
   ```bash
   databricks bundle deploy -t dev
   databricks bundle run credit_risk_pipeline -t dev
   ```
   This recreates the catalog, regenerates the synthetic data, retrains all 3 models, registers
   them in the new account's Unity Catalog Model Registry, and rebuilds the RAG Vector Search
   index — all from scratch, in one command.
3. Don't try to migrate MLflow experiments, registered models, or Delta tables between accounts —
   it's not worth the effort. Everything here is synthetic and fully reproducible; re-running the
   pipeline on the new account is faster and cleaner than exporting/importing state.
4. Double-check the actual credit/compute policy of each account type before relying on it (Free
   Edition, trial, student/academic access, and Community Edition all have different rules) — the
   assumption that "credits reset every 24h" may only hold for one specific plan.

---

## 🐳 Local Development Environment (Docker Compose)

`docker-compose.local.yml` (repo root) spins up three services for local experimentation, closer
to Databricks' real characteristics than the in-process `local[1]` `SparkSession` already used by
`tests/conftest.py`:

| Service | Image | Purpose |
|---|---|---|
| `spark-master` / `spark-worker` | `apache/spark:3.5.10-python3` | A real standalone Spark **cluster** (`spark://localhost:7077`) to `spark-submit` jobs against, instead of only an in-process `local[1]` session. |
| `minio` | `bitnamilegacy/minio:latest` | S3-compatible object storage, for exercising Spark's `s3a://` connector against something closer to the cloud storage that backs Unity Catalog, instead of only the local filesystem. `minio/minio` is no longer published on Docker Hub (removed from the free tier); `bitnamilegacy/minio` is the closest free, working substitute — fine for this ephemeral, local-only use, not a recommendation for production. |
| `postgres` | `postgres:16-alpine` | A relational database available for anyone who wants to configure a persistent, external **Hive Metastore** for their local Spark session (`spark.hadoop.javax.jdo.option.ConnectionURL=jdbc:postgresql://localhost:5432/credit_risk_metastore`, plus the `org.postgresql:postgresql` JDBC driver on the classpath) instead of Spark's default in-memory/Derby catalog, which doesn't survive a session restart. Not wired up automatically — schema initialization (`schematool -initSchema`) is a manual, opt-in step, since most local experimentation doesn't need a persistent catalog at all. |

### Usage

```bash
docker compose -f docker-compose.local.yml up -d     # start all 3 services
docker compose -f docker-compose.local.yml down -v    # stop and remove volumes
```

Default credentials (local-only, never use these outside this compose file): MinIO
`minioadmin` / `minioadmin123` (API on `:9000`, console on `:9001`); Postgres
`credit_risk` / `credit_risk_local`, database `credit_risk_metastore`.

### What this does *not* replace

This is a **local experimentation aid**, not a Databricks emulator. It does not provide
`dbutils`, Unity Catalog, managed Delta Lake, or MLflow Model Registry — the notebooks in this
repo still require a real Databricks workspace to run end-to-end (see
[Quick Start](../README.md#-quick-start)). It's meant for things like trying out a PySpark
transformation against a real (not in-process) cluster, or testing `s3a://` reads/writes before
reasoning about the equivalent Unity Catalog storage location — not for running the pipeline's
notebooks as-is.

---

## 🛠️ Troubleshooting

**Table not found** — confirm the `catalog` widget matches where you actually ran setup:
```sql
SHOW SCHEMAS IN credit_risk;
```

**Silver/Gold tables empty or stale** — re-run `03_feature_engineering/01_` through `04_` in order;
each one depends on the previous (Bronze → Silver → Gold aggregates → RFM → clustering). 

**Model performance looks off** — check the target distribution first
(`SELECT categoria_risco, COUNT(*) FROM credit_risk.bronze.clientes GROUP BY categoria_risco`,
should be roughly 70/20/10 for a fresh synthetic run),  then check for drift via
`07_monitoring/01_drift_detection.py`.

**`pytest tests/` hangs or fails silently with no clear error locally** — this is almost always
a Java version mismatch, not a code or test problem. `pip install pyspark` currently resolves to
PySpark 4.x, which requires **Java 17+**; it won't run on Java 8. Check your local JDK with
`java -version` and install/switch to Java 17+ if needed. The CI pipeline
(`.github/workflows/tests.yml`) already pins Java 17 via `actions/setup-java`, so this only
affects running the suite locally.

**Checking test coverage locally** — `pip install pytest-cov` then
`pytest tests/ 10_rag_agent/tests/test_config.py --cov --cov-report=term-missing` (scope defined
in `.coveragerc`). CI runs the same command and regenerates `.github/badges/coverage.svg` (shown
in the root README) on every push to `main`/`dev` — if that commit step ever fails in Actions,
it's almost certainly because **Settings → Actions → General → Workflow permissions** is set to
read-only for `GITHUB_TOKEN`; the test job itself still passes either way (`continue-on-error` on
that one step), so coverage is still measured and printed even if the badge can't be committed.
