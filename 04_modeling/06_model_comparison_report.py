# Databricks notebook source
# DBTITLE 1,Model Comparison Report — Histórico de Versões do Classificador
# MAGIC %md
# MAGIC # 📊 Model Comparison Report — Classificador de Risco de Crédito
# MAGIC
# MAGIC ## Objetivo
# MAGIC `04_modeling/01_modelo_classificacao_risco.py` registra uma nova versão de
# MAGIC `credit_risk_classifier` a cada execução, e `05_mlops/01_mlops_pipeline.py` decide se ela
# MAGIC vira Champion — mas nenhum dos dois mostra a evolução das métricas entre versões num único
# MAGIC lugar. Este notebook lê o histórico completo direto do UC Model Registry (`MlflowClient`,
# MAGIC mesmo client já usado em `01_` e `05_mlops/01_`) e monta:
# MAGIC
# MAGIC 1. Uma tabela comparativa por versão (métricas de teste, `cv_auc_mean`, KS, data de registro,
# MAGIC    alias atual — Champion/Challenger/nenhum).
# MAGIC 2. Gráficos da evolução dessas métricas ao longo das versões.
# MAGIC
# MAGIC Puramente leitura — não treina, não registra, não promove nada. Sem efeito nenhum sobre o
# MAGIC Champion/Challenger atual.

# COMMAND ----------

# DBTITLE 1,Instalação de Bibliotecas
# mlflow não vem pré-instalado em compute serverless (mesmo motivo dos outros notebooks de modelagem)
%pip install mlflow==2.9.2 --quiet

# COMMAND ----------

# DBTITLE 1,Restart Python
dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Setup e Imports
dbutils.widgets.text("catalog", "credit_risk", "Nome do catálogo")
CATALOG = dbutils.widgets.get("catalog")

import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from mlflow.tracking import MlflowClient
import mlflow

# Mesmo nome/registro usado por 04_modeling/01_modelo_classificacao_risco.py e
# 05_mlops/01_mlops_pipeline.py — uma única entrada no UC Model Registry.
MODEL_NAME = "credit_risk_classifier"
MODEL_REGISTRY_NAME = f"{CATALOG}.gold.{MODEL_NAME}"
mlflow.set_registry_uri("databricks-uc")

client = MlflowClient()

print(f"✅ MLflow configurado (registry: {MODEL_REGISTRY_NAME})")

# COMMAND ----------

# DBTITLE 1,Buscar Aliases Atuais (Champion/Challenger)
# Mesma lógica de leitura de alias já usada em 01_modelo_classificacao_risco.py e
# 05_mlops/01_mlops_pipeline.py (get_model_version_by_alias) — aqui só para marcar, na tabela
# comparativa abaixo, qual versão é Champion/Challenger hoje, sem alterar nada.
aliases_por_versao = {}
for alias in ("Champion", "Challenger"):
    try:
        versao_alias = client.get_model_version_by_alias(MODEL_REGISTRY_NAME, alias)
        aliases_por_versao[versao_alias.version] = alias
    except Exception:
        pass  # alias ainda não existe (ex: catálogo novo, sem retreino aprovado) — tudo bem

print(f"🏆 Aliases encontrados: {aliases_por_versao or 'nenhum ainda'}")

# COMMAND ----------

# DBTITLE 1,Listar Todas as Versões Registradas e Montar Tabela Comparativa
# MAGIC %md
# MAGIC ## 1. Tabela Comparativa por Versão
# MAGIC `search_model_versions` lista todas as versões já registradas de `credit_risk_classifier`.
# MAGIC Para cada uma, a run de treino (`version.run_id`) tem as métricas logadas em
# MAGIC `04_modeling/01_modelo_classificacao_risco.py` (`accuracy`, `precision`, `recall`,
# MAGIC `f1_score`, `auc_roc`, `cv_auc_mean`, `ks_treino`, `ks_teste`, `ks_diff`) — não precisamos
# MAGIC recalcular nada, só ler o que já está salvo.

# COMMAND ----------

# DBTITLE 1,Buscar Versões e Métricas
METRICAS_COLUNAS = [
    "cv_auc_mean", "auc_roc", "ks_teste", "ks_treino", "ks_diff",
    "f1_score", "precision", "recall", "accuracy",
]

linhas_tabela = []
versoes_sem_run = []

try:
    versoes = client.search_model_versions(f"name='{MODEL_REGISTRY_NAME}'")
except Exception as e:
    print(f"⚠️ Não foi possível consultar o UC Model Registry ({type(e).__name__}: {e})")
    print("↳ Verifique se o catálogo existe e se já houve ao menos um registro bem-sucedido "
          "em 04_modeling/01_modelo_classificacao_risco.py.")
    versoes = []

for versao in versoes:
    linha = {
        "versao": int(versao.version),
        "alias": aliases_por_versao.get(versao.version, "-"),
        "registrado_em": datetime.fromtimestamp(versao.creation_timestamp / 1000),
        "run_id": versao.run_id,
    }
    try:
        run = client.get_run(versao.run_id)
        for metrica in METRICAS_COLUNAS:
            linha[metrica] = run.data.metrics.get(metrica)
    except Exception:
        # Run pode ter sido apagada/arquivada sem apagar a versão do modelo — a versão
        # continua aparecendo na tabela, só sem as métricas (em vez de quebrar o notebook).
        versoes_sem_run.append(versao.version)
        for metrica in METRICAS_COLUNAS:
            linha[metrica] = None
    linhas_tabela.append(linha)

df_comparacao = pd.DataFrame(linhas_tabela).sort_values("versao").reset_index(drop=True)

if versoes_sem_run:
    print(f"⚠️ Versões sem run de treino acessível (métricas indisponíveis): {versoes_sem_run}")

print(f"📊 Total de versões registradas: {len(df_comparacao)}")
display(df_comparacao)

# COMMAND ----------

# DBTITLE 1,Evolução das Métricas ao Longo das Versões
# MAGIC %md
# MAGIC ## 2. Evolução das Métricas
# MAGIC Mesma tabela acima, em gráfico — útil para ver de uma vez se o retreino está melhorando,
# MAGIC piorando ou estagnado, em vez de comparar números espalhados entre runs do MLflow.

# COMMAND ----------

# DBTITLE 1,Plotar Evolução
if len(df_comparacao) == 0:
    print("ℹ️ Nenhuma versão registrada ainda — nada para plotar. Rode "
          "04_modeling/01_modelo_classificacao_risco.py ao menos uma vez antes.")
elif df_comparacao[METRICAS_COLUNAS].isnull().all().all():
    print("ℹ️ Nenhuma versão tem métricas acessíveis (runs ausentes) — nada para plotar.")
else:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax1 = axes[0]
    for metrica, cor in [("cv_auc_mean", "steelblue"), ("auc_roc", "darkorange")]:
        if df_comparacao[metrica].notna().any():
            ax1.plot(df_comparacao["versao"], df_comparacao[metrica], marker="o", label=metrica, color=cor)
    ax1.set_xlabel("Versão")
    ax1.set_ylabel("AUC")
    ax1.set_title("AUC-ROC (teste) vs. CV AUC (tuning) por versão", fontweight="bold")
    ax1.set_xticks(df_comparacao["versao"])
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2 = axes[1]
    for metrica, cor in [("ks_teste", "seagreen"), ("ks_treino", "mediumpurple")]:
        if df_comparacao[metrica].notna().any():
            ax2.plot(df_comparacao["versao"], df_comparacao[metrica], marker="o", label=metrica, color=cor)
    ax2.set_xlabel("Versão")
    ax2.set_ylabel("KS")
    ax2.set_title("KS (Kolmogorov-Smirnov) treino vs. teste por versão", fontweight="bold")
    ax2.set_xticks(df_comparacao["versao"])
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("/tmp/model_comparison_evolucao_metricas.png", dpi=150, bbox_inches="tight")
    plt.show()

# COMMAND ----------

# DBTITLE 1,Resumo Final
print("\n" + "=" * 80)
print("📊 RESUMO — MODEL COMPARISON REPORT")
print("=" * 80)
print(f"Modelo: {MODEL_REGISTRY_NAME}")
print(f"Total de versões registradas: {len(df_comparacao)}")
if aliases_por_versao:
    for versao, alias in sorted(aliases_por_versao.items()):
        print(f"  • v{versao}: {alias}")
else:
    print("  • Nenhum alias Champion/Challenger definido ainda")
if len(df_comparacao) > 0 and df_comparacao["auc_roc"].notna().any():
    melhor = df_comparacao.loc[df_comparacao["auc_roc"].idxmax()]
    print(f"\n🏆 Melhor AUC-ROC de teste até agora: v{int(melhor['versao'])} ({melhor['auc_roc']:.4f})")
print("=" * 80)

# COMMAND ----------
