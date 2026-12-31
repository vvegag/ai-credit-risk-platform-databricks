# Databricks notebook source
# DBTITLE 1,📤 Export Helpers — Predições para CSV
# MAGIC %md
# MAGIC # 📤 Export Helpers — Predições para CSV
# MAGIC
# MAGIC ## Objetivo
# MAGIC Helper de exportação ad-hoc: gerar um CSV a partir de uma tabela Gold de predições
# MAGIC (`gold.model_predictions` por padrão), para times de negócio que precisam de um extrato
# MAGIC pontual fora do Databricks (ex: anexar num e-mail, abrir no Excel) — sem depender de
# MAGIC acesso a SQL Warehouse ou Catalog Explorer.
# MAGIC
# MAGIC ## Por que um Volume UC, não DBFS root
# MAGIC Mesmo padrão de fallback já usado em `04_modeling/01_modelo_classificacao_risco.py` e
# MAGIC `05_mlops/01_mlops_pipeline.py` (`FALLBACK_MODEL_PATH`): DBFS root está bloqueado nesta
# MAGIC conta, então o CSV é escrito num Volume do Unity Catalog (`/Volumes/{catalog}/gold/exports/`),
# MAGIC criado sob demanda se ainda não existir.
# MAGIC
# MAGIC ## Escopo
# MAGIC Notebook helper — não é uma task do Job em `databricks.yml` (não há agendamento/retreino
# MAGIC aqui, só uma função utilitária para ser chamada manualmente ou importada por outro notebook).

# COMMAND ----------

# DBTITLE 1,Setup e Imports
dbutils.widgets.text("catalog", "credit_risk", "Nome do catálogo")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA_GOLD = "gold"
EXPORT_VOLUME = "exports"

from datetime import datetime

print(f"✅ Setup concluído (catalog={CATALOG})")

# COMMAND ----------

# DBTITLE 1,📝 Função: export_predictions_to_csv
def export_predictions_to_csv(table_name="model_predictions", catalog=CATALOG, columns=None):
    """
    Exporta uma tabela Gold de predições para CSV num Volume do Unity Catalog.

    Args:
        table_name: nome da tabela em {catalog}.gold (ex: "model_predictions",
            "previsao_valor_inadimplente", "priorizacao_cobranca")
        catalog: catálogo UC (default: widget "catalog")
        columns: lista de colunas a exportar (opcional); None exporta todas as colunas da tabela

    Returns:
        str: caminho do diretório no Volume onde o CSV foi escrito (ver nota abaixo sobre
        o nome do arquivo).

    Nota: `coalesce(1)` força o Spark a escrever um único arquivo de dados (em vez de um
    por partição), mas o caminho retornado ainda é um diretório contendo esse arquivo
    (`part-00000-*.csv`) mais os arquivos de metadata do Spark (`_SUCCESS` etc.) — comportamento
    padrão do `DataFrameWriter.csv`, não um bug. Quem for baixar o CSV pega o único `part-*.csv`
    dentro do diretório retornado.
    """
    full_table_name = f"{catalog}.{SCHEMA_GOLD}.{table_name}"
    print(f"📥 Lendo {full_table_name}...")

    df = spark.table(full_table_name)
    if columns:
        df = df.select(*columns)

    spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{SCHEMA_GOLD}.{EXPORT_VOLUME}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"/Volumes/{catalog}/{SCHEMA_GOLD}/{EXPORT_VOLUME}/{table_name}_{timestamp}"

    df.coalesce(1).write.mode("overwrite").option("header", "true").csv(output_dir)

    print(f"✅ CSV exportado: {output_dir} ({df.count():,} linhas)")
    return output_dir

print("✅ Função export_predictions_to_csv definida")

# COMMAND ----------

# DBTITLE 1,🧪 Exemplo de Uso
# MAGIC %md
# MAGIC ## Exemplo de uso
# MAGIC
# MAGIC ```python
# MAGIC # Exportar predições do classificador (default)
# MAGIC export_predictions_to_csv()
# MAGIC
# MAGIC # Exportar só algumas colunas da priorização de cobrança
# MAGIC export_predictions_to_csv(
# MAGIC     table_name="priorizacao_cobranca",
# MAGIC     columns=["ranking", "id_cliente", "score_priorizacao", "faixa_prioridade"],
# MAGIC )
# MAGIC ```

# COMMAND ----------

# DBTITLE 1,🚀 Execução (roda apenas se a tabela já existir)
# Execução direta do notebook: exporta gold.model_predictions se ela já existir (ex: depois de
# rodar 04_modeling/01_modelo_classificacao_risco.py). Não quebra o notebook se a tabela ainda
# não foi criada — só avisa, já que este é um helper chamado sob demanda, não uma task do Job.
if spark.catalog.tableExists(f"{CATALOG}.{SCHEMA_GOLD}.model_predictions"):
    export_predictions_to_csv()
else:
    print(
        f"⚠️ {CATALOG}.{SCHEMA_GOLD}.model_predictions ainda não existe — rode "
        "04_modeling/01_modelo_classificacao_risco.py antes de exportar."
    )
