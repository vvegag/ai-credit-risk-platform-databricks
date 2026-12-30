# Databricks notebook source
# DBTITLE 1,🔌 Exemplo (Placeholder) — Integração com CRM (Salesforce)
# MAGIC %md
# MAGIC # 🔌 Exemplo (Placeholder) — Integração com CRM (Salesforce)
# MAGIC
# MAGIC ## O que este notebook é
# MAGIC Um **placeholder ilustrativo** do contrato de integração entre a tabela de priorização de
# MAGIC cobrança (`gold.priorizacao_cobranca`, gerada por `04_modeling/05_priorizacao_cobranca.py`) e
# MAGIC um CRM externo (Salesforce), listado como "future work" no [README](../../README.md#-documented-as-future-work-not-built-in-this-repo)
# MAGIC raiz: "CRM integration (Salesforce), Next Best Action, Lifetime Value (LTV) prediction".
# MAGIC
# MAGIC ## O que este notebook NÃO é
# MAGIC - Não é uma integração real: não há conta Salesforce, Connected App, Security Token ou
# MAGIC   `simple-salesforce` instalado neste ambiente — nada aqui chama uma API externa de verdade.
# MAGIC - Não está conectado a nenhum Job do `databricks.yml` nem roda em produção.
# MAGIC - Não decide o escopo final da feature (quais campos do CRM, qual objeto do Salesforce —
# MAGIC   `Task`, `Lead`, objeto customizado — isso é decisão de produto do dono do projeto,
# MAGIC   registrada como pendente em `09_docs/ROADMAP_TECNICO.md`, Fase G).
# MAGIC
# MAGIC ## O que ele mostra
# MAGIC O **contrato** de integração — como os dados já calculados em `gold.priorizacao_cobranca`
# MAGIC (ranking, probabilidade de inadimplência, valor em risco, faixa de prioridade) seriam
# MAGIC traduzidos em "Next Best Action" no CRM, um cliente por vez, usando um cliente placeholder
# MAGIC (`SalesforceNextBestActionClient`) que só loga o que faria. Trocar o placeholder por
# MAGIC `simple-salesforce` de verdade (autenticação via Secret Scope, mesmo padrão já usado para
# MAGIC SMTP em `05_mlops/01_mlops_pipeline.py`) é o único passo que falta pra produção.

# COMMAND ----------

# DBTITLE 1,Setup e Imports
from dataclasses import dataclass
from typing import Any, Dict, List

dbutils.widgets.text("catalog", "credit_risk", "Nome do catálogo")
dbutils.widgets.text("top_n", "10", "Quantos clientes do topo do ranking sincronizar")

CATALOG = dbutils.widgets.get("catalog")
TOP_N = int(dbutils.widgets.get("top_n"))

print("✅ Setup concluído")

# COMMAND ----------

# DBTITLE 1,Cliente CRM — Placeholder
# MAGIC %md
# MAGIC `SalesforceNextBestActionClient` é um **stub**: não autentica em nenhum serviço, só imprime o
# MAGIC que enviaria. A assinatura dos métodos é desenhada para já refletir o que uma implementação
# MAGIC real com `simple-salesforce` precisaria (credenciais via `dbutils.secrets.get`, nunca
# MAGIC hardcoded — mesmo padrão de `enviar_alertas_por_email()` em `05_mlops/01_mlops_pipeline.py`).

# COMMAND ----------

# DBTITLE 1,Definir Cliente Placeholder


@dataclass
class NextBestActionResult:
    """Resultado (simulado) de uma chamada ao CRM."""

    id_cliente: int
    sucesso: bool
    mensagem: str


class SalesforceNextBestActionClient:
    """Placeholder do cliente de integração com Salesforce.

    Numa implementação real, `__init__` leria credenciais de um Secret Scope
    (ex: `dbutils.secrets.get("credit_risk_crm", "salesforce_token")`) e inicializaria
    `simple_salesforce.Salesforce(...)`. Aqui não há credencial nem chamada de rede —
    cada método só documenta o que faria e retorna um resultado simulado.
    """

    def __init__(self, secret_scope: str = "credit_risk_crm") -> None:
        self.secret_scope = secret_scope
        self.autenticado = False

    def autenticar(self) -> bool:
        """Simula autenticação. Numa implementação real: `Salesforce(username=..., password=...,
        security_token=dbutils.secrets.get(self.secret_scope, "salesforce_token"))`."""
        print(
            f"🔌 [placeholder] Autenticação simulada (secret scope: '{self.secret_scope}'). "
            f"Nenhuma credencial real foi lida."
        )
        self.autenticado = True
        return self.autenticado

    def registrar_next_best_action(
        self,
        id_cliente: int,
        faixa_prioridade: str,
        probabilidade_inadimplencia: float,
        valor_previsto: float,
    ) -> NextBestActionResult:
        """Simula a criação de uma Task/Next Best Action no CRM para um cliente.

        Numa implementação real, isso mapearia para algo como
        `sf.Task.create({...})` ou um objeto customizado de "Next Best Action",
        com o `id_cliente` resolvido para o `Contact`/`Account` correspondente no Salesforce
        (fora do escopo deste placeholder — exigiria uma tabela de de-para cliente↔CRM que
        não existe neste projeto).
        """
        if not self.autenticado:
            return NextBestActionResult(
                id_cliente=id_cliente,
                sucesso=False,
                mensagem="Falha: cliente CRM não autenticado.",
            )

        acao = (
            "Contato urgente de cobrança"
            if faixa_prioridade in ("Crítica", "Alta")
            else "Acompanhamento de rotina"
        )
        mensagem = (
            f"[placeholder] Next Best Action '{acao}' para cliente {id_cliente} "
            f"(prioridade={faixa_prioridade}, prob={probabilidade_inadimplencia:.1%}, "
            f"valor_em_risco=R$ {valor_previsto:,.2f})"
        )
        print(f"  📤 {mensagem}")
        return NextBestActionResult(id_cliente=id_cliente, sucesso=True, mensagem=mensagem)


print("✅ Cliente placeholder definido")

# COMMAND ----------

# DBTITLE 1,Carregar Top-N da Priorização de Cobrança
# `gold.priorizacao_cobranca` já é 1 linha por cliente e aqui recortamos só o Top-N do ranking
# (TOP_N, tipicamente 10) — mesmo padrão de `.limit(N).toPandas()` já usado na seção "Sumário
# Executivo" de `04_modeling/05_priorizacao_cobranca.py` para formatar/iterar linha a linha no
# driver, aceitável por ser um recorte pequeno e explícito, não parte do pipeline de ETL.
df_top_priorizacao = (
    spark.table(f"{CATALOG}.gold.priorizacao_cobranca")
    .select(
        "ranking",
        "id_cliente",
        "faixa_prioridade",
        "probabilidade_inadimplencia",
        "valor_previsto",
    )
    .orderBy("ranking")
    .limit(TOP_N)
)

top_priorizacao_pd = df_top_priorizacao.toPandas()

print(f"✅ {len(top_priorizacao_pd)} clientes carregados do topo do ranking de cobrança")

# COMMAND ----------

# DBTITLE 1,Simular Sincronização com o CRM
crm_client = SalesforceNextBestActionClient()
crm_client.autenticar()

resultados: List[NextBestActionResult] = []
for _, row in top_priorizacao_pd.iterrows():
    resultado = crm_client.registrar_next_best_action(
        id_cliente=int(row["id_cliente"]),
        faixa_prioridade=row["faixa_prioridade"],
        probabilidade_inadimplencia=float(row["probabilidade_inadimplencia"]),
        valor_previsto=float(row["valor_previsto"]),
    )
    resultados.append(resultado)

num_sucesso = sum(1 for r in resultados if r.sucesso)
print(f"\n✅ {num_sucesso}/{len(resultados)} Next Best Actions simuladas com sucesso")

# COMMAND ----------

# DBTITLE 1,Próximos Passos (Para uma Integração Real)
# MAGIC %md
# MAGIC Para transformar este placeholder numa integração real, seria necessário (decisões de
# MAGIC produto do dono do projeto, não implementadas aqui):
# MAGIC
# MAGIC 1. **Credenciais**: criar Secret Scope (`credit_risk_crm`) com usuário/senha/security token
# MAGIC    do Salesforce, lido via `dbutils.secrets.get` — nunca hardcoded.
# MAGIC 2. **Dependência**: adicionar `simple-salesforce` a `10_rag_agent/requirements.txt`.
# MAGIC 3. **De-para de identidade**: mapear `id_cliente` (deste projeto) para `Contact`/`Account`
# MAGIC    (no Salesforce) — não existe essa tabela de correspondência hoje.
# MAGIC 4. **Objeto de destino**: decidir se "Next Best Action" vira uma `Task` padrão do Salesforce
# MAGIC    ou um objeto customizado (`Next_Best_Action__c`), e quais campos ele expõe.
# MAGIC 5. **Agendamento**: decidir a cadência de sincronização (ex: após cada execução de
# MAGIC    `04_modeling/05_priorizacao_cobranca.py` no `databricks.yml`) e volume (todo o ranking
# MAGIC    ou só as faixas "Crítica"/"Alta").
