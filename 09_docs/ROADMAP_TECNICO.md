# 🗺️ Roadmap Técnico — Melhorias Contínuas

Este documento é a fonte de verdade do que falta melhorar no projeto, além do que já está
descrito como "future work" no [README](../README.md#-roadmap). É atualizado por um processo
diário automatizado (ver `.github/workflows/` e a rotina agendada) que pega o próximo item não
concluído, implementa, valida, e marca como feito.

## Regras para quem (humano ou agente) for trabalhar num item daqui

1. **Um item por vez.** Pegue o primeiro item não marcado (`[ ]`) na ordem em que aparecem.
2. **Não quebre o que já está validado.** Mudanças devem ser aditivas sempre que possível —
   não reescreva lógica já testada só por elegância.
3. **Valide antes de commitar**:
   - `python -c "import ast; ..."` em todo `.py` de notebook editado, ignorando linhas
     `%pip install` (comentando-as antes do parse — elas não são Python válido fora do
     Databricks).
   - Scanner de células: nenhuma célula que comece com `# MAGIC %md` pode conter código
     executável depois (vira markdown morto no Databricks — bug real já encontrado neste
     projeto).
   - `pytest tests/` deve passar limpo.
4. **Se um item exigir algo que você não tem** (privilégio de admin no workspace, conta
   Databricks estável, decisão de produto que só o dono do projeto pode tomar) — **não
   force**. Marque o item como `[blocked: <motivo>]` em vez de `[x]`, não implemente uma
   versão degradada só pra marcar como feito, e pare por aí nesse dia.
5. **Commit direto em `main`** (fluxo combinado com o dono do projeto) — mensagem descritiva
   em português, no mesmo estilo dos commits já existentes no histórico.
6. Ao concluir um item, marque `[x]` aqui **e** faça o commit dessa mudança **junto** com o
   código (mesmo commit, ou o imediatamente seguinte) — o checklist não pode ficar
   desatualizado em relação ao código real.

---

## ✅ Fase A — Tuning de hiperparâmetros + validação cruzada (concluída)

- [x] Optuna + StratifiedKFold no classificador (`04_modeling/01_modelo_classificacao_risco.py`)
- [x] Optuna + KFold no regressor (`04_modeling/02_modelo_regressao.py`)

## Fase B — Completar governança do Model Registry

Hoje só `04_modeling/01_modelo_classificacao_risco.py` registra no UC Model Registry com
alias Champion/Challenger (ver `MODEL_REGISTRY_NAME`, `MlflowClient.set_registered_model_alias`,
padrão de fallback pra Volume UC se o registro falhar — reusar esse mesmo padrão, não inventar
um novo).

- [x] Registrar o regressor (`04_modeling/02_modelo_regressao.py`) no UC Model Registry como
      `credit_risk_regressor`, com fallback pra Volume UC.
- [x] Registrar o modelo de forecast (`04_modeling/03_modelo_forecast_cashflow.py`) no UC
      Model Registry como `credit_risk_forecast` (usar `mlflow.prophet.log_model` já
      existente, só adicionar `registered_model_name`).
- [x] Registrar o LightGBM (`04_modeling/04_automl_lightgbm_comparacao.py`) — avaliar se faz
      sentido registrar como modelo próprio ou só documentar que ele é exploratório/
      comparativo e não deveria ir pro registry (decisão a documentar, não só código).
      **Decisão**: não registrar — mesmo problema de negócio do `credit_risk_classifier`
      (já governado por Champion/Challenger em `05_mlops/`), registrar separadamente criaria
      um segundo modelo desgovernado para o mesmo problema. Documentado no notebook e em
      `ARQUITETURA.md`.

## Fase C — Testes mais profundos (além do estático)

`tests/test_leakage_consistency.py` hoje só faz análise estática (AST), sem depender de
Spark/Databricks. Testar a lógica de transformação de dados de verdade precisa mockar
`dbutils`/`spark`.

- [x] Configurar uma `SparkSession` local (`SparkSession.builder.master("local[1]")`) +
      mock simples de `dbutils.widgets` utilizável nos testes.
- [x] Testes unitários pra lógica de `03_feature_engineering/03_feature_store_rfm.py` (scoring
      RFM) — começar por aqui, não pelos 20 notebooks de uma vez.
- [x] Testes unitários pra lógica de `03_feature_engineering/04_clustering_features_ml.py`
      (validar que o silhouette score é calculado corretamente sobre um dataset sintético
      pequeno).

## Fase D — Maturidade de infraestrutura (Asset Bundle)

- [x] Adicionar targets `staging`/`prod` em `databricks.yml` (mesmo Job, catálogo
      parametrizado via `var.catalog` já existente — ex: `credit_risk_staging`,
      `credit_risk_prod`). Documentar o fluxo de promoção em `09_docs/GUIA_USO.md`.
- [x] Inference Tables no Model Serving endpoint
      (`05_mlops/02_model_serving_endpoint.py`) — log automático de request/response.
- [blocked: requer privilégio de admin real no workspace] `run_as` de service principal no
      Job — não implementar até haver uma conta com esse privilégio confirmado.

## Fase E — Governança/compliance mais fundo

- [x] Coluna de "Sensitivity"/classificação em `09_docs/DICIONARIO_DADOS.md` (marcar `cnpj`
      como PII) — puramente documentação.
- [blocked: requer privilégio de admin real no workspace] Masking de `cnpj` via Unity
      Catalog column mask — o desenho já está documentado em `09_docs/ARQUITETURA.md`, seção
      "Sensitive data"; não implementar até ter workspace com privilégio confirmado.
- [x] Nota de governança de custo (dimensionamento de cluster/warehouse, orçamento) em
      `09_docs/ARQUITETURA.md`.
- [x] Lineage real: descrever passo a passo como gerar/ler o UC Lineage Graph pra
      `gold.features_ml` no workspace, substituindo a frase solta que existe hoje em
      `ARQUITETURA.md`.

## Fase F — Data quality como código

- [x] `StructType` explícito nos pontos de ingestão que hoje inferem schema (auditar
      `02_ingestion/*.py` e `03_feature_engineering/*.py`, listar quais ainda inferem).
      **Auditoria**: `01_popular_dados_completos.py` já usa `StructType` explícito nas 3
      tabelas Bronze; `03_feature_engineering/*.py` só lê tabelas Delta já tipadas (sem
      `spark.read`/`inferSchema`); único ponto real de inferência era
      `02_ingestao_csv_manuais.py`, que usava `.option("inferSchema", "true")` no Auto Loader
      para `clientes_manuais.csv` e `faturas_manuais.csv` — substituído por `.schema(...)`
      explícito, mesmo padrão de `StructType` já usado em `01_popular_dados_completos.py`.
- [x] `ALTER TABLE ... ADD CONSTRAINT` (`NOT NULL`, `CHECK`) nas tabelas Gold mais críticas
      (`features_ml`, `model_predictions`) — hoje zero constraints declaradas.
      Implementado em `01_setup/03_manutencao_delta.py`: `NOT NULL` em `id_cliente` +
      colunas consumidas direto pelos modelos, `CHECK` nas faixas de valor já garantidas
      implicitamente pela lógica de geração (cluster 0-3, rfm_score 1-5, probabilidade
      [0,1], predição binária), com try/except idempotente igual ao resto do notebook.

## Fase G — Achados de auditoria de repositório (10/09/2026)

Levantamento cobrindo o que as Fases A-F não tocam: o submódulo `10_rag_agent/` (que tem
README/testes/deploy próprios mas nunca apareceu neste roadmap), consistência de docs e
hygiene geral do repo. Itens em ordem de segurança/impacto — mudanças pequenas e aditivas
primeiro, decisões de produto do dono do projeto por último.

- [x] Corrigir licença divergente em `10_rag_agent/README.md` (linha final dizia
      "Licença: Proprietário"; o repo inteiro é MIT — `LICENSE` e `README.md` raiz linha
      312-314 confirmam) — alinhar com MIT.
- [x] Remover workspace path + e-mail pessoal hardcoded. Achado na auditoria: além de
      `10_rag_agent/tests/test_rag_agent.py:4`, o mesmo `sys.path.append(...)` com e-mail
      hardcoded também estava em `10_rag_agent/deploy/model_serving.py:4` e
      `10_rag_agent/example_usage.py:18`. Substituído pelo placeholder genérico
      `<seu_usuario>` nos 3 arquivos, mesmo padrão já usado em `10_rag_agent/README.md:44`.
- [x] Testes leves (sem workspace Databricks real) pra `10_rag_agent/src/config.py`, seguindo
      o mesmo padrão de mock/SparkSession local já usado em `tests/conftest.py` (Fase C).
      **Nota**: `config.py` não usa Spark/dbutils, então não há SparkSession pra mockar aqui;
      o padrão reaproveitado foi o de `load_notebook_functions` (carregar o módulo isolado,
      sem executar a cadeia pesada de imports) — necessário porque `10_rag_agent/src/__init__.py`
      importa `RAGAgent`/`VectorSearch`/`EmbeddingModel`, que dependem de
      `langchain_databricks`, `databricks-vectorsearch` e `sentence-transformers`. Testes em
      `10_rag_agent/tests/test_config.py`.
- [x] Incluir os testes de `10_rag_agent/tests/` que não dependem de workspace real no
      `.github/workflows/tests.yml` (hoje só roda `pytest tests/`, ignora o submódulo).
      **Auditoria**: só `test_config.py` não depende de workspace real; `test_rag_agent.py`
      importa `VectorSearchClient`/`ChatDatabricks`/`SentenceTransformer` de verdade (precisa
      de workspace Databricks configurado e baixa modelo real), então continua fora do CI.
      Adicionado `10_rag_agent/tests/test_config.py` explicitamente ao comando `pytest` do
      workflow, sem alterar dependências instaladas (o módulo só usa `dataclasses`/`os`).
- [x] Reconciliar pins de dependência entre `requirements.txt` (raiz) e
      `10_rag_agent/requirements.txt` nos pacotes que se sobrepõem (`langchain`, `mlflow`,
      `sentence-transformers`) — hoje um usa `==` fixo e o outro só `>=`.
      **Implementado**: pacotes sobrepostos sem pin no raiz (`sentence-transformers`,
      `langchain`, `langchain-databricks`, `databricks-vectorsearch`, `pypdf`) agora usam o
      mesmo piso de versão (`>=`) já declarado em `10_rag_agent/requirements.txt`. `mlflow`
      continua fora do raiz (decisão já documentada: vem embutido no Databricks Runtime ML) —
      adicionado comentário em `10_rag_agent/requirements.txt` explicando por que ele só é
      pinado ali (testes do submódulo rodam fora do Runtime ML).
- [x] Criar `CONTRIBUTING.md` na raiz, formalizando o fluxo de 5 passos já resumido no
      `README.md` (fork/branch/commit/push/PR). Também documenta convenções já existentes
      (formato de notebook, regra PySpark-first, idioma código PT-BR/docs EN) e o comando de
      teste local, pra centralizar num único ponto de entrada pra quem for contribuir.
- [x] Remover linha comentada obsoleta em `.gitignore` (regra de exclusão de PDFs de notas
      fiscais deixada comentada em vez de removida).
- [blocked: requer decisão do dono do projeto sobre escopo/prioridade de cada item] Formalizar
      o bloco "🚧 future work" do `README.md` raiz (Genie Space, alertas Slack/e-mail,
      CRM/Next-Best-Action/LTV) como itens rastreáveis aqui, com decisão de escopo/prioridade
      de cada um. Simplesmente copiar os 3 bullets pro roadmap sem decidir escopo/prioridade
      seria uma versão degradada do que o item pede (regra 4); a decisão de quais desses
      recursos entram no roadmap, e em que ordem, é do dono do projeto, não do agente.
- [x] Corrigir e-mail de contato inconsistente no `README.md` raiz. **Decisão revista do dono
      do projeto (2026-10)**: a decisão anterior nesta mesma linha (não expor e-mail público)
      foi substituída — o dono quer o e-mail institucional `valdomiro.vega@alumni.usp.br`
      sempre visível na seção Contact do README e em qualquer config pública (ex:
      `email_notifications` do `databricks.yml`). **Não reverter isso automaticamente** nem
      tratar como pendência de privacidade; se uma futura auditoria achar esse e-mail exposto
      em outro arquivo público, está correto — não é um achado a "corrigir".

## Fase H — Apresentação do projeto (primeira impressão de quem visita o repo)

- [x] Adicionar um preview visual do AI/BI Dashboard Executivo ao README raiz e ao
      `08_dashboards/README.md`. Não há captura de tela real disponível neste ambiente de
      desenvolvimento (não há workspace Databricks acessível daqui), então o preview foi
      gerado localmente a partir de dados sintéticos representativos, reconstruindo os
      mesmos painéis definidos em `08_dashboards/exports/*.lvdash.json` (KPIs, trend de
      inadimplência, distribuição por risco, evolução de cashflow, performance do modelo) —
      deixado explícito em ambos os READMEs que é um preview ilustrativo, não um screenshot
      do Databricks, para não induzir a erro.
- [x] Ligar os alertas de drift/qualidade já gravados por `05_mlops/01_mlops_pipeline.py` a
      um canal real. Implementado via **e-mail** (não Slack — decisão do dono do projeto):
      `enviar_alertas_por_email()` dispara pra `high`/`critical`, credenciais SMTP num Secret
      Scope (`credit_risk_alerts`), destinatário = mesmo e-mail já usado em
      `email_notifications.on_failure` do `databricks.yml`. Falha silenciosa (log de aviso)
      se o scope não existir — o alerta continua gravado em `model_alerts` de qualquer forma.
      Setup documentado em `09_docs/GUIA_USO.md` ("E-mail Alerts for Drift/Performance").

## Fase I — Débito técnico pequeno (governança de modelo, docs, ambiente local)

- [x] Model Card formal para o classificador (`04_modeling/01_modelo_classificacao_risco.py`),
      seguindo o mesmo padrão já usado no forecast (`04_modeling/03_modelo_forecast_cashflow.py`,
      seção "Model Card: metodologia do forecast") — artefato JSON via `mlflow.log_dict`
      descrevendo metodologia, features usadas, threshold de decisão, limitações conhecidas
      (dados sintéticos, janela de treino). Hoje o classificador só loga métricas soltas
      (accuracy/precision/recall/AUC/KS), sem esse artefato de documentação.
      **Implementado**: `model_card.json` logado na mesma run de treino, cobrindo definição do
      problema/target, features base usadas e excluídas (com motivo), metodologia de
      tuning/split (deixando explícito que o split 80/20 é aleatório estratificado sobre um
      snapshot único, não temporal), hiperparâmetros finais, métricas de teste, e uma seção
      `threshold_decisao` que documenta a lacuna real entre o threshold de produção (0.50,
      padrão do XGBoost) e o threshold ótimo de F1 já calculado no notebook mas não aplicado
      às predições — e `limitacoes_conhecidas` (dados sintéticos, ausência de split temporal,
      KS possivelmente inflado, gap de threshold).
- [x] Documentar em `09_docs/GUIA_USO.md` (seção Troubleshooting) que `pytest tests/` local
      exige **Java 17+** para rodar com o PySpark atual (`pip install pyspark` resolve pra
      4.x, que não roda em Java 8) — achado real durante o desenvolvimento deste roadmap:
      ambiente local só tinha Java 8, testes com SparkSession travavam/falhavam sem erro
      claro. Mencionar que o CI (`.github/workflows/tests.yml`) já usa Java 17 via
      `actions/setup-java`, então isso só afeta quem roda localmente.
- [x] Teste leve (sem SMTP real) para `enviar_alertas_por_email()` em
      `05_mlops/01_mlops_pipeline.py` — mockar `dbutils.secrets.get` e `smtplib.SMTP`,
      validar que alertas `low`/`medium` NÃO disparam e-mail e que `high`/`critical` sim,
      e que uma exceção ao buscar o secret scope não propaga (falha silenciosa documentada).
      **Implementado**: `tests/test_mlops_pipeline.py`, reusando `load_notebook_functions`
      (Fase C) para extrair só `enviar_alertas_por_email` do notebook via AST. Como essa
      função referencia constantes de módulo fora dela (inclusive como default de
      parâmetro, avaliado na própria definição), `load_notebook_functions` ganhou um
      parâmetro opcional `extra_globals` para injetá-las no namespace do `exec`. Também
      passou a filtrar os `import`s copiados para só os de fato usados pelas funções
      pedidas (preservando sempre `from x import *`) — sem isso, extrair uma função deste
      notebook puxaria `xgboost`/`sklearn`/`mlflow`/`pandas`/`scipy` sem necessidade,
      exigindo essas dependências pesadas no `pytest` da CI só por causa do `import` no
      topo do arquivo.
- [x] Documentar a tabela `model_alerts` em `09_docs/DICIONARIO_DADOS.md` — hoje só
      `model_metrics`/`model_alerts`/`model_versions` aparecem juntas num parágrafo corrido,
      sem o detalhamento de colunas que outras tabelas gold têm.
      **Implementado**: tabela de colunas dedicada pra `model_alerts` (mesmo padrão usado em
      `model_predictions`/`previsao_valor_inadimplente`), baseada no `CREATE TABLE` real em
      `05_mlops/01_mlops_pipeline.py` (`verificar_alertas()`). Documentado explicitamente que
      `period_start`/`period_end`/`resolved_at`/`resolved_by` são sempre `NULL` hoje — o
      código nunca os popula (sem workflow de resolução de alerta implementado), e que todo
      alerta é inserido com `status='open'`. `model_metrics`/`model_versions` continuam no
      parágrafo corrido original, fora do escopo deste item.

## Fase J — Modelo e observabilidade (qualidade além do que já funciona)

- [x] Resolver a divergência já documentada no Model Card do classificador entre
      `threshold_producao` (0.50, fixo) e `threshold_otimo_f1_encontrado` (calculado na seção
      "Threshold Tuning" de `04_modeling/01_modelo_classificacao_risco.py`, nunca aplicado às
      predições reais). Se a decisão de qual threshold usar em produção for de produto (não
      técnica), marcar `[blocked: ...]` explicando a decisão pendente em vez de escolher por
      conta própria — mas ao menos tornar o threshold uma constante nomeada e reutilizada
      (hoje está implícito no `.predict()` do XGBoost), documentando a lacuna de forma mais
      visível do que hoje (que já existe só no `model_card.json`).
      **Implementado**: a decisão de QUAL threshold usar em produção continua pendente do dono
      do projeto (trade-off de negócio entre falso positivo e falso negativo, não técnico) —
      isso não foi decidido aqui. O que foi feito: nova constante `THRESHOLD_PRODUCAO` (nova
      seção "Threshold de Decisão em Produção", antes da célula "Fazer Predições"), substituindo
      o 0.50 implícito em `model.predict()` tanto na avaliação em `X_test` quanto nas predições
      finais salvas em `gold.model_predictions` (antes via `champion_model.predict()`, agora via
      `champion_model.predict_proba()` + comparação explícita com a constante) — mesmo valor
      numérico de hoje (0.50), mas agora nomeado e reutilizado num único lugar em vez de
      implícito em duas chamadas distintas. A lacuna com o threshold ótimo de F1 passou a ser
      documentada em 3 lugares visíveis no próprio output do notebook (célula de markdown
      dedicada, print na seção "Threshold Tuning", print no "Resumo Final"), além do
      `model_card.json` (que também passou a referenciar a constante em vez de um 0.50
      hardcoded).
- [x] Analisar se vale a pena um split temporal no treino do classificador, em vez do split
      aleatório estratificado atual sobre um snapshot único (risco de otimismo já citado como
      `limitacoes_conhecidas` no Model Card). Se os dados sintéticos não tiverem uma dimensão
      temporal explorável o suficiente para isso fazer sentido, documentar essa conclusão em
      vez de forçar um split artificial — não é um item que precisa terminar em código.
      **Conclusão: split temporal descartado, não implementado.** `gold.features_ml` é um
      snapshot único por cliente (sem série temporal de observações repetidas por cliente), e
      as únicas datas da cadeia (`data_cadastro`/`data_emissao`, geradas em
      `02_ingestion/01_popular_dados_completos.py` via `random.randint(...)` dias atrás de
      `datetime.now()`) são sorteadas **independentemente de `categoria_risco`** — o gerador
      não modela deriva de risco ao longo do tempo. Ordenar clientes por data e usar os mais
      antigos como treino produziria uma partição estatisticamente equivalente ao split
      aleatório já usado (mesma distribuição de classes/features), sem validar estabilidade
      temporal de fato — só a aparência de um split mais rigoroso. Documentado em nova célula
      de markdown ("Nota: Split Temporal Avaliado e Descartado") logo após o Train/Test Split
      em `04_modeling/01_modelo_classificacao_risco.py`, e em novo campo
      `analise_split_temporal` do `model_card.json` (referenciado também em
      `limitacoes_conhecidas`).
- [x] Notebook "Model Comparison Report" (`04_modeling/05_model_comparison_report.py` ou
      similar): usar `MlflowClient` pra listar todas as versões registradas de
      `credit_risk_classifier`, montar uma tabela comparativa (métricas de teste, `cv_auc_mean`,
      KS, data de registro) por versão, e plotar a evolução dessas métricas ao longo do tempo —
      hoje não existe visibilidade do histórico de versões num único lugar.
      **Implementado**: `04_modeling/06_model_comparison_report.py` (nome `05_` já estava em uso
      por `05_priorizacao_cobranca.py`). Usa `MlflowClient.search_model_versions` pra listar todas
      as versões de `credit_risk_classifier`, `client.get_run(version.run_id)` pra ler as métricas
      já logadas por `01_modelo_classificacao_risco.py` (`accuracy`, `precision`, `recall`,
      `f1_score`, `auc_roc`, `cv_auc_mean`, `ks_treino`, `ks_teste`, `ks_diff`), e
      `get_model_version_by_alias` (mesmo padrão de `01_`/`05_mlops/01_`) pra marcar qual versão é
      Champion/Challenger hoje. Monta uma tabela comparativa por versão e dois gráficos de
      evolução (AUC-ROC/CV-AUC e KS treino/teste por versão). Puramente leitura — não treina, não
      registra, não promove nada. Wired no `databricks.yml` como task `model_comparison_report`
      (depende de `mlops_pipeline`, roda em paralelo com `monitoring_drift`).
- [x] Medir cobertura de testes no CI (`pytest-cov`) e expor isso como badge no README — hoje
      `.github/workflows/tests.yml` só roda `pytest tests/` sem medir ou reportar cobertura.
      **Implementado**: `pytest-cov` adicionado à instalação da CI; `.github/workflows/tests.yml`
      agora roda com `--cov --cov-report=term-missing --cov-report=xml`, escopo restrito pelo
      novo `.coveragerc` aos arquivos de notebook que os testes de fato exercitam
      (`03_feature_engineering/03_feature_store_rfm.py`,
      `03_feature_engineering/04_clustering_features_ml.py`, `10_rag_agent/src/config.py`) —
      `05_mlops/01_mlops_pipeline.py` fica de fora porque o parser de relatório do coverage.py
      não lida com a linha solta `%pip install ...` (válida só como magic Databricks/IPython,
      mesmo problema que `load_notebook_functions` já trata para `ast.parse`, documentado no
      próprio `.coveragerc`). Cobertura local hoje: 51.7%. Pra expor como badge sem depender de
      serviço externo (Codecov) ou de um secret/PAT que não existe neste ambiente (ex: gist
      token), o badge é um SVG gerado por script próprio em stdlib
      (`.github/scripts/generate_coverage_badge.py` — o pacote `coverage-badge` do PyPI está
      quebrado em Python 3.13+, depende de `pkg_resources` removido do `setuptools` recente) e
      commitado de volta ao repositório pela própria CI (`.github/badges/coverage.svg`,
      referenciado no README raiz), só em push direto e com `continue-on-error` — se o
      workflow não tiver permissão de escrita do `GITHUB_TOKEN` (depende de
      Settings → Actions → General no GitHub, fora do meu alcance aqui), esse passo falha
      isolado sem derrubar o job de testes; documentado em `09_docs/GUIA_USO.md`.
- [x] Diagrama de arquitetura visual (Mermaid, embutido em Markdown — GitHub renderiza nativamente)
      complementando (não substituindo) o texto de `09_docs/ARQUITETURA.md`, referenciado também
      no README raiz. Hoje a arquitetura só existe descrita em texto corrido.
      **Implementado**: novo diagrama Mermaid (`flowchart TD`) em `09_docs/ARQUITETURA.md`, logo
      após o diagrama ASCII já existente (mantido, não substituído) — cobre o grafo completo de
      componentes (ingestão → bronze/silver/gold → modelagem → UC Model Registry →
      MLOps/monitoring → RAG), espelhando a numeração 1-7 já usada na seção "Components" logo
      abaixo. README raiz já tinha um `flowchart BT` simplificado (Bronze→Silver→Gold) na seção
      Architecture; adicionada uma nota logo abaixo dele referenciando o diagrama completo em
      `ARQUITETURA.md#-overview`, sem duplicar o conteúdo nem substituir o diagrama simplificado
      existente.
- [x] Incluir no `model_card.json` do classificador as top-N features por importância SHAP média
      (`shap_values` já calculado na seção de explicabilidade do notebook) — hoje o Model Card
      lista as features usadas/excluídas mas não cruza isso com a explicabilidade já gerada no
      mesmo notebook.
      **Implementado**: nova célula "SHAP Feature Importance (Média Absoluta)" logo após o
      cálculo de `shap_values` (seção "7. SHAP Values - Explicabilidade do Modelo"), calculando
      `shap_mean_abs = np.abs(shap_values).mean(axis=0)` por feature sobre `X_test` — mesmo
      padrão de `DataFrame` + `sort_values` já usado em `feature_importance_df` (baseada em
      `model.feature_importances_`, "gain" do XGBoost). Top 10 features por essa métrica
      (`top_shap_df`) adicionadas ao `model_card.json` num novo campo `explicabilidade_shap`
      (`metodo` + `top_10_features_shap_mean_abs`), cruzando a explicabilidade SHAP já gerada
      com a documentação de features do Model Card.

## Fase K — Manutenção e qualidade (1 item/dia, sem workspace Databricks real)

Itens complementares aos roadmaps técnico e de produto; executáveis no ambiente de desenvolvimento
sem depender de workspace Databricks estável (semana 29/12/2026 — 02/01/2027).

- [x] Type hints completos no submódulo RAG (`10_rag_agent/src/`), validação com `mypy`.
      **Nota de continuidade**: o type hinting em si (`config.py`, `embeddings.py`,
      `vector_search.py`, `rag_agent.py`) já tinha sido implementado no commit `0030df8`, mas
      o checklist não foi marcado `[x]` no mesmo commit (violação da regra 6 deste roadmap) e
      a validação `mypy` daquele commit rodou sem as dependências do submódulo instaladas
      (`sentence-transformers`/`langchain-databricks`), então checou os tipos como `Any` sem
      pegar incompatibilidades reais. Rodando `mypy 10_rag_agent/src/ --ignore-missing-imports`
      com as dependências de fato instaladas, apareceram 2 erros reais:
      `EmbeddingModel.dimension` recebendo `get_sentence_embedding_dimension()` (que retorna
      `Optional[int]`) direto numa variável anotada `int`, e `resposta` recebendo
      `AIMessage.content` (tipado `str | list[str | dict]` pelo LangChain) numa variável
      anotada `str`. Corrigidos com fallback pra `CONFIG.embedding.dimension` no primeiro caso
      (mesmo padrão de fallback já usado em `EmbeddingConfig.__post_init__`) e `str(...)`
      explícito no segundo. `mypy 10_rag_agent/src/ --ignore-missing-imports`: 0 erros com as
      dependências reais instaladas. `pytest tests/ 10_rag_agent/tests/test_config.py`: 22/22
      passando (sem regressão).
- [x] Exemplo de integração com CRM (Salesforce placeholder) em `10_rag_agent/examples/crm_integration_example.py`.
      **Implementado**: notebook Databricks placeholder — `SalesforceNextBestActionClient`
      (classe stub, sem credencial nem chamada de rede real) traduzindo o Top-N já calculado
      em `gold.priorizacao_cobranca` (`04_modeling/05_priorizacao_cobranca.py`) em "Next Best
      Action" simulada por cliente. Documentado explicitamente como ilustração do contrato de
      integração (não produção, não plugado a nenhum Job), com os passos pendentes (Secret
      Scope, `simple-salesforce`, de-para de identidade cliente↔CRM, objeto de destino,
      cadência) listados como decisão de produto do dono do projeto — mesma pendência já
      registrada na Fase G sobre o bloco "future work" do README.
- [x] Função helper `export_predictions_to_csv()` em novo arquivo `05_mlops/03_export_helpers.py`.
      **Implementado**: função exporta qualquer tabela de `{catalog}.gold` (default
      `model_predictions`) pra CSV num Volume do Unity Catalog (`/Volumes/{catalog}/gold/exports/`),
      mesmo padrão de fallback-para-Volume já usado em `04_modeling/01_modelo_classificacao_risco.py`/
      `05_mlops/01_mlops_pipeline.py` (DBFS root bloqueado nesta conta). `coalesce(1)` garante um único
      arquivo de dados por export. Notebook helper puro — não wired em `databricks.yml` (não é uma task
      do Job, é chamado sob demanda), com execução condicional que só roda se `gold.model_predictions`
      já existir. Referenciado na listagem de estrutura do `README.md`.
- [x] Documentar trade-offs de performance e decisões de design em `09_docs/ARQUITETURA.md`.
      **Implementado**: nova seção "⚖️ Design Trade-offs", logo após "Performance & Delta
      maintenance"/"Governance" e antes do Roadmap — consolida 8 decisões de "por que isto, não
      aquilo" (Medallion vs. tabela única, Delta vs. Parquet puro, Champion/Challenger vs. A/B
      completo, XGBoost vs. LightGBM como classificador governado, Prophet pro forecast, ausência
      de `.cache()`/`.persist()` no serverless, serverless vs. cluster dimensionado, dados
      sintéticos vs. dataset real), cada uma com a alternativa considerada e o motivo da escolha
      pro contexto deste repo. Decisões já detalhadas em outras seções (ex: Model Registry,
      PySpark-first, Cost governance) são referenciadas, não duplicadas.
- [x] Setup de ambiente local melhorado: `docker-compose.local.yml` com Spark/MinIO/PostgreSQL.
      **Implementado**: `docker-compose.local.yml` na raiz, com 3 serviços — cluster Spark
      standalone real (`apache/spark:3.5.10-python3`, master+worker via `spark-submit --master
      spark://localhost:7077`, em vez do `local[1]` in-process já usado em `tests/conftest.py`),
      MinIO (storage S3-compatível, pra exercitar o conector `s3a://` contra algo mais próximo
      do storage em nuvem que sustenta o Unity Catalog do que o filesystem local) e PostgreSQL
      (disponível pra quem quiser configurar um Hive Metastore externo/persistente, em vez do
      catálogo Derby/em memória padrão do Spark, que não sobrevive a um restart de sessão — não
      vem pré-configurado, é uso opcional documentado). **Achado durante a validação**: a imagem
      `minio/minio` não está mais disponível publicamente no Docker Hub (removida do tier
      gratuito); usado `bitnamilegacy/minio` como substituto gratuito equivalente (aceitável aqui
      — uso estritamente local/efêmero, sem dado real). As 3 imagens foram de fato baixadas e
      subidas neste ambiente (`docker compose up`): master e worker do Spark se registraram e
      executaram um job real (`spark-submit` do exemplo `pi.py`), o MinIO respondeu no endpoint
      de health e aceitou criação de bucket via `mc`, e o Postgres aceitou conexão via
      `pg_isready` — não é só um YAML não testado. Documentado em
      `09_docs/GUIA_USO.md` ("🐳 Local Development Environment") com a tabela de serviços,
      credenciais padrão (uso local apenas) e o que isto **não** substitui (não emula
      `dbutils`/Unity Catalog/Delta gerido/MLflow Registry — os notebooks continuam exigindo um
      workspace Databricks real). Referenciado na listagem de estrutura do `README.md`. Não
      wired a `databricks.yml`, `tests/` nem à CI — é uma ferramenta de apoio opcional para quem
      quiser experimentar localmente, não uma dependência do pipeline nem da suíte de testes
      existente, que continua passando sem Docker.

---

## Sequência recomendada

A (feita) → B → C → F → D/E → G → H → I → J → K — as duas do meio (D/E) dependem de privilégios de
workspace que hoje não são garantidos numa conta trial/acadêmica; os itens
`[blocked: ...]` ficam documentados como desenho, não implementados, até isso mudar. As
Fases G, H, I, J e K foram adicionadas a partir de pedidos diretos do dono do projeto e seguem o
mesmo processo de 1 item por dia quando rodadas pela automação.
