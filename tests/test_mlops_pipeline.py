"""Teste leve (sem SMTP real) pra `enviar_alertas_por_email()`
(`05_mlops/01_mlops_pipeline.py`), Fase I do roadmap técnico.

Mocka `dbutils.secrets.get` e `smtplib.SMTP` — não há workspace Databricks nem servidor SMTP
real disponível neste ambiente. Usa `load_notebook_functions` (mesmo padrão de
`test_clustering_features_ml.py`/`test_feature_store_rfm.py`, Fase C), com `extra_globals`
porque `enviar_alertas_por_email` referencia constantes de módulo (EMAIL_ALERTA,
SECRET_SCOPE_SMTP, EMAIL_SEVERITY_MINIMA, TABLE_ALERTS) definidas fora da própria função —
inclusive como valor default de parâmetro, avaliado na definição da função, não na chamada.
"""
import smtplib
from datetime import datetime

from conftest import load_notebook_functions

NOTEBOOK = "05_mlops/01_mlops_pipeline.py"

_funcs = load_notebook_functions(
    NOTEBOOK,
    ["enviar_alertas_por_email"],
    extra_globals={
        "EMAIL_ALERTA": "alertas-teste@example.com",
        "SECRET_SCOPE_SMTP": "credit_risk_alerts",
        "EMAIL_SEVERITY_MINIMA": {"high", "critical"},
        "TABLE_ALERTS": "credit_risk.gold.model_alerts",
    },
)
enviar_alertas_por_email = _funcs["enviar_alertas_por_email"]


def _alerta(severity):
    return {
        "alert_id": f"TEST_{severity.upper()}",
        "timestamp": datetime.now(),
        "alert_type": "performance",
        "severity": severity,
        "metric_name": "auc_roc",
        "current_value": 0.5,
        "threshold_value": 0.75,
        "message": f"alerta de teste ({severity})",
    }


class FakeSecrets:
    """Mock de `dbutils.secrets`, cobrindo só `.get(scope=..., key=...)`."""

    def __init__(self, values=None, erro=None):
        self._values = values or {}
        self._erro = erro

    def get(self, scope, key):
        if self._erro is not None:
            raise self._erro
        return self._values[key]


class FakeDbutils:
    def __init__(self, secrets):
        self.secrets = secrets


class FakeSMTP:
    """Mock de `smtplib.SMTP` usado como context manager (`with smtplib.SMTP(...) as server`);
    grava os envios em `enviados` (nível de classe) pra inspeção pelo teste, sem abrir
    conexão real nenhuma."""

    enviados = []

    def __init__(self, host, port, timeout=None):
        self.host = host
        self.port = port

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def starttls(self):
        pass

    def login(self, user, password):
        pass

    def sendmail(self, from_addr, to_addrs, msg):
        FakeSMTP.enviados.append((from_addr, to_addrs, msg))


_SECRETS_OK = {
    "smtp_host": "smtp.teste.local",
    "smtp_port": "587",
    "smtp_user": "remetente@teste.local",
    "smtp_password": "segredo",
}


def test_alertas_low_e_medium_nao_disparam_email(monkeypatch):
    FakeSMTP.enviados = []
    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    enviar_alertas_por_email.__globals__["dbutils"] = FakeDbutils(FakeSecrets(_SECRETS_OK))

    enviar_alertas_por_email([_alerta("low"), _alerta("medium")])

    assert FakeSMTP.enviados == []


def test_alertas_high_e_critical_disparam_email(monkeypatch):
    FakeSMTP.enviados = []
    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    enviar_alertas_por_email.__globals__["dbutils"] = FakeDbutils(FakeSecrets(_SECRETS_OK))

    enviar_alertas_por_email([_alerta("high"), _alerta("critical"), _alerta("low")])

    assert len(FakeSMTP.enviados) == 2
    destinatarios = {to_addrs[0] for (_, to_addrs, _) in FakeSMTP.enviados}
    assert destinatarios == {"alertas-teste@example.com"}


def test_falha_ao_buscar_secret_scope_nao_propaga(monkeypatch):
    FakeSMTP.enviados = []
    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    enviar_alertas_por_email.__globals__["dbutils"] = FakeDbutils(
        FakeSecrets(erro=Exception("scope 'credit_risk_alerts' não existe"))
    )

    # Não deve levantar exceção — falha silenciosa documentada (ver docstring da função):
    # o alerta já está gravado em TABLE_ALERTS, o e-mail é só um canal adicional.
    enviar_alertas_por_email([_alerta("critical")])

    assert FakeSMTP.enviados == []
