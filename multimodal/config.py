# ================================
# CONFIGURAÇÃO DA FASE 4 (MONITORAMENTO MULTIMODAL)
# ================================
# Lê as chaves da Azure do arquivo .env (nunca versionado).

import os
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "dados"
SAIDA = RAIZ / "saida"
ALERTAS_ARQUIVO = SAIDA / "alertas.jsonl"


def _carregar_env():
    caminho = RAIZ / ".env"
    if not caminho.exists():
        return
    # utf-8-sig: o Bloco de Notas salva com BOM, que grudaria na 1ª chave
    for linha in caminho.read_text(encoding="utf-8-sig").splitlines():
        linha = linha.strip()
        if linha.startswith("export "):
            linha = linha[7:]
        if not linha or linha.startswith("#") or "=" not in linha:
            continue
        chave, _, valor = linha.partition("=")
        valor = valor.split(" #", 1)[0]
        chave, valor = chave.strip(), valor.strip().strip('"').strip("'")
        if chave and chave not in os.environ:
            os.environ[chave] = valor


_carregar_env()

AZURE_SPEECH_KEY = os.environ.get("AZURE_SPEECH_KEY", "")
AZURE_SPEECH_REGION = os.environ.get("AZURE_SPEECH_REGION", "brazilsouth")
AZURE_LANGUAGE_KEY = os.environ.get("AZURE_LANGUAGE_KEY", "")
AZURE_LANGUAGE_ENDPOINT = os.environ.get("AZURE_LANGUAGE_ENDPOINT", "").rstrip("/")

TIMEOUT = 60


def azure_speech_ok():
    # região validada: a chave só é enviada para um host *.microsoft.com legítimo
    return bool(AZURE_SPEECH_KEY) and bool(re.fullmatch(r"[a-z0-9-]+", AZURE_SPEECH_REGION))


def azure_language_ok():
    return bool(AZURE_LANGUAGE_KEY) and AZURE_LANGUAGE_ENDPOINT.startswith("https://") \
        and AZURE_LANGUAGE_ENDPOINT.split("/")[2].endswith(
            (".cognitiveservices.azure.com", ".api.cognitive.microsoft.com"))


def garantir_pastas():
    DADOS.mkdir(parents=True, exist_ok=True)
    SAIDA.mkdir(parents=True, exist_ok=True)
