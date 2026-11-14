# ================================
# INTEGRAÇÃO COM AZURE AI (SPEECH + LANGUAGE)
# ================================
# Usa as APIs REST oficiais (sem SDK), autenticadas pela chave do .env:
# - Speech to Text  : transcrição da consulta (pt-BR);
# - Text to Speech  : usado só para GERAR os áudios de demonstração (sem baixar
#                     gravações de terceiros e sem expor voz de paciente real);
# - Language        : sentimento (com opiniões por frase) e frases-chave.
#
# As chaves nunca aparecem em log nem em mensagem de erro (_limpar).

import re
from xml.sax.saxutils import escape

import requests

from .. import config


class AzureIndisponivel(Exception):
    pass


def _limpar(msg):
    for chave in (config.AZURE_SPEECH_KEY, config.AZURE_LANGUAGE_KEY):
        if chave:
            msg = msg.replace(chave, "***")
    return msg


def _post(url, **kwargs):
    try:
        r = requests.post(url, timeout=config.TIMEOUT, **kwargs)
        r.raise_for_status()
        return r
    except requests.RequestException as e:
        raise AzureIndisponivel(_limpar(str(e))) from e


# ---------- Speech to Text ----------
def transcrever(caminho_wav, idioma="pt-BR"):
    """Transcreve um WAV PCM 16 kHz mono (até ~60 s, API de áudio curto)."""
    if not config.azure_speech_ok():
        raise AzureIndisponivel("AZURE_SPEECH_KEY não configurada no .env")
    url = (f"https://{config.AZURE_SPEECH_REGION}.stt.speech.microsoft.com/speech/recognition/"
           f"conversation/cognitiveservices/v1?language={idioma}&format=detailed")
    with open(caminho_wav, "rb") as f:
        r = _post(url, data=f.read(), headers={
            "Ocp-Apim-Subscription-Key": config.AZURE_SPEECH_KEY,
            "Content-Type": "audio/wav; codecs=audio/pcm; samplerate=16000",
        })
    try:
        corpo = r.json()
        melhor = (corpo.get("NBest") or [{}])[0]
        return {
            "texto": corpo.get("DisplayText", ""),
            "confianca": melhor.get("Confidence"),
            "duracao_s": corpo.get("Duration", 0) / 1e7,
            "status": corpo.get("RecognitionStatus"),
        }
    except (ValueError, KeyError, IndexError, AttributeError) as e:
        raise AzureIndisponivel(_limpar(f"resposta inesperada do Speech: {e}")) from e


# ---------- Text to Speech (só para gerar a demo) ----------
def sintetizar(texto, caminho_saida, voz="pt-BR-AntonioNeural", velocidade="0%",
               pausas_ms=0):
    """Gera um WAV 16 kHz. 'velocidade' e 'pausas_ms' simulam fala cansada."""
    if not config.azure_speech_ok():
        raise AzureIndisponivel("AZURE_SPEECH_KEY não configurada no .env")
    # SSML: escapa o texto e valida voz/velocidade (evita quebra e injeção de XML)
    if not re.fullmatch(r"[A-Za-z]{2}-[A-Za-z]{2}-\w+", voz):
        raise ValueError("nome de voz inválido")
    if not re.fullmatch(r"[+-]?\d{1,3}%", velocidade):
        raise ValueError("velocidade inválida (use ex.: -20%)")
    texto = escape(texto)
    pausas_ms = int(pausas_ms)
    if pausas_ms:
        texto = texto.replace(", ", f', <break time="{pausas_ms}ms"/> ').replace(
            ". ", f'. <break time="{pausas_ms * 2}ms"/> ')
    ssml = (f"<speak version='1.0' xml:lang='pt-BR'><voice name='{voz}'>"
            f"<prosody rate='{velocidade}'>{texto}</prosody></voice></speak>")
    url = f"https://{config.AZURE_SPEECH_REGION}.tts.speech.microsoft.com/cognitiveservices/v1"
    r = _post(url, data=ssml.encode("utf-8"), headers={
        "Ocp-Apim-Subscription-Key": config.AZURE_SPEECH_KEY,
        "Content-Type": "application/ssml+xml",
        "X-Microsoft-OutputFormat": "riff-16khz-16bit-mono-pcm",
        "User-Agent": "tech-challenge-fase4",
    })
    with open(caminho_saida, "wb") as f:
        f.write(r.content)
    return caminho_saida


# ---------- Language (Text Analytics) ----------
def analisar_texto(texto, idioma="pt-BR"):
    """Sentimento (com opinion mining) + frases-chave do texto transcrito."""
    if not config.azure_language_ok():
        raise AzureIndisponivel("AZURE_LANGUAGE_KEY/ENDPOINT não configurados no .env")
    url = f"{config.AZURE_LANGUAGE_ENDPOINT}/language/:analyze-text?api-version=2023-04-01"
    cab = {"Ocp-Apim-Subscription-Key": config.AZURE_LANGUAGE_KEY,
           "Content-Type": "application/json"}
    doc = {"documents": [{"id": "1", "language": idioma, "text": texto}]}

    try:
        sent = _post(url, headers=cab, json={"kind": "SentimentAnalysis",
                     "parameters": {"opinionMining": True}, "analysisInput": doc}).json()
        chaves = _post(url, headers=cab, json={"kind": "KeyPhraseExtraction",
                       "analysisInput": doc}).json()
    except ValueError as e:
        raise AzureIndisponivel(_limpar(f"resposta não-JSON do Language: {e}")) from e

    try:
        d_sent = sent["results"]["documents"][0]
        return {
            "sentimento": d_sent["sentiment"],
            "scores": d_sent["confidenceScores"],
            "frases": [{"texto": s["text"], "sentimento": s["sentiment"]}
                       for s in d_sent.get("sentences", [])],
            "frases_chave": chaves["results"]["documents"][0]["keyPhrases"],
        }
    except (KeyError, IndexError, TypeError) as e:
        erros = (sent.get("results") or {}).get("errors") if isinstance(sent, dict) else None
        raise AzureIndisponivel(_limpar(f"resposta inesperada do Language: {erros or e}")) from e
