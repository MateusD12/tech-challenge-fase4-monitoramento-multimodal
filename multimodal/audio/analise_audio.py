# ================================
# ANÁLISE DE ÁUDIO DE CONSULTA
# ================================
# Junta as três fontes de evidência em um alerta:
# 1. o que o paciente DIZ  -> transcrição (Azure Speech) + termos críticos;
# 2. COMO ele se sente     -> sentimento (Azure Language);
# 3. COMO ele fala         -> marcadores vocais (voz.py).
#
# Se a Azure não estiver configurada/acessível, a análise vocal continua
# funcionando e o relatório registra que a parte de nuvem ficou de fora.

import re
import unicodedata

from ..alertas import Alerta
from . import azure, voz

# Termos que sozinhos já justificam atenção da equipe (sinais de alarme).
TERMOS_CRITICOS = {
    "falta de ar": "respiratorio", "sem ar": "respiratorio", "cansaço": "fadiga",
    "cansado": "fadiga", "cansada": "fadiga", "fraqueza": "fadiga",
    "dor no peito": "cardiovascular", "aperto no peito": "cardiovascular",
    "tontura": "neurologico", "desmaio": "neurologico", "dormência": "neurologico",
    "fala enrolada": "neurologico", "dificuldade para falar": "neurologico",
    "não consigo respirar": "respiratorio",
}

# Referências de fala típica de adulto (pt-BR, leitura/conversa calma).
REF = {"palavras_por_s_min": 1.9, "proporcao_pausa_max": 0.35,
       "pausas_longas_max": 3, "f0_variacao_min_hz": 12}


def _norm(t):
    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


NEGACOES = {"nao", "sem", "nunca", "nega", "nenhum", "nenhuma"}


def termos_criticos(texto):
    """Termos de alarme citados, ignorando os negados ("não sinto dor no peito").

    Termos que já contêm a negação ("sem ar", "não consigo respirar") são
    sintomas por si só e não passam pelo filtro.
    """
    texto_n = _norm(texto)
    achados = set()
    for termo, cat in TERMOS_CRITICOS.items():
        termo_n = _norm(termo)
        for m in re.finditer(rf"\b{re.escape(termo_n)}\b", texto_n):
            anteriores = re.findall(r"\w+", texto_n[:m.start()])[-3:]
            if termo_n.split()[0] in NEGACOES or not NEGACOES & set(anteriores):
                achados.add((termo, cat))
                break
    return sorted(achados)


def analisar(caminho_wav, paciente_id, texto_referencia=None):
    """Analisa uma gravação. 'texto_referencia' só é usado se a Azure falhar."""
    resultado = {"arquivo": str(caminho_wav), "azure": True}

    try:
        stt = azure.transcrever(caminho_wav)
        texto = stt["texto"]
        resultado["transcricao"] = stt
    except azure.AzureIndisponivel as e:
        resultado["azure"] = False
        resultado["erro_azure"] = str(e)
        texto = texto_referencia or ""
        resultado["transcricao"] = {"texto": texto, "origem": "texto de referência (sem Azure)"}

    try:
        resultado["linguagem"] = azure.analisar_texto(texto) if texto else None
    except azure.AzureIndisponivel as e:
        resultado["azure"] = False
        resultado["linguagem"] = None
        resultado["erro_language"] = str(e)

    n_palavras = len(texto.split()) if texto else None
    resultado["voz"] = voz.extrair(caminho_wav, n_palavras)
    # A API de áudio curto só transcreve ~60 s. Não dá para comparar com a duração
    # devolvida pela Azure (ela exclui as pausas, e fala cansada tem muitas pausas):
    # o critério é o próprio tamanho do arquivo.
    if resultado.get("azure") and resultado["voz"]["duracao_s"] > 55:
        resultado["voz"]["palavras_por_s"] = None
        resultado["aviso"] = "transcrição parcial (áudio > 60 s); taxa de fala ignorada"
    resultado["termos_criticos"] = termos_criticos(texto)

    return resultado, _alertas(resultado, paciente_id)


def _alertas(r, paciente_id):
    alertas = []
    v = r["voz"]

    marcadores = []
    if v["palavras_por_s"] is not None and v["palavras_por_s"] < REF["palavras_por_s_min"]:
        marcadores.append(f"fala lenta ({v['palavras_por_s']} palavras/s)")
    if v["proporcao_pausa"] > REF["proporcao_pausa_max"]:
        marcadores.append(f"{v['proporcao_pausa']:.0%} do tempo em pausa")
    if v["pausas_longas"] > REF["pausas_longas_max"]:
        marcadores.append(f"{v['pausas_longas']} pausas longas (interrupções da fala)")
    if v["f0_variacao_hz"] is not None and v["f0_variacao_hz"] < REF["f0_variacao_min_hz"]:
        marcadores.append(f"entonação monótona (variação de {v['f0_variacao_hz']} Hz)")

    if len(marcadores) >= 2:
        alertas.append(Alerta(
            paciente_id=paciente_id, modalidade="audio",
            severidade="atencao",
            titulo="Alteração vocal compatível com fadiga/esforço respiratório",
            detalhe="; ".join(marcadores),
            evidencias={"voz": v},
        ))

    termos = r["termos_criticos"]
    if termos:
        cats = sorted({c for _, c in termos})
        sev = "critico" if {"cardiovascular", "respiratorio", "neurologico"} & set(cats) else "atencao"
        alertas.append(Alerta(
            paciente_id=paciente_id, modalidade="audio", severidade=sev,
            titulo="Queixa crítica relatada na consulta",
            detalhe="Termos: " + ", ".join(t for t, _ in termos),
            evidencias={"termos": termos, "categorias": cats},
        ))

    ling = r.get("linguagem")
    if ling and ling["sentimento"] == "negative" and ling["scores"]["negative"] >= 0.7:
        alertas.append(Alerta(
            paciente_id=paciente_id, modalidade="audio", severidade="info",
            titulo="Sentimento predominantemente negativo",
            detalhe=f"Confiança negativa {ling['scores']['negative']:.0%} (Azure Language)",
            evidencias={"scores": ling["scores"]},
        ))
    return alertas
