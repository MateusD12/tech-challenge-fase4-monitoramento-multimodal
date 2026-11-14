# ================================
# ANOMALIAS EM SINAIS VITAIS (SÉRIES TEMPORAIS)
# ================================
# Duas técnicas complementares:
#
# 1. Z-score em janela móvel (por sinal): mede o quanto cada ponto se afasta
#    do comportamento recente DAQUELE paciente. Pega mudanças bruscas mesmo
#    dentro de faixas "normais" de população.
# 2. Isolation Forest (multivariado): olha FC, PA, SpO2 e FR juntos e isola
#    combinações raras (ex.: FC alta + SpO2 caindo ao mesmo tempo).
#
# Além disso, limites clínicos absolutos (ex.: SpO2 < 90) geram alerta direto,
# independente de estatística — segurança primeiro.

import numpy as np
from sklearn.ensemble import IsolationForest

from ..alertas import Alerta

SINAIS = ["fc", "pas", "pad", "spo2", "fr"]

LIMITES_CLINICOS = {
    "fc": (45, 120),
    "pas": (90, 160),
    "pad": (50, 100),
    "spo2": (92, 101),
    "fr": (10, 24),
}

NOMES = {
    "fc": "frequência cardíaca", "pas": "pressão sistólica",
    "pad": "pressão diastólica", "spo2": "saturação de O2", "fr": "frequência respiratória",
}


def zscore_movel(serie, janela=60):
    media = serie.rolling(janela, min_periods=15).mean().shift(1)
    desvio = serie.rolling(janela, min_periods=15).std().shift(1)
    return ((serie - media) / desvio.replace(0, np.nan)).fillna(0)


def detectar(df, paciente_id, limiar_z=4.0, contaminacao=0.03, seed=42):
    """Retorna (df_marcado, lista_de_alertas)."""
    df = df.copy()
    if df.empty:
        return df, []
    # leitura faltante (sensor solto) não pode derrubar a análise: a falha
    # vira alerta próprio e a série é preenchida para os modelos.
    faltantes = int(df[SINAIS].isna().any(axis=1).sum())
    df[SINAIS] = df[SINAIS].ffill().bfill()

    for s in SINAIS:
        df[f"z_{s}"] = zscore_movel(df[s])

    if len(df) >= 30:
        modelo = IsolationForest(contamination=contaminacao, random_state=seed)
        df["iforest"] = modelo.fit_predict(df[SINAIS]) == -1
    else:
        df["iforest"] = False

    df["fora_limite"] = False
    for s, (mn, mx) in LIMITES_CLINICOS.items():
        df["fora_limite"] |= (df[s] < mn) | (df[s] > mx)

    df["z_alto"] = (df[[f"z_{s}" for s in SINAIS]].abs() > limiar_z).any(axis=1)
    # anomalia confirmada: limite clínico OU (estatística E modelo concordam)
    df["anomalia"] = df["fora_limite"] | (df["z_alto"] & df["iforest"])

    alertas = []
    if faltantes:
        alertas.append(Alerta(
            paciente_id=paciente_id, modalidade="sinais_vitais", severidade="atencao",
            titulo="Leituras de sinais vitais ausentes",
            detalhe=f"{faltantes} minuto(s) sem leitura — verificar sensor/monitor",
            evidencias={"minutos_sem_leitura": faltantes},
        ))
    for inicio, fim in _episodios(df["anomalia"].to_numpy()):
        trecho = df.iloc[inicio:fim + 1]
        sinais_afetados = [
            s for s in SINAIS
            if (trecho[f"z_{s}"].abs() > limiar_z).any()
            or ((trecho[s] < LIMITES_CLINICOS[s][0]) | (trecho[s] > LIMITES_CLINICOS[s][1])).any()
        ]
        critico = trecho["fora_limite"].any()
        descricao = ", ".join(
            f"{NOMES[s]} {trecho[s].min():.0f}–{trecho[s].max():.0f}" for s in sinais_afetados
        ) or "padrão multivariado incomum"
        alertas.append(Alerta(
            paciente_id=paciente_id,
            modalidade="sinais_vitais",
            severidade="critico" if critico else "atencao",
            titulo=f"Alteração de sinais vitais ({len(trecho)} min)",
            detalhe=f"{trecho['momento'].iloc[0]:%H:%M}–{trecho['momento'].iloc[-1]:%H:%M}: {descricao}",
            evidencias={"inicio_idx": int(inicio), "fim_idx": int(fim),
                        "sinais": sinais_afetados, "fora_limite_clinico": bool(critico)},
        ))
    return df, alertas


def _episodios(mascara, gap=3, duracao_min=3):
    """Junta pontos anômalos próximos em episódios contínuos."""
    idx = np.flatnonzero(mascara)
    if idx.size == 0:
        return []
    episodios, inicio, anterior = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - anterior > gap:
            episodios.append((inicio, anterior))
            inicio = i
        anterior = i
    episodios.append((inicio, anterior))
    return [(a, b) for a, b in episodios if b - a + 1 >= duracao_min]
