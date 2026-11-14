# ================================
# ANOMALIAS NO PADRÃO DE MOVIMENTAÇÃO DO PACIENTE
# ================================
# O "normal" de movimentação depende da hora (dia agitado, noite calma).
# Por isso a referência é por PERÍODO: comparamos cada hora com a mediana e o
# desvio robusto (MAD) das horas do mesmo período (diurno/noturno).
#
# - muito abaixo do esperado no período diurno -> imobilidade (sedação, piora);
# - muito acima do esperado no período noturno -> agitação (delirium, risco de queda).

import numpy as np

from ..alertas import Alerta


def _z_robusto(valores):
    mediana = np.median(valores)
    mad = np.median(np.abs(valores - mediana)) * 1.4826 or 1.0
    return (valores - mediana) / mad


def detectar(df, paciente_id, limiar=3.5, horas_min=2):
    df = df.copy()
    hora = df["momento"].dt.hour
    df["periodo"] = np.where((hora >= 7) & (hora <= 22), "diurno", "noturno")
    df["z"] = 0.0
    for periodo, grupo in df.groupby("periodo"):
        df.loc[grupo.index, "z"] = _z_robusto(grupo["movimentos_hora"].to_numpy())

    alertas = []
    regras = [
        ("diurno", df["z"] < -limiar, "Imobilidade prolongada", "atencao"),
        ("noturno", df["z"] > limiar, "Agitação noturna (risco de queda)", "atencao"),
    ]
    for periodo, mascara, titulo, sev in regras:
        sel = df[(df["periodo"] == periodo) & mascara]
        if len(sel) >= horas_min:
            alertas.append(Alerta(
                paciente_id=paciente_id, modalidade="movimentacao", severidade=sev,
                titulo=titulo,
                detalhe=(f"{len(sel)} h fora do padrão ({sel['momento'].iloc[0]:%d/%m %H}h–"
                         f"{sel['momento'].iloc[-1]:%d/%m %H}h), média "
                         f"{sel['movimentos_hora'].mean():.0f} mov/h"),
                evidencias={"horas": int(len(sel)), "z_medio": round(float(sel['z'].mean()), 2)},
            ))
    return df, alertas
