# ================================
# ANOMALIAS NA EVOLUÇÃO DE PRESCRIÇÕES
# ================================
# Compara cada dia com o anterior e sinaliza mudanças inesperadas:
# - salto de dose acima do limite (padrão: >100%, ou seja, mais que dobrar);
# - início de dose a partir de zero e mudança de frequência;
# - combinação de risco conhecida (tabela de interações), inclusive se ela já
#   estiver presente desde o primeiro dia da internação.
#
# A tabela de interações é um EXEMPLO acadêmico; em produção viria de uma base
# farmacológica validada.

import math

from ..alertas import Alerta

INTERACOES_RISCO = {
    frozenset({"Varfarina", "Ibuprofeno"}): "risco de sangramento (anticoagulante + AINE)",
    frozenset({"Varfarina", "Aspirina"}): "risco de sangramento (anticoagulante + antiagregante)",
    frozenset({"Losartana", "Espironolactona"}): "risco de hipercalemia",
}


def _por_dia(df, dia):
    # o mesmo medicamento em duas linhas no dia vira uma só (dose total, maior frequência)
    return df[df["dia"] == dia].groupby("medicamento").agg(
        dose_mg=("dose_mg", "sum"), frequencia_dia=("frequencia_dia", "max"))


def _interacoes(meds_hoje, novos, dia, paciente_id):
    alertas = []
    for par, risco in INTERACOES_RISCO.items():
        if par <= meds_hoje and par & novos:
            alertas.append(Alerta(
                paciente_id=paciente_id, modalidade="prescricao", severidade="critico",
                titulo="Combinação de medicamentos de risco",
                detalhe=f"Dia {dia}: {' + '.join(sorted(par))} — {risco}",
                evidencias={"medicamentos": sorted(par)},
            ))
    return alertas


def detectar(df, paciente_id, limite_variacao=1.0):
    if df.empty:
        return []
    dias = sorted(df["dia"].unique())
    primeiro = _por_dia(df, dias[0])
    alertas = _interacoes(set(primeiro.index), set(primeiro.index), dias[0], paciente_id)

    for anterior, atual in zip(dias, dias[1:]):
        ontem, hoje = _por_dia(df, anterior), _por_dia(df, atual)

        for med in hoje.index.intersection(ontem.index):
            d0, d1 = float(ontem.at[med, "dose_mg"]), float(hoje.at[med, "dose_mg"])
            variacao = (d1 - d0) / d0 if d0 else (math.inf if d1 else 0)
            if abs(variacao) > limite_variacao:
                texto = "início a partir de 0" if math.isinf(variacao) else f"{variacao:+.0%}"
                alertas.append(Alerta(
                    paciente_id=paciente_id, modalidade="prescricao", severidade="critico",
                    titulo=f"Variação de dose inesperada: {med}",
                    detalhe=f"Dia {anterior}→{atual}: {d0:g} mg → {d1:g} mg ({texto})",
                    evidencias={"medicamento": med, "dose_anterior": d0, "dose_atual": d1,
                                "variacao": None if math.isinf(variacao) else round(variacao, 3)},
                ))
            f0, f1 = ontem.at[med, "frequencia_dia"], hoje.at[med, "frequencia_dia"]
            if f0 != f1:
                alertas.append(Alerta(
                    paciente_id=paciente_id, modalidade="prescricao", severidade="atencao",
                    titulo=f"Mudança de frequência: {med}",
                    detalhe=f"Dia {anterior}→{atual}: {f0}x → {f1}x ao dia",
                    evidencias={"medicamento": med},
                ))

        meds_hoje = set(hoje.index)
        alertas += _interacoes(meds_hoje, meds_hoje - set(ontem.index), atual, paciente_id)
    return alertas
