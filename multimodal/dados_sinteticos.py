# ================================
# DADOS SINTÉTICOS COM ANOMALIAS CONHECIDAS
# ================================
# Gera internações fictícias (sem nenhum dado real de paciente) com anomalias
# INJETADAS em momentos conhecidos. Como sabemos onde cada anomalia está
# ("gabarito"), dá para medir se os detectores realmente as encontram.
#
# Os sinais seguem a fisiologia típica de adulto em repouso (formato inspirado
# nos registros do PhysioNet/MIMIC): FC, PA sistólica/diastólica, SpO2 e FR.

import numpy as np
import pandas as pd

SEED = 42

PACIENTES = {
    "P01": {"nome": "Paciente A (68a)", "perfil": "pos-operatorio cardiaco"},
    "P02": {"nome": "Paciente B (45a)", "perfil": "fisioterapia pos-AVC"},
    "P03": {"nome": "Paciente C (30a)", "perfil": "observacao clinica estavel"},
}


def sinais_vitais(paciente_id, minutos=720, seed=SEED):
    """Série de 12h, um ponto por minuto, com ruído fisiológico realista."""
    rng = np.random.default_rng(seed + int(paciente_id[1:]))
    t = pd.date_range("2026-11-01 08:00", periods=minutos, freq="min")

    fc = 72 + 4 * np.sin(np.arange(minutos) / 90) + rng.normal(0, 2.0, minutos)
    pas = 122 + rng.normal(0, 3.5, minutos)
    pad = 78 + rng.normal(0, 2.5, minutos)
    spo2 = np.clip(97 + rng.normal(0, 0.6, minutos), 90, 100)
    fr = 15 + rng.normal(0, 1.0, minutos)

    gabarito = []
    if paciente_id == "P01":
        # taquicardia súbita (~arritmia) + queda de saturação associada
        fc[300:320] += 45
        spo2[305:325] -= 7
        gabarito += [("taquicardia", 300, 320), ("dessaturacao", 305, 325)]
    elif paciente_id == "P02":
        # pico hipertensivo
        pas[480:500] += 48
        pad[480:500] += 22
        gabarito += [("crise_hipertensiva", 480, 500)]
    # P03 fica estável: serve de controle (não deve gerar alerta)

    df = pd.DataFrame({
        "momento": t, "fc": fc.round(1), "pas": pas.round(1), "pad": pad.round(1),
        "spo2": spo2.round(1), "fr": fr.round(1),
    })
    df.attrs["gabarito"] = gabarito
    return df


def prescricoes(paciente_id):
    """Histórico de prescrições ao longo da internação (dose em mg)."""
    base = [
        {"dia": 1, "medicamento": "Losartana", "dose_mg": 50, "frequencia_dia": 1},
        {"dia": 1, "medicamento": "Metformina", "dose_mg": 850, "frequencia_dia": 2},
        {"dia": 2, "medicamento": "Losartana", "dose_mg": 50, "frequencia_dia": 1},
        {"dia": 2, "medicamento": "Metformina", "dose_mg": 850, "frequencia_dia": 2},
    ]
    if paciente_id == "P01":
        # dose quadruplicada de um dia para o outro (provável erro de digitação)
        base += [
            {"dia": 3, "medicamento": "Losartana", "dose_mg": 200, "frequencia_dia": 1},
            {"dia": 3, "medicamento": "Metformina", "dose_mg": 850, "frequencia_dia": 2},
        ]
    elif paciente_id == "P02":
        # entrada de anticoagulante junto com AINE -> combinação de risco
        base += [
            {"dia": 3, "medicamento": "Losartana", "dose_mg": 50, "frequencia_dia": 1},
            {"dia": 3, "medicamento": "Varfarina", "dose_mg": 5, "frequencia_dia": 1},
            {"dia": 3, "medicamento": "Ibuprofeno", "dose_mg": 600, "frequencia_dia": 3},
        ]
    else:
        base += [
            {"dia": 3, "medicamento": "Losartana", "dose_mg": 50, "frequencia_dia": 1},
            {"dia": 3, "medicamento": "Metformina", "dose_mg": 850, "frequencia_dia": 2},
        ]
    return pd.DataFrame(base)


def movimentacao(paciente_id, horas=48, seed=SEED):
    """Atividade no leito (sensor/câmera): movimentos por hora."""
    rng = np.random.default_rng(seed + 100 + int(paciente_id[1:]))
    t = pd.date_range("2026-11-01 00:00", periods=horas, freq="h")
    hora = t.hour.to_numpy()
    dia = (hora >= 7) & (hora <= 22)
    mov = np.where(dia, 35, 8) + rng.normal(0, 3, horas)

    gabarito = []
    if paciente_id == "P01":
        # imobilidade prolongada durante o dia (sedação excessiva / piora)
        mov[30:38] = rng.normal(2, 1, 8)
        gabarito.append(("imobilidade", 30, 38))
    elif paciente_id == "P02":
        # agitação noturna (risco de queda / delirium)
        mov[24:28] = rng.normal(60, 4, 4)
        gabarito.append(("agitacao_noturna", 24, 28))

    df = pd.DataFrame({"momento": t, "movimentos_hora": np.clip(mov, 0, None).round(1)})
    df.attrs["gabarito"] = gabarito
    return df
