# ================================
# CARACTERÍSTICAS VOCAIS (PROCESSAMENTO DE SINAL, LOCAL)
# ================================
# Extrai do próprio sinal de áudio marcadores ligados a fadiga e dificuldade
# respiratória, sem depender de nuvem:
# - taxa de fala (palavras/s, usando a transcrição) -> fala lenta = fadiga;
# - proporção de pausas e número de pausas longas -> interrupções por falta de ar;
# - energia média (volume) -> voz fraca;
# - variação de pitch (F0) -> voz monótona/arrastada = fadiga, disartria.
#
# Implementado só com numpy (autocorrelação para F0), sem baixar modelos.

import wave

import numpy as np

QUADRO_MS = 30


def ler_wav(caminho):
    with wave.open(str(caminho), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"WAV precisa ser PCM 16 bits (recebido {8 * w.getsampwidth()} bits)")
        sr = w.getframerate()
        dados = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        if w.getnchannels() > 1:
            dados = dados.reshape(-1, w.getnchannels()).mean(axis=1)
    return dados.astype(np.float32) / 32768.0, sr


def _quadros(sinal, sr):
    n = int(sr * QUADRO_MS / 1000)
    total = len(sinal) // n
    return sinal[: total * n].reshape(total, n)


def _f0(quadro, sr, fmin=70, fmax=350):
    quadro = quadro - quadro.mean()
    corr = np.correlate(quadro, quadro, mode="full")[len(quadro) - 1:]
    if corr[0] <= 0:
        return np.nan
    lmin, lmax = int(sr / fmax), int(sr / fmin)
    trecho = corr[lmin:lmax]
    if trecho.size == 0:
        return np.nan
    lag = lmin + int(np.argmax(trecho))
    return sr / lag if corr[lag] / corr[0] > 0.3 else np.nan


def extrair(caminho_wav, n_palavras=None):
    sinal, sr = ler_wav(caminho_wav)
    q = _quadros(sinal, sr)
    vazio = {"duracao_s": 0.0, "proporcao_pausa": 0, "pausas_longas": 0, "energia_media": 0.0,
             "f0_medio_hz": None, "f0_variacao_hz": None, "palavras_por_s": None}
    if q.size == 0:
        return vazio
    energia = np.sqrt((q ** 2).mean(axis=1))
    limiar = max(0.02, np.percentile(energia, 90) * 0.15)
    voz = energia > limiar
    if not voz.any():
        return vazio

    # pausas = sequências de quadros sem voz entre trechos falados
    pausas, atual = [], 0
    inicio, fim = np.argmax(voz), len(voz) - np.argmax(voz[::-1])
    for v in voz[inicio:fim]:
        if not v:
            atual += 1
        elif atual:
            pausas.append(atual * QUADRO_MS / 1000)
            atual = 0

    f0 = np.array([_f0(fr, sr) for fr in q[voz]])
    f0 = f0[~np.isnan(f0)]
    duracao_fala = voz.sum() * QUADRO_MS / 1000
    duracao_total = (fim - inicio) * QUADRO_MS / 1000

    return {
        "duracao_s": round(duracao_total, 2),
        "proporcao_pausa": round(1 - duracao_fala / duracao_total, 3) if duracao_total else 0,
        "pausas_longas": int(sum(p >= 0.6 for p in pausas)),
        "energia_media": round(float(energia[voz].mean()) if voz.any() else 0.0, 4),
        "f0_medio_hz": round(float(f0.mean()), 1) if f0.size else None,
        "f0_variacao_hz": round(float(f0.std()), 1) if f0.size else None,
        "palavras_por_s": round(n_palavras / duracao_total, 2)
        if n_palavras and duracao_total else None,
    }
