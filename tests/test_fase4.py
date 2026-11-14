# Testes da Fase 4 — sem rede (Azure é mockada/ignorada).
import math
import wave

import numpy as np
import pytest

from multimodal import alertas as al
from multimodal import dados_sinteticos as ds
from multimodal.anomalias import movimentacao, prescricoes, sinais_vitais
from multimodal.audio import analise_audio, azure, voz
from multimodal.video import analise_video


def _sobrepoe(a, b, c, d):
    return a <= d and c <= b


# ---------- sinais vitais ----------
@pytest.mark.parametrize("pid", ["P01", "P02"])
def test_vitais_encontra_todas_anomalias_injetadas(pid):
    df = ds.sinais_vitais(pid)
    _, alertas = sinais_vitais.detectar(df, pid)
    for _, ini, fim in df.attrs["gabarito"]:
        assert any(_sobrepoe(ini, fim, a.evidencias["inicio_idx"], a.evidencias["fim_idx"])
                   for a in alertas)


def test_vitais_paciente_estavel_sem_falso_alarme():
    _, alertas = sinais_vitais.detectar(ds.sinais_vitais("P03"), "P03")
    assert alertas == []


def test_vitais_limite_clinico_vira_critico():
    df = ds.sinais_vitais("P03")
    df.loc[400:410, "spo2"] = 85
    _, alertas = sinais_vitais.detectar(df, "P03")
    assert any(a.severidade == "critico" and "spo2" in a.evidencias["sinais"] for a in alertas)


# ---------- prescrições ----------
def test_prescricao_salto_de_dose():
    a = prescricoes.detectar(ds.prescricoes("P01"), "P01")
    assert any("Losartana" in x.titulo and x.severidade == "critico" for x in a)


def test_prescricao_interacao_de_risco():
    a = prescricoes.detectar(ds.prescricoes("P02"), "P02")
    assert any("Combinação" in x.titulo for x in a)


def test_prescricao_estavel_sem_alerta():
    assert prescricoes.detectar(ds.prescricoes("P03"), "P03") == []


# ---------- movimentação ----------
def test_movimentacao_detecta_imobilidade_e_agitacao():
    _, a1 = movimentacao.detectar(ds.movimentacao("P01"), "P01")
    _, a2 = movimentacao.detectar(ds.movimentacao("P02"), "P02")
    _, a3 = movimentacao.detectar(ds.movimentacao("P03"), "P03")
    assert any("Imobilidade" in a.titulo for a in a1)
    assert any("Agitação" in a.titulo for a in a2)
    assert a3 == []


# ---------- vídeo ----------
def test_angulo_reto():
    assert analise_video.angulo([0, 1], [0, 0], [1, 0]) == pytest.approx(90, abs=0.1)


@pytest.mark.parametrize("cenario,esperado", [
    ("normal", set()),
    ("assimetrico", {"Assimetria entre membros", "Amplitude de movimento reduzida"}),
    ("queda", {"Possível queda durante a sessão"}),
])
def test_video_cenarios(tmp_path, cenario, esperado):
    p = analise_video.gerar_demo(tmp_path / "pose.json", cenario)
    _, alertas = analise_video.analisar(p, "PX")
    titulos = {a.titulo for a in alertas}
    assert esperado <= titulos
    if not esperado:
        assert titulos == set()


# ---------- áudio ----------
def _wav(caminho, segmentos, sr=16000):
    """segmentos: lista de (duracao_s, falando, freq_hz)."""
    partes = []
    for dur, fala, f0 in segmentos:
        t = np.arange(int(dur * sr)) / sr
        partes.append(0.5 * np.sin(2 * math.pi * f0 * t) if fala else np.zeros_like(t))
    dados = (np.concatenate(partes) * 32767).astype(np.int16)
    with wave.open(str(caminho), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(dados.tobytes())
    return caminho


def test_voz_mede_pausas(tmp_path):
    p = _wav(tmp_path / "a.wav", [(1, True, 150), (1, False, 0), (1, True, 150)])
    v = voz.extrair(p, n_palavras=6)
    assert 0.25 < v["proporcao_pausa"] < 0.45
    assert v["pausas_longas"] == 1
    assert v["f0_medio_hz"] == pytest.approx(150, rel=0.1)


def test_termos_criticos_ignora_acento():
    termos = analise_audio.termos_criticos("Sinto FALTA DE AR e cansaco")
    assert ("falta de ar", "respiratorio") in termos
    assert ("cansaço", "fadiga") in termos


def test_audio_sem_azure_usa_fallback(tmp_path, monkeypatch):
    def falha(*a, **k):
        raise azure.AzureIndisponivel("sem chave")
    monkeypatch.setattr(azure, "transcrever", falha)
    monkeypatch.setattr(azure, "analisar_texto", falha)
    p = _wav(tmp_path / "b.wav", [(1, True, 140)] * 2)
    r, alertas = analise_audio.analisar(p, "P01", texto_referencia="dor no peito ontem")
    assert r["azure"] is False
    assert any(a.severidade == "critico" for a in alertas)


def test_limpa_chave_de_mensagem(monkeypatch):
    monkeypatch.setattr(azure.config, "AZURE_SPEECH_KEY", "segredo123")
    assert "segredo123" not in azure._limpar("erro url?key=segredo123")


# ---------- fusão ----------
def test_fusao_eleva_para_critico_com_modalidades_convergentes():
    alertas = [al.Alerta("P9", "audio", "atencao", "a", "a"),
               al.Alerta("P9", "video", "atencao", "b", "b")]
    resumo = al.fundir(alertas)
    assert resumo[0]["prioridade"] == "critico"
    assert "convergentes" in resumo[0]["motivo_prioridade"]


def test_fusao_ordena_por_prioridade():
    alertas = [al.Alerta("A", "audio", "info", "x", "x"),
               al.Alerta("B", "sinais_vitais", "critico", "y", "y")]
    assert [r["paciente_id"] for r in al.fundir(alertas)] == ["B", "A"]


# ---------- regressões da revisão de código ----------
def test_negacao_nao_gera_alerta():
    assert analise_audio.termos_criticos("Não sinto dor no peito e sem falta de ar") == []
    assert analise_audio.termos_criticos("sinto dor no peito")  # sem negação continua


def test_sintoma_que_contem_negacao_continua_valendo():
    assert ("não consigo respirar", "respiratorio") in analise_audio.termos_criticos(
        "às vezes não consigo respirar")


def test_interacao_desde_o_primeiro_dia():
    import pandas as pd
    df = pd.DataFrame([{"dia": 1, "medicamento": "Varfarina", "dose_mg": 5, "frequencia_dia": 1},
                       {"dia": 1, "medicamento": "Ibuprofeno", "dose_mg": 600, "frequencia_dia": 3}])
    assert any("Combinação" in a.titulo for a in prescricoes.detectar(df, "PX"))


def test_medicamento_duplicado_e_dose_inicial_zero():
    import pandas as pd
    df = pd.DataFrame([{"dia": 1, "medicamento": "X", "dose_mg": 0, "frequencia_dia": 1},
                       {"dia": 2, "medicamento": "X", "dose_mg": 10, "frequencia_dia": 1},
                       {"dia": 2, "medicamento": "X", "dose_mg": 10, "frequencia_dia": 1}])
    assert any("início a partir de 0" in a.detalhe for a in prescricoes.detectar(df, "PX"))


def test_vitais_com_leitura_ausente_nao_quebra():
    df = ds.sinais_vitais("P03")
    df.loc[100:104, "fc"] = float("nan")
    _, alertas = sinais_vitais.detectar(df, "P03")
    assert any("ausentes" in a.titulo for a in alertas)


def test_video_pose_parcial_nao_quebra(tmp_path):
    import json as _j
    frames = [{"t": i / 10, "pose": {"ombro_e": [0.4, 0.2]}, "objetos": []} for i in range(10)]
    p = tmp_path / "parcial.json"
    p.write_text(_j.dumps({"fps": 10, "frames": frames}))
    achados, alertas = analise_video.analisar(p, "PX")
    assert "erro" in achados and alertas == []


def test_wav_vazio_nao_quebra(tmp_path):
    p = _wav(tmp_path / "v.wav", [(0.01, False, 0)])
    assert voz.extrair(p)["palavras_por_s"] is None


def test_ssml_escapado(monkeypatch, tmp_path):
    capturado = {}
    class R:
        content = b"RIFF"
        def raise_for_status(self): pass
    def falso_post(url, timeout, data, headers):
        capturado["ssml"] = data.decode()
        return R()
    monkeypatch.setattr(azure.config, "AZURE_SPEECH_KEY", "k")
    monkeypatch.setattr(azure.requests, "post", falso_post)
    azure.sintetizar("dor & <febre>", tmp_path / "x.wav")
    assert "&amp;" in capturado["ssml"] and "<febre>" not in capturado["ssml"]
    with pytest.raises(ValueError):
        azure.sintetizar("oi", tmp_path / "y.wav", voz="x'/><voice")


def test_pipeline_isola_falha_de_modulo(monkeypatch):
    import pipeline
    def quebra(*a, **k):
        raise KeyError("ombro_e")
    monkeypatch.setattr(pipeline.analise_video, "analisar", quebra)
    resultado, alertas = pipeline.processar_paciente("P03")
    if (pipeline.config.DADOS / "video" / "P03.json").exists():
        assert any(a.titulo == "Falha na análise de video" for a in alertas)
    assert "sinais_vitais" in resultado
