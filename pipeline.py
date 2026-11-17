# ================================
# PIPELINE MULTIMODAL COMPLETO
# ================================
# Para cada paciente internado:
#   sinais vitais ─┐
#   prescrições ───┤
#   movimentação ──┼──> alertas por modalidade ──> FUSÃO ──> notificação à equipe
#   vídeo (pose) ──┤                                   (prioridade final)
#   áudio (Azure) ─┘
#
# Saídas em saida/:
#   alertas.jsonl        -> fila de alertas lida pelo painel
#   relatorio_<data>.json -> resultado completo (evidências de cada módulo)
#   relatorio_<data>.md   -> relatório automático legível para a equipe
#
# Uso: python pipeline.py

import json
from datetime import datetime

from multimodal import alertas as al
from multimodal import config, dados_sinteticos as ds
from multimodal.anomalias import movimentacao, prescricoes, sinais_vitais
from multimodal.audio import analise_audio
from multimodal.video import analise_video


def _seguro(modalidade, pid, todos, funcao):
    """Executa uma modalidade sem deixar uma falha derrubar as outras.

    Em monitoramento clínico, falha silenciosa é o pior cenário: se um módulo
    quebra, a equipe recebe um alerta dizendo que aquela modalidade não foi
    analisada, e o restante segue normalmente.
    """
    try:
        return funcao()
    except Exception as e:  # noqa: BLE001 — isolamento proposital por modalidade
        todos.append(al.Alerta(pid, modalidade, "atencao",
                               f"Falha na análise de {modalidade}",
                               f"{type(e).__name__}: {e}", {}))
        return {"erro": f"{type(e).__name__}: {e}"}


def processar_paciente(pid):
    resultado = {"paciente_id": pid, **ds.PACIENTES[pid]}
    todos = []

    def vitais():
        _, a = sinais_vitais.detectar(ds.sinais_vitais(pid), pid)
        todos.extend(a)
        return {"alertas": len(a)}

    def presc():
        a = prescricoes.detectar(ds.prescricoes(pid), pid)
        todos.extend(a)
        return {"alertas": len(a)}

    def mov():
        _, a = movimentacao.detectar(ds.movimentacao(pid), pid)
        todos.extend(a)
        return {"alertas": len(a)}

    def video():
        arq = config.DADOS / "video" / f"{pid}.json"
        if not arq.exists():
            return {"status": "sem JSON de pose (rode gerar_dados_demo.py ou o Colab)"}
        achados, a = analise_video.analisar(arq, pid)
        todos.extend(a)
        return achados

    def audio():
        arq = config.DADOS / "audio" / f"{pid}.wav"
        if not arq.exists():
            return {"status": "sem áudio (rode gerar_dados_demo.py com a Azure configurada)"}
        r, a = analise_audio.analisar(arq, pid)
        todos.extend(a)
        return r

    for nome, chave, funcao in (("sinais_vitais", "sinais_vitais", vitais),
                                ("prescricao", "prescricoes", presc),
                                ("movimentacao", "movimentacao", mov),
                                ("video", "video", video), ("audio", "audio", audio)):
        resultado[chave] = _seguro(nome, pid, todos, funcao)

    return resultado, todos


def relatorio_md(resumo, detalhes):
    linhas = [f"# Relatório de monitoramento multimodal — {datetime.now():%d/%m/%Y %H:%M}", ""]
    for item in resumo:
        d = detalhes[item["paciente_id"]]
        linhas += [f"## {d['nome']} ({item['paciente_id']}) — prioridade **{item['prioridade'].upper()}**",
                   f"_{d['perfil']} · {item['motivo_prioridade']}_", ""]
        for a in item["alertas"]:
            linhas.append(f"- **[{a['severidade']}] {a['modalidade']}** — {a['titulo']}: {a['detalhe']}")
        transcr = (d.get("audio") or {}).get("transcricao", {}).get("texto")
        if transcr:
            linhas += ["", f"> Transcrição da consulta: “{transcr}”"]
        linhas.append("")
    sem_alerta = [pid for pid in detalhes if pid not in {r["paciente_id"] for r in resumo}]
    if sem_alerta:
        linhas.append("Sem alertas: " + ", ".join(sem_alerta))
    return "\n".join(linhas)


def main():
    config.garantir_pastas()
    todos, detalhes = [], {}
    for pid in ds.PACIENTES:
        print(f"Analisando {pid} (vídeo, áudio via Azure, sinais vitais, prescrições, movimentação)...", flush=True)
        resultado, alertas = processar_paciente(pid)
        print(f"  {pid}: {len(alertas)} alerta(s) gerado(s)", flush=True)
        detalhes[pid] = resultado
        todos += alertas

    resumo = al.fundir(todos)
    al.notificar_equipe(resumo)

    carimbo = datetime.now().strftime("%Y%m%d_%H%M%S")
    (config.SAIDA / f"relatorio_{carimbo}.json").write_text(
        json.dumps({"resumo": resumo, "detalhes": detalhes}, ensure_ascii=False,
                   indent=2, default=str), encoding="utf-8")
    md = config.SAIDA / f"relatorio_{carimbo}.md"
    md.write_text(relatorio_md(resumo, detalhes), encoding="utf-8")
    print(f"\nRelatório: {md}")
    return resumo, detalhes


if __name__ == "__main__":
    main()
