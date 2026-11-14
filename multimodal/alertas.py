# ================================
# ALERTAS À EQUIPE MÉDICA
# ================================
# Toda anomalia detectada (vídeo, áudio, sinais vitais, prescrição,
# movimentação) vira um Alerta padronizado. A fusão agrupa os alertas por
# paciente e eleva a prioridade quando várias modalidades apontam risco ao
# mesmo tempo — é aqui que o monitoramento vira "multimodal".

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime

from . import config

PESO_SEVERIDADE = {"info": 1, "atencao": 2, "critico": 3}


@dataclass
class Alerta:
    paciente_id: str
    modalidade: str          # video | audio | sinais_vitais | prescricao | movimentacao
    severidade: str          # info | atencao | critico
    titulo: str
    detalhe: str
    evidencias: dict = field(default_factory=dict)
    momento: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def to_dict(self):
        return asdict(self)


def fundir(alertas):
    """Agrupa por paciente e calcula a prioridade final.

    Regra de fusão:
    - prioridade base = maior severidade individual;
    - se 2+ modalidades diferentes geraram 'atencao' ou acima, sobe para 'critico'
      (sinais convergentes de canais independentes são mais confiáveis).
    """
    por_paciente = {}
    for a in alertas:
        por_paciente.setdefault(a.paciente_id, []).append(a)

    resumo = []
    for paciente, lista in por_paciente.items():
        maior = max(lista, key=lambda a: PESO_SEVERIDADE[a.severidade]).severidade
        modalidades_relevantes = {
            a.modalidade for a in lista if PESO_SEVERIDADE[a.severidade] >= 2
        }
        prioridade = maior
        motivo = "maior severidade individual"
        if len(modalidades_relevantes) >= 2:
            prioridade = "critico"
            motivo = f"sinais convergentes em {len(modalidades_relevantes)} modalidades"

        resumo.append({
            "paciente_id": paciente,
            "prioridade": prioridade,
            "motivo_prioridade": motivo,
            "modalidades": sorted({a.modalidade for a in lista}),
            "total_alertas": len(lista),
            "alertas": [a.to_dict() for a in sorted(
                lista, key=lambda a: -PESO_SEVERIDADE[a.severidade])],
        })

    return sorted(resumo, key=lambda r: -PESO_SEVERIDADE[r["prioridade"]])


def notificar_equipe(resumo, arquivo=None):
    """Simula o envio à equipe: grava em JSONL (lido pelo painel) e imprime.

    Em produção, este ponto chamaria um canal real (Teams, pager, painel da
    enfermagem). Mantido local de propósito: dados de saúde não saem da máquina.
    """
    config.garantir_pastas()
    arquivo = arquivo or config.ALERTAS_ARQUIVO
    # "w": a fila reflete a execução mais recente (reprocessar não duplica alertas);
    # o histórico de cada execução fica em saida/relatorio_<data>.json
    with open(arquivo, "w", encoding="utf-8") as f:
        for item in resumo:
            f.write(json.dumps({**item, "notificado_em": datetime.now().isoformat(
                timespec="seconds")}, ensure_ascii=False) + "\n")

    for item in resumo:
        if item["prioridade"] in ("critico", "atencao"):
            print(f"[ALERTA {item['prioridade'].upper()}] paciente {item['paciente_id']}: "
                  f"{item['total_alertas']} alerta(s) em {', '.join(item['modalidades'])} "
                  f"({item['motivo_prioridade']})")
    return arquivo
