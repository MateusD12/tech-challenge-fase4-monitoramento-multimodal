# ================================
# GERA OS DADOS DE DEMONSTRAÇÃO
# ================================
# - Áudios de consulta: sintetizados pela própria Azure (Text to Speech), com
#   velocidade e pausas controladas para simular fala normal x fala cansada.
#   Nenhuma gravação de paciente real é usada.
# - Poses de vídeo: sequências sintéticas, usadas só quando ainda não existe o
#   JSON real gerado pelo notebook do Colab em dados/video/<paciente>.json.
#
# Uso: python gerar_dados_demo.py

from multimodal import config
from multimodal.audio import azure
from multimodal.video import analise_video

CONSULTAS = {
    "P01": {
        "texto": ("Doutor, desde ontem eu sinto muito cansaço. Quando eu ando um pouco, "
                  "fico com falta de ar, e à noite sinto um aperto no peito. "
                  "Eu não estou conseguindo dormir direito."),
        "velocidade": "-35%", "pausas_ms": 700, "voz": "pt-BR-AntonioNeural",
    },
    "P02": {
        "texto": ("Hoje a fisioterapia foi difícil. Senti uma dormência no braço esquerdo "
                  "e às vezes fico com tontura quando levanto da cama."),
        "velocidade": "-15%", "pausas_ms": 300, "voz": "pt-BR-FranciscaNeural",
    },
    "P03": {
        "texto": ("Estou me sentindo bem, doutor. Dormi a noite toda, consegui caminhar "
                  "pelo corredor e me alimentei normalmente."),
        "velocidade": "0%", "pausas_ms": 0, "voz": "pt-BR-FranciscaNeural",
    },
}

CENARIO_VIDEO = {"P01": "queda", "P02": "assimetrico", "P03": "normal"}


def main():
    config.garantir_pastas()
    (config.DADOS / "audio").mkdir(exist_ok=True)
    (config.DADOS / "video").mkdir(exist_ok=True)

    for pid, c in CONSULTAS.items():
        destino = config.DADOS / "audio" / f"{pid}.wav"
        try:
            azure.sintetizar(c["texto"], destino, voz=c["voz"],
                             velocidade=c["velocidade"], pausas_ms=c["pausas_ms"])
            print(f"áudio {pid}: {destino.name} gerado pela Azure")
        except azure.AzureIndisponivel as e:
            print(f"áudio {pid}: não gerado ({e})")

    for pid, cenario in CENARIO_VIDEO.items():
        destino = config.DADOS / "video" / f"{pid}.json"
        if destino.exists() and "sintetico" not in destino.read_text(encoding="utf-8")[:200]:
            print(f"vídeo {pid}: mantendo o JSON real do Colab")
            continue
        analise_video.gerar_demo(destino, cenario)
        print(f"vídeo {pid}: pose sintética ({cenario})")


if __name__ == "__main__":
    main()
