# ================================
# ANÁLISE DE VÍDEO CLÍNICO (SESSÃO DE FISIOTERAPIA)
# ================================
# Entrada: JSON gerado pelo notebook do Colab (notebooks/fase4_video_colab.ipynb),
# que roda MediaPipe Pose (keypoints do corpo, papel do OpenPose) e YOLOv8
# (pessoas/objetos) sobre o vídeo. Formato:
#   {"fps": 30, "frames": [{"t": 0.0,
#       "pose": {"ombro_e": [x, y], "quadril_d": [x, y], ...},   # coords normalizadas
#       "objetos": [{"classe": "person", "conf": 0.91, "bbox": [x1, y1, x2, y2]}]}]}
#
# A partir dos keypoints calculamos ângulos articulares quadro a quadro e
# comparamos com o padrão esperado do exercício (ex.: agachamento assistido):
# - amplitude de flexão do joelho abaixo do mínimo -> exercício incompleto;
# - assimetria esquerda × direita -> compensação / déficit unilateral (pós-AVC);
# - inclinação de tronco excessiva -> compensação postural, risco de lesão;
# - queda brusca do quadril -> possível queda;
# - pessoa ausente do quadro (YOLO) -> paciente saiu do campo / sem supervisão.

import json
import math

import numpy as np

from ..alertas import Alerta

PADRAO_AGACHAMENTO = {
    "flexao_joelho_min_graus": 60,    # o joelho deve dobrar pelo menos 60°
    "assimetria_max_graus": 15,
    "tronco_max_graus": 35,
    "queda_quadril_por_s": 0.5,       # fração da altura do quadro/s (agachamento normal ~0,15)
}


def angulo(a, b, c):
    """Ângulo ABC em graus (b é o vértice)."""
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return math.degrees(math.acos(np.clip(cos, -1, 1)))


def inclinacao_tronco(ombro, quadril):
    """Ângulo do tronco em relação à vertical (0° = ereto)."""
    dx, dy = ombro[0] - quadril[0], quadril[1] - ombro[1]
    return abs(math.degrees(math.atan2(dx, dy)))


PONTOS = [f"{j}_{l}" for j in ("ombro", "quadril", "joelho", "tornozelo") for l in ("e", "d")]


def series(dados):
    fps = dados.get("fps", 30)
    linhas = []
    for f in dados["frames"]:
        p = f.get("pose") or {}
        pessoas = sum(1 for o in f.get("objetos", []) if o.get("classe") == "person")
        # MediaPipe omite pontos de baixa visibilidade: pose parcial = quadro sem pose
        if not all(k in p for k in PONTOS):
            p = {}
        if not p:
            linhas.append({"t": f["t"], "pessoa": pessoas > 0, "pose": False})
            continue
        ombro = np.mean([p["ombro_e"], p["ombro_d"]], axis=0)
        quadril = np.mean([p["quadril_e"], p["quadril_d"]], axis=0)
        linhas.append({
            "t": f["t"], "pessoa": pessoas > 0 or bool(p), "pose": True,
            "joelho_e": angulo(p["quadril_e"], p["joelho_e"], p["tornozelo_e"]),
            "joelho_d": angulo(p["quadril_d"], p["joelho_d"], p["tornozelo_d"]),
            "tronco": inclinacao_tronco(ombro, quadril),
            "quadril_y": float(quadril[1]),
        })
    return fps, linhas


def analisar(caminho_json, paciente_id, padrao=PADRAO_AGACHAMENTO):
    with open(caminho_json, encoding="utf-8") as f:
        dados = json.load(f)
    fps, ls = series(dados)
    com_pose = [l for l in ls if l["pose"]]
    alertas, achados = [], {}

    if not com_pose:
        return {"erro": "nenhuma pose detectada"}, []

    je = np.array([l["joelho_e"] for l in com_pose])
    jd = np.array([l["joelho_d"] for l in com_pose])
    tronco = np.array([l["tronco"] for l in com_pose])
    qy = np.array([l["quadril_y"] for l in com_pose])
    tempos = np.array([l["t"] for l in com_pose])

    # flexão = 180° (perna estendida) - menor ângulo atingido
    flex_e, flex_d = 180 - je.min(), 180 - jd.min()
    assimetria = np.abs(je - jd)
    achados.update({
        "quadros": len(ls), "quadros_com_pose": len(com_pose), "fps": fps,
        "flexao_joelho_e": round(float(flex_e), 1), "flexao_joelho_d": round(float(flex_d), 1),
        "assimetria_media": round(float(assimetria.mean()), 1),
        "assimetria_max": round(float(assimetria.max()), 1),
        "tronco_max": round(float(tronco.max()), 1),
    })

    if min(flex_e, flex_d) < padrao["flexao_joelho_min_graus"]:
        lado = "esquerdo" if flex_e < flex_d else "direito"
        alertas.append(Alerta(
            paciente_id, "video", "atencao", "Amplitude de movimento reduzida",
            f"Flexão máxima do joelho {lado}: {min(flex_e, flex_d):.0f}° "
            f"(esperado ≥ {padrao['flexao_joelho_min_graus']}°)",
            {"flexao_e": achados["flexao_joelho_e"], "flexao_d": achados["flexao_joelho_d"]}))

    pico_assim = assimetria > padrao["assimetria_max_graus"]
    if pico_assim.mean() > 0.2:
        alertas.append(Alerta(
            paciente_id, "video", "atencao", "Assimetria entre membros",
            f"{pico_assim.mean():.0%} dos quadros com diferença > {padrao['assimetria_max_graus']}° "
            f"entre joelhos (máx {assimetria.max():.0f}°) — possível compensação/déficit unilateral",
            {"assimetria_max": achados["assimetria_max"]}))

    if tronco.max() > padrao["tronco_max_graus"]:
        i = int(tronco.argmax())
        alertas.append(Alerta(
            paciente_id, "video", "atencao", "Compensação postural de tronco",
            f"Inclinação de {tronco.max():.0f}° em t={tempos[i]:.1f}s "
            f"(limite {padrao['tronco_max_graus']}°)", {"t": float(tempos[i])}))

    if len(qy) > 1:
        vel = np.diff(qy) / np.diff(tempos).clip(1e-3)
        if vel.max() > padrao["queda_quadril_por_s"] and qy[-1] > 0.85:
            i = int(vel.argmax())
            alertas.append(Alerta(
                paciente_id, "video", "critico", "Possível queda durante a sessão",
                f"Descida brusca do quadril em t={tempos[i]:.1f}s terminando próximo ao chão",
                {"t": float(tempos[i]), "velocidade": round(float(vel.max()), 2)}))

    ausentes = [l["t"] for l in ls if not l["pessoa"]]
    if len(ausentes) / len(ls) > 0.25:
        alertas.append(Alerta(
            paciente_id, "video", "info", "Paciente fora do campo de visão",
            f"{len(ausentes) / len(ls):.0%} do vídeo sem pessoa detectada (YOLOv8)", {}))

    return achados, alertas


def gerar_demo(caminho, cenario="normal", segundos=12, fps=10, seed=42):
    """Sequência de pose sintética (sem vídeo real) para testes e para a demo
    local quando o Colab não estiver disponível. Cenários: normal | assimetrico | queda."""
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(segundos * fps):
        t = i / fps
        fase = (1 - math.cos(2 * math.pi * t / 4)) / 2         # 1 agachamento a cada 4 s
        desc = 0.18 * fase
        flex_e = 1.0 if cenario != "assimetrico" else 0.35       # perna esquerda flexiona menos
        pose = {}
        for lado, x, fator in (("e", 0.45, flex_e), ("d", 0.55, 1.0)):
            qy = 0.50 + desc
            pose[f"ombro_{lado}"] = [x, 0.25 + desc]
            pose[f"quadril_{lado}"] = [x, qy]
            pose[f"joelho_{lado}"] = [x + 0.10 * fase * fator, 0.70 + desc * 0.3]
            pose[f"tornozelo_{lado}"] = [x, 0.92]
        if cenario == "queda" and t >= segundos - 2:
            # tomba de lado em ~0,6 s e fica deitado próximo ao chão
            s = min(1.0, (t - segundos + 2) / 0.6)
            deitado = {"ombro": (0.35, 0.90), "quadril": (0.0, 0.95),
                       "joelho": (-0.18, 0.94), "tornozelo": (-0.36, 0.96)}
            for k in pose:
                dx, y = deitado[k.split("_")[0]]
                x0, y0 = pose[k]
                pose[k] = [x0 + s * dx, y0 + s * (y - y0)]
        for k in pose:
            pose[k] = [float(v + rng.normal(0, 0.003)) for v in pose[k]]
        frames.append({"t": round(t, 2), "pose": pose,
                       "objetos": [{"classe": "person", "conf": 0.9, "bbox": [0.3, 0.1, 0.7, 1.0]}]})
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump({"fps": fps, "origem": f"sintetico:{cenario}", "frames": frames}, f)
    return caminho
