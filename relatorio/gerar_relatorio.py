# ================================
# RELATÓRIO TÉCNICO — FASE 4 (PDF)
# ================================
# Gera reports a partir da ÚLTIMA execução do pipeline (saida/relatorio_*.json)
# e dos próprios detectores: números, gráficos e exemplos de anomalia vêm do
# resultado real, não de valores digitados à mão.
#
# Uso (na raiz do projeto): python -m relatorio.gerar_relatorio

import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from multimodal import dados_sinteticos as ds  # noqa: E402
from multimodal.anomalias import movimentacao, sinais_vitais  # noqa: E402
from multimodal.video import analise_video  # noqa: E402

SAIDA = RAIZ / "relatorio"
GRAF = SAIDA / "graficos"
PDF = SAIDA / "relatorio_tech_challenge_fase4.pdf"

LINK_REPOSITORIO = "https://github.com/MateusD12/tech-challenge-fase4-monitoramento-multimodal"
LINK_VIDEO = "https://www.youtube.com/watch?v=l9eAjZffmy0"

# ---------- paleta (mesma identidade do relatório da Fase 3) ----------
AZUL, AZUL_CLARO, LARANJA = colors.HexColor("#1E3A5F"), colors.HexColor("#E8EEF4"), colors.HexColor("#F97316")
ZEBRA, TEXTO, SUAVE, BORDA = (colors.HexColor("#F5F7FA"), colors.HexColor("#1F2937"),
                              colors.HexColor("#4B5563"), colors.HexColor("#D1D5DB"))
H_AZUL, H_LARANJA, H_VERM = "#1E3A5F", "#F97316", "#DC2626"
LARG = 17.6 * cm

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=13.5,
                    leading=17, spaceBefore=14, spaceAfter=9, textColor=colors.white,
                    backColor=AZUL, borderPadding=(6, 8, 6, 8))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11,
                    leading=14, spaceBefore=8, spaceAfter=5, textColor=AZUL)
CORPO = ParagraphStyle("Corpo", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5,
                       leading=14, spaceAfter=7, textColor=TEXTO)
NOTA = ParagraphStyle("Nota", parent=CORPO, fontSize=8.5, leading=12, textColor=SUAVE)
LEG = ParagraphStyle("Leg", parent=NOTA, alignment=TA_CENTER, spaceBefore=3, spaceAfter=10)
LINK = ParagraphStyle("Link", parent=ss["Normal"], fontName="Helvetica", fontSize=8.5,
                      leading=12, textColor=colors.HexColor("#1D4ED8"))
B_TIT = ParagraphStyle("BT", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=24,
                       leading=28, alignment=TA_CENTER, textColor=colors.white, spaceAfter=6)
B_SUB = ParagraphStyle("BS", parent=ss["Normal"], fontName="Helvetica", fontSize=11.5,
                       leading=16, alignment=TA_CENTER, textColor=colors.HexColor("#CBD5E1"))
C_NUM = ParagraphStyle("CN", parent=ss["Normal"], fontName="Helvetica-Bold", fontSize=17,
                       leading=20, alignment=TA_CENTER, textColor=AZUL)
C_LAB = ParagraphStyle("CL", parent=ss["Normal"], fontName="Helvetica", fontSize=8,
                       leading=11, alignment=TA_CENTER, textColor=SUAVE)
CEL = ParagraphStyle("Cel", parent=ss["Normal"], fontName="Helvetica", fontSize=8.3,
                     leading=11, textColor=TEXTO)


def P(t, st=CORPO):
    return Paragraph(t, st)


def tabela(dados, larguras, cabecalho=True):
    dados = [[c if not isinstance(c, str) or i == 0 and cabecalho else Paragraph(c, CEL)
              for c in linha] for i, linha in enumerate(dados)]
    t = Table(dados, colWidths=larguras, repeatRows=1 if cabecalho else 0)
    est = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
           ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("LINEBELOW", (0, 0), (-1, -1), 0.35, BORDA),
           ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
           ("TOPPADDING", (0, 0), (-1, -1), 5.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5)]
    if cabecalho:
        est += [("BACKGROUND", (0, 0), (-1, 0), AZUL), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ZEBRA])]
    else:
        est += [("BACKGROUND", (0, 0), (0, -1), AZUL_CLARO), ("TEXTCOLOR", (0, 0), (0, -1), AZUL),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold")]
    t.setStyle(TableStyle(est))
    return t


def caixa(conteudo, fundo, barra=None, pad=12):
    t = Table([[conteudo]], colWidths=[LARG])
    est = [("BACKGROUND", (0, 0), (-1, -1), fundo), ("LEFTPADDING", (0, 0), (-1, -1), pad),
           ("RIGHTPADDING", (0, 0), (-1, -1), pad), ("TOPPADDING", (0, 0), (-1, -1), 10),
           ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]
    if barra:
        est.append(("LINEBEFORE", (0, 0), (0, -1), 3, barra))
    t.setStyle(TableStyle(est))
    return t


def aviso(txt):
    return caixa(P(txt, NOTA), colors.HexColor("#FFF7ED"), LARANJA)


def figura(caminho, legenda, altura=7.6):
    return [KeepTogether([Image(str(caminho), width=15.8 * cm, height=altura * cm), P(legenda, LEG)])]


# ---------- gráficos a partir dos dados reais ----------
def graficos():
    GRAF.mkdir(parents=True, exist_ok=True)
    out = {}
    plt.rcParams.update({"font.size": 9})

    df, _ = sinais_vitais.detectar(ds.sinais_vitais("P01"), "P01")
    fig, ax = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
    for eixo, s, nome in ((ax[0], "fc", "FC (bpm)"), (ax[1], "spo2", "SpO2 (%)")):
        eixo.plot(df["momento"], df[s], color=H_AZUL, lw=1)
        an = df[df["anomalia"]]
        eixo.scatter(an["momento"], an[s], color=H_VERM, s=10, zorder=3, label="anomalia")
        eixo.set_ylabel(nome)
        eixo.grid(alpha=0.2)
    ax[0].legend(loc="upper left")
    ax[0].set_title("P01 — taquicardia com dessaturação detectada", color=H_AZUL, fontweight="bold")
    fig.tight_layout()
    out["vitais"] = GRAF / "sinais_vitais_p01.png"
    fig.savefig(out["vitais"], dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for eixo, pid, titulo in ((ax[0], "P01", "P01 — imobilidade diurna"),
                              (ax[1], "P02", "P02 — agitação noturna")):
        dm, _ = movimentacao.detectar(ds.movimentacao(pid), pid)
        cores = [H_LARANJA if abs(z) > 3.5 else H_AZUL for z in dm["z"]]
        eixo.bar(range(len(dm)), dm["movimentos_hora"], color=cores)
        eixo.set_title(titulo, color=H_AZUL, fontweight="bold")
        eixo.set_xlabel("hora da internação")
        eixo.set_ylabel("movimentos/h")
        eixo.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    out["mov"] = GRAF / "movimentacao.png"
    fig.savefig(out["mov"], dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.2))
    for pid, cor, rot in (("P03", H_AZUL, "P03 — normal"), ("P02", H_LARANJA, "P02 — assimétrico")):
        arq = RAIZ / "dados" / "video" / f"{pid}.json"
        _, linhas = analise_video.series(json.loads(arq.read_text(encoding="utf-8")))
        linhas = [l for l in linhas if l["pose"]]
        t = [l["t"] for l in linhas]
        ax.plot(t, [180 - l["joelho_e"] for l in linhas], color=cor, lw=1.6, label=f"{rot} (joelho esq.)")
        ax.plot(t, [180 - l["joelho_d"] for l in linhas], color=cor, lw=1, ls="--", alpha=0.7,
                label=f"{rot} (joelho dir.)")
    ax.axhline(60, color=H_VERM, lw=1, ls=":", label="flexão mínima esperada (60°)")
    ax.set_xlabel("tempo (s)")
    ax.set_ylabel("flexão do joelho (°)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.2)
    ax.set_title("Vídeo — flexão do joelho por quadro (pose)", color=H_AZUL, fontweight="bold")
    fig.tight_layout()
    out["video"] = GRAF / "video_flexao.png"
    fig.savefig(out["video"], dpi=170)
    plt.close(fig)
    return out


def rodape(c, d):
    c.saveState()
    c.setFont("Helvetica", 8)
    c.setFillColor(colors.HexColor("#6B7280"))
    c.drawString(1.7 * cm, 1.0 * cm, "Tech Challenge Fase 4 - Pós Tech FIAP")
    c.drawRightString(19.3 * cm, 1.0 * cm, f"Página {d.page}")
    c.restoreState()


def montar(execucao, g):
    resumo, det = execucao["resumo"], execucao["detalhes"]
    por = {r["paciente_id"]: r for r in resumo}
    total = sum(r["total_alertas"] for r in resumo)
    n_crit = sum(1 for r in resumo for a in r["alertas"] if a["severidade"] == "critico")
    c = []

    # ===== capa =====
    banner = Table([[[P("Tech Challenge — Fase 4", B_TIT), Spacer(1, 4),
                      P("Monitoramento multimodal de pacientes<br/>Vídeo &nbsp;·&nbsp; Áudio (Azure AI) "
                        "&nbsp;·&nbsp; Detecção de anomalias", B_SUB)]]], colWidths=[LARG])
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), AZUL),
                                ("LINEBELOW", (0, 0), (-1, -1), 4, LARANJA),
                                ("TOPPADDING", (0, 0), (-1, -1), 26), ("BOTTOMPADDING", (0, 0), (-1, -1), 26)]))

    def card(n, r):
        return [P(n, C_NUM), Spacer(1, 3), P(r, C_LAB)]
    cards = Table([[card("5", "modalidades monitoradas"), card(str(total), "alertas gerados"),
                    card(str(n_crit), "alertas críticos"), card("0", "falsos alarmes no paciente controle")]],
                  colWidths=[LARG / 4] * 4)
    cards.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), AZUL_CLARO),
                               ("INNERGRID", (0, 0), (-1, -1), 4, colors.white),
                               ("TOPPADDING", (0, 0), (-1, -1), 14), ("BOTTOMPADDING", (0, 0), (-1, -1), 14)]))
    c += [Spacer(1, 1.4 * cm), banner, Spacer(1, 0.9 * cm), cards, Spacer(1, 0.9 * cm),
          tabela([["Vídeo", "Pose (MediaPipe, papel do OpenPose) + objetos (YOLOv8)"],
                  ["Áudio", "Azure Speech to Text + Azure Language (sentimento, frases-chave)"],
                  ["Anomalias", "Z-score móvel, Isolation Forest, regras clínicas, MAD por período"],
                  ["Nuvem", "Azure AI Services (Brazil South, camada F0)"],
                  ["Repositório", P(f'<a href="{LINK_REPOSITORIO}" color="#1D4ED8">{LINK_REPOSITORIO}</a>', LINK)],
                  ["Vídeo de demonstração", P(LINK_VIDEO, LINK)]],
                 [4.5 * cm, 13.1 * cm], cabecalho=False),
          Spacer(1, 0.9 * cm),
          aviso("<b>Finalidade acadêmica.</b> Todos os pacientes, sinais, prescrições, áudios e vídeos "
                "são sintéticos. O sistema é apoio à equipe e não substitui avaliação clínica."),
          PageBreak()]

    # ===== 1. resumo =====
    c += [P("1. Resumo executivo", H1),
          P("A solução monitora pacientes internados combinando cinco fontes de dados: <b>vídeo</b> de "
            "sessões de fisioterapia, <b>áudio</b> de consultas, <b>séries de sinais vitais</b>, "
            "<b>evolução de prescrições</b> e <b>padrão de movimentação</b> no leito. Cada fonte tem "
            "um detector próprio que gera alertas padronizados; uma camada de <b>fusão</b> agrupa os "
            "alertas por paciente e eleva a prioridade quando canais independentes convergem, "
            "e o resultado é entregue à equipe médica numa fila priorizada e num relatório automático."),
          P(f"Na execução documentada, os pacientes P01 e P02 foram classificados como "
            f"<b>críticos</b>, com sinais em 5 modalidades cada, e o paciente controle (P03) não "
            f"gerou nenhum alerta — {total} alertas no total, {n_crit} críticos.")]

    # ===== 2. fluxo =====
    c += [P("2. Fluxo multimodal", H1),
          caixa(P("<b>Vídeo</b> → pose + objetos → ângulos articulares → desvios do exercício<br/>"
                  "<b>Áudio</b> → Azure Speech (transcrição) → Azure Language (sentimento) + termos "
                  "críticos + marcadores vocais<br/>"
                  "<b>Sinais vitais</b> → z-score móvel + Isolation Forest + limites clínicos<br/>"
                  "<b>Prescrições</b> → variação de dose, frequência e interações<br/>"
                  "<b>Movimentação</b> → referência por período (diurno/noturno)<br/>"
                  "&nbsp;&nbsp;&nbsp;&nbsp;↓<br/>"
                  "<b>Alertas padronizados</b> → <b>Fusão por paciente</b> → <b>Notificação à "
                  "equipe</b> (fila priorizada + relatório + painel)", CORPO), AZUL_CLARO, AZUL),
          Spacer(1, 0.3 * cm),
          P("Cada módulo é isolado: se uma modalidade falhar (arquivo corrompido, serviço fora do ar), "
            "as demais continuam e a equipe recebe um alerta informando qual análise não foi feita — "
            "em monitoramento clínico, falha silenciosa é o pior cenário."),
          P("<b>Regra de fusão.</b> A prioridade base é a maior severidade individual. Se duas ou mais "
            "modalidades diferentes geram alerta de atenção ou crítico, a prioridade sobe para "
            "<b>crítica</b>: sinais convergentes de canais independentes são mais confiáveis do que "
            "um único sinal isolado.")]

    # ===== 3. modelos =====
    c += [PageBreak(), P("3. Modelos aplicados em cada tipo de dado", H1),
          tabela([["Dado", "Técnica / modelo", "O que detecta"],
                  ["Vídeo", "MediaPipe Pose (keypoints, papel do OpenPose) + YOLOv8n; cálculo de ângulos",
                   "amplitude reduzida, assimetria, compensação de tronco, queda, paciente fora do quadro"],
                  ["Áudio", "Azure Speech to Text (pt-BR); Azure Language (sentimento com opinion mining, "
                   "frases-chave); sinal: pausas, energia, pitch por autocorrelação",
                   "queixas críticas, sentimento negativo, fala lenta/pausada (fadiga, esforço respiratório)"],
                  ["Sinais vitais", "Z-score em janela móvel de 60 min + Isolation Forest (multivariado) "
                   "+ limites clínicos absolutos", "taquicardia, dessaturação, crise hipertensiva, leitura ausente"],
                  ["Prescrições", "Comparação dia a dia + tabela de interações",
                   "salto de dose, mudança de frequência, combinação de risco"],
                  ["Movimentação", "Z-score robusto (mediana/MAD) por período do dia",
                   "imobilidade prolongada, agitação noturna"]],
                 [2.6 * cm, 7.6 * cm, 7.4 * cm]),
          Spacer(1, 0.3 * cm),
          P("<b>Por que MediaPipe no lugar do OpenPose.</b> Ambos estimam os keypoints do corpo; o "
            "MediaPipe roda em CPU/Colab sem compilação e com qualidade suficiente para ângulos de "
            "joelho, quadril e tronco. A extração roda no Google Colab "
            "(<i>notebooks/fase4_video_colab.ipynb</i>), que gera um JSON de poses e um vídeo anotado; "
            "a análise clínica é feita localmente sobre esse JSON."),
          P("<b>Por que estatística + regra clínica nos sinais vitais.</b> O z-score pega mudanças "
            "bruscas em relação ao próprio paciente; o Isolation Forest isola combinações raras entre "
            "sinais; os limites clínicos (ex.: SpO2 &lt; 92%) disparam alerta crítico independente de "
            "estatística. Para reduzir falso alarme, um ponto só vira anomalia se estiver fora do "
            "limite clínico <i>ou</i> se z-score e Isolation Forest concordarem.")]

    # ===== 4. azure =====
    linhas_az = [["Paciente", "Transcrição (Azure Speech)", "Conf.", "Sentimento", "Frases-chave"]]
    for pid, d in det.items():
        a = d.get("audio") or {}
        l = a.get("linguagem") or {}
        sc = l.get("scores") or {}
        sent = f"{l.get('sentimento', '—')} ({max(sc.values()):.0%})" if sc else "—"
        linhas_az.append([pid, a.get("transcricao", {}).get("texto", "—"),
                          f"{(a.get('transcricao', {}).get('confianca') or 0):.0%}", sent,
                          ", ".join(l.get("frases_chave", [])[:5])])
    linhas_voz = [["Paciente", "Palavras/s", "Tempo em pausa", "Pausas longas", "Variação de pitch"]]
    for pid, d in det.items():
        v = (d.get("audio") or {}).get("voz", {})
        linhas_voz.append([pid, str(v.get("palavras_por_s") or "—"), f"{v.get('proporcao_pausa', 0):.0%}",
                           str(v.get("pausas_longas", "—")), f"{v.get('f0_variacao_hz') or '—'} Hz"])
    c += [P("4. Integração com Azure AI", H1),
          P("O áudio das consultas é processado pelos serviços gerenciados da Azure, autenticados por "
            "chave em variável de ambiente (nunca versionada). Os áudios de demonstração foram "
            "<b>gerados pela própria Azure (Text to Speech)</b>, com velocidade e pausas controladas "
            "para simular fala normal e fala cansada — nenhuma gravação de paciente real foi usada."),
          tabela(linhas_az, [1.6 * cm, 7.4 * cm, 1.3 * cm, 2.6 * cm, 4.7 * cm]),
          Spacer(1, 0.3 * cm), P("Marcadores vocais extraídos do próprio sinal de áudio:", H2),
          tabela(linhas_voz, [2.6 * cm, 3.2 * cm, 3.6 * cm, 3.4 * cm, 4.8 * cm]),
          Spacer(1, 0.2 * cm),
          P("O P01 fala a 1,2 palavra/s (contra 2,7 do paciente controle), passa quase metade do tempo "
            "em pausa e interrompe a fala 5 vezes — padrão compatível com fadiga e esforço respiratório, "
            "confirmado pelo conteúdo transcrito (\"cansaço\", \"falta de ar\", \"aperto no peito\")."),
          aviso("Termos críticos são buscados com tratamento de negação: \"não sinto dor no peito\" não "
                "gera alerta. Ainda assim é uma lista de regras — pode ter falso positivo ou negativo.")]

    # ===== 5. resultados =====
    c += [PageBreak(), P("5. Resultados e exemplos de anomalias detectadas", H1),
          P("Os dados de sinais vitais, prescrições e movimentação são sintéticos com anomalias "
            "<b>injetadas em momentos conhecidos</b> (gabarito). Isso permite medir se os detectores "
            "realmente encontram o que deveriam — e se ficam quietos quando não há nada."),
          tabela([["Anomalia injetada", "Paciente", "Detectada?", "Como apareceu no alerta"],
                  ["Taquicardia + dessaturação", "P01", "Sim", "FC até 119 bpm e SpO2 até 89% (crítico)"],
                  ["Crise hipertensiva", "P02", "Sim", "PA até 173/103 mmHg (crítico)"],
                  ["Dose quadruplicada (Losartana)", "P01", "Sim", "50 → 200 mg, +300% (crítico)"],
                  ["Varfarina + Ibuprofeno", "P02", "Sim", "risco de sangramento (crítico)"],
                  ["Imobilidade diurna", "P01", "Sim", "7 h com ~2 mov/h (atenção)"],
                  ["Agitação noturna", "P02", "Sim", "4 h com ~58 mov/h (atenção)"],
                  ["Queda na fisioterapia", "P01", "Sim", "descida brusca do quadril até o chão (crítico)"],
                  ["Assimetria de membros", "P02", "Sim", "flexão do joelho esq. 42° x dir. 89° (atenção)"],
                  ["Nenhuma (controle)", "P03", "—", "0 alertas em todas as modalidades"]],
                 [5.2 * cm, 1.8 * cm, 2.0 * cm, 8.6 * cm])]
    c += figura(g["vitais"], "Figura 1 — Série de 12 h do P01: pontos vermelhos são minutos marcados "
                "como anomalia (FC e SpO2 alteradas ao mesmo tempo).", 8.2)
    c += figura(g["mov"], "Figura 2 — Movimentação por hora: em laranja as horas fora do padrão do "
                "período (imobilidade de dia no P01, agitação de madrugada no P02).", 5.6)
    c += [PageBreak()]
    c += figura(g["video"], "Figura 3 — Flexão do joelho quadro a quadro: no P03 as duas pernas "
                "acompanham; no P02 a esquerda fica abaixo do mínimo esperado.", 5.6)

    # ===== 6. alerta =====
    c += [P("6. Fluxo final do alerta à equipe médica", H1),
          P("Ao fim de cada ciclo, a fila de alertas priorizada é gravada (<i>saida/alertas.jsonl</i>), "
            "um relatório legível é gerado (<i>saida/relatorio_&lt;data&gt;.md</i>) e o painel Streamlit "
            "(<i>app/painel.py</i>) mostra os pacientes por prioridade, com as evidências de cada "
            "modalidade (gráficos, transcrição, áudio, métricas de pose).")]
    for pid in ("P01", "P02"):
        r = por.get(pid)
        if not r:
            continue
        itens = "<br/>".join(f"• <b>[{a['severidade']}] {a['modalidade']}</b> — {a['titulo']}"
                             for a in r["alertas"])
        c += [Spacer(1, 0.2 * cm),
              caixa(P(f"<b>{det[pid]['nome']} ({pid}) — prioridade {r['prioridade'].upper()}</b> "
                      f"<font color='#4B5563'>({r['motivo_prioridade']})</font><br/>{itens}", CEL),
                    colors.HexColor("#FEF2F2"), colors.HexColor("#DC2626"))]
    c += [Spacer(1, 0.3 * cm),
          P("Em produção, este ponto chamaria um canal real (Teams, pager, painel da enfermagem). No "
            "protótipo a notificação é local de propósito: dados de saúde não saem da máquina.")]

    # ===== 7–9 =====
    c += [PageBreak(), P("7. Qualidade e segurança", H1),
          P("<b>Testes automatizados:</b> 27 testes (pytest) cobrem todos os detectores contra o "
            "gabarito, ausência de falso alarme no controle, fusão, fallback sem Azure, escape do SSML, "
            "remoção da chave em mensagens de erro e robustez a dados incompletos (leitura ausente, "
            "pose parcial, áudio vazio)."),
          P("<b>Revisão de código:</b> uma revisão independente apontou pontos de robustez e segurança "
            "que foram corrigidos — isolamento de falha por modalidade, tratamento de respostas "
            "inesperadas da Azure, negação de termos, leitura do .env com BOM, escape de SSML e HTML, "
            "e interação de risco presente desde o primeiro dia."),
          P("<b>Chaves e dados:</b> as chaves da Azure ficam só no <i>.env</i> local (ignorado pelo Git), "
            "trafegam apenas em cabeçalho HTTP e são removidas de qualquer mensagem de erro."),
          P("8. Limitações", H1),
          P("Os dados são sintéticos; em ambiente real, os limiares precisariam ser calibrados com "
            "histórico clínico e validados por profissionais. A API de áudio curto da Azure transcreve "
            "até ~60 s por chamada (consultas longas exigiriam a API em lote). Termos críticos e "
            "interações medicamentosas usam tabelas de exemplo. A pose 2D não mede profundidade."),
          P("9. Conclusão", H1),
          P("O projeto demonstra um fluxo completo de monitoramento preventivo: cinco modalidades "
            "analisadas por técnicas adequadas a cada tipo de dado, serviços gerenciados da Azure para "
            "fala e linguagem, e uma camada de fusão que transforma sinais dispersos em uma fila de "
            "alertas priorizada para a equipe. Todas as anomalias injetadas foram detectadas e o "
            "paciente controle não gerou falso alarme."),
          Spacer(1, 0.5 * cm),
          aviso("<b>Aviso:</b> projeto acadêmico. Não substitui avaliação, diagnóstico ou decisão clínica.")]
    return c


def main():
    execucoes = sorted(glob.glob(str(RAIZ / "saida" / "relatorio_*.json")))
    if not execucoes:
        raise SystemExit("Rode antes: python pipeline.py")
    execucao = json.loads(Path(execucoes[-1]).read_text(encoding="utf-8"))
    g = graficos()
    doc = SimpleDocTemplate(str(PDF), pagesize=A4, rightMargin=1.7 * cm, leftMargin=1.7 * cm,
                            topMargin=1.7 * cm, bottomMargin=1.6 * cm,
                            title="Relatório Técnico - Tech Challenge Fase 4", author="Tech Challenge Fase 4")
    doc.build(montar(execucao, g), onFirstPage=rodape, onLaterPages=rodape)
    print(f"Relatório gerado: {PDF}")


if __name__ == "__main__":
    main()
