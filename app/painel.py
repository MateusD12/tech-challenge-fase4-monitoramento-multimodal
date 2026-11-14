# ================================
# PAINEL DA EQUIPE MÉDICA (STREAMLIT)
# ================================
# Mostra a fila de alertas priorizada e as evidências de cada modalidade.
# Uso (na raiz do projeto): python -m streamlit run app/painel.py

import html
import json
import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipeline  # noqa: E402
from multimodal import dados_sinteticos as ds  # noqa: E402
from multimodal.anomalias import movimentacao, sinais_vitais  # noqa: E402

st.set_page_config(page_title="Monitoramento Multimodal", page_icon="🩺", layout="wide")

COR = {"critico": "#DC2626", "atencao": "#F59E0B", "info": "#2563EB"}
ICONE = {"critico": "🔴", "atencao": "🟠", "info": "🔵"}

st.title("🩺 Monitoramento multimodal de pacientes")
st.caption("Tech Challenge Fase 4 — vídeo · áudio (Azure AI) · sinais vitais · "
           "prescrições · movimentação. Dados fictícios, uso acadêmico.")


@st.cache_data(show_spinner="Processando todas as modalidades...")
def rodar():
    resumo, detalhes = pipeline.main()
    return resumo, json.loads(json.dumps(detalhes, default=str))


if st.button("🔄 Reprocessar agora"):
    rodar.clear()
resumo, detalhes = rodar()

# ---------- fila de alertas ----------
st.subheader("Fila de alertas para a equipe")
cols = st.columns(len(ds.PACIENTES))
por_pid = {r["paciente_id"]: r for r in resumo}
for col, pid in zip(cols, ds.PACIENTES):
    r = por_pid.get(pid)
    with col:
        if r:
            st.markdown(f"### {ICONE[r['prioridade']]} {pid}")
            st.markdown(f"**{r['prioridade'].upper()}** · {r['total_alertas']} alerta(s)")
            st.caption(f"{ds.PACIENTES[pid]['perfil']} — {r['motivo_prioridade']}")
        else:
            st.markdown(f"### 🟢 {pid}")
            st.markdown("**Estável** · sem alertas")
            st.caption(ds.PACIENTES[pid]["perfil"])

st.divider()
pid = st.selectbox("Detalhar paciente", list(ds.PACIENTES),
                   format_func=lambda p: f"{p} — {ds.PACIENTES[p]['nome']}")
r = por_pid.get(pid)
d = detalhes[pid]

if r:
    for a in r["alertas"]:
        st.markdown(f"{ICONE[a['severidade']]} **{a['modalidade']}** — {html.escape(a['titulo'])}  \n"
                    f"<span style='color:#6B7280'>{html.escape(a['detalhe'])}</span>",
                    unsafe_allow_html=True)

aba_v, aba_a, aba_vid, aba_m = st.tabs(["Sinais vitais", "Áudio da consulta", "Vídeo", "Movimentação"])

with aba_v:
    df, _ = sinais_vitais.detectar(ds.sinais_vitais(pid), pid)
    sinal = st.radio("Sinal", sinais_vitais.SINAIS, horizontal=True,
                     format_func=lambda s: sinais_vitais.NOMES[s])
    fig = go.Figure()
    fig.add_scatter(x=df["momento"], y=df[sinal], mode="lines", name=sinal,
                    line=dict(color="#1E3A5F"))
    an = df[df["anomalia"]]
    fig.add_scatter(x=an["momento"], y=an[sinal], mode="markers", name="anomalia",
                    marker=dict(color=COR["critico"], size=6))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

with aba_a:
    au = d.get("audio") or {}
    if "transcricao" in au:
        wav = Path(au["arquivo"])
        if wav.exists():
            st.audio(str(wav))
        st.markdown("**Transcrição (Azure Speech):**")
        st.text(au["transcricao"].get("texto") or "—")
        ling = au.get("linguagem")
        if ling:
            st.markdown("**Sentimento (Azure Language):**")
            st.text(f"{ling['sentimento']} · frases-chave: {', '.join(ling['frases_chave'])}")
        st.json(au["voz"])
        if not au.get("azure"):
            st.warning("Azure indisponível nesta execução — análise vocal local apenas.")
    else:
        st.info(au.get("status", "sem áudio"))

with aba_vid:
    st.json(d.get("video", {}))

with aba_m:
    dm, _ = movimentacao.detectar(ds.movimentacao(pid), pid)
    fig = go.Figure(go.Bar(x=dm["momento"], y=dm["movimentos_hora"],
                           marker_color=[COR["atencao"] if abs(z) > 3.5 else "#1E3A5F"
                                         for z in dm["z"]]))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)
