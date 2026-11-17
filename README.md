# Tech Challenge – Fase 4 · Monitoramento multimodal de pacientes

Projeto da Pós Tech FIAP (IA para Devs). O sistema monitora pacientes internados a partir de cinco fontes de dados, detecta anomalias e entrega à equipe médica um **alerta priorizado por paciente**.

| Modalidade | Técnica | O que detecta |
|---|---|---|
| Vídeo (fisioterapia) | MediaPipe Pose + YOLOv8 (Colab) → ângulos articulares | amplitude reduzida, assimetria, compensação de tronco, queda, paciente fora do quadro |
| Áudio (consulta) | Azure Speech-to-Text + Azure Language + marcadores vocais | queixas críticas, sentimento negativo, fala lenta/pausada (fadiga, esforço respiratório) |
| Sinais vitais | z-score móvel + Isolation Forest + limites clínicos | taquicardia, dessaturação, crise hipertensiva |
| Prescrições | comparação dia a dia + tabela de interações | salto de dose, mudança de frequência, interação de risco |
| Movimentação | z-score robusto (mediana/MAD) por período do dia | imobilidade prolongada, agitação noturna |

> ⚠️ **Projeto acadêmico.** Todos os pacientes, sinais, áudios e vídeos são sintéticos. Não substitui avaliação clínica.

## Entregáveis

- **Relatório técnico:** [`relatorio/relatorio_tech_challenge_fase4.pdf`](relatorio/relatorio_tech_challenge_fase4.pdf)
- **Vídeo de demonstração:** https://www.youtube.com/watch?v=l9eAjZffmy0
- **Arquitetura detalhada:** [`docs/ARQUITETURA.md`](docs/ARQUITETURA.md)

## Fluxo

```
Vídeo ──► pose/objetos ──► ângulos ──────────┐
Áudio ──► Azure STT + Language + voz ────────┤
Sinais vitais ──► z-score + IForest + limites ┼──► Alertas padronizados ──► Fusão por paciente ──► Notificação
Prescrições ──► variação de dose/interações ──┤        (severidade)        (2+ modalidades = crítico)   (JSONL + relatório + painel)
Movimentação ──► MAD por período ────────────┘
```

Cada módulo roda isolado: se um falhar, os demais continuam e a equipe recebe um alerta “Falha na análise de X”, nunca uma falha silenciosa.

## Estrutura

```
multimodal/
  config.py            # leitura do .env e validação de endpoints
  alertas.py           # dataclass Alerta, fusão e notificação
  dados_sinteticos.py  # pacientes P01/P02/P03 com gabarito
  anomalias/           # sinais_vitais.py, prescricoes.py, movimentacao.py
  audio/               # azure.py (REST), voz.py (features), analise_audio.py
  video/               # analise_video.py (ângulos, padrões, demo)
app/painel.py          # painel Streamlit da equipe médica
notebooks/             # fase4_video_colab.ipynb (extração de pose/YOLO)
dados/                 # áudios (gerados por Azure TTS) e poses de demonstração
relatorio/             # gerador do PDF, gráficos e relatório
tests/                 # 27 testes (pytest)
pipeline.py            # execução ponta a ponta
gerar_dados_demo.py    # gera áudios (Azure TTS) e poses de demonstração
```

## Como executar

Requisitos: Python 3.11+ e, para a parte de áudio, uma conta Azure com os recursos **Speech** e **Language** (o plano gratuito F0 basta).

```bash
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env         # Linux/macOS: cp .env.example .env  → preencha as chaves
```

```bash
python gerar_dados_demo.py              # (opcional) regenera áudios e poses de demonstração
python pipeline.py                      # análise completa → saida/relatorio_<data>.md|json e saida/alertas.jsonl
python -m streamlit run app/painel.py   # painel da equipe médica
python -m pytest -q                     # testes
python -m relatorio.gerar_relatorio     # regenera o PDF a partir da última execução
```

Sem chaves Azure, o pipeline continua funcionando: a análise vocal roda localmente e a transcrição usa o texto de referência, registrando que a parte de nuvem ficou de fora.

### Vídeo real (opcional)

Abra `notebooks/fase4_video_colab.ipynb` no Google Colab, envie um vídeo do exercício (agachamento), escolha o paciente e execute. O notebook baixa `<PACIENTE>.json`, que deve ser colocado em `dados/video/`, e o vídeo anotado `anotado.mp4`.

## Pacientes e resultados

| Paciente | Perfil | Resultado esperado | Resultado obtido |
|---|---|---|---|
| P01 | pós-operatório cardíaco | crítico | **crítico**: 8 alertas em 5 modalidades |
| P02 | fisioterapia pós-AVC | crítico | **crítico**: 7 alertas |
| P03 | estável (controle) | nenhum alerta | **0 alertas** |

Todas as anomalias injetadas foram detectadas, e o paciente controle não gerou falso alarme. Os detalhes estão no relatório técnico.

## Segurança e privacidade

- As chaves da Azure ficam apenas no `.env` local (ignorado pelo Git), viajam só no cabeçalho HTTP e são removidas de qualquer mensagem de erro.
- Os endpoints da Azure são validados (HTTPS e domínio da Microsoft) antes de qualquer chamada.
- Texto de usuário é escapado no SSML (TTS) e no HTML do painel.
- Em produção, dados de saúde exigiriam criptografia, controle de acesso por papel (RBAC), trilha de auditoria e conformidade com a LGPD.
