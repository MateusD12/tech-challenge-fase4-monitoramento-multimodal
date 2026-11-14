# Arquitetura

## 1. Contrato comum: `Alerta`

Todos os detectores devolvem uma lista de `Alerta` (`multimodal/alertas.py`):

| Campo | Descrição |
|---|---|
| `paciente_id` | P01, P02… |
| `modalidade` | `video`, `audio`, `sinais_vitais`, `prescricoes`, `movimentacao` |
| `severidade` | `info` < `atencao` < `critico` |
| `titulo`, `detalhe` | texto legível pela equipe |
| `evidencias` | números que justificam o alerta |

**Fusão (`fundir`):** a prioridade do paciente é a maior severidade entre os alertas. Se duas ou mais modalidades **diferentes** estiverem em `atencao` ou acima, o paciente passa a `critico` (“sinais convergentes em N modalidades”).

**Notificação (`notificar_equipe`):** grava `saida/alertas.jsonl` e imprime `[ALERTA ...]`. Em produção, este é o ponto de integração com um canal real (Teams, painel de enfermagem, pager).

## 2. Detectores

### Sinais vitais: `anomalias/sinais_vitais.py`
- z-score móvel (janela de 60 min, limiar 4) e Isolation Forest (contaminação 3%, apenas com 30 ou mais leituras).
- Limites clínicos: FC 45–120, PAS 90–160, PAD 50–100, SpO₂ ≥ 92, FR 10–24.
- Um ponto é anômalo se passar do limite clínico **ou** se o z-score e o IForest concordarem. Pontos próximos viram episódios (gap 3, duração mínima 3 min).
- Leituras ausentes são preenchidas e geram um alerta próprio.

### Prescrições: `anomalias/prescricoes.py`
- Variação de dose maior que 100% de um dia para o outro, início a partir de zero e mudança de frequência.
- Tabela de interações (ex.: varfarina + AINE), verificada desde o primeiro dia.

### Movimentação: `anomalias/movimentacao.py`
- z-score robusto (mediana/MAD) separado por período diurno e noturno, com limiar 3,5 e pelo menos 2 h consecutivas.

### Áudio: `audio/`
- `azure.py`: chamadas REST sem SDK, para Speech STT (áudio curto, pt-BR, formato detalhado), TTS (SSML) e Language (`analyze-text`: sentimento com opinion mining e frases-chave).
- `voz.py`: extrai, só com numpy, a energia, as pausas, as pausas longas (≥ 0,6 s), o F0 por autocorrelação e a taxa de palavras por segundo.
- `analise_audio.py`: termos críticos com tratamento de negação, duas ou mais alterações vocais geram alerta de fadiga, e sentimento negativo ≥ 70% gera alerta informativo.

### Vídeo: `video/analise_video.py`
- Entrada: JSON de pose por quadro (gerado no Colab com MediaPipe Pose + YOLOv8).
- Calcula a flexão do joelho, a assimetria entre as pernas, a inclinação do tronco e a velocidade de descida do quadril.
- Padrão do agachamento: flexão ≥ 60°, assimetria ≤ 15°, tronco ≤ 35°, queda de quadril > 0,5/s indica possível queda.

## 3. Por que MediaPipe e Colab
O OpenPose exige compilação e GPU. O MediaPipe entrega keypoints com qualidade suficiente para os ângulos clínicos usando só CPU. A extração roda no Colab, que já tem mediapipe e ultralytics prontos, e a análise roda localmente sobre o JSON. Assim, o pipeline principal não depende de bibliotecas pesadas.

## 4. Dados sintéticos com gabarito
`dados_sinteticos.py` gera os três pacientes e guarda em `df.attrs["gabarito"]` onde cada anomalia foi injetada. Os testes comparam a saída dos detectores com esse gabarito e exigem zero alertas para o P03.

## 5. Robustez
- `pipeline._seguro` isola a falha de cada modalidade.
- Falhas da Azure, como rede, chave inválida ou JSON inesperado, viram `AzureIndisponivel`, e a análise segue sem a parte de nuvem.
- Entradas vazias, silenciosas ou com pose parcial são tratadas sem exceção.
