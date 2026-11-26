# Roteiro — comparação de poda orientada a energia (EBP × HALP × proxy analítico)

Objetivo: comparar três estratégias de poda estrutural no YOLOv10m, julgadas
por **energia medida no Raspberry** e mAP, em vários níveis de poda:

1. **HALP** (baseline da literatura) — poda hardware-aware por knapsack com
   tabela de LATÊNCIA medida no dispositivo [1].
2. **Proxy analítico** (classe Yang'17/ECSSG [2,3]) — mesmo alocador, custos
   ESTIMADOS por FLOPs, sem nenhuma medição na decisão.
3. **EBP (proposta)** — budget em ENERGIA medida ("quero −X% de J/img"), com
   custo fixo E0 e verificação de viabilidade.

Tudo roda com `budgeted_pruning.py`; o que muda entre métodos são os flags.
Executar sempre **da raiz do repositório**.

## Pré-requisitos (uma vez)

- Baseline YOLOv10m treinado na base Oxford (receita corrigida: fine-tuning
  de recuperação com 300 épocas nos podados — ver README).
- `pip install -r requirements.txt` na GPU; no Pi, o ambiente usual de
  medição + `torch`/`ultralytics`.
- Valor da potência média do Pi usado no projeto (ex.: 3,5 W) e o J/imagem
  total do baseline YOLOv10m na tabela (ex.: Oxford: 19,69 J).

## ETAPA 1 — Profiling por camada (NO RASPBERRY, ~10 min, uma vez)

Necessário para o HALP (tabela de latência) e para o EBP (tabela de energia).
Instruções detalhadas em `MEDICAO_RASPBERRY.md`. Resumo:

```bash
cd yolov10-structured-pruning && mkdir -p profiles
python3 profile_layers.py \
    --model /caminho/yolov10m_oxford_best.pt \
    --imgsz 640 --runs 30 --warmup 5 --power 3.5 \
    --out profiles/profile_yolov10m_oxford.json
```

Conferir no final: cobertura das convs (>60% do forward) e ausência de
throttling (`vcgencmd get_throttled` → 0x0). Enviar o JSON para a GPU.

## ETAPA 2 — Poda + fine-tuning (NA GPU, por nível de poda)

Níveis: EBP e proxy em X ∈ {20, 35, 50, 65}% ; HALP com budget de latência
F ∈ {0.80, 0.65, 0.50, 0.35}. (Se algum alvo do EBP for rejeitado como
inviável, o script explica — registre a mensagem, é resultado.)

```bash
BEST=/caminho/yolov10m_oxford_best.pt
DATA=$(pwd)/datasets/oxford/data.yaml
PROF=profiles/profile_yolov10m_oxford.json
FT="--data $DATA --ft-epochs 300 --label yolov10m --out results_energia --split test"

# (1) HALP — baseline da literatura
for F in 0.80 0.65 0.50 0.35; do
  python budgeted_pruning.py --model $BEST --profile $PROF \
      --latency-budget $F $FT
done

# (2) Proxy analítico (classe ECSSG) — sem profile, sem medição na decisão
for X in 0.20 0.35 0.50 0.65; do
  python budgeted_pruning.py --model $BEST --cost-source analytical \
      --target-energy-reduction $X $FT
done

# (3) EBP (proposta) — budget em energia medida, com E0
for X in 0.20 0.35 0.50 0.65; do
  python budgeted_pruning.py --model $BEST --profile $PROF \
      --target-energy-reduction $X --total-joules 19.69 $FT
done
```

Cada execução grava uma linha em `results_energia/results.csv` (métricas de
GPU/desktop) e um checkpoint em `results_energia/<nome>/weights/best.pt`.
**Anotar a "energia prevista pós-poda" que o EBP imprime** — ela entra na
métrica de fidelidade.

## ETAPA 3 — Medição final (NO RASPBERRY, todos os checkpoints)

Para cada um dos 12 checkpoints (4 HALP + 4 proxy + 4 EBP) + o baseline:
medir **J/imagem, FPS e RAM com o protocolo usual do projeto** (mesmo usado
na planilha; n≥5 repetições, média±desvio, Pi sem throttling).

Observação: os checkpoints podados carregam com `YOLO(caminho)` desde que o
script rode da raiz do repo (precisa de `c2f_splitfree.py` importável).

## Entregáveis de volta

1. `profiles/*.json` (etapa 1)
2. `results_energia/results.csv` (etapa 2)
3. Planilha/CSV das medições do Pi (etapa 3), identificando cada checkpoint
4. A "energia prevista" impressa pelo EBP em cada nível (ou o log)

Com isso fechamos: curvas mAP × J medido por método, e a fidelidade ao
budget (|medido − previsto| / pedido) do EBP vs proxy analítico.

## (Opcional, +1h no Pi) Decomposição do E0

Medir J/img de (a) só o pré-processamento e (b) só o pós-processamento, no
protocolo usual. Valida por medição direta o custo fixo E0 que o EBP usa.

## Referências

[1] Shen, M., Molchanov, P., Yin, H., Alvarez, J. M. **"Structural Pruning
    via Latency-Saliency Knapsack"**. NeurIPS 2022.
    https://arxiv.org/abs/2110.10811 — código: https://github.com/NVlabs/HALP
    (nossa implementação porta o algoritmo para YOLOv10/torch-pruning,
    com a tabela medida no Pi; adaptação declarada no texto)

[2] Yang, T.-J., Chen, Y.-H., Sze, V. **"Designing Energy-Efficient
    Convolutional Neural Networks using Energy-Aware Pruning"**. CVPR 2017.
    https://arxiv.org/abs/1611.05128

[3] Sheng, L. et al. **"Energy constrained and structure sensitivity guided
    pruning algorithm for aerial object detection networks"**. Complex &
    Intelligent Systems, 2026. DOI: 10.1007/s40747-026-02298-0
    (sem código público — representado pelo proxy analítico)

[4] Yang, H., Zhu, Y., Liu, J. **"ECC: Platform-Independent Energy-
    Constrained Deep Neural Network Compression via a Bilinear Regression
    Model"**. CVPR 2019. https://arxiv.org/abs/1812.01803

[5] Fang, G. et al. **"DepGraph: Towards Any Structural Pruning"**. CVPR
    2023. https://arxiv.org/abs/2301.12900 (base da ferramenta torch-pruning)
