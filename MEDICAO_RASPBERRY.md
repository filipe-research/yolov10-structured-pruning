# Medição no Raspberry — instruções (profiling por camada)

Este documento descreve o que precisa ser executado **no Raspberry Pi** para
gerar a tabela de energia por camada que alimenta a poda orçada por energia
(`budgeted_pruning.py`, modos EBP e HALP). É uma medição **única por
modelo/dispositivo**; toda a otimização e os treinos rodam depois na GPU.

## Pré-requisitos no Pi

- Mesmo ambiente das medições de energia do projeto (mesmo Pi, mesma fonte,
  sem outros processos pesados; atenção a throttling térmico).
- Python com `torch` e `ultralytics` instalados (o mesmo usado nas medições
  de FPS/energia do projeto serve).
- Clonar/copiar este repositório no Pi e **executar a partir da raiz dele**
  (os scripts importam `c2f_splitfree.py`).
- Os checkpoints `best.pt` dos modelos a medir (baseline treinado na base).

## Passo 1 — profiling por camada (por modelo)

```bash
cd yolov10-structured-pruning
mkdir -p profiles

python3 profile_layers.py \
    --model /caminho/para/yolov10m_oxford_best.pt \
    --imgsz 640 --runs 30 --warmup 5 \
    --power 3.5 \
    --out profiles/profile_yolov10m_oxford.json
```

Parâmetros a atenção:
- `--power`: a potência média **medida no projeto** para esse Pi (em W).
  Use o valor da campanha de medição (ex.: 3,5). É ela que converte ms→J.
- `--runs 30`: 30 forwards medidos; o script reporta média ± desvio.
- `--threads N`: fixe se as medições do projeto usavam nº de threads fixo.
- Duração: ~`runs × latência do modelo` (ex.: YOLO10m ≈ 5,6 s/frame no Pi →
  ~3 min). Rodar 1 vez por modelo de interesse (prioridade: **YOLOv10m**).

O que o script faz: converte o modelo para a forma split-free (idêntica
numericamente — mesma usada na poda), mede o tempo de cada Conv2d via hooks
em inferências reais e grava o JSON com ms e J por camada, o total do
forward e a cobertura.

## Passo 2 — anotar a energia total por imagem

Para o mesmo modelo, anote o **J/imagem total** da medição usual do projeto
(coluna "Joules/images" da planilha — ex.: YOLO10m Oxford baseline: 19,69 J).
O `budgeted_pruning.py` usa esse valor para estimar o custo fixo
E0 = total − E_comp (pré/pós-processamento, overhead — a parte que a poda
não alcança).

## Passo 3 — enviar de volta

Enviar os arquivos `profiles/*.json` (poucos KB cada). Só isso.

## (Depois, na GPU) uso dos profiles

```bash
# proposta EBP: "quero -20% da energia total por imagem"
python budgeted_pruning.py --model best.pt \
    --profile profiles/profile_yolov10m_oxford.json \
    --target-energy-reduction 0.20 --total-joules 19.69 \
    --data datasets/oxford/data.yaml --ft-epochs 300 \
    --label yolov10m --out results_ebp --split test

# baseline HALP (literatura): manter 70% da latência das convs
python budgeted_pruning.py --model best.pt \
    --profile profiles/profile_yolov10m_oxford.json \
    --latency-budget 0.70 \
    --data datasets/oxford/data.yaml --ft-epochs 300 \
    --label yolov10m --out results_ebp --split test
```

O EBP imprime a **energia prevista pós-poda**; o modelo podado volta ao Pi
para a medição usual de J/imagem, e a comparação |medido − previsto| / pedido
é a métrica de *fidelidade ao budget* do método.

## Passo 4 (opcional, ~1h) — decomposição do custo fixo E0

Para validar o E0 por medição direta (não só por subtração): medir o J/img
de (a) só o pré-processamento (loop de leitura+resize+normalização das
imagens da base, sem modelo) e (b) só o pós-processamento, com o protocolo
usual de energia. A soma deve aproximar o E0 estimado. Reportar os dois.

## Problemas comuns

- `ModuleNotFoundError: c2f_splitfree` → rodar da raiz do repo.
- Checkpoint podado não abre → idem (o pickle referencia a classe do repo).
- Variância alta entre runs → verificar throttling (`vcgencmd get_throttled`)
  e repetir com o Pi frio.
