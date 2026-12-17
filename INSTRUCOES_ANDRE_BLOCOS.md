# Instruções — remoção automática de blocos (depth pruning guiado por energia)


## 0. Preparação (uma vez, na GPU)

```bash
cd ~/pesquisa/yolov10-structured-pruning
git pull
pip install -r requirements.txt   # se o ambiente já existe, só confirmar

BEST=/caminho/yolov10m_oxford_best.pt        # ajuste para o seu checkpoint
DATA=$(pwd)/datasets/oxford/data.yaml
PROF=profiles/profile_yolov10m_oxford_v2_384x640.json   # já está no repo
```


## 1. Remoção automática (GPU, 3 níveis de energia)

```bash
for X in  0.10 0.15 0.20; do
  python auto_block_pruning.py --model $BEST --data $DATA --profile $PROF \
      --target-energy-reduction $X --ft-epochs 100 --device 0 \
      --label yolov10m --out results_blocos --split test
done
```

O que cada rodada faz e imprime:

1. **Validacoes de blocos**: ~16 validações no split `val` (forward puro, sem treino),
   medindo o dano de mAP de cada bloco;
2. **Seleção**: ordena por J/dano e adiciona blocos revalidando o dano
   ACUMULADO; um bloco só entra se a queda acumulada (sem finetune) ficar
   dentro de `--max-drop` (default 0,03 de mAP50-95); para ao atingir o
   orçamento de energia;
3. **Finetune** (100 épocas )
   e avaliação no split `test`.

Saídas por rodada:
- `results_blocos/auto_selecao_yolov10m.csv` — tabela de blocos + quais
  blocos entraram;
- linha em `results_blocos/results.csv`
  (`compressao = remocao_blocos_auto_<k>b_<X>pct`);
- checkpoint em `results_blocos/yolov10m_remocao_blocos_auto_*/weights/best.pt`.

Observações:
- O teto do método é ~24% do forward (soma dos 16 blocos); pedir mais que
  isso dispara um aviso e o script entrega o máximo viável. O nível 0.20 é
  um teste de estresse: é esperado que a trava de mAP pare a seleção antes
  do orçamento.


## 2. Combinação blocos + PE (GPU, 3 rodadas)

Poda estrutural de canais SOBRE o modelo da rodada de 10%


```bash
BLOCOS=$(ls -d results_blocos/yolov10m_remocao_blocos_auto_*10pct)/weights/best.pt
for R in 0.2 0.4 0.6; do
  python prune_pipeline.py --model $BLOCOS --data $DATA \
      --ratio $R --ft-epochs 100 --device 0 \
      --label yolov10m_blocos10pct --out results_blocos --split test
done
```


## 3. Medição no Raspberry (todos os checkpoints)

Para os 6 checkpoints novos (3 automáticos + 3 combinados): medir
**J/imagem, FPS e RAM com o protocolo usual do projeto**.





