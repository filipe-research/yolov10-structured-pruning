# Roteiro — Remoção de blocos guiada por energia (depth pruning)

Objetivo: reduzir energia no Raspberry atacando o que a poda de canais (PE)
não alcança — blocos residuais inteiros, que devolvem custo marginal + custo
fixo por camada. Comparação final no plano mAP×J contra a curva do PE, e
combinação blocos+PE como candidata a dominar a curva toda.

Decisão de escopo: a remoção da cabeça one2many fica FORA dos experimentos
(é específica do YOLOv10 e não generaliza para os outros detectores). Ela
está presente em TODAS as condições comparadas (baseline, PE, blocos), então
seu custo cancela na comparação. O script `prepare_deploy.py` fica no
repositório apenas como utilidade de implantação.

A remoção de blocos, ao contrário, generaliza: o ResNet-50 do Faster R-CNN
e do RetinaNet tem 3/4/6/3 bottlenecks residuais por estágio, e os inverted
residuals do MobileNet-SSD têm identidade quando stride=1 com canais iguais
— o mesmo método vale para os quatro detectores da dissertação (implementado
aqui para o YOLOv10; os demais são extensão direta).

Scripts: `lesion_blocks.py`, `remove_blocks.py`, `prune_pipeline.py` (PE).
Perfis medidos no Pi: `profiles/profile_yolov10m_oxford_v2_384x640.json`
(entrada retangular, a mesma do val do Oxford — use este como referência) e
`..._640x640.json`.

## Etapa 1 — Teste de lesão (GPU zeus, ~1–2 h)

Mede o dano de mAP de remover cada bloco residual, SEM finetune:

```bash
python lesion_blocks.py --model best.pt --data datasets/oxford/data.yaml \
    --profile profiles/profile_yolov10m_oxford_v2_384x640.json \
    --profile profiles/profile_yolov10m_oxford_v2_640x640.json \
    --device 0
```

- São 16 blocos candidatos no YOLOv10m (1 validação por bloco).
- Sai `lesion_best.csv`: J medido por bloco (perfil do Pi) × queda de mAP.

Teto do método segundo o perfil 384×640 (16,76 J de forward): os 16 blocos
somam 4,06 J = 24,2% do forward. Cenários (limite superior, pelos blocos de
maior energia; a lesão dirá quais são viáveis):

| k blocos | J devolvido | % do forward |
|---|---|---|
| 2 | 0,87 | 5,2% |
| 4 | 1,51 | 9,0% |
| 6 | 2,13 | 12,7% |
| 8 | 2,66 | 15,9% |
| 12 | 3,64 | 21,7% |
| 16 (todos) | 4,06 | 24,2% |

(Sem o estágio 2, que opera em alta resolução e tende a ser mais sensível:
k=4 → 7,5%, k=6 → 10,7%, k=8 → 13,8%.)

## Etapa 2 — Remoção + finetune (GPU zeus)

Três orçamentos, para traçar a curva (como no PE):

```bash
# k = 2, 4, 6 (ou 8) blocos, menor dano primeiro segundo o CSV da lesão
python remove_blocks.py --model best.pt --data datasets/oxford/data.yaml \
    --lesion-csv lesion_best.csv --top-k 4 --ft-epochs 300 --device 0
```

- Mesmo finetune (300 épocas) e mesmo CSV de métricas do pipeline do PE —
  comparação justa por construção.
- Alternativa com orçamento de energia explícito (a interface "quero
  devolver X J"): `--budget-joules 2.0 --j-col J_profile_..._384x640`.

## Etapa 3 — Combinação blocos + PE (GPU zeus)

Aplicar a poda estrutural de canais SOBRE o modelo sem blocos — os dois
métodos removem custos de naturezas diferentes (canais ≈ custo marginal;
blocos ≈ marginal + fixo), então a combinação é a candidata a dominar a
curva do PE puro:

```bash
# PE sobre o best.pt da Etapa 2 (ex.: k=4 blocos removidos)
python prune_pipeline.py \
    --model results/yolov10m_remocao_blocos_4b/weights/best.pt \
    --data datasets/oxford/data.yaml --ratio 0.4 --ft-epochs 300 \
    --device 0 --label yolov10m_blocos4
```

Sugestão mínima: blocos(k=4) + PE 20% e blocos(k=4) + PE 40% — dois pontos
combinados bastam para ver se a curva combinada fica abaixo da do PE.
(O pipeline converte para split-free e checa equivalência normalmente; os
blocos removidos viram Identity e passam ilesos pela conversão e pela poda.)

## Etapa 4 — Medição no Pi e comparação final

Medir cada checkpoint no Pi — todas as linhas (baseline, PE, blocos,
combinado) pelo MESMO script e mesmo caminho de carga do modelo — e plotar
no plano mAP50-95 × J medido:

- curva do PE (L1 20/40/60/80, já medida);
- pontos `remocao_blocos_k` (k = 2, 4, 6);
- pontos combinados `blocos_k + PE_r` (Etapa 3).

Critérios de sucesso: (i) algum ponto de blocos abaixo da curva do PE no
mesmo J; (ii) o combinado dominando o PE puro; ou (iii) blocos/combinado
alcançando J que o PE não alcança sem colapsar a mAP.

## Fundamentação (para a escrita)

- Blocos residuais toleram remoção individual: Veit et al. 2016
  (arXiv:1605.06431, lesion study em ResNets); stochastic depth (Huang et
  al. 2016, DOI 10.1007/978-3-319-46493-0_39).
- Depth pruning como paradigma de compressão p/ eficiência real de
  hardware: DepthShrinker (ICML 2022), UPDP (AAAI 2024), LayerMerge
  (ICML 2024) — usam latência GPU/busca; nenhum usa energia medida no
  dispositivo-alvo, nenhum em detecção no edge: é a lacuna deste trabalho.
- O número de bottlenecks por C2f é o botão oficial de profundidade da
  família YOLOv10 (depth_multiple) — remover blocos interpola entre
  membros da família.
