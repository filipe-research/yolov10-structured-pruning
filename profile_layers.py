#!/usr/bin/env python3
"""
Profiling de custo POR CAMADA no dispositivo-alvo (Raspberry Pi).

Mede, via hooks, o tempo de forward de cada Conv2d do modelo em inferencias
reais na CPU, e converte em energia usando a potencia media medida do
dispositivo (J = ms/1000 * W — valido porque a potencia do Pi e ~constante,
como medido no projeto). A saida e um JSON ("tabela de energia por camada")
que alimenta o budgeted_pruning.py (EBP proposto e baseline HALP).

IMPORTANTE:
- Rodar A PARTIR DA RAIZ DO REPO (precisa importar c2f_splitfree para abrir
  checkpoints podados, e o modelo e convertido para split-free ANTES do
  profiling — conversao numericamente identica — para que os nomes das
  camadas coincidam com os usados na poda).
- Rodar no MESMO dispositivo e condicoes das medicoes de energia do projeto
  (mesmo Pi, mesma alimentacao, sem outros processos pesados).

Uso tipico no Raspberry:
  python3 profile_layers.py \
      --model checkpoints/yolov10m_oxford_best.pt \
      --imgsz 640 --runs 30 --warmup 5 --power 3.5 \
      --out profiles/profile_yolov10m_oxford.json
"""

import argparse
import json
import platform
import time
from pathlib import Path

import torch
import torch.nn as nn

from c2f_splitfree import convert_c2f_splitfree  # noqa: F401 (tambem p/ unpickle)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Checkpoint .pt (Ultralytics)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--runs", type=int, default=30, help="Forwards medidos")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--power", type=float, required=True,
                   help="Potencia media do dispositivo em W (medida no projeto; "
                        "ex.: 3.5). Usada para converter ms -> J.")
    p.add_argument("--threads", type=int, default=0,
                   help="torch.set_num_threads (0 = padrao do sistema)")
    p.add_argument("--out", required=True, help="Arquivo JSON de saida")
    return p.parse_args()


def main():
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    from ultralytics import YOLO
    yolo = YOLO(args.model)
    det = yolo.model.float().eval().cpu()

    n_conv = convert_c2f_splitfree(det)
    print(f"[conversao] {n_conv} blocos C2f/C2fCIB -> split-free "
          f"(nomes de camada alinhados com a poda)")

    # metadados + acumuladores por Conv2d
    convs, acc = {}, {}
    for name, m in det.named_modules():
        if isinstance(m, nn.Conv2d):
            convs[name] = m
            acc[name] = []

    out_shapes = {}

    def make_pre(name):
        def _pre(module, inputs):
            module.__t0 = time.perf_counter()
        return _pre

    def make_post(name):
        def _post(module, inputs, output):
            acc[name].append((time.perf_counter() - module.__t0) * 1000.0)
            if name not in out_shapes and isinstance(output, torch.Tensor):
                out_shapes[name] = list(output.shape[-2:])
        return _post

    handles = []
    for name, m in convs.items():
        handles.append(m.register_forward_pre_hook(make_pre(name)))
        handles.append(m.register_forward_hook(make_post(name)))

    x = torch.randn(1, 3, args.imgsz, args.imgsz)
    totals = []
    with torch.no_grad():
        for _ in range(args.warmup):
            det(x)
        for name in acc:            # descarta tempos do warmup
            acc[name].clear()
        for i in range(args.runs):
            t0 = time.perf_counter()
            det(x)
            totals.append((time.perf_counter() - t0) * 1000.0)
            print(f"\r[profiling] run {i+1}/{args.runs}  "
                  f"({totals[-1]:.0f} ms)", end="", flush=True)
    print()
    for h in handles:
        h.remove()

    def stats(v):
        t = torch.tensor(v)
        return float(t.mean()), float(t.std()) if len(v) > 1 else 0.0

    total_mean, total_std = stats(totals)
    per_conv, sum_convs = {}, 0.0
    for name, m in convs.items():
        ms_mean, ms_std = stats(acc[name])
        sum_convs += ms_mean
        per_conv[name] = {
            "ms_mean": round(ms_mean, 4), "ms_std": round(ms_std, 4),
            "joules": round(ms_mean / 1000.0 * args.power, 6),
            "in_ch": m.in_channels, "out_ch": m.out_channels,
            "kernel": list(m.kernel_size), "groups": m.groups,
            "out_hw": out_shapes.get(name),
        }

    result = {
        "meta": {
            "model": str(args.model), "imgsz": args.imgsz,
            "runs": args.runs, "warmup": args.warmup,
            "power_w": args.power, "threads": args.threads or None,
            "torch": torch.__version__, "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "total_forward_ms": round(total_mean, 2),
        "total_forward_ms_std": round(total_std, 2),
        "sum_convs_ms": round(sum_convs, 2),
        "conv_coverage": round(sum_convs / total_mean, 4),
        "E_comp_joules": round(total_mean / 1000.0 * args.power, 4),
        "convs": per_conv,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))

    print(f"[ok] forward total: {total_mean:.1f} ± {total_std:.1f} ms  "
          f"({result['E_comp_joules']:.3f} J de computo do modelo a {args.power} W)")
    print(f"[ok] soma das convs: {sum_convs:.1f} ms "
          f"({100*result['conv_coverage']:.1f}% do forward)")
    print(f"[ok] tabela salva em: {out}")
    print("\nLembrete: anote tambem o J/imagem TOTAL do pipeline (medicao usual "
          "do projeto) para o mesmo modelo — a diferenca para E_comp e o custo "
          "fixo E0 usado pelo budgeted_pruning.py.")


if __name__ == "__main__":
    main()
