#!/usr/bin/env python3
"""
Remocao de BLOCOS guiada por energia medida (depth pruning): substitui por
Identity os bottlenecks residuais escolhidos, faz finetune e avalia com as
MESMAS metricas/CSV do prune_pipeline.py — para comparar no plano mAP x J
com a poda estrutural de canais (PE).

Por que isso difere do PE: a poda de canais afina as camadas mas mantem as
150 camadas vivas, cada uma pagando seu custo fixo por chamada (o regime de
overhead visivel no perfil do Pi); remover o bloco inteiro devolve o custo
marginal E o fixo. O criterio aqui usa o J MEDIDO de cada bloco (perfil do
Pi) cruzado com o dano de mAP do teste de lesao (lesion_blocks.py).

Selecao dos blocos (uma das tres formas):
  --blocks model.4.m.2,model.6.m.3     lista explicita
  --lesion-csv lesion.csv --top-k 4    os k de menor dano no teste de lesao
  --lesion-csv lesion.csv --budget-joules 2.0 --j-col J_profile_...
                                       menor dano primeiro, ate devolver X J

Depois do finetune, rode prepare_deploy.py no best.pt para tirar a cabeca
one2many antes de medir no Pi (os dois cortes se somam).

Exemplos:
  python remove_blocks.py --model best.pt --data data.yaml \
      --lesion-csv lesion_best.csv --top-k 4 --ft-epochs 300 --device 0

  python remove_blocks.py --model best.pt --data data.yaml \
      --blocks model.4.m.1,model.4.m.3,model.6.m.1,model.6.m.3 \
      --ft-epochs 300 --device 0
"""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn as nn

from c2f_splitfree import convert_c2f_splitfree  # noqa: F401 (p/ unpickle)
from prune_pipeline import (append_csv, count_ops_params, evaluate, finetune,
                            load_model)
from lesion_blocks import find_candidates, swap


def pick_blocks(args):
    if args.blocks:
        return [b.strip() for b in args.blocks.split(",") if b.strip()]
    if not args.lesion_csv:
        raise SystemExit("Informe --blocks OU --lesion-csv (+ --top-k/--budget-joules)")
    with open(args.lesion_csv) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: float(r["delta_mAP50_95"]))  # menor dano primeiro
    if args.top_k:
        return [r["bloco"] for r in rows[: args.top_k]]
    if args.budget_joules:
        jcol = args.j_col or next((c for c in rows[0] if c.startswith("J_")), None)
        if not jcol:
            raise SystemExit("CSV de lesao sem coluna J_*; gere com --profile")
        chosen, acc = [], 0.0
        for r in rows:
            if acc >= args.budget_joules:
                break
            chosen.append(r["bloco"])
            acc += float(r[jcol])
        print(f"[orcamento] {len(chosen)} blocos somam {acc:.2f} J "
              f"({jcol}) para o alvo de {args.budget_joules:.2f} J")
        return chosen
    raise SystemExit("Com --lesion-csv, informe --top-k ou --budget-joules")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--data", help="data.yaml (obrigatorio sem --sanity-only)")
    p.add_argument("--blocks", default=None)
    p.add_argument("--lesion-csv", default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--budget-joules", type=float, default=None)
    p.add_argument("--j-col", default=None,
                   help="Coluna J_* do CSV de lesao a usar no orcamento")
    p.add_argument("--ft-epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--out", default="results")
    p.add_argument("--label", default=None)
    p.add_argument("--no-finetune", action="store_true",
                   help="Avalia a remocao sem finetune (dano bruto)")
    p.add_argument("--sanity-only", action="store_true")
    args = p.parse_args()

    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    device = torch.device(f"cuda:{args.device}" if use_cuda else "cpu")
    device_arg = args.device if use_cuda else "cpu"
    out_dir = Path(args.out)
    label = args.label or Path(args.model).stem

    yolo, det = load_model(args.model, device)
    valid = {n for n, _ in find_candidates(det)}
    blocks = pick_blocks(args)
    bad = [b for b in blocks if b not in valid]
    if bad:
        raise SystemExit(f"Blocos invalidos (nao sao bottleneck residual add=True): {bad}\n"
                         f"Validos: {sorted(valid)}")

    example = torch.randn(1, 3, args.imgsz, args.imgsz, device=device)
    macs0, params0 = count_ops_params(det, example)
    for b in blocks:
        swap(det, b, nn.Identity())
    with torch.no_grad():
        det(example)                      # sanity: forward valido
    macs1, params1 = count_ops_params(det, example)
    print(f"[remocao] {len(blocks)} blocos -> Identity: {', '.join(blocks)}")
    print(f"[remocao] params: {params0/1e6:.2f}M -> {params1/1e6:.2f}M "
          f"(-{100*(1-params1/params0):.1f}%) | MACs: {macs0/1e9:.2f}G -> "
          f"{macs1/1e9:.2f}G (-{100*(1-macs1/macs0):.1f}%)")

    if args.sanity_only:
        print("[sanity-only] OK — forward valido apos remocao.")
        return
    if not args.data:
        raise SystemExit("--data e obrigatorio sem --sanity-only")

    cond = f"remocao_blocos_{len(blocks)}b"
    run_name = f"{label}_{cond}"
    if args.no_finetune:
        from copy import deepcopy
        best = out_dir / run_name / "model.pt"
        best.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": deepcopy(det).half(), "train_args": {}}, best)
        cond += "_sem_ft"
    else:
        best = finetune(det, args.model, args.data, out_dir, run_name,
                        args.ft_epochs, args.batch, args.imgsz, args.lr,
                        device_arg, args.workers)

    metrics = evaluate(best, args.data, args.imgsz, device, device_arg,
                       split=args.split)
    row = {
        "modelo": label,
        "compressao": cond,
        "taxa_compressao_pct": round(100 * (1 - params1 / params0), 2),
        "checkpoint": str(best),
        **metrics,
    }
    append_csv(out_dir / "results.csv", row)
    print("\nResumo:")
    for k, v in row.items():
        print(f"  {k:22s}: {v}")
    print("\nProximo passo: prepare_deploy.py neste best.pt (tira a cabeca "
          "one2many) e medir no Pi — os blocos removidos aqui + a cabeca "
          "somam a reducao total de energia.")


if __name__ == "__main__":
    main()
