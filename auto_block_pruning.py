#!/usr/bin/env python3
"""
Remocao AUTOMATICA de blocos guiada por energia medida (depth pruning).

Um comando faz o ciclo inteiro, sem decisao manual:
  1. LESAO (sem treino): remove cada bloco residual por vez (Identity) e
     valida — mede o dano individual de mAP de cada bloco;
  2. SELECAO automatica: ordena por score = J_medido / dano e vai removendo
     cumulativamente, revalidando a cada adicao; um bloco so entra se a
     queda ACUMULADA de mAP (sem finetune) ficar dentro de --max-drop;
     para quando atinge o orcamento de energia (--target-energy-reduction,
     fracao do forward do perfil; ou --budget-joules) ou quando nenhum
     candidato restante respeita a trava;
  3. FINETUNE unico do modelo final + avaliacao no padrao do pipeline
     (mesma linha de CSV do prune_pipeline.py).

A selecao usa SEMPRE o split de validacao (a escolha nao olha o test);
a avaliacao final usa --split (test, por padrao, como na tabela).

Custo: (n_candidatos + n_removidos) validacoes, forward puro, zero treino
na selecao — ~16+k vals no YOLOv10m. O unico treino e o finetune final.

Exemplos:
  # "quero devolver 10% da energia do forward" (perfil 384x640 do Pi)
  python auto_block_pruning.py --model best.pt --data data.yaml \
      --profile profiles/profile_yolov10m_oxford_v2_384x640.json \
      --target-energy-reduction 0.10 --ft-epochs 100 --device 0 \
      --out results_blocos --split test

  # orcamento absoluto em joules
  python auto_block_pruning.py ... --budget-joules 2.0
"""

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn

from c2f_splitfree import convert_c2f_splitfree  # noqa: F401 (p/ unpickle)
from lesion_blocks import block_joules, find_candidates, swap
from prune_pipeline import (append_csv, count_ops_params, evaluate, finetune,
                            load_model)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--profile", required=True,
                   help="profiles/*.json do Pi — use o da MESMA resolucao da "
                        "medicao de J/img (Oxford: 384x640)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--target-energy-reduction", type=float,
                   help="Fracao do forward do perfil a devolver (ex.: 0.10)")
    g.add_argument("--budget-joules", type=float,
                   help="Orcamento absoluto em J a devolver")
    p.add_argument("--max-drop", type=float, default=0.03,
                   help="Queda ACUMULADA maxima de mAP50-95 tolerada na "
                        "selecao, SEM finetune (default 0.03; o finetune "
                        "recupera parte disso)")
    p.add_argument("--ft-epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--split", default="test", choices=["val", "test"],
                   help="Split da avaliacao FINAL (a selecao usa sempre val)")
    p.add_argument("--out", default="results")
    p.add_argument("--label", default=None)
    p.add_argument("--no-finetune", action="store_true")
    p.add_argument("--max-blocks", type=int, default=None,
                   help="Limita candidatos (smoke test)")
    args = p.parse_args()

    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    device = torch.device(f"cuda:{args.device}" if use_cuda else "cpu")
    device_arg = args.device if use_cuda else "cpu"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    label = args.label or Path(args.model).stem

    prof = json.loads(Path(args.profile).read_text())
    E_fwd = prof["E_comp_joules"]
    budget = (args.budget_joules if args.budget_joules
              else args.target_energy_reduction * E_fwd)

    yolo, det = load_model(args.model, device)
    cands = find_candidates(det)
    if args.max_blocks:
        cands = cands[: args.max_blocks]
    J = {name: block_joules(name, prof) for name, _ in cands}
    J_total = sum(J.values())
    print(f"[auto] {len(cands)} blocos candidatos | energia dos candidatos: "
          f"{J_total:.2f} J | forward do perfil: {E_fwd:.2f} J | "
          f"orcamento: {budget:.2f} J ({100*budget/E_fwd:.1f}% do forward)")
    if budget > J_total:
        print(f"[auto] AVISO: orcamento ({budget:.2f} J) excede o teto dos "
              f"blocos removiveis ({J_total:.2f} J = {100*J_total/E_fwd:.1f}% "
              "do forward). O que exceder nao sera atingido por este metodo.")

    def val():
        m = yolo.val(data=args.data, imgsz=args.imgsz, split="val",
                     device=device_arg, verbose=False, plots=False)
        return float(m.box.map)

    # ---------------- 1) lesao individual (sem treino) ----------------
    print("[lesao] baseline (val)...")
    base = val()
    print(f"[lesao] mAP50-95 baseline = {base:.4f}")
    lesion = []
    for name, _ in cands:
        old = swap(det, name, nn.Identity())
        try:
            m = val()
        finally:
            swap(det, name, old)
        dano = base - m
        score = J[name] / max(dano, 1e-4)   # J devolvido por ponto de dano
        lesion.append({"bloco": name, "J": round(J[name], 4),
                       "mAP50_95_sem_bloco": round(m, 4),
                       "dano": round(dano, 4), "score_J_por_dano": round(score, 2)})
        print(f"[lesao] {name:16s} dano={dano:+.4f}  J={J[name]:.3f}  "
              f"score={score:.1f}")

    # ---------------- 2) selecao gulosa com trava de mAP ----------------
    order = sorted(lesion, key=lambda r: -r["score_J_por_dano"])
    chosen, saved = [], 0.0
    cur = base
    for r in order:
        if saved >= budget:
            break
        name = r["bloco"]
        swap(det, name, nn.Identity())
        m = val()                             # dano ACUMULADO real
        if base - m > args.max_drop:
            # estourou a trava: desfaz e tenta o proximo candidato
            old_idx = [c for c in cands if c[0] == name][0][1]
            swap(det, name, old_idx)
            print(f"[selecao] {name}: cumulativo {base-m:+.4f} > "
                  f"max-drop {args.max_drop} — pulado")
            continue
        chosen.append(name)
        saved += J[name]
        cur = m
        print(f"[selecao] + {name}  (acum: {len(chosen)} blocos, "
              f"{saved:.2f} J = {100*saved/E_fwd:.1f}% do forward, "
              f"mAP50-95 sem FT = {cur:.4f})")

    # log da selecao
    sel_csv = out_dir / f"auto_selecao_{label}.csv"
    with open(sel_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lesion[0].keys()) + ["escolhido"])
        w.writeheader()
        for r in lesion:
            w.writerow({**r, "escolhido": int(r["bloco"] in chosen)})
    print(f"\n[auto] selecionados {len(chosen)}/{len(cands)} blocos | "
          f"{saved:.2f} J ({100*saved/E_fwd:.1f}% do forward; pedido: "
          f"{100*budget/E_fwd:.1f}%) | mAP50-95 sem FT: {base:.4f} -> {cur:.4f}")
    print(f"[csv] log da selecao: {sel_csv}")
    if not chosen:
        raise SystemExit("[auto] nenhum bloco respeita a trava --max-drop; "
                         "afrouxe a trava ou reduza o orcamento.")

    # ---------------- 3) finetune unico + avaliacao ----------------
    # O val() do ultralytics funde o modelo in-place (remove a cabeca de
    # treino one2many e funde BN), entao o 'det' usado na selecao NAO serve
    # para treinar. Recarregamos um checkpoint limpo e aplicamos nele os
    # blocos escolhidos.
    del yolo, det
    yolo2, det2 = load_model(args.model, device)
    example = torch.randn(1, 3, args.imgsz, args.imgsz, device=device)
    _, params0 = count_ops_params(det2, example)
    for name in chosen:
        swap(det2, name, nn.Identity())
    with torch.no_grad():
        det2(example)                       # sanity: forward valido
    macs1, params1 = count_ops_params(det2, example)

    pct = int(round(100 * saved / E_fwd))
    cond = f"remocao_blocos_auto_{len(chosen)}b_{pct}pct"
    run_name = f"{label}_{cond}"

    if args.no_finetune:
        from copy import deepcopy
        best = out_dir / run_name / "model.pt"
        best.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": deepcopy(det2).half(), "train_args": {}}, best)
        cond += "_sem_ft"
    else:
        best = finetune(det2, args.model, args.data, out_dir, run_name,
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
    print(f"\nEnergia prevista devolvida (perfil): {saved:.2f} J = "
          f"{100*saved/E_fwd:.1f}% do forward — confirmar medindo no Pi.")


if __name__ == "__main__":
    main()
