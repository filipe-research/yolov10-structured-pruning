#!/usr/bin/env python3
"""
Teste de LESAO por bloco: mede quanto cada bottleneck residual do YOLOv10
custa em ENERGIA (perfil medido no Pi) e quanto custa em mAP removido
(substituido por Identity, SEM finetune). Gera a tabela custo x dano que
alimenta a remocao de blocos (remove_blocks.py).

Fundamento: os bottlenecks internos dos C2f/C2fCIB com shortcut (add=True)
computam y = x + f(x). Substituir um por Identity preserva o caminho
identidade e as dimensoes (a concatenacao do C2f apenas recebe uma copia
duplicada), entao a rede continua valida — perde-se so o refinamento f(x).
Redes residuais toleram bem a remocao de blocos individuais (Veit et al.
2016, lesion study; stochastic depth, Huang et al. 2016), e e exatamente o
botao de profundidade que a propria familia YOLOv10 n/s/m/l/x usa
(depth_multiple). O que este script mede e QUAIS blocos doem menos AQUI.

Candidatos: todo modulo Bottleneck/CIB com add=True (backbone e, quando o
yaml usa shortcut=True, pescoco). Convs de transicao/downsample ficam fora.

Saida: lesion_<modelo>.csv com, por bloco:
  bloco, params_K, J_perfil (por perfil passado), mAP50, mAP50_95,
  delta_mAP50_95 (baseline - lesado), J_por_ponto_de_mAP.

Exemplos:
  # listar candidatos e custos de energia, sem rodar validacao
  python lesion_blocks.py --model best.pt --profile profiles/p.json --list-only

  # teste completo (1 validacao por bloco; ~16 blocos no YOLOv10m)
  python lesion_blocks.py --model best.pt --data data.yaml \
      --profile profiles/profile_yolov10m_oxford_v2.json --device 0
"""

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn

from c2f_splitfree import convert_c2f_splitfree  # noqa: F401 (p/ unpickle)
from prune_pipeline import load_model

CANDIDATE_CLASSES = ("Bottleneck", "CIB", "RepVGGDW")  # RepVGGDW nunca tem .add; fica de fora via filtro


def find_candidates(det):
    """Blocos residuais removiveis: modulos com atributo add=True, que vivem
    dentro de uma nn.ModuleList 'm' de um C2f/C2fCIB (ou split-free)."""
    cands = []
    for name, mod in det.named_modules():
        if getattr(mod, "add", False) and mod.__class__.__name__ in CANDIDATE_CLASSES:
            cands.append((name, mod))
    return cands


def swap(det, block_name, new_module):
    """Substitui det.<block_name> por new_module; devolve o modulo original."""
    parent_name, _, idx = block_name.rpartition(".")
    parent = det.get_submodule(parent_name)
    old = parent[int(idx)] if idx.isdigit() else getattr(parent, idx)
    if idx.isdigit():
        parent[int(idx)] = new_module
    else:
        setattr(parent, idx, new_module)
    return old


def block_params(mod):
    return sum(p.numel() for p in mod.parameters())


def load_profiles(paths):
    profs = {}
    for p in paths or []:
        prof = json.loads(Path(p).read_text())
        profs[Path(p).stem] = prof
    return profs


def block_joules(block_name, prof):
    return sum(d["joules"] for name, d in prof["convs"].items()
               if name.startswith(block_name + "."))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--data", help="data.yaml (obrigatorio sem --list-only)")
    p.add_argument("--profile", action="append", default=[],
                   help="profiles/*.json do Pi (pode repetir p/ 640 e 384x640)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--out", default=None, help="CSV de saida")
    p.add_argument("--list-only", action="store_true",
                   help="So lista candidatos + energia, sem validacoes")
    p.add_argument("--max-blocks", type=int, default=None,
                   help="Limita o n. de blocos testados (smoke test)")
    args = p.parse_args()

    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    device = torch.device(f"cuda:{args.device}" if use_cuda else "cpu")
    device_arg = args.device if use_cuda else "cpu"

    yolo, det = load_model(args.model, device)
    cands = find_candidates(det)
    if args.max_blocks:
        cands = cands[: args.max_blocks]
    profs = load_profiles(args.profile)

    print(f"{len(cands)} blocos residuais candidatos:")
    rows = []
    for name, mod in cands:
        row = {"bloco": name, "params_K": round(block_params(mod) / 1e3, 1)}
        for pname, prof in profs.items():
            row[f"J_{pname}"] = round(block_joules(name, prof), 4)
        rows.append(row)
        print("  " + " | ".join(f"{k}={v}" for k, v in row.items()))

    if args.list_only:
        return
    if not args.data:
        raise SystemExit("--data e obrigatorio sem --list-only")

    def val():
        m = yolo.val(data=args.data, imgsz=args.imgsz, split=args.split,
                     device=device_arg, verbose=False, plots=False)
        return float(m.box.map50), float(m.box.map)

    print("\n[baseline] validando modelo intacto...")
    base50, base5095 = val()
    print(f"[baseline] mAP50={base50:.4f}  mAP50-95={base5095:.4f}")

    jkey = next((f"J_{k}" for k in profs), None)
    for row in rows:
        name = row["bloco"]
        old = swap(det, name, nn.Identity())
        try:
            m50, m5095 = val()
        finally:
            swap(det, name, old)          # restaura SEMPRE
        row["mAP50"] = round(m50, 4)
        row["mAP50_95"] = round(m5095, 4)
        row["delta_mAP50_95"] = round(base5095 - m5095, 4)
        if jkey:
            row["J_por_ponto_mAP"] = round(
                row[jkey] / max(row["delta_mAP50_95"], 1e-4), 2)
        print(f"[lesao] {name:18s} mAP50-95={m5095:.4f} "
              f"(delta={row['delta_mAP50_95']:+.4f})"
              + (f"  {jkey}={row[jkey]:.3f}" if jkey else ""))

    out = Path(args.out or f"lesion_{Path(args.model).stem}.csv")
    fields = list(rows[0].keys())
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r.get("delta_mAP50_95", 0)))
    print(f"\n[csv] {out} — baseline mAP50-95={base5095:.4f}. "
          "Blocos no topo = menor dano (melhores candidatos a remocao).")


if __name__ == "__main__":
    main()
