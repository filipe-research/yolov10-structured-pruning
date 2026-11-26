#!/usr/bin/env python3
"""
Poda estrutural ORCADA: o alvo e um budget de ENERGIA (metodo proposto, EBP)
ou de LATENCIA (baseline HALP, Shen et al., NeurIPS 2022), nao uma taxa de
parametros.

Mecanismo (knapsack orcado):
  - "pesos"  : custo medido por canal, derivado da tabela de profiling do
               dispositivo-alvo (profile_layers.py no Raspberry). O custo de
               remover um canal inclui a camada dona (J/out_ch) e as camadas
               consumidoras (J/in_ch), via grupos de dependencia do
               torch-pruning.
  - "valores": importancia L1 do canal (magnitude do grupo acoplado).
  - selecao  : gulosa por razao importancia/custo (remove primeiro canais
               pouco importantes e caros), com teto por camada
               (--max-layer-ratio) para nao esvaziar camadas criticas.

Modo EBP (--target-energy-reduction X):
  O alvo "reduzir X da energia TOTAL por imagem" e traduzido para o dominio
  podavel descontando o custo fixo E0 do pipeline (pre/pos-processamento,
  overhead — a poda nao o alcanca). O script verifica VIABILIDADE: se o alvo
  exigir mais do que a parte podavel permite, aborta explicando. Tambem
  reporta a energia prevista pos-poda, para validar a FIDELIDADE ao budget
  medindo no Pi depois.

Modo HALP (--latency-budget F):
  Interface do HALP original: manter no maximo F (fracao) da latencia das
  convolucoes, usando a tabela de latencia medida. (No Pi, potencia ~constante
  => proporcional a energia; e o baseline da literatura, como publicado.)

Exemplos:
  # proposta: -20% da energia total (modelo gastava 19.69 J/img no Pi)
  python budgeted_pruning.py --model best.pt --profile profiles/profile_m.json \
      --target-energy-reduction 0.20 --total-joules 19.69 \
      --data datasets/oxford/data.yaml --ft-epochs 300 --label yolov10m --out results_ebp

  # baseline HALP: manter 70% da latencia das convs
  python budgeted_pruning.py --model best.pt --profile profiles/profile_m.json \
      --latency-budget 0.70 --data ... --ft-epochs 300 --label yolov10m --out results_ebp

  # sanity sem dataset (so poda + contagens + previsao de energia)
  python budgeted_pruning.py --model yolov10n.pt --profile profile_n.json \
      --target-energy-reduction 0.20 --total-joules 3.66 --sanity-only
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from c2f_splitfree import convert_c2f_splitfree
from prune_pipeline import (CSV_FIELDS, append_csv, build_ignored_layers,
                            count_ops_params, evaluate, finetune,
                            forward_head_inputs, check_equivalence)


# ---------------------------------------------------------------------------
# Knapsack orcado sobre grupos de dependencia
# ---------------------------------------------------------------------------

def collect_groups(det, example, ignored):
    """Enumera grupos de poda (canais acoplados) com raiz em Conv2d."""
    import torch_pruning as tp
    dg = tp.DependencyGraph().build_dependency(det, example_inputs=example)
    ignored_mods = set()
    for layer in ignored:
        ignored_mods.update(layer.modules())
    groups = []
    for g in dg.get_all_groups(ignored_layers=list(ignored_mods),
                               root_module_types=(nn.Conv2d,)):
        root = g[0].dep.target.module
        if root.groups != 1:          # depthwise: canais presos 1-a-1
            continue
        groups.append(g)
    return dg, groups


def group_cost_per_channel(group, table, metric):
    """Custo (J ou ms) de remover UM canal deste grupo: soma a contribuicao
    da(s) camada(s) dona(s) (custo/out_ch) e consumidoras (custo/in_ch),
    conforme a dimensao afetada em cada dependencia do grupo."""
    import torch_pruning as tp
    cost = 0.0
    seen = set()
    for dep, _ in group:
        m = dep.target.module
        if not isinstance(m, nn.Conv2d) or id(m) in seen:
            continue
        name = dep.target.name  # pode divergir; resolvemos por mapa externo
        entry = table.get(name)
        if entry is None:
            continue
        seen.add(id(m))
        fn = dep.handler.__name__ if hasattr(dep.handler, "__name__") else str(dep.handler)
        val = entry["joules"] if metric == "energy" else entry["ms_mean"]
        if "out_channel" in fn:
            cost += val / max(entry["out_ch"], 1)
        elif "in_channel" in fn:
            cost += val / max(entry["in_ch"], 1)
    return cost


def build_name_table(det, profile):
    """Mapeia nome qualificado -> entrada do profile, validando correspondencia."""
    table, missing = {}, []
    prof = profile["convs"]
    for name, m in det.named_modules():
        if isinstance(m, nn.Conv2d):
            if name in prof:
                e = dict(prof[name])
                if e["out_ch"] != m.out_channels or e["in_ch"] != m.in_channels:
                    raise SystemExit(
                        f"[erro] camada '{name}': canais do profile "
                        f"({e['in_ch']}->{e['out_ch']}) nao batem com o modelo "
                        f"({m.in_channels}->{m.out_channels}). O profile foi "
                        "gerado com OUTRO checkpoint — refaca o profiling.")
                table[name] = e
            else:
                missing.append(name)
    if missing:
        print(f"[aviso] {len(missing)} Conv2d sem entrada no profile "
              f"(ex.: {missing[:3]}) — custo tratado como 0 nelas.")
    return table


def budgeted_prune(det, example, profile, metric, target_amount,
                   max_layer_ratio=0.8, min_keep=8, verbose=True):
    """Selecao gulosa global por importancia/custo ate atingir target_amount
    (em J ou ms) de reducao prevista no custo das convs. Retorna reducao
    prevista efetivamente alcancada."""
    import torch_pruning as tp

    ignored = build_ignored_layers(det)
    table = build_name_table(det, profile)

    # nome por id p/ resolver dep.target.name inconsistente entre versoes
    name_of = {id(m): n for n, m in det.named_modules()}

    req = {n: p.requires_grad for n, p in det.named_parameters()}
    det.requires_grad_(True)
    dg, groups = collect_groups(det, example, ignored)

    imp_fn = tp.importance.MagnitudeImportance(p=1)
    candidates = []   # (ratio, imp, cost, gi, ch_idx)
    group_info = []   # (root_module, n_ch, cost_per_ch, handler)
    for gi, g in enumerate(groups):
        root = g[0].dep.target.module
        imp = imp_fn(g)
        if imp is None:
            continue
        # custo por canal somando donas/consumidoras presentes no profile
        cost = 0.0
        seen = set()
        for dep, _ in g:
            m = dep.target.module
            if not isinstance(m, nn.Conv2d) or id(m) in seen:
                continue
            entry = table.get(name_of.get(id(m), ""))
            if entry is None:
                continue
            seen.add(id(m))
            fn = getattr(dep.handler, "__name__", str(dep.handler))
            val = entry["joules"] if metric == "energy" else entry["ms_mean"]
            if "out_channel" in fn:
                cost += val / max(entry["out_ch"], 1)
            elif "in_channel" in fn:
                cost += val / max(entry["in_ch"], 1)
        if cost <= 0:
            continue
        n_ch = len(imp)
        group_info.append((root, n_ch, cost))
        for ch in range(n_ch):
            candidates.append((float(imp[ch]) / cost, float(imp[ch]), cost, gi, ch))

    for n, p in det.named_parameters():
        if n in req:
            p.requires_grad_(req[n])

    # guloso: menor importancia-por-custo primeiro
    candidates.sort(key=lambda t: t[0])
    chosen = {}
    per_group_cap = {gi: min(int(info[1] * max_layer_ratio), info[1] - min_keep)
                     for gi, info in enumerate(group_info)}
    saved = 0.0
    for ratio, imp_v, cost, gi, ch in candidates:
        if saved >= target_amount:
            break
        if per_group_cap.get(gi, 0) <= len(chosen.get(gi, [])):
            continue
        chosen.setdefault(gi, []).append(ch)
        saved += cost

    if verbose:
        unit = "J" if metric == "energy" else "ms"
        print(f"[knapsack] alvo={target_amount:.3f}{unit}  "
              f"previsto={saved:.3f}{unit}  grupos afetados={len(chosen)}")
    if saved < target_amount * 0.98:
        raise SystemExit(
            f"[erro] alvo inviavel com os tetos atuais (max {saved:.3f} vs "
            f"{target_amount:.3f}): afrouxe --max-layer-ratio, use INT8 em "
            "conjunto, ou escolha um modelo maior.")

    # aplica a poda grupo a grupo com os indices escolhidos
    import torch_pruning as tp
    for gi, idxs in sorted(chosen.items()):
        root = group_info[gi][0]
        pg = dg.get_pruning_group(root, tp.prune_conv_out_channels,
                                  idxs=sorted(idxs))
        pg.prune()
    return saved


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_analytical_profile(det, example):
    """Tabela de custos estimada por FLOPs (2*k^2*Cin*Cout*H*W), capturando os
    shapes de saida com um forward. Unidades arbitrarias (so proporcoes
    importam para a alocacao e para a traducao relativa do budget)."""
    shapes = {}
    hooks = []
    convs = {n: m for n, m in det.named_modules() if isinstance(m, nn.Conv2d)}
    for n, m in convs.items():
        def _capture(mod, i, o, n=n):
            if isinstance(o, torch.Tensor):
                shapes.setdefault(n, list(o.shape[-2:]))
            return None   # hook NAO pode retornar valor (substituiria a saida)
        hooks.append(m.register_forward_hook(_capture))
    with torch.no_grad():
        det(example)
    for h in hooks:
        h.remove()
    entries, total = {}, 0.0
    for n, m in convs.items():
        h, w = shapes.get(n, (1, 1))
        flops = 2 * m.kernel_size[0] * m.kernel_size[1] * \
            (m.in_channels // m.groups) * m.out_channels * h * w
        gf = flops / 1e9
        entries[n] = {"joules": gf, "ms_mean": gf,
                      "in_ch": m.in_channels, "out_ch": m.out_channels,
                      "kernel": list(m.kernel_size), "groups": m.groups,
                      "out_hw": [h, w]}
        total += gf
    return {"meta": {"source": "analytical_flops"},
            "E_comp_joules": total, "sum_convs_ms": total,
            "total_forward_ms": total, "convs": entries}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--profile",
                   help="JSON do profile_layers.py (obrigatorio com --cost-source measured)")
    p.add_argument("--cost-source", choices=["measured", "analytical"],
                   default="measured",
                   help="measured: tabela de energia MEDIDA no dispositivo (proposta/HALP). "
                        "analytical: custo estimado por FLOPs, sem nenhuma medicao na "
                        "decisao — representa a classe de metodos com energia modelada "
                        "(Yang'17/ECSSG); nao conhece E0, entao traduz o budget sobre os "
                        "FLOPs do modelo.")
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--target-energy-reduction", type=float,
                   help="[EBP] fracao da energia TOTAL/img a reduzir (ex.: 0.2)")
    m.add_argument("--latency-budget", type=float,
                   help="[HALP] fracao da latencia das convs a MANTER (ex.: 0.7)")
    p.add_argument("--total-joules", type=float,
                   help="[EBP] J/img total medido no Pi para este modelo "
                        "(da tabela do projeto). E0 = total - E_comp do profile.")
    p.add_argument("--e0", type=float,
                   help="[EBP] custo fixo E0 em J (alternativa a --total-joules)")
    p.add_argument("--max-layer-ratio", type=float, default=0.8)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--data"); p.add_argument("--ft-epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--label", default=None)
    p.add_argument("--out", default="results_budget")
    p.add_argument("--sanity-only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    device = torch.device(f"cuda:{args.device}" if use_cuda else "cpu")
    device_arg = args.device if use_cuda else "cpu"
    if args.cost_source == "measured":
        if not args.profile:
            raise SystemExit("--profile e obrigatorio com --cost-source measured")
        profile = json.loads(Path(args.profile).read_text())
    else:
        profile = None  # construido apos carregar o modelo (precisa dos shapes)
    label = args.label or Path(args.model).stem

    from ultralytics import YOLO
    yolo = YOLO(args.model)
    det = yolo.model.to(device).float().eval()
    example = torch.randn(1, 3, args.imgsz, args.imgsz, device=device)

    base_macs, base_params = count_ops_params(det, example)
    ref = forward_head_inputs(det, example)
    n_conv = convert_c2f_splitfree(det)
    new = forward_head_inputs(det, example)
    diff = check_equivalence(ref, new, atol=1e-3)
    print(f"[conversao] {n_conv} blocos split-free (diff {diff:.1e})")

    if profile is None:
        profile = build_analytical_profile(det, example)
        print(f"[analitico] custos estimados por FLOPs "
              f"({len(profile['convs'])} convs, nenhuma medicao usada na decisao)")

    E_comp = profile["E_comp_joules"]
    sum_convs_J = sum(e["joules"] for e in profile["convs"].values())

    if args.target_energy_reduction is not None:
        X = args.target_energy_reduction
        if args.cost_source == "analytical":
            # a classe analitica assume E_total ∝ custo do modelo: sem E0.
            E0 = 0.0
        elif args.e0 is not None:
            E0 = args.e0
        elif args.total_joules is not None:
            E0 = max(args.total_joules - E_comp, 0.0)
        else:
            raise SystemExit("[EBP] informe --total-joules (da tabela do Pi) ou --e0")
        E_total = E_comp + E0
        delta_total = X * E_total
        print(f"[EBP] E_total={E_total:.3f}J (E_comp={E_comp:.3f} + E0={E0:.3f}) "
              f"-> alvo: -{delta_total:.3f}J ({X:.0%} do total)")
        feasible = args.max_layer_ratio * sum_convs_J
        if delta_total > feasible:
            raise SystemExit(
                f"[EBP] BUDGET INVIAVEL: o alvo (-{delta_total:.2f}J) excede o "
                f"podavel (~{feasible:.2f}J; E0={E0:.2f}J e intocavel pela poda, "
                f"{100*E0/E_total:.0f}% do total). Opcoes: alvo menor, modelo "
                "maior, ou poda+INT8.")
        target, metric = delta_total, "energy"
        cond = (f"EBP_-{int(round(X*100))}pct_energia" if args.cost_source == "measured"
                else f"proxyAnalitico_-{int(round(X*100))}pct")
    else:
        F = args.latency_budget
        sum_convs_ms = profile["sum_convs_ms"]
        target, metric = (1.0 - F) * sum_convs_ms, "latency"
        cond = f"HALP_budget{int(round(F*100))}pct"
        print(f"[HALP] convs={sum_convs_ms:.0f}ms -> alvo: -{target:.0f}ms "
              f"(manter {F:.0%})")

    saved = budgeted_prune(det, example, profile, metric, target,
                           max_layer_ratio=args.max_layer_ratio)
    with torch.no_grad():
        det(example)
    macs, params = count_ops_params(det, example)
    print(f"[poda] params {base_params/1e6:.2f}M -> {params/1e6:.2f}M "
          f"({100*(1-params/base_params):.1f}%) | MACs {base_macs/1e9:.2f}G -> "
          f"{macs/1e9:.2f}G ({100*(1-macs/base_macs):.1f}%)")
    if metric == "energy":
        pred = E_comp - saved + E0
        if args.cost_source == "analytical":
            print(f"[previsao] custo estimado pos-poda ≈ {pred:.3f} (unidades "
                  f"proporcionais a FLOPs — a classe analitica nao preve joules; "
                  f"a energia real sai da medicao no Pi)")
        else:
            print(f"[previsao] energia pos-poda ≈ {pred:.3f} J/img "
                  f"(validar medindo no Pi — métrica de fidelidade: "
                  f"|medido - {pred:.3f}| / pedido)")

    if args.sanity_only:
        print("[sanity-only] OK.")
        return
    if not args.data:
        raise SystemExit("--data e obrigatorio sem --sanity-only")

    out_dir = Path(args.out)
    run_name = f"{label}_{cond}"
    best = finetune(det, args.model, args.data, out_dir, run_name,
                    args.ft_epochs, args.batch, args.imgsz, args.lr,
                    device_arg, args.workers)
    metrics = evaluate(best, args.data, args.imgsz, device, device_arg,
                       split=args.split)
    row = {"modelo": label, "compressao": cond,
           "taxa_compressao_pct": round(100*(1-params/base_params), 2),
           "checkpoint": str(best), **metrics}
    append_csv(out_dir / "results.csv", row)
    for k in CSV_FIELDS:
        print(f"  {k:22s}: {row[k]}")


if __name__ == "__main__":
    main()
