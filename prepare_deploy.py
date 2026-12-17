#!/usr/bin/env python3
"""
Prepara o modelo de IMPLANTACAO do YOLOv10: remove a cabeca one2many
(cv2/cv3, usada so no treinamento) e, opcionalmente, funde Conv+BN.

Por que: o v10Detect treina com duas cabecas (one2many + one2one), mas a
inferencia NMS-free usa SOMENTE a one2one — as saidas da one2many sao
descartadas. O forward "cru" do checkpoint (.pt) computa as duas: no perfil
por camada medido no Raspberry Pi (profiles/*.json), os modulos
model.23.cv2/cv3 aparecem com ~10% da energia das convs, gastos em uma
computacao cujo resultado e jogado fora. Remover a cabeca one2many muda a
predicao em NADA (checado bit a bit abaixo) e devolve essa energia.

No ultralytics 8.4.x isso e o que Detect.fuse() faz ("remove the unused
detection branch"); aqui aplicamos de forma explicita e verificada, com a
fusao de BN separada em outra flag para que cada efeito seja medido sozinho.

PROTOCOLO DE MEDICAO (importante para a dissertacao): o modelo medido no Pi
ate agora era o checkpoint cru (duas cabecas, BN nao fundida) — e o perfil
prova isso. Ao introduzir o modelo "deploy", meca e reporte as condicoes
separadamente: (a) cru, (b) sem one2many, (c) sem one2many + BN fundida.
NAO misture linhas de condicoes diferentes na mesma tabela sem rotular.

Exemplos:
  # so remover a cabeca one2many (equivalencia EXATA, checada)
  python prepare_deploy.py --model best.pt --out best_deploy.pt

  # tambem fundir Conv+BN (diferencas numericas ~1e-5, reportadas)
  python prepare_deploy.py --model best.pt --out best_deploy.pt --fuse-bn

  # estimar a energia devolvida usando o perfil medido no Pi
  python prepare_deploy.py --model best.pt --out best_deploy.pt \
      --profile profiles/profile_yolov10m_oxford_v2.json

  # conferir que a mAP nao muda (requer data.yaml)
  python prepare_deploy.py --model best.pt --out best_deploy.pt --data data.yaml
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

from c2f_splitfree import convert_c2f_splitfree  # noqa: F401 (p/ unpickle de podados)
from prune_pipeline import count_ops_params, load_model


@torch.no_grad()
def final_predictions(det, x):
    """Saida final da inferencia (tensor (B, max_det, 6) no v10 end2end)."""
    out = det(x)
    y = out[0] if isinstance(out, (tuple, list)) else out
    return y.detach().float().clone()


def strip_one2many(det):
    """Remove os modulos cv2/cv3 (one2many) da cabeca v10Detect.

    A inferencia usa preds["one2one"]; com cv2/cv3 = None, forward_head
    devolve {} para a one2many e o ramo simplesmente nao e computado.
    Equivalente ao Detect.fuse() do ultralytics 8.4.x, sem tocar em BN."""
    head = det.model[-1]
    if getattr(head, "one2one_cv2", None) is None:
        raise SystemExit("Este checkpoint nao tem cabeca one2one (nao e YOLOv10 "
                         "end2end) — nada a remover.")
    head.cv2 = None
    head.cv3 = None
    return head


def profile_energy_of(prefixes, profile_path):
    """Soma os joules das convs do perfil cujo nome comeca com um dos prefixos."""
    prof = json.loads(Path(profile_path).read_text())
    total = sum(d["joules"] for d in prof["convs"].values())
    sel = sum(d["joules"] for name, d in prof["convs"].items()
              if any(name.startswith(p) for p in prefixes))
    return sel, total, prof


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Checkpoint .pt (cru ou podado)")
    p.add_argument("--out", required=True, help="Caminho do checkpoint deploy")
    p.add_argument("--fuse-bn", action="store_true",
                   help="Alem da cabeca, funde Conv+BN (deploy canonico)")
    p.add_argument("--profile", default=None,
                   help="profiles/*.json do Pi p/ estimar a energia devolvida")
    p.add_argument("--data", default=None,
                   help="data.yaml: valida mAP antes/depois (prova de mAP intacta)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = torch.device(args.device if args.device != "cpu" else "cpu")
    yolo, det = load_model(args.model, device)
    # Checkpoints despicklados podem nao ter o atributo _end2end (criado no
    # __init__ de versoes novas): sem ele, o forward cru decodifica o ramo
    # one2many em vez do one2one. Forcamos a semantica correta do v10 antes
    # da referencia, para a comparacao ser one2one vs one2one.
    if getattr(det.model[-1], "one2one_cv2", None) is not None:
        det.model[-1].end2end = True
    example = torch.randn(1, 3, args.imgsz, args.imgsz, device=device)

    macs0, params0 = count_ops_params(det, example)
    y_ref = final_predictions(det, example)
    map_before = None
    if args.data:
        # instancia SEPARADA: o val() do ultralytics funde o modelo in-place
        # (AutoBackend fuse=True), o que esvaziaria a demonstracao abaixo
        from ultralytics import YOLO
        m = YOLO(str(args.model)).val(data=args.data, imgsz=args.imgsz,
                                      device=args.device, verbose=False,
                                      plots=False)
        map_before = (float(m.box.map50), float(m.box.map))

    # 1) remocao da cabeca one2many — equivalencia EXATA exigida
    strip_one2many(det)
    y_strip = final_predictions(det, example)
    diff = (y_ref - y_strip).abs().max().item()
    assert diff == 0.0, (f"saida mudou apos remover one2many (max diff {diff:.3e}) "
                         "— isso NAO deveria acontecer; verifique a versao do ultralytics")
    macs1, params1 = count_ops_params(det, example)
    print(f"[one2many removida] params: {params0/1e6:.2f}M -> {params1/1e6:.2f}M "
          f"(-{100*(1-params1/params0):.1f}%) | MACs: {macs0/1e9:.2f}G -> "
          f"{macs1/1e9:.2f}G (-{100*(1-macs1/macs0):.1f}%) | "
          f"predicoes identicas (max diff = 0)")

    # 2) fusao Conv+BN (opcional) — diferencas numericas pequenas, reportadas
    if args.fuse_bn:
        det.fuse(verbose=False)
        y_fused = final_predictions(det, example)
        d = (y_ref[..., :5] - y_fused[..., :5]).abs().max().item()
        print(f"[fuse BN] Conv+BN fundidas | max diff nas predicoes: {d:.2e} "
              "(esperado ~1e-5; vem da reassociacao de floats, nao e erro)")

    # 3) energia devolvida segundo o perfil do Pi
    if args.profile:
        head_idx = len(det.model) - 1
        prefixes = [f"model.{head_idx}.cv2", f"model.{head_idx}.cv3"]
        sel, total, prof = profile_energy_of(prefixes, args.profile)
        extra = ""
        if args.fuse_bn:
            extra = (" (a fusao de BN devolve tempo ADICIONAL fora das convs, "
                     "nao estimavel por este perfil)")
        print(f"[energia] one2many no perfil {Path(args.profile).name}: "
              f"{sel:.2f} J = {100*sel/total:.1f}% da energia das convs"
              f" (E_comp total do perfil: {prof['E_comp_joules']:.2f} J){extra}")

    # 4) salvar deploy
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": deepcopy(det).half(), "train_args": {}}, out)
    print(f"[deploy] salvo em {out} ({out.stat().st_size/1e6:.2f} MB)")

    # 5) prova de mAP intacta
    if args.data:
        from ultralytics import YOLO
        m2 = YOLO(str(out)).val(data=args.data, imgsz=args.imgsz,
                                device=args.device, verbose=False, plots=False)
        print(f"[mAP] antes: mAP50={map_before[0]:.4f} mAP50-95={map_before[1]:.4f} | "
              f"deploy: mAP50={float(m2.box.map50):.4f} mAP50-95={float(m2.box.map):.4f}")

    print("\nAVISO: o modelo deploy NAO serve para continuar treinando "
          "(a loss do YOLOv10 precisa da cabeca one2many). Treine/finetune "
          "sempre no checkpoint completo; rode este script como ULTIMO passo.")


if __name__ == "__main__":
    main()
