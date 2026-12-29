#!/usr/bin/env python3
"""Attack reconciliation diagnostic (read-only: loads a checkpoint, never trains or writes to it).

Runs, on the SAME batch of test samples, the SAME checkpoint, and scores with the SAME metric
(top-1 accuracy + macro-F1 over all classes, as AdvLinearClassificationEvaluator does):

  in-house  : FGSM / IFGSM / MI-FGSM / PGD / APGD exactly as perform_attack() dispatches them
              (pangaea/engine/adv_evaluator.py:840-858, i.e. default constructor args)
  in-house* : PGD with alpha = 2.5*eps/steps (Madry-style) -- isolates the alpha=0.1 default
  reference : AutoAttack APGD-CE (fra31/auto-attack, installed in .venv), run two ways:
              (a) "as run_autoattack.py does": raw z-scored tensor -> APGD clamps every iterate to
                  [0,1] (autopgd_base.py:230,330-333), which is NOT an eps-ball in z-space
              (b) "clamp-neutralised": z mapped affinely into the middle of [0,1]
                  (u = z/S + 0.5, eps_u = eps/S); the model wrapper inverts it. The clamp never binds,
                  so this is genuine Linf APGD-CE at radius eps in z-space.

For every attack it also reports the realised max |x_adv - x| in z-space, so a broken budget is
visible directly.

Usage (single-modality classification checkpoints only, e.g. DOFA / ResNet50 / RemoteCLIP on EuroSAT):
  .venv/bin/python tools/reconcile_attacks.py --ckpt-dir results/<dir> --n 256 --eps 0.1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import sklearn.metrics
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from pangaea.datasets.base import GeoFMDataset  # noqa: E402
from pangaea.engine.adv_evaluator import PGD, perform_attack  # noqa: E402
from pangaea.utils.collate_fn import get_collate_fn  # noqa: E402
from pangaea.utils.utils import get_best_model_ckpt_path  # noqa: E402


class AffineWrapper(torch.nn.Module):
    """(N,C,H,W) in [0,1]-space -> pangaea dict model. z = (u - 0.5) * S."""

    def __init__(self, model, modality, scale):
        super().__init__()
        self.model, self.modality, self.scale = model, modality, scale

    def forward(self, u):
        z = (u - 0.5) * self.scale
        return self.model({self.modality: z.unsqueeze(2)})


def scores(model, modality, x, y, num_classes, bs):
    preds = []
    with torch.no_grad():
        for i in range(0, x.shape[0], bs):
            preds.append(model({modality: x[i:i + bs].cuda()}).argmax(1).cpu())
    p = torch.cat(preds).numpy()
    acc = float((p == y.numpy()).mean())
    f1 = sklearn.metrics.f1_score(y.numpy(), p, labels=list(range(num_classes)), average="macro", zero_division=0)
    return acc, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--skip-autoattack", action="store_true")
    ap.add_argument("--reference-only", action="store_true",
                    help="skip the in-house attacks; run only the clamp-neutralised AutoAttack APGD-CE")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    ckpt_dir = Path(args.ckpt_dir)
    cfg = OmegaConf.load(ckpt_dir / "configs" / "config.yaml")
    encoder = instantiate(cfg.encoder)
    import logging
    encoder.load_encoder_weights(logging.getLogger())
    model = instantiate(cfg.decoder, encoder=encoder).cuda().eval()
    sd = torch.load(get_best_model_ckpt_path(ckpt_dir), map_location="cuda", weights_only=False)
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    modality = list(encoder.input_bands.keys())[0]
    assert len(encoder.input_bands) == 1, "single-modality checkpoints only"
    # same gate bypass every in-house attack and run_autoattack.py use
    model.finetune = True

    pre = instantiate(cfg.preprocessing.test, dataset_cfg=cfg.dataset, encoder_cfg=cfg.encoder, _recursive_=False)
    ds = GeoFMDataset(instantiate(cfg.dataset, split="test"), pre)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=4, collate_fn=get_collate_fn([modality]))
    xs, ys = [], []
    for d in dl:
        xs.append(d["image"][modality]); ys.append(d["target"])
        if sum(len(t) for t in ys) >= args.n:
            break
    x = torch.cat(xs)[: args.n]  # (N,C,1,H,W), z-scored
    y = torch.cat(ys)[: args.n]
    num_classes = cfg.dataset.num_classes
    crit = torch.nn.CrossEntropyLoss()

    print(f"ckpt={ckpt_dir.name}  n={len(y)}  eps={args.eps}  z-range=[{x.min():.2f},{x.max():.2f}]")
    acc, f1 = scores(model, modality, x, y, num_classes, args.bs)
    print(f"{'clean':38s} acc={acc:.3f}  macroF1={f1:.3f}")

    def run_inhouse(label, fn):
        advs = []
        for i in range(0, len(y), args.bs):
            xb, yb = x[i:i + args.bs].cuda(), y[i:i + args.bs].cuda()
            advs.append(fn({modality: xb}, yb)[modality].detach().cpu())
        xa = torch.cat(advs)
        acc, f1 = scores(model, modality, xa, y, num_classes, args.bs)
        linf = (xa - x).abs().amax().item()
        print(f"{label:38s} acc={acc:.3f}  macroF1={f1:.3f}  max|dz|={linf:.4f}")

    inhouse = [] if args.reference_only else [("fgsm", args.eps), ("ifgsm", args.eps), ("mi-fgsm", args.eps), ("mi-fgsm", 0.03),
                      ("pgd", args.eps), ("apgd", args.eps)]
    for name, eps in inhouse:
        run_inhouse(f"in-house {name} (eps={eps})",
                    lambda im, lb, n=name, e=eps: perform_attack(n, model, e, 1.0, "cuda", im, lb, crit))
    if not args.reference_only:
        run_inhouse(f"in-house* pgd alpha=2.5eps/20 (eps={args.eps})",
                    lambda im, lb: PGD(model, epsilon=args.eps, alpha=2.5 * args.eps / 20, device="cuda").perturb(im, lb, crit))

    if args.skip_autoattack:
        return
    from autoattack.autopgd_base import APGDAttack

    # (a) as run_autoattack.py: raw z-tensor, AutoAttack's [0,1] clamp active
    class Raw(torch.nn.Module):
        def forward(self, z):
            return model({modality: z.unsqueeze(2)})
    variants = [
        ("AutoAttack APGD-CE, raw z (as run)", Raw(), lambda z: z, lambda u: u, args.eps),
        ("AutoAttack APGD-CE, clamp-neutralised", AffineWrapper(model, modality, S := float(4 * x.abs().max() + 1)),
         lambda z: z / S + 0.5, lambda u: (u - 0.5) * S, args.eps / S),
    ]
    for label, net, to_u, from_u, eps_u in (variants[1:] if args.reference_only else variants):
        att = APGDAttack(net, n_iter=100, norm="Linf", n_restarts=1, eps=eps_u, loss="ce", rho=0.75,
                         device="cuda", seed=args.seed)
        advs = []
        for i in range(0, len(y), args.bs):
            xb = to_u(x[i:i + args.bs, :, 0]).cuda()
            advs.append(from_u(att.perturb(xb, y[i:i + args.bs].cuda()).detach().cpu()).unsqueeze(2))
        xa = torch.cat(advs)
        acc, f1 = scores(model, modality, xa, y, num_classes, args.bs)
        linf = (xa - x).abs().amax().item()
        print(f"{label:38s} acc={acc:.3f}  macroF1={f1:.3f}  max|dz|={linf:.4f}")


if __name__ == "__main__":
    main()
