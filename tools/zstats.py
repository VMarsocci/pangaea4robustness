#!/usr/bin/env python3
"""Per-band statistics of the preprocessed (z-scored) test inputs of a checkpoint's config: a band whose
normalisation stats do not match the data shows |mean| >> 0, std far from 1 or huge extremes. Since attack
budgets are in z-units, such a band gets a very different effective budget. CPU only.
Usage: python tools/zstats.py <ckpt_dir> [--n 200]"""
import argparse, sys
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pangaea.datasets.base import GeoFMDataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ckpt_dir")
ap.add_argument("--n", type=int, default=200)
args = ap.parse_args()
cfg = OmegaConf.load(Path(args.ckpt_dir) / "configs" / "config.yaml")
pre = instantiate(cfg.preprocessing.test, dataset_cfg=cfg.dataset, encoder_cfg=cfg.encoder, _recursive_=False)
raw = instantiate(cfg.dataset, split="test")
ds = GeoFMDataset(raw, pre)
n = min(args.n, len(ds))
idx = torch.linspace(0, len(ds) - 1, n).long().tolist()
acc = {}
for i in idx:
    for m, v in ds[i]["image"].items():  # (C, T, H, W)
        acc.setdefault(m, []).append(v.float().flatten(1))
bands = OmegaConf.to_container(cfg.encoder.input_bands) if "input_bands" in cfg.encoder else {}
print(f"{Path(args.ckpt_dir).name}: {n}/{len(ds)} test samples")
for m, chunks in acc.items():
    x = torch.cat(chunks, 1)
    names = bands.get(m, [str(c) for c in range(x.shape[0])])
    print(f"  {m}: band  mean    std     p0.1%    p99.9%   min      max")
    for c in range(x.shape[0]):
        xc = x[c]
        q = torch.quantile(xc[torch.randperm(xc.numel())[:2_000_000]], torch.tensor([0.001, 0.999]))
        flag = "  <--" if (abs(xc.mean()) > 2 or xc.std() > 3 or xc.std() < 0.2 or xc.abs().max() > 20) else ""
        print(f"     {str(names[c]) if c < len(names) else c:>5} {xc.mean():7.3f} {xc.std():7.3f} {q[0]:8.3f} {q[1]:8.3f} "
              f"{xc.min():8.3f} {xc.max():8.3f}{flag}")
