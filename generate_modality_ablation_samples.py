#!/usr/bin/env python3
"""
Standalone CLEAN modality/band-ablation sample generator -- companion to
generate_adversarial_samples.py, but with no attack involved at all.

Where the modality- and band-restricted attacks (generate_adversarial_samples.py --target-modality /
--target-bands) ask "how much does an ATTACK confined to one
modality/band-subset hurt", this script answers a different question: "how much does the model lose
by simply not HAVING a modality/band-subset available, with no attack at all". It zeros out every
band that isn't in --keep (no gradients, no model loaded) and caches the result in exactly the same
per-sample .pt format generate_adversarial_samples.py already produces, so the existing
`--config-name=test ckpt_dir=... adv_cache_dir=<output-dir>/test adv_ratio=1.0` evaluation path picks
it up unmodified -- no new eval code needed, only a new cache generator.

Usage:
    # optical-only ablation (SAR zeroed, no attack) -- Set-3 analog for DOFA segmentation
    python generate_modality_ablation_samples.py --ckpt-dir <DOFA_SEG_FT> --keep optical --split test

    # SAR-only ablation (optical zeroed, no attack)
    python generate_modality_ablation_samples.py --ckpt-dir <DOFA_SEG_FT> --keep sar --split test

    # RGB-only ablation (all other optical bands + any other modality zeroed, no attack) -- Set-5 analog
    python generate_modality_ablation_samples.py --ckpt-dir <DOFA_CLS_FT> --keep optical:B4,B3,B2 --split test

Output directory defaults to `<ckpt-dir>/adv_cache/clean_<keep-tag>_only/<split>/`.
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pangaea.datasets.base import GeoFMDataset, RawGeoFMDataset  # noqa: E402
from pangaea.utils.collate_fn import get_collate_fn  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute CLEAN (unattacked) modality/band-ablated samples.")
    p.add_argument("--ckpt-dir", required=True, help="Training result dir (contains configs/config.yaml)")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--output-dir", default=None, help="Defaults to <ckpt-dir>/adv_cache/clean_<keep-tag>_only/<split>")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="Only process the first N samples (debug/dry-run)")
    p.add_argument(
        "--keep",
        required=True,
        help="What survives in the cached sample; everything else is zeroed (no attack, no gradients). "
        "'MODALITY' keeps that whole modality and zeros every other modality entirely (e.g. 'optical' "
        "-> optical-only ablation). 'MODALITY:BAND1,BAND2,...' keeps only those bands within MODALITY "
        "and zeros every other band in it AND every other modality entirely (e.g. 'optical:B4,B3,B2' "
        "-> RGB-only ablation). Band names resolve against this checkpoint's own "
        "encoder.input_bands[MODALITY] order.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_dir = Path(args.ckpt_dir)
    cfg_path = ckpt_dir / "configs" / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Saved training config not found: {cfg_path}")
    cfg = OmegaConf.load(cfg_path)

    if args.split in ("train", "val"):
        limited_label_key = f"limited_label_{args.split}"
        limited_label = cfg.get(limited_label_key, 1)
        if 0 < limited_label < 1:
            raise NotImplementedError(
                f"{cfg_path} was trained with {limited_label_key}={limited_label} (a label-subset). "
                "This script caches by full raw-dataset index and does not yet replicate that subsetting."
            )

    modalities = list(OmegaConf.to_container(cfg.encoder.input_bands, resolve=True).keys())

    if ":" in args.keep:
        keep_modality, bands_str = args.keep.split(":", 1)
        keep_bands = bands_str.split(",")
    else:
        keep_modality, keep_bands = args.keep, None

    if keep_modality not in modalities:
        raise ValueError(f"--keep modality {keep_modality!r} not in this checkpoint's modalities {modalities}")

    keep_band_idx = None
    if keep_bands is not None:
        modality_bands = list(cfg.encoder.input_bands[keep_modality])
        missing = [b for b in keep_bands if b not in modality_bands]
        if missing:
            raise ValueError(f"--keep band(s) {missing} not found in {keep_modality!r}'s bands {modality_bands}")
        keep_band_idx = torch.tensor(sorted(modality_bands.index(b) for b in keep_bands), dtype=torch.long)
        logger.info(
            f"--keep={args.keep!r}: within {keep_modality!r} ({modality_bands}) only bands "
            f"{keep_bands} survive; every other band -- in this modality and any other -- is zeroed."
        )
    else:
        logger.info(f"--keep={args.keep!r}: only modality {keep_modality!r} survives; every other modality is zeroed.")

    preprocessor = instantiate(
        getattr(cfg.preprocessing, args.split),
        dataset_cfg=cfg.dataset,
        encoder_cfg=cfg.encoder,
        _recursive_=False,
    )
    raw_dataset: RawGeoFMDataset = instantiate(cfg.dataset, split=args.split)
    dataset = GeoFMDataset(raw_dataset, preprocessor)
    collate_fn = get_collate_fn(modalities)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
        collate_fn=collate_fn,
    )

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        tag = args.keep.replace(":", "_").replace(",", "-")
        output_dir = ckpt_dir / "adv_cache" / f"clean_{tag}_only" / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Writing cache to {output_dir}")

    processed = 0
    for batch_idx, data in enumerate(tqdm(loader, desc=f"Ablating ({args.split})")):
        image, target = data["image"], data["target"]

        masked = {}
        for k, v in image.items():
            if k != keep_modality:
                masked[k] = torch.zeros_like(v)
            elif keep_band_idx is not None:
                m = torch.zeros_like(v)
                m[:, keep_band_idx] = v[:, keep_band_idx]
                masked[k] = m
            else:
                masked[k] = v

        batch_size = target.shape[0]
        for i in range(batch_size):
            global_index = batch_idx * args.batch_size + i
            sample = {
                "image": {k: v[i].clone() for k, v in masked.items()},
                "target": target[i].clone(),
                "metadata": data["metadata"][i],
            }
            torch.save(sample, output_dir / f"{global_index:07d}.pt")

        processed += batch_size
        if args.limit is not None and processed >= args.limit:
            logger.info(f"Reached --limit {args.limit}, stopping.")
            break

    logger.info(f"Done: {processed} clean ablated samples written to {output_dir}")


if __name__ == "__main__":
    main()
