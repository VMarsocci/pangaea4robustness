#!/usr/bin/env python3
"""
AutoAttack (Croce & Hein, ICML 2020) evaluation for single-modality classification checkpoints.

Requires the official implementation, which isn't on PyPI under a plain `pip install autoattack`:
    uv pip install git+https://github.com/fra31/auto-attack

Scope limitation: AutoAttack's standard ensemble (APGD-CE, APGD-T, FAB-T, Square) is built around a
plain (N, C, H, W) -> (N, num_classes) classifier interface (APGD-T/FAB-T's loss functions assume a
single-label multi-class logit vector per sample). It does not extend to this repo's dense per-pixel
segmentation output, nor to multi-modality inputs (it attacks one tensor). For segmentation, use
APGD with restarts=5 (already implemented in pangaea/engine/adv_evaluator.py) as the closest
available hedge -- see ADVERSARIAL_README.md, "Known caveats". This script only accepts
single-modality classification checkpoints (e.g. encoder=dofa or encoder=resnet50_pretrained on
meurosat/EuroSAT) and will raise a clear error otherwise.

Usage:
    python run_autoattack.py --ckpt-dir /path/to/result_dir --epsilon 0.1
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
from pangaea.utils.utils import (  # noqa: E402
    get_best_model_ckpt_path,
    get_final_model_ckpt_path,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class _SingleModalityWrapper(torch.nn.Module):
    """Adapts pangaea's dict-of-modalities, (B,C,T,H,W) model interface to AutoAttack's plain
    (N,C,H,W) -> (N,num_classes) classifier interface. Only valid for single-modality models.

    AutoAttack clamps every iterate to [0, 1] (autopgd_base.py), but pangaea inputs are z-scored
    (NormalizeMeanStd), so feeding them directly made the clamp rewrite the image (realised Linf ~142 at
    eps=0.1). AutoAttack therefore runs on u = z / scale + 0.5, chosen so all u lie well inside [0, 1] and the
    clamp never binds, with eps_u = eps / scale; this wrapper maps u back to z before the model."""

    def __init__(self, model: torch.nn.Module, modality: str, scale: float = 1.0):
        super().__init__()
        self.model = model
        self.modality = modality
        self.scale = scale

    def to_u(self, z: torch.Tensor) -> torch.Tensor:
        return z / self.scale + 0.5

    def to_z(self, u: torch.Tensor) -> torch.Tensor:
        return (u - 0.5) * self.scale

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.model({self.modality: self.to_z(u).unsqueeze(2)})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run AutoAttack against a classification checkpoint.")
    p.add_argument("--ckpt-dir", required=True, help="Training result dir (contains configs/config.yaml + checkpoints)")
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--version", default="standard", choices=["standard", "rand", "plus"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--use-final-ckpt", action="store_true", help="Use the final checkpoint instead of the best one")
    p.add_argument("--limit", type=int, default=None, help="Evaluate only the first N test samples (debug/dry-run)")
    p.add_argument("--attacks", default=None,
                   help="Comma-separated subset of AutoAttack attacks (e.g. apgd-ce,apgd-dlr,square), run with the "
                        "settings of the standard version (APGD 1 restart x 100 iterations, Square 5000 queries). "
                        "Default: the full --version ensemble")
    p.add_argument("--log-name", default=None, help="Defaults to autoattack_eps<eps>_test.log inside ckpt-dir")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_dir = Path(args.ckpt_dir)
    cfg_path = ckpt_dir / "configs" / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Saved training config not found: {cfg_path}")
    cfg = OmegaConf.load(cfg_path)

    if "seg" in cfg.decoder._target_.lower():
        raise NotImplementedError(
            f"{cfg_path} is a segmentation checkpoint ({cfg.decoder._target_}). AutoAttack's "
            "components assume a (N, num_classes) classifier output and don't extend to dense "
            "per-pixel prediction here. Use APGD (restarts=5) via pangaea/engine/adv_evaluator.py "
            "instead -- see ADVERSARIAL_README.md."
        )

    try:
        from autoattack import AutoAttack
    except ImportError as e:
        raise ImportError(
            "AutoAttack isn't installed. It isn't on PyPI as a plain `autoattack` package -- run:\n"
            "  uv pip install git+https://github.com/fra31/auto-attack"
        ) from e

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    encoder = instantiate(cfg.encoder)
    encoder.load_encoder_weights(logger)
    modalities = list(encoder.input_bands.keys())
    if len(modalities) != 1:
        raise NotImplementedError(
            "AutoAttack's official implementation attacks a single plain image tensor; "
            f"{cfg_path} is multi-modal ({modalities}). Restrict to a single-modality "
            "classification checkpoint (e.g. encoder=dofa on meurosat/EuroSAT)."
        )
    modality = modalities[0]

    decoder = instantiate(cfg.decoder, encoder=encoder)
    decoder.to(device)
    decoder.eval()

    model_ckpt_path = (
        get_final_model_ckpt_path(ckpt_dir) if args.use_final_ckpt else get_best_model_ckpt_path(ckpt_dir)
    )
    if model_ckpt_path is None:
        raise ValueError(f"No checkpoint found in {ckpt_dir}")
    model_dict = torch.load(model_ckpt_path, map_location=device, weights_only=False)
    state_dict = model_dict["model"] if "model" in model_dict else model_dict
    decoder.load_state_dict(state_dict)
    logger.info(f"Loaded {Path(model_ckpt_path).name} for AutoAttack evaluation")

    preprocessor = instantiate(
        cfg.preprocessing.test, dataset_cfg=cfg.dataset, encoder_cfg=cfg.encoder, _recursive_=False
    )
    raw_dataset: RawGeoFMDataset = instantiate(cfg.dataset, split="test")
    dataset = GeoFMDataset(raw_dataset, preprocessor)
    collate_fn = get_collate_fn(modalities)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_fn)

    x_chunks, y_chunks = [], []
    n_loaded = 0
    for data in tqdm(loader, desc="Loading test set"):
        x_chunks.append(data["image"][modality][:, :, 0, :, :])  # (B,C,T,H,W) -> (B,C,H,W)
        y_chunks.append(data["target"])
        n_loaded += data["target"].shape[0]
        if args.limit is not None and n_loaded >= args.limit:
            break
    x_test = torch.cat(x_chunks, dim=0)
    y_test = torch.cat(y_chunks, dim=0)
    if args.limit is not None:
        x_test, y_test = x_test[: args.limit], y_test[: args.limit]
    logger.info(f"Loaded {x_test.shape[0]} test samples, shape={tuple(x_test.shape)}")

    # 4x the largest |z| keeps u in [0.375, 0.625] (plus eps_u), so the [0, 1] clamp never binds
    scale = float(4 * x_test.abs().max().item() + 1.0)
    wrapped_model = _SingleModalityWrapper(decoder, modality, scale).to(device).eval()
    u_test = wrapped_model.to_u(x_test)
    eps_u = args.epsilon / scale
    logger.info(f"z-range [{x_test.min():.3f}, {x_test.max():.3f}] -> u-range [{u_test.min():.4f}, {u_test.max():.4f}] "
                f"(scale={scale:.3f}); AutoAttack eps_u={eps_u:.6g} == eps={args.epsilon} in z-units. "
                "AutoAttack's own log reports perturbations in u-units (multiply by scale for z-units).")

    # Same bypass used by FGSM/IFGSM/etc. in adv_evaluator.py: forward passes are gated behind
    # `if not self.finetune: torch.no_grad()`, which would silently zero out AutoAttack's input
    # gradients for a frozen-encoder (finetune=false) checkpoint.
    original_finetune = getattr(decoder, "finetune", None)
    if original_finetune is not None:
        decoder.finetune = True

    def _batched_logits(u: torch.Tensor) -> torch.Tensor:
        # Unlike adversary.run_standard_evaluation() below (which already batches internally via
        # bs=args.batch_size), a plain wrapped_model(x_test) call has no batching at all -- pushing
        # the whole test set through a ViT in one forward pass OOMs on this 10GB MIG GPU well before
        # AutoAttack itself even starts. Chunk it the same way.
        chunks = []
        with torch.no_grad():
            for i in range(0, u.shape[0], args.batch_size):
                chunks.append(wrapped_model(u[i : i + args.batch_size].to(device)).cpu())
        return torch.cat(chunks, dim=0)

    log_path = ckpt_dir / (args.log_name or f"autoattack_eps{str(args.epsilon).replace('.', 'p')}_test.log")
    try:
        custom = [a.strip() for a in args.attacks.split(",")] if args.attacks else None
        adversary = AutoAttack(
            wrapped_model,
            norm="Linf",
            eps=eps_u,
            version="custom" if custom else args.version,
            attacks_to_run=custom or [],
            device=device,
            log_path=str(log_path),
        )
        if custom:  # same per-attack settings as version="standard"
            adversary.apgd.n_restarts = 1
            adversary.apgd_targeted.n_restarts = 1
            adversary.fab.n_restarts = 1
            adversary.square.n_queries = 5000
            logger.info(f"AutoAttack custom subset: {custom}")

        clean_logits = _batched_logits(u_test)
        clean_acc = (clean_logits.argmax(1) == y_test).float().mean().item()
        logger.info(f"Clean accuracy: {clean_acc * 100:.2f}%")

        # Deliberately NOT .to(device) here: autoattack's run_standard_evaluation() already moves
        # each bs-sized slice to self.device internally (autoattack/autoattack.py, e.g.
        # `x = x_orig[start_idx:end_idx, :].clone().to(self.device)`). Passing an already-GPU
        # x_orig just means its own `x_adv = x_orig.clone().detach()` (a FULL-dataset-sized
        # persistent tensor kept alive for the whole run, not batched) ends up GPU-resident too --
        # for 1000 samples that's an extra ~5GB of idle memory on top of the actual per-batch
        # gradient computation, which is what OOM'd. Keeping x_test/y_test on CPU keeps that
        # bookkeeping in host RAM instead.
        u_adv = adversary.run_standard_evaluation(u_test, y_test, bs=args.batch_size)

        adv_logits = _batched_logits(u_adv)
        linf_z = (wrapped_model.to_z(u_adv) - x_test).abs().amax().item()
        logger.info(f"Realised max Linf perturbation in z-units: {linf_z:.5f} (budget {args.epsilon})")
        robust_acc = (adv_logits.argmax(1) == y_test).float().mean().item()
        logger.info(f"AutoAttack ({args.attacks or args.version}) robust accuracy @ eps={args.epsilon}: {robust_acc * 100:.2f}%")
        logger.info(f"Full AutoAttack log written to {log_path}")
    finally:
        if original_finetune is not None:
            decoder.finetune = original_finetune


if __name__ == "__main__":
    main()
