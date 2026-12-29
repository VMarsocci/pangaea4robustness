#!/usr/bin/env python3
"""
Standalone adversarial-sample generator.

Given a trained checkpoint (a ckpt_dir as produced by `pangaea/run.py --config-name=train`), crafts
adversarial versions of a dataset split using the same attack implementations as
`pangaea/engine/adv_evaluator.py` (via its `perform_attack` dispatcher), and caches them to disk --
one file per dataset index -- for reuse by:
  - adversarial training, via `pangaea.datasets.adversarial_cache.AdversarialMixDataset`
    (point `adv_cache_dir=<output-dir>` at a `--split train` cache)
  - black-box / cross-modal transfer-attack evaluation (a later `--split test` cache generated
    against a surrogate model's checkpoint, then loaded against a different target model)

Usage:
    python generate_adversarial_samples.py --ckpt-dir /path/to/result_dir --attack ifgsm --epsilon 0.1 \
        --split train

Output directory defaults to `<ckpt-dir>/adv_cache/<attack>_eps<eps>_mask<mask>/<split>/`, containing
one `{index:07d}.pt` file per dataset sample: `{"image": {modality: Tensor}, "target": Tensor}`,
already in final (preprocessed) form.
"""

import argparse
import logging
import math
import os
import sys
from pathlib import Path

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pangaea.datasets.base import GeoFMDataset, RawGeoFMDataset  # noqa: E402
from pangaea.engine.adv_evaluator import FP16_GRAD_SCALE, SlidingWindowModel, _GradScaleModel, perform_attack  # noqa: E402
from pangaea.engine.data_preprocessor import (  # noqa: E402
    BandFilter,
    BandPadding,
    ResizeToEncoder,
)
from pangaea.utils.collate_fn import get_collate_fn  # noqa: E402
from pangaea.utils.utils import (  # noqa: E402
    get_best_model_ckpt_path,
    get_final_model_ckpt_path,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

ATTACK_CHOICES = ["fgsm", "ifgsm", "mi-fgsm", "pgd", "apgd", "jsma"]


def _attack_with_amp(amp: str, model: torch.nn.Module, *attack_args, **attack_kw) -> dict[str, torch.Tensor]:
    """Runs perform_attack(attack_name, <model>, ...) in the requested crafting precision.

    fp32 (default): plain full-precision crafting.
    fp16: autocast to float16 with static gradient scaling at the logits (_GradScaleModel), exactly as the
    white-box evaluator does with ATTACK_AMP=fp16. Roughly halves activation memory; use it when fp32 does
    not fit on the GPU (e.g. CROMA-joint on Sen1Floods11 with a 10-12 GB card, together with
    SLIDING_CKPT_CHUNK). Never bf16: it measurably weakens the attacks.
    The returned adversarial images are always float32.
    """
    attack_name, *rest = attack_args
    if amp == "fp16":
        with torch.autocast("cuda", dtype=torch.float16):
            adv = perform_attack(attack_name, _GradScaleModel(model, FP16_GRAD_SCALE), *rest, **attack_kw)
    else:
        adv = perform_attack(attack_name, model, *rest, **attack_kw)
    return {k: v.float() for k, v in adv.items()}


def _tile_attack_sample(
    attack: str,
    model: torch.nn.Module,
    epsilon: float,
    mask_ratio: float,
    device: torch.device,
    image: dict[str, torch.Tensor],
    target: torch.Tensor,
    criterion,
    input_size: int,
    attack_kwargs: dict | None = None,
    perturb_mask: dict | None = None,
    amp: str = "fp32",
) -> dict[str, torch.Tensor]:
    """Attacks one sample whose spatial size doesn't match the encoder's fixed `input_size` (e.g. a
    segmentation test-split image at native resolution -- train-split samples are already cropped to
    `input_size` by RandomCropToEncoder, and classification samples are already resized to it by
    cls_resize, so this path is only exercised there). A plain forward pass would break any ViT-style
    encoder with fixed positional embeddings (e.g. DOFA: pos_embed sized for 224x224).

    The attack runs on the FULL image through SlidingWindowModel (same crop grid and logit averaging as the
    evaluator's sliding inference), so it optimises exactly the image that is cached and later scored.
    (Attacking each crop separately and averaging the adversarial crops back would weaken the perturbation
    wherever crops overlap.)

    `image` values and `target` are single-sample tensors (no batch dim): (C, T, H, W) / (H, W).
    Returns a full-resolution adversarial image dict in the same shape.
    """
    sliding = SlidingWindowModel(model, input_size)
    batch = {k: v.unsqueeze(0) for k, v in image.items()}
    adv = _attack_with_amp(amp, sliding, attack, epsilon, mask_ratio, device, batch, target.unsqueeze(0), criterion,
                           attack_kwargs, perturb_mask)
    return {k: v[0].detach() for k, v in adv.items()}


def _build_band_remap(surrogate_bands: dict, target_bands: dict, dataset_img_size: int):
    """Builds a callable that remaps a surrogate-native sample's image dict into a *different*
    target encoder's band space, for cross-architecture black-box transfer: a surrogate's
    cached adversarial image is in the surrogate's own band space (e.g. DOFA's 13 optical + 2 SAR
    bands), which generally isn't the shape a different target encoder expects (e.g. ResNet50's 3
    RGB bands only). Reuses pangaea.engine.data_preprocessor's BandFilter/BandPadding UNMODIFIED --
    the same classes the normal training/eval preprocessing pipeline already uses (see
    configs/preprocessing/*.yaml) -- rather than reimplementing band selection/padding here.

    Returns (transform, placeholder_keys):
      - If every modality/band the target needs is already present in the surrogate's own bands,
        `transform` is a BandFilter: selects+reorders the needed subset and cleanly drops any
        surrogate-only modality the target doesn't use (e.g. dropping SAR for an RGB-only target).
      - Otherwise `transform` is a BandPadding: zero-fills whatever the surrogate never captured
        (e.g. the extra optical bands / the whole SAR modality a 3-band RGB surrogate never touched)
        -- the same zero-padding semantics the normal pipeline already uses for bands a dataset
        lacks. `placeholder_keys` lists modalities wholly absent from the surrogate that must get an
        empty placeholder tensor injected into the per-sample image dict before calling `transform`
        (see call site) -- BandPadding.__call__ has a latent bug for a modality that's entirely
        missing from `data_bands` (indexes `data["image"]` with `()` instead of `[]`); pre-declaring
        it as present-but-empty routes it through the class's working partial-availability branch
        instead, without touching pangaea's code.
    """
    is_subset = all(
        k in surrogate_bands and all(b in surrogate_bands[k] for b in bands)
        for k, bands in target_bands.items()
    )
    meta = {
        "data_bands": {k: list(v) for k, v in surrogate_bands.items()},
        "encoder_bands": {k: list(v) for k, v in target_bands.items()},
    }
    if is_subset:
        return BandFilter(**meta), []

    placeholder_keys = [k for k in target_bands if k not in meta["data_bands"]]
    for k in placeholder_keys:
        meta["data_bands"][k] = []
    meta["data_img_size"] = dataset_img_size
    return BandPadding(**meta), placeholder_keys


def _build_spatial_remap(target_cfg) -> ResizeToEncoder | None:
    """Builds a callable that resizes a cached image to the TARGET checkpoint's fixed encoder
    input_size, for cross-architecture transfer where the two checkpoints' own preprocessing
    pipelines don't produce the same spatial size (e.g. classification: ResNet50's input_size is
    `${dataset.img_size}` -- so its own cache stays at the dataset's native size, e.g. 64x64 for
    EuroSAT -- while DOFA's is a fixed 224, so DOFA's fixed positional embeddings break on a
    ResNet50-crafted cache without this). Reuses pangaea.engine.data_preprocessor's ResizeToEncoder
    UNMODIFIED, same as the normal preprocessing.*.cls_resize pipeline already uses.

    Only applies when the TARGET's own test preprocessing pipeline actually resizes to a fixed size
    (detected by a "Resize" step in its preprocessor_cfg) -- segmentation's seg_default pipeline has
    no such step (both checkpoints evaluate at native resolution via sliding-window, see
    _tile_attack_sample), so this correctly returns None there rather than shrinking a full-resolution
    segmentation image down to a classification-style fixed crop.
    """
    steps = target_cfg.preprocessing.test.preprocessor_cfg
    if not any("resize" in step._target_.lower() for step in steps):
        return None
    return ResizeToEncoder(encoder_input_size=target_cfg.encoder.input_size)


def _band_std(dataset_cfg) -> dict[tuple[str, str], float]:
    """(modality, band) -> std used by NormalizeMeanStd for that band."""
    bands = OmegaConf.to_container(dataset_cfg.bands, resolve=True)
    std = OmegaConf.to_container(dataset_cfg.data_std, resolve=True)
    return {(m, b): float(s) for m in bands for b, s in zip(bands[m], std[m])}


class _CleanComposer:
    """--compose-onto-clean: builds the TARGET's own clean preprocessed sample at the same dataset index and
    adds the surrogate's perturbation delta = x_adv - x_clean (surrogate space) onto the bands the two encoders
    share; every other target band/modality keeps its clean value. Replaces BandPadding's zero-fill, which made
    the cached transfer input identical to the clean RGB-only ablation except for the perturbation.

    delta is rescaled from the surrogate's z-units to the target's (delta * std_sur / std_tgt; 1 when both use
    the same dataset statistics) and resized with the same interpolation as ResizeToEncoder when the spatial
    sizes differ (e.g. EuroSAT ResNet50 64 px -> DOFA 224 px)."""

    def __init__(self, sur_cfg, target_cfg, split: str):
        pre = instantiate(getattr(target_cfg.preprocessing, split), dataset_cfg=target_cfg.dataset,
                          encoder_cfg=target_cfg.encoder, _recursive_=False)
        self.dataset = GeoFMDataset(instantiate(target_cfg.dataset, split=split), pre)
        sur_bands = OmegaConf.to_container(sur_cfg.encoder.input_bands, resolve=True)
        tgt_bands = OmegaConf.to_container(target_cfg.encoder.input_bands, resolve=True)
        sur_std, tgt_std = _band_std(sur_cfg.dataset), _band_std(target_cfg.dataset)
        # (target modality, target band index) <- (surrogate modality, surrogate band index, scale)
        self.links = []
        for m, bands in tgt_bands.items():
            for ti, b in enumerate(bands):
                if m in sur_bands and b in sur_bands[m]:
                    self.links.append((m, ti, m, sur_bands[m].index(b), sur_std[(m, b)] / tgt_std[(m, b)]))
        if not self.links:
            raise ValueError(f"No shared bands between surrogate {sur_bands} and target {tgt_bands}")
        logger.info("--compose-onto-clean: perturbation added to target bands "
                    + ", ".join(f"{m}:{tgt_bands[m][ti]} (x{sc:.3g})" for m, ti, _, _, sc in self.links)
                    + "; all other target bands keep their clean values")

    def __call__(self, index: int, delta: dict[str, torch.Tensor], surrogate_target: torch.Tensor) -> dict:
        sample = self.dataset[index]
        if not torch.equal(sample["target"].cpu(), surrogate_target.cpu()):
            raise ValueError(f"Index {index}: target dataset label differs from the surrogate's -- index spaces "
                             "are misaligned, refusing to compose")
        image = {k: v.clone() for k, v in sample["image"].items()}
        for m, ti, sm, si, scale in self.links:
            d = delta[sm][si]  # (T, H, W)
            if d.shape[-2:] != image[m].shape[-2:]:
                d = TF.resize(d, list(image[m].shape[-2:]), interpolation=T.InterpolationMode.BILINEAR,
                              antialias=True)
            image[m][ti] = image[m][ti] + scale * d
        return {"image": image, "target": sample["target"], "metadata": sample["metadata"]}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute adversarial samples for a dataset split.")
    p.add_argument("--ckpt-dir", required=True, help="Training result dir (contains configs/config.yaml + checkpoints)")
    p.add_argument("--attack", required=True, choices=ATTACK_CHOICES)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument(
        "--attack-config",
        default=None,
        help="Optional configs/attack/<name>.yaml; its `kwargs` (alpha, steps, restarts, ...) are passed to the "
        "attack constructor. --epsilon/--mask-ratio given on the CLI still take precedence.",
    )
    p.add_argument("--mask-ratio", type=float, default=1.0)
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--use-final-ckpt", action="store_true", help="Use the final checkpoint instead of the best one")
    p.add_argument("--output-dir", default=None, help="Defaults to <ckpt-dir>/adv_cache/<attack>_eps<eps>_mask<mask>/<split>")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="Only process the first N samples (debug/dry-run)")
    p.add_argument(
        "--amp",
        default="fp32",
        choices=["fp32", "fp16"],
        help="Attack crafting precision. fp32 (default) for all cache-based results unless noted; fp16 "
        "(autocast + static gradient scaling, as the white-box evaluator's ATTACK_AMP=fp16) when fp32 does not "
        "fit in GPU memory. Never bf16 (weakens the attacks).",
    )
    p.add_argument(
        "--target-modality",
        default=None,
        help="If set, only this modality key (e.g. 'optical' or 'sar') is perturbed; gradients still "
        "flow through the full joint forward pass, but every other modality is reverted to its clean "
        "value before caching. Use for single-modality/cross-modal transfer experiments.",
    )
    p.add_argument(
        "--target-bands",
        default=None,
        help="'MODALITY:BAND1,BAND2,...' (e.g. 'optical:B4,B3,B2'). Band-level sibling of "
        "--target-modality: only the named bands within that modality are perturbed; every other "
        "band -- in this modality and any other -- is reverted to its clean value before caching. "
        "Gradients still flow through the full joint forward pass. Band names are resolved against "
        "this checkpoint's own encoder.input_bands[MODALITY] order. Mutually exclusive with "
        "--target-modality. Use for band-subset attack experiments (e.g. RGB-only against a "
        "multi-band encoder like DOFA).",
    )
    p.add_argument(
        "--target-ckpt-dir",
        default=None,
        help="If set, remaps the crafted adversarial image from this (surrogate) checkpoint's own "
        "band space into the given TARGET checkpoint's band space before caching (via BandFilter/ "
        "BandPadding, see _build_band_remap) -- for cross-architecture black-box transfer "
        "where surrogate and target encoders don't share the same input_bands (e.g. DOFA's 13 "
        "optical + 2 SAR vs ResNet50's 3 RGB bands only).",
    )
    p.add_argument(
        "--compose-onto-clean",
        action="store_true",
        help="With --target-ckpt-dir: instead of remapping the surrogate's adversarial image (which zero-fills "
        "every band the surrogate lacks), add the surrogate's perturbation onto the TARGET's own clean sample, "
        "so only the perturbation differs from clean. Use for controlled black-box transfer.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.target_modality is not None and args.target_bands is not None:
        raise ValueError("--target-modality and --target-bands are mutually exclusive")
    if args.compose_onto_clean and not args.target_ckpt_dir:
        raise ValueError("--compose-onto-clean requires --target-ckpt-dir")
    ckpt_dir = Path(args.ckpt_dir)
    cfg_path = ckpt_dir / "configs" / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Saved training config not found: {cfg_path}")
    cfg = OmegaConf.load(cfg_path)

    # limited_label_{train,val} subsetting isn't replicated here yet -- if a baseline was trained
    # with a subset, the raw-dataset index space used at train time and here would diverge, silently
    # misaligning cached files with the indices AdversarialMixDataset will look up. Fail loudly instead.
    if args.split in ("train", "val"):
        limited_label_key = f"limited_label_{args.split}"
        limited_label = cfg.get(limited_label_key, 1)
        if 0 < limited_label < 1:
            raise NotImplementedError(
                f"{cfg_path} was trained with {limited_label_key}={limited_label} (a label-subset). "
                "This script caches by full raw-dataset index and does not yet replicate that "
                "subsetting, which would misalign the cache with training-time indices. "
                "Extend this script with pangaea.utils.subset_sampler.get_subset_indices before "
                "using it against a subset-trained checkpoint."
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    encoder = instantiate(cfg.encoder)
    encoder.load_encoder_weights(logger)
    decoder = instantiate(cfg.decoder, encoder=encoder)
    decoder.to(device)
    decoder.eval()

    model_ckpt_path = (
        get_final_model_ckpt_path(ckpt_dir) if args.use_final_ckpt else get_best_model_ckpt_path(ckpt_dir)
    )
    if model_ckpt_path is None:
        raise ValueError(f"No checkpoint found in {ckpt_dir}")
    model_dict = torch.load(model_ckpt_path, map_location="cpu", weights_only=False)
    state_dict = model_dict["model"] if "model" in model_dict else model_dict
    decoder.load_state_dict(state_dict)
    del model_dict, state_dict
    logger.info(f"Loaded {Path(model_ckpt_path).name} for adversarial-sample generation")

    preprocessor = instantiate(
        getattr(cfg.preprocessing, args.split),
        dataset_cfg=cfg.dataset,
        encoder_cfg=cfg.encoder,
        _recursive_=False,
    )
    raw_dataset: RawGeoFMDataset = instantiate(cfg.dataset, split=args.split)
    dataset = GeoFMDataset(raw_dataset, preprocessor)

    modalities = list(encoder.input_bands.keys())
    collate_fn = get_collate_fn(modalities)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
        collate_fn=collate_fn,
    )

    criterion = instantiate(cfg.criterion)

    attack_kwargs = {}
    if args.attack_config:
        attack_kwargs = dict(OmegaConf.to_container(OmegaConf.load(args.attack_config), resolve=True).get("kwargs") or {})
    logger.info(f"Attack {args.attack}: eps={args.epsilon}, mask_ratio={args.mask_ratio}, kwargs={attack_kwargs}, amp={args.amp}, "
                f"sliding_ckpt_chunk={os.environ.get('SLIDING_CKPT_CHUNK', '0')}")

    band_remap, band_remap_placeholders, spatial_remap, composer = None, [], None, None
    if args.target_ckpt_dir:
        target_cfg_path = Path(args.target_ckpt_dir) / "configs" / "config.yaml"
        if not target_cfg_path.exists():
            raise FileNotFoundError(f"--target-ckpt-dir config not found: {target_cfg_path}")
        target_cfg = OmegaConf.load(target_cfg_path)
        surrogate_bands = OmegaConf.to_container(cfg.encoder.input_bands, resolve=True)
        target_bands = OmegaConf.to_container(target_cfg.encoder.input_bands, resolve=True)
        band_remap, band_remap_placeholders = _build_band_remap(
            surrogate_bands, target_bands, cfg.dataset.img_size
        )
        logger.info(
            f"--target-ckpt-dir set: remapping cached images from this checkpoint's bands "
            f"{surrogate_bands} into the target's bands {target_bands} "
            f"(using {type(band_remap).__name__})"
        )
        spatial_remap = _build_spatial_remap(target_cfg)
        if args.compose_onto_clean:
            composer = _CleanComposer(cfg, target_cfg, args.split)
            band_remap, band_remap_placeholders, spatial_remap = None, [], None
        if spatial_remap is not None:
            logger.info(
                f"--target-ckpt-dir set: also resizing to the target's encoder_input_size="
                f"{target_cfg.encoder.input_size} (its own preprocessing pipeline expects a fixed "
                f"size, unlike this checkpoint's)"
            )

    target_bands_modality, target_bands_revert_idx = None, None
    if args.target_bands is not None:
        if ":" not in args.target_bands:
            raise ValueError(f"--target-bands must be 'MODALITY:BAND1,BAND2,...', got {args.target_bands!r}")
        target_bands_modality, bands_str = args.target_bands.split(":", 1)
        keep_bands = bands_str.split(",")
        if target_bands_modality not in modalities:
            raise ValueError(
                f"--target-bands modality {target_bands_modality!r} not in this checkpoint's "
                f"modalities {modalities}"
            )
        modality_bands = list(cfg.encoder.input_bands[target_bands_modality])
        missing = [b for b in keep_bands if b not in modality_bands]
        if missing:
            raise ValueError(
                f"--target-bands names {missing} not found in modality {target_bands_modality!r}'s "
                f"bands {modality_bands}"
            )
        keep_idx = {modality_bands.index(b) for b in keep_bands}
        target_bands_revert_idx = [i for i in range(len(modality_bands)) if i not in keep_idx]
        logger.info(
            f"--target-bands set: only {keep_bands} of {target_bands_modality!r}'s bands "
            f"{modality_bands} will be perturbed (bands at indices {target_bands_revert_idx} "
            "reverted to clean, all other modalities reverted to clean)"
        )

    # Band/modality restriction is enforced INSIDE the attack (perform_attack's perturb_mask), so the attack
    # optimises the restricted threat model; the post-hoc revert further below is then a no-op kept as a guard.
    perturb_mask = None
    if args.target_modality is not None:
        if args.target_modality not in modalities:
            raise ValueError(f"--target-modality={args.target_modality!r} not in this model's modalities {modalities}")
        perturb_mask = {k: torch.zeros(()) for k in modalities if k != args.target_modality}
    elif target_bands_modality is not None:
        perturb_mask = {k: torch.zeros(()) for k in modalities if k != target_bands_modality}
        band_mask = torch.ones(len(modality_bands))
        band_mask[target_bands_revert_idx] = 0
        perturb_mask[target_bands_modality] = band_mask.view(1, -1, 1, 1, 1)
    if perturb_mask is not None:
        logger.info(f"Restricted attack (optimised under the restriction): perturb_mask="
                    f"{ {k: v.flatten().tolist() for k, v in perturb_mask.items()} }")

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        tag = f"{args.attack}_eps{args.epsilon}_mask{args.mask_ratio}".replace(".", "p").replace("-", "")
        output_dir = ckpt_dir / "adv_cache" / tag / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Writing cache to {output_dir}")

    processed = 0
    for batch_idx, data in enumerate(tqdm(loader, desc=f"Generating {args.attack} samples ({args.split})")):
        image, target = data["image"], data["target"]
        image = {k: v.to(device) for k, v in image.items()}
        target = target.to(device)

        encoder_input_size = getattr(encoder, "input_size", None)
        first_modality = next(iter(image))
        if encoder_input_size is not None and image[first_modality].shape[-1] != encoder_input_size:
            # Native-resolution sample (e.g. segmentation test split, no crop/resize in preprocessing)
            # larger than the encoder's fixed input_size -- tile+stitch per sample instead of a single
            # direct forward pass, which would break ViT encoders with fixed positional embeddings.
            adv_images = {k: [] for k in image}
            for i in range(target.shape[0]):
                sample_image = {k: v[i] for k, v in image.items()}
                merged = _tile_attack_sample(
                    args.attack, decoder, args.epsilon, args.mask_ratio, device,
                    sample_image, target[i], criterion, encoder_input_size, attack_kwargs, perturb_mask,
                    amp=args.amp,
                )
                for k in adv_images:
                    adv_images[k].append(merged[k])
            adv_images = {k: torch.stack(v, dim=0) for k, v in adv_images.items()}
        else:
            adv_images = _attack_with_amp(
                args.amp, decoder, args.attack, args.epsilon, args.mask_ratio, device, image, target, criterion,
                attack_kwargs, perturb_mask,
            )

        if args.target_modality is not None:
            if args.target_modality not in adv_images:
                raise ValueError(
                    f"--target-modality={args.target_modality!r} not in this model's modalities "
                    f"{list(adv_images.keys())}"
                )
            for k in adv_images:
                if k != args.target_modality:
                    adv_images[k] = image[k]

        if target_bands_modality is not None:
            for k in adv_images:
                if k != target_bands_modality:
                    adv_images[k] = image[k]
                elif target_bands_revert_idx:
                    adv_images[k] = adv_images[k].clone()
                    adv_images[k][:, target_bands_revert_idx] = image[k][:, target_bands_revert_idx]

        batch_size = target.shape[0]
        for i in range(batch_size):
            global_index = batch_idx * args.batch_size + i
            if composer is not None:
                delta = {k: (adv_images[k][i] - image[k][i]).detach().cpu() for k in adv_images}
                torch.save(composer(global_index, delta, target[i]), output_dir / f"{global_index:07d}.pt")
                continue
            sample_image = {k: v[i].detach().cpu() for k, v in adv_images.items()}
            if spatial_remap is not None:
                sample_image = spatial_remap({"image": sample_image})["image"]
            if band_remap is not None:
                # Placeholder for any modality the target needs but the surrogate never captured at
                # all (e.g. SAR for a ResNet50 surrogate) -- see _build_band_remap's docstring.
                for k in band_remap_placeholders:
                    ref = next(iter(sample_image.values()))
                    sample_image[k] = torch.zeros((0,) + tuple(ref.shape[1:]), dtype=ref.dtype)
                sample_image = band_remap({"image": sample_image})["image"]
            sample = {
                "image": sample_image,
                "target": target[i].detach().cpu(),
                "metadata": data["metadata"][i],
            }
            torch.save(sample, output_dir / f"{global_index:07d}.pt")

        processed += batch_size
        if args.limit is not None and processed >= args.limit:
            logger.info(f"Reached --limit {args.limit}, stopping.")
            break

    logger.info(f"Done: {processed} adversarial samples written to {output_dir}")


if __name__ == "__main__":
    main()
