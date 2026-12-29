#!/usr/bin/env python3
"""One-off visualization: for the DOFA classification checkpoint (EuroSAT) and the DOFA segmentation
checkpoint (Sen1Floods11), grab 3 candidate test samples per task, craft all 5 attacks
(fgsm/ifgsm/mi-fgsm/pgd/apgd, eps=0.1 -- the budget used throughout the paper)
against each, and render three views per sample:
  1. clean vs. each attack, side by side (input space)
  2. the raw input perturbation magnitude (input space) -- kept for reference, but see caveat below
  3. "damage": what the attack actually did to the *prediction*, not the input -- a true-class
     probability bar chart for classification, a correct/flipped/still-wrong flip map for segmentation
Plus a separate per-sample trajectory plot: mean probability assigned to the true class vs. attack
progress (fraction of gradient steps used), one line per attack.

Caveat baked into this script's design (from qualitative review of an earlier version): raw input
perturbation magnitude is NOT a proxy for how damaging an attack is -- e.g. APGD is consistently the
most damaging attack in the eval tables despite not maximizing pixel-level change (it spends its
epsilon budget more efficiently via adaptive step search, rather than saturating every pixel like
single-step FGSM does). Views 3 and the trajectory plot exist to show damage directly instead.

Not part of the experiment pipeline -- a quick qualitative sanity check, run read-only against
already-trained Set-0 checkpoints while the real pipeline continues in the background.
"""

import copy
import os
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from generate_adversarial_samples import _tile_attack_sample  # noqa: E402
from pangaea.datasets.base import GeoFMDataset  # noqa: E402
import pangaea.engine.adv_evaluator as adv_evaluator  # noqa: E402
from pangaea.engine.adv_evaluator import perform_attack  # noqa: E402
from pangaea.utils.utils import get_best_model_ckpt_path  # noqa: E402

# Figure typography -- sized for legibility at paper size
# (titles, legends and tick labels were too small; the seg flip-map legend was also clipped).
FS_SUPTITLE = 16
FS_ROWLABEL = 15
FS_PANEL_TITLE = 11        # per-panel titles; "(FLIPPED)" goes on its own line so long class names don't collide
FS_PANEL_TITLE_SM = 11
FS_AXIS = 14
FS_TICK = 12
FS_LEGEND = 13
FS_BARTEXT = 12

ATTACKS = ["fgsm", "ifgsm", "mi-fgsm", "pgd", "apgd"]
# Total loss/grad evaluations each attack performs at these defaults (adv_evaluator.py), used to
# normalize the trajectory plot's x-axis onto a shared [0, 1] "fraction of attack budget used" scale.
ATTACK_STEPS = {"fgsm": 1, "ifgsm": 20, "mi-fgsm": 20, "pgd": 20, "apgd": 100}  # APGD-CE: 1 restart x 100 iterations
EPSILON = 0.1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Run directories of the two checkpoints shown in the paper figures (DOFA fine-tuned on EuroSAT and on Sen1Floods11);
# override with CLS_CKPT=... SEG_CKPT=... to render your own.
CLS_CKPT = os.environ.get("CLS_CKPT", "results/20260807_160143_8d7c5e_dofa_cls_linear_meurosat")
SEG_CKPT = os.environ.get("SEG_CKPT", "results/20260807_181004_3c6a2d_dofa_seg_upernet_sen1floods11")

# 3 candidate samples per dataset, spread across classes / flood-fraction so the best one can be
# picked -- indices chosen by inspecting labels/mask coverage ahead of time (see conversation).
CLS_SAMPLES = [3, 300, 900, 320]  # Highway, Industrial, Residential; 320 = Residential w/ graded collapse across attacks
SEG_SAMPLES = [12, 33, 60]  # flood fraction ~0.44, ~0.46, ~0.17

FLIP_COLORS = ["#dcdcdc", "#d62728", "#1f77b4", "#4d4d4d", "#ffffff"]
FLIP_LABELS = ["still correct", "flipped WRONG (damage)", "flipped right (rare)", "still wrong", "no data"]


class TrackedLoss:
    """Wraps a real criterion so every loss_fn(outputs, labels) call made *inside* an unmodified
    attack loop (adv_evaluator.py) is also logged, without changing what value is returned or how
    gradients flow -- the attack itself is byte-for-byte the same computation as the real eval
    pipeline. Records, per call: the loss value and the mean softmax probability assigned to the
    true class (over valid pixels, for segmentation).

    Build it with make_tracked_loss(): the tracker is a shallow copy of the criterion whose class is a
    subclass of the criterion's class, so the isinstance(loss_fn, nn.CrossEntropyLoss / nn.BCEWithLogitsLoss)
    checks in adv_evaluator.py (per-sample loss, lowest-accuracy iterate for segmentation, misclassified
    iterate for APGD) take exactly the branch they take for the real criterion."""

    def forward(self, outputs, labels):
        loss = self.criterion(outputs, labels)
        self.record(outputs, labels, loss)
        return loss

    def record(self, outputs, labels, loss):
        with torch.no_grad():
            probs = torch.softmax(outputs.float(), dim=1)
            if labels.ndim == 1:  # classification: (N,)
                true_probs = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
                mean_true_prob = true_probs.mean().item()
            else:  # segmentation: (N, H, W)
                valid = labels != self.track_ignore_index if self.track_ignore_index is not None else torch.ones_like(labels, dtype=torch.bool)
                safe_labels = labels.clone()
                safe_labels[~valid] = 0
                true_probs = probs.gather(1, safe_labels.unsqueeze(1)).squeeze(1)
                true_probs = true_probs[valid]
                mean_true_prob = true_probs.mean().item() if true_probs.numel() > 0 else float("nan")
        self.history.append((loss.detach().mean().item(), mean_true_prob))


def make_tracked_loss(criterion, ignore_index=None):
    tracker = copy.copy(criterion)
    tracker.__class__ = type(f"Tracked{type(criterion).__name__}", (TrackedLoss, type(criterion)), {})
    object.__setattr__(tracker, "criterion", criterion)  # not a registered submodule (copy.copy shares _modules)
    tracker.track_ignore_index = ignore_index
    tracker.history = []  # list of (loss, mean_true_class_prob)
    return tracker


# PGD and APGD do not call loss_fn(outputs, labels): they take a per-sample loss from
# adv_evaluator._per_sample_loss (best-iterate bookkeeping), which only knows the real criterion types.
# Unwrap TrackedLoss there and record the call too, so those attacks are tracked as well. The value
# returned (and so every gradient) is exactly what the unwrapped criterion gives.
_orig_per_sample_loss = adv_evaluator._per_sample_loss


def _tracked_per_sample_loss(outputs, labels, loss_fn):
    if isinstance(loss_fn, TrackedLoss):
        loss = _orig_per_sample_loss(outputs, labels, loss_fn.criterion)
        loss_fn.record(outputs, labels, loss)
        return loss
    return _orig_per_sample_loss(outputs, labels, loss_fn)


adv_evaluator._per_sample_loss = _tracked_per_sample_loss


def load_model(ckpt_dir: str):
    ckpt_dir = Path(ckpt_dir)
    cfg = OmegaConf.load(ckpt_dir / "configs" / "config.yaml")

    encoder = instantiate(cfg.encoder)
    encoder.load_encoder_weights(print)
    decoder = instantiate(cfg.decoder, encoder=encoder)
    decoder.to(DEVICE)
    decoder.eval()

    state = torch.load(get_best_model_ckpt_path(ckpt_dir), map_location="cpu", weights_only=False)  # CPU, as in 30ff30f
    decoder.load_state_dict(state["model"] if "model" in state else state)

    preprocessor = instantiate(cfg.preprocessing.test, dataset_cfg=cfg.dataset, encoder_cfg=cfg.encoder, _recursive_=False)
    raw_dataset = instantiate(cfg.dataset, split="test")
    dataset = GeoFMDataset(raw_dataset, preprocessor)
    return decoder, dataset, cfg


def load_sample(dataset, sample_idx: int):
    sample = dataset[sample_idx]
    image = {k: v.unsqueeze(0).to(DEVICE) for k, v in sample["image"].items()}
    target = sample["target"].unsqueeze(0).to(DEVICE)
    return image, target


def craft_all_attacks(decoder, image, target, criterion, input_size, ignore_index=None):
    """Returns (adv_images, histories): adv_images[attack] is the crafted image dict (as before);
    histories[attack] is that attack's TrackedLoss.history (see class docstring)."""
    first_key = next(iter(image))
    native = image[first_key].shape[-1] != input_size
    results, histories = {}, {}
    for attack in ATTACKS:
        tracker = make_tracked_loss(criterion, ignore_index=ignore_index)
        # Crafted in full fp32 (no autocast): bf16 autocast weakens the attacks; only a few images here,
        # so fp32 is cheap.
        if native:
            merged = _tile_attack_sample(
                attack, decoder, EPSILON, 1.0, DEVICE,
                {k: v[0] for k, v in image.items()}, target[0], tracker, input_size,
            )
            results[attack] = {k: v.unsqueeze(0) for k, v in merged.items()}
        else:
            results[attack] = perform_attack(attack, decoder, EPSILON, 1.0, DEVICE, image, target, tracker)
        histories[attack] = tracker.history
        torch.cuda.empty_cache()
    return results, histories


def tile_predict(decoder, image, input_size):
    """Plain (no-attack) tiled forward pass over a full-resolution image -- same crop grid as
    _tile_attack_sample / adv_evaluator.sliding_adversarial_inference, but just inference, used to
    get a full-resolution predicted mask for images larger than the encoder's fixed input_size."""
    img_key = next(iter(image))
    _, _, _, height, width = image[img_key].shape
    h_crops = int(math.ceil(height / input_size))
    w_crops = int(math.ceil(width / input_size))
    h_grid = torch.linspace(0, height - input_size, h_crops).round().long()
    w_grid = torch.linspace(0, width - input_size, w_crops).round().long()

    logits_sum, count = None, torch.zeros((height, width), device=DEVICE)
    for i in range(h_crops):
        for j in range(w_crops):
            h0, w0 = h_grid[i].item(), w_grid[j].item()
            crop = {k: v[:, :, :, h0:h0 + input_size, w0:w0 + input_size] for k, v in image.items()}
            with torch.no_grad():  # fp32 scoring, consistent with the fp32 crafting above
                out = decoder(crop, output_shape=(input_size, input_size)).float()
            if logits_sum is None:
                logits_sum = torch.zeros((1, out.shape[1], height, width), device=DEVICE)
            logits_sum[:, :, h0:h0 + input_size, w0:w0 + input_size] += out
            count[h0:h0 + input_size, w0:w0 + input_size] += 1
    return logits_sum / count.clamp(min=1)


def mean_true_class_prob(logits: torch.Tensor, target: torch.Tensor, ignore_index) -> float:
    """logits: (1, C, H, W) or (1, C); target: (1, H, W) or (1,) int labels. Mirrors the calc inside
    TrackedLoss, used here for a clean (no-attack) forward pass."""
    with torch.no_grad():
        probs = torch.softmax(logits.float(), dim=1)
        if target.ndim == 1:
            return probs[0, target.item()].item()
        valid = target != ignore_index if ignore_index is not None else torch.ones_like(target, dtype=torch.bool)
        safe_target = target.clone()
        safe_target[~valid] = 0
        true_probs = probs.gather(1, safe_target.unsqueeze(1)).squeeze(1)[valid]
        return true_probs.mean().item() if true_probs.numel() > 0 else float("nan")


def flip_map(pred_clean: np.ndarray, pred_adv: np.ndarray, target: np.ndarray, ignore_index) -> np.ndarray:
    """Categorizes each pixel: 0 still correct, 1 flipped to wrong (the actual damage), 2 flipped to
    right (rare), 3 still wrong, 4 no-data. This is the metric the paper reports (IoU/F1), made
    spatial -- unlike the input diff map, it's a direct readout of what the attack broke."""
    valid = target != ignore_index if ignore_index is not None else np.ones_like(target, dtype=bool)
    correct_clean = (pred_clean == target) & valid
    correct_adv = (pred_adv == target) & valid
    cat = np.zeros_like(target, dtype=np.uint8)
    cat[correct_clean & ~correct_adv] = 1
    cat[~correct_clean & correct_adv] = 2
    cat[~correct_clean & ~correct_adv] = 3
    cat[~valid] = 4
    return cat


def to_rgb(img_tensor: torch.Tensor, band_names: list[str]) -> np.ndarray:
    """img_tensor: (C, T, H, W) normalized optical tensor -> (H, W, 3) uint8 for display."""
    r, g, b = band_names.index("B4"), band_names.index("B3"), band_names.index("B2")
    rgb = img_tensor[[r, g, b], 0].detach().cpu().float().numpy()  # (3, H, W)
    lo, hi = np.percentile(rgb, 1), np.percentile(rgb, 99)
    rgb = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)
    return np.transpose(rgb, (1, 2, 0))


def diff_map(clean: torch.Tensor, adv: torch.Tensor) -> np.ndarray:
    """L2 norm of the perturbation across ALL bands of one modality -- input-space magnitude only;
    see module docstring for why this doesn't track actual damage."""
    diff = (adv - clean).detach().cpu().float()
    return torch.linalg.vector_norm(diff, dim=0)[0].numpy()


def make_trajectory_figure(histories: dict, clean_prob: float, title: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(ATTACKS)))
    for attack, color in zip(ATTACKS, colors):
        vals = [p for _, p in histories[attack]]
        n = len(vals)  # includes the appended true-final-image point, so n-1 is the real step count
        xs = [i / (n - 1) for i in range(n)]
        ax.plot(xs, vals, color=color, label=f"{attack} ({ATTACK_STEPS[attack]} steps)", marker="o", markersize=3, linewidth=1.5)
        ax.scatter([xs[-1]], [vals[-1]], color=color, marker="*", s=110, zorder=4, edgecolors="black", linewidths=0.5)
    ax.axhline(clean_prob, color="black", linestyle="--", linewidth=1, label="clean (unattacked)")
    all_vals = [p for h in histories.values() for _, p in h] + [clean_prob]
    lo, hi = min(all_vals), max(all_vals)
    pad = max((hi - lo) * 0.08, 0.01)
    ax.set_ylim(max(0, lo - pad), min(1.02, hi + pad))
    ax.set_xlabel("fraction of attack's gradient-step budget used", fontsize=FS_AXIS)
    ax.set_ylabel("mean probability assigned to true class", fontsize=FS_AXIS)
    ax.tick_params(labelsize=FS_TICK)
    ax.set_title(title.replace(" -- ", "\n"), fontsize=FS_AXIS)  # two lines: the one-line title was clipped
    ax.legend(fontsize=FS_LEGEND - 2, loc="upper right")
    ax.grid(alpha=0.25)
    fig.text(
        0.01, 0.01,
        "x-axis is normalized per attack -- APGD uses 100 steps, ifgsm/mi-fgsm/pgd 20, fgsm 1, so budgets\n"
        "differ. Star = the adversarial image the attack returns (the last iterate; the best iterate for\n"
        "pgd/apgd), evaluated separately since each loop logs the loss before its own update.",
        fontsize=9, color="gray",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def _to_cpu(image: dict) -> dict:
    return {k: v.detach().cpu() for k, v in image.items()}


def prep_cls(decoder, dataset, cfg, sample_idx: int) -> dict:
    """Runs everything that needs the classification model (craft attacks, clean/adv forward passes,
    input-space diff maps) and returns a plain-data bundle for render_cls. Split from rendering so
    the diff colorbar can share one scale with the segmentation figure (see main)."""
    bands = list(cfg.encoder.input_bands.optical)
    class_names = list(cfg.dataset.classes)
    image, target = load_sample(dataset, sample_idx)
    true_idx = int(target.item())
    criterion = instantiate(cfg.criterion)
    attacks, histories = craft_all_attacks(decoder, image, target, criterion, cfg.encoder.input_size)

    with torch.no_grad():
        probs_clean = torch.softmax(decoder(image).float(), dim=1)[0]
    pred_clean = probs_clean.argmax().item()
    p_true_clean = probs_clean[true_idx].item()

    preds_adv, p_true_adv = {}, {}
    for attack in ATTACKS:
        with torch.no_grad():
            probs_adv = torch.softmax(decoder(attacks[attack]).float(), dim=1)[0]
        preds_adv[attack] = probs_adv.argmax().item()
        p_true_adv[attack] = probs_adv[true_idx].item()
        # each attack's internal loop logs loss/prob BEFORE that step's update is applied, so the
        # last history entry is the pre-final-step state, not the actually-returned image -- append
        # the real endpoint so the trajectory plot doesn't understate the final damage (e.g. FGSM's
        # single logged point is essentially the clean image, not the attacked one).
        histories[attack].append((float("nan"), p_true_adv[attack]))

    diffs = {a: diff_map(image["optical"][0], attacks[a]["optical"][0]) for a in ATTACKS}
    return dict(
        sample_idx=sample_idx, bands=bands, class_names=class_names, true_idx=true_idx,
        image=_to_cpu(image), attacks={a: _to_cpu(attacks[a]) for a in ATTACKS},
        pred_clean=pred_clean, p_true_clean=p_true_clean,
        preds_adv=preds_adv, p_true_adv=p_true_adv, histories=histories,
        diffs=diffs, vmax=float(max(d.max() for d in diffs.values())),
    )


def render_cls(d: dict, shared_vmax: float, out_dir: Path):
    bands, class_names, true_idx = d["bands"], d["class_names"], d["true_idx"]
    image, attacks, diffs = d["image"], d["attacks"], d["diffs"]
    pred_clean, preds_adv = d["pred_clean"], d["preds_adv"]
    sample_idx = d["sample_idx"]

    ncols = 1 + len(ATTACKS)
    fig = plt.figure(figsize=(3 * ncols + 1.6, 10.2))
    gs = fig.add_gridspec(3, ncols + 1, width_ratios=[1] * ncols + [0.09], height_ratios=[1, 1, 0.85], wspace=0.08, hspace=0.6)

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(to_rgb(image["optical"][0], bands))
    ax.set_title(f"Clean\npred: {class_names[pred_clean]}", fontsize=FS_PANEL_TITLE)
    ax.axis("off")
    for i, attack in enumerate(ATTACKS):
        ax = fig.add_subplot(gs[0, i + 1])
        ax.imshow(to_rgb(attacks[attack]["optical"][0], bands))
        pred_name = class_names[preds_adv[attack]]
        flipped = preds_adv[attack] != pred_clean
        ax.set_title(f"{attack}\npred: {pred_name}{chr(10) + '(FLIPPED)' if flipped else ''}", fontsize=FS_PANEL_TITLE, color="crimson" if flipped else "black")
        ax.axis("off")

    fig.add_subplot(gs[1, 0]).axis("off")
    diff_im = None
    for i, attack in enumerate(ATTACKS):
        ax = fig.add_subplot(gs[1, i + 1])
        diff_im = ax.imshow(diffs[attack], cmap="inferno", vmin=0, vmax=shared_vmax)
        ax.set_title(f"|{attack} - clean| (L2, all bands)", fontsize=FS_PANEL_TITLE_SM)
        ax.axis("off")
    cax = fig.add_subplot(gs[1, ncols])
    cb = fig.colorbar(diff_im, cax=cax)
    cb.set_label("perturbation magnitude", fontsize=FS_AXIS)
    cb.ax.tick_params(labelsize=FS_TICK)

    ax = fig.add_subplot(gs[2, :])
    bar_labels = ["clean"] + ATTACKS
    bar_vals = [d["p_true_clean"]] + [d["p_true_adv"][a] for a in ATTACKS]
    bar_colors = ["#4d4d4d"] + ["#2ca02c" if preds_adv[a] == pred_clean else "#d62728" for a in ATTACKS]
    bars = ax.bar(bar_labels, bar_vals, color=bar_colors)
    for b, v in zip(bars, bar_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=FS_BARTEXT)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel(f"P(true class = {class_names[true_idx]})", fontsize=FS_AXIS)
    ax.tick_params(labelsize=FS_TICK)
    ax.set_title("Damage: probability assigned to the true class (output space, not input pixels)", fontsize=FS_PANEL_TITLE)
    legend_handles = [Patch(color="#2ca02c", label="prediction still correct"), Patch(color="#d62728", label="prediction flipped")]
    ax.legend(handles=legend_handles, fontsize=FS_LEGEND, loc="upper right")

    fig.text(0.012, 0.80, "Attacks", rotation=90, va="center", fontsize=FS_ROWLABEL, fontweight="bold")
    fig.text(0.012, 0.47, "Diff", rotation=90, va="center", fontsize=FS_ROWLABEL, fontweight="bold")
    fig.text(0.012, 0.14, "Damage", rotation=90, va="center", fontsize=FS_ROWLABEL, fontweight="bold")
    fig.suptitle(
        f"DOFA -- classification (EuroSAT, test idx {sample_idx}, true class: {class_names[true_idx]}) -- eps={EPSILON}",
        fontsize=FS_SUPTITLE, y=0.985,
    )
    fig.subplots_adjust(left=0.075, right=0.93, top=0.88, bottom=0.05)
    out_path = out_dir / f"attack_visualization_cls_{sample_idx}.pdf"
    # vector PDF: text/axes stay sharp at any zoom, only the imshow rasters carry a dpi -- 200 keeps
    # the diff maps crisp while the file stays a fraction of the old 400-dpi PNG.
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_path}")

    make_trajectory_figure(
        d["histories"], d["p_true_clean"],
        f"DOFA classification (EuroSAT idx {sample_idx}, true class: {class_names[true_idx]}) -- damage vs. attack progress",
        out_dir / f"attack_visualization_cls_{sample_idx}_trajectory.png",
    )


def prep_seg(decoder, dataset, cfg, sample_idx: int) -> dict:
    """Segmentation counterpart of prep_cls: craft attacks, run tiled clean/adv inference, build the
    flip maps and input-space diff maps, and return a plain-data bundle for render_seg."""
    bands = list(cfg.encoder.input_bands.optical)
    ignore_index = int(cfg.dataset.ignore_index)
    image, target = load_sample(dataset, sample_idx)
    criterion = instantiate(cfg.criterion)
    input_size = cfg.encoder.input_size
    attacks, histories = craft_all_attacks(decoder, image, target, criterion, input_size, ignore_index=ignore_index)

    diffs = {a: diff_map(image["optical"][0], attacks[a]["optical"][0]) for a in ATTACKS}

    target_np = target[0].detach().cpu().numpy()
    clean_logits = tile_predict(decoder, image, input_size)
    pred_clean_np = clean_logits.argmax(dim=1)[0].detach().cpu().numpy()
    p_true_clean = mean_true_class_prob(clean_logits, target, ignore_index)
    adv_logits = {a: tile_predict(decoder, attacks[a], input_size) for a in ATTACKS}
    pred_adv_np = {a: adv_logits[a].argmax(dim=1)[0].detach().cpu().numpy() for a in ATTACKS}
    flips = {a: flip_map(pred_clean_np, pred_adv_np[a], target_np, ignore_index) for a in ATTACKS}
    damage_pct = {a: 100.0 * (flips[a] == 1).sum() / max((target_np != ignore_index).sum(), 1) for a in ATTACKS}
    # see prep_cls comment: append the real post-attack endpoint, since each attack's last logged
    # history entry is the pre-final-step state rather than the actually-returned image.
    for a in ATTACKS:
        histories[a].append((float("nan"), mean_true_class_prob(adv_logits[a], target, ignore_index)))

    return dict(
        sample_idx=sample_idx, bands=bands,
        image=_to_cpu(image), attacks={a: _to_cpu(attacks[a]) for a in ATTACKS},
        diffs=diffs, vmax=float(max(d.max() for d in diffs.values())),
        target_np=target_np, pred_clean_np=pred_clean_np, flips=flips, damage_pct=damage_pct,
        p_true_clean=p_true_clean, histories=histories,
        flood_frac=float((target_np == 1).mean()),
    )


def render_seg(d: dict, shared_vmax: float, out_dir: Path):
    bands, image, attacks, diffs = d["bands"], d["image"], d["attacks"], d["diffs"]
    target_np, pred_clean_np = d["target_np"], d["pred_clean_np"]
    flips, damage_pct = d["flips"], d["damage_pct"]
    sample_idx, flood_frac = d["sample_idx"], d["flood_frac"]

    ncols = 2 + len(ATTACKS)  # clean + 5 attacks + gt mask
    # extra trailing columns: a thin one for the diff colorbar and a wide one for the flip-map
    # legend (the legend used to share the colorbar's sliver of a column and got clipped).
    fig = plt.figure(figsize=(3 * ncols + 6.0, 9.6))
    gs = fig.add_gridspec(
        3, ncols + 2, width_ratios=[1] * ncols + [0.08, 1.25],
        height_ratios=[1, 1, 1], wspace=0.08, hspace=0.4,
    )

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(to_rgb(image["optical"][0], bands))
    ax.set_title("Clean", fontsize=FS_PANEL_TITLE)
    ax.axis("off")
    for i, attack in enumerate(ATTACKS):
        ax = fig.add_subplot(gs[0, i + 1])
        ax.imshow(to_rgb(attacks[attack]["optical"][0], bands))
        ax.set_title(attack, fontsize=FS_PANEL_TITLE)
        ax.axis("off")
    ax = fig.add_subplot(gs[0, len(ATTACKS) + 1])
    ax.imshow(target_np, cmap="Blues", vmin=0, vmax=1)
    ax.set_title("Ground-truth\n(flood mask)", fontsize=FS_PANEL_TITLE)
    ax.axis("off")

    fig.add_subplot(gs[1, 0]).axis("off")
    diff_im = None
    for i, attack in enumerate(ATTACKS):
        ax = fig.add_subplot(gs[1, i + 1])
        diff_im = ax.imshow(diffs[attack], cmap="inferno", vmin=0, vmax=shared_vmax)
        ax.set_title(f"|{attack} - clean| (L2, all bands)", fontsize=FS_PANEL_TITLE_SM)
        ax.axis("off")
    fig.add_subplot(gs[1, len(ATTACKS) + 1]).axis("off")
    cax = fig.add_subplot(gs[1, ncols])
    cb = fig.colorbar(diff_im, cax=cax)
    cb.set_label("perturbation magnitude", fontsize=FS_AXIS)
    cb.ax.tick_params(labelsize=FS_TICK)

    flip_cmap = mcolors.ListedColormap(FLIP_COLORS)
    ax = fig.add_subplot(gs[2, 0])
    ax.imshow(pred_clean_np, cmap="Blues", vmin=0, vmax=1)
    ax.set_title("Clean prediction", fontsize=FS_PANEL_TITLE_SM)
    ax.axis("off")
    for i, attack in enumerate(ATTACKS):
        ax = fig.add_subplot(gs[2, i + 1])
        ax.imshow(flips[attack], cmap=flip_cmap, vmin=0, vmax=4)
        ax.set_title(f"damage: {damage_pct[attack]:.1f}% flipped wrong", fontsize=FS_PANEL_TITLE_SM)
        ax.axis("off")
    fig.add_subplot(gs[2, len(ATTACKS) + 1]).axis("off")

    legend_ax = fig.add_subplot(gs[2, ncols + 1])
    legend_ax.axis("off")
    legend_ax.legend(
        handles=[Patch(color=c, label=l) for c, l in zip(FLIP_COLORS[:4], FLIP_LABELS[:4])],
        loc="center left", fontsize=FS_LEGEND, frameon=False,
    )

    fig.text(0.005, 0.82, "Images", rotation=90, va="center", fontsize=FS_ROWLABEL, fontweight="bold")
    fig.text(0.005, 0.50, "Diff", rotation=90, va="center", fontsize=FS_ROWLABEL, fontweight="bold")
    fig.text(0.005, 0.16, "Damage", rotation=90, va="center", fontsize=FS_ROWLABEL, fontweight="bold")
    fig.suptitle(
        f"DOFA -- segmentation (Sen1Floods11, test idx {sample_idx}, flood frac {flood_frac:.2f}) -- eps={EPSILON}",
        fontsize=FS_SUPTITLE,
    )
    fig.subplots_adjust(left=0.04, right=0.99, top=0.92, bottom=0.03)
    out_path = out_dir / f"attack_visualization_seg_{sample_idx}.pdf"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_path}")

    make_trajectory_figure(
        d["histories"], d["p_true_clean"],
        f"DOFA segmentation (Sen1Floods11 idx {sample_idx}, flood frac {flood_frac:.2f}) -- damage vs. attack progress",
        out_dir / f"attack_visualization_seg_{sample_idx}_trajectory.png",
    )


def main():
    # Reproduce just the two figures used in the paper: cls idx 320 and seg idx 33. Both are
    # prepped first (each needs its own model) so render_cls/render_seg can plot the input-space
    # perturbation-magnitude colorbar on one shared scale.
    print("Loading classification model...")
    cls_decoder, cls_dataset, cls_cfg = load_model(CLS_CKPT)
    cls_data = prep_cls(cls_decoder, cls_dataset, cls_cfg, 320)
    del cls_decoder
    torch.cuda.empty_cache()

    print("Loading segmentation model...")
    seg_decoder, seg_dataset, seg_cfg = load_model(SEG_CKPT)
    seg_data = prep_seg(seg_decoder, seg_dataset, seg_cfg, 33)
    del seg_decoder
    torch.cuda.empty_cache()

    shared_vmax = max(cls_data["vmax"], seg_data["vmax"])
    print(f"Shared perturbation-magnitude scale: vmax={shared_vmax:.4f} "
          f"(cls {cls_data['vmax']:.4f}, seg {seg_data['vmax']:.4f})")

    render_cls(cls_data, shared_vmax, REPO_ROOT)
    render_seg(seg_data, shared_vmax, REPO_ROOT)


if __name__ == "__main__":
    main()
