import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F
import math
import os
import logging
import time
import numpy as np
import sklearn.metrics
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb # Assuming wandb might be used, keep import

# ATTACK_NAME = "fgsm" # PUT HERE THE ATTACK TO PERFORM. CHOOSE AMONG ["fgsm", "ifgsm", "mifgsm", "pgd", "apgd", "jsma"]


def _per_sample_loss(outputs, labels, loss_fn):
    """Per-sample loss for best-iterate bookkeeping (PGD, APGD). Segmentation per-pixel CE is averaged over
    the valid (non-ignored) pixels of each sample; summing these gives the same per-sample gradient sign as
    the batch-mean loss the other attacks use."""
    if isinstance(loss_fn, nn.CrossEntropyLoss):
        loss = F.cross_entropy(outputs.float(), labels, weight=loss_fn.weight,
                               ignore_index=loss_fn.ignore_index, reduction="none")
        if loss.ndim > 1:
            valid = (labels != loss_fn.ignore_index).flatten(1).to(loss.dtype)
            loss = (loss.flatten(1) * valid).sum(1) / valid.sum(1).clamp(min=1)
        return loss
    if isinstance(loss_fn, nn.BCEWithLogitsLoss):
        return F.binary_cross_entropy_with_logits(outputs.float(), labels.float(), reduction="none").flatten(1).mean(1)
    raise NotImplementedError(f"Per-sample loss not implemented for {type(loss_fn).__name__}")


def _loss_and_grad(model, images, labels, loss_fn, output_shape):
    """Returns (detached outputs, detached per-sample loss, input gradients) at `images`."""
    images = {k: v.clone().detach().requires_grad_(True) for k, v in images.items()}
    with torch.enable_grad():
        outputs = model(images, output_shape=output_shape)
        loss_indiv = _per_sample_loss(outputs, labels, loss_fn)
        model.zero_grad()
        loss_indiv.sum().backward()
    grads = {k: v.grad.detach() if v.grad is not None else torch.zeros_like(v) for k, v in images.items()}
    return outputs.detach(), loss_indiv.detach(), grads


def _pixel_accuracy(outputs, labels, loss_fn):
    """Per-sample pixel accuracy over valid (non-ignored) pixels, for segmentation outputs (N, K, H, W) with
    labels (N, H, W); None for any other task. Used to pick the per-sample *lowest-accuracy* iterate, the
    segmentation analogue of keeping a misclassified point in classification: CE is the optimisation
    surrogate, but the iterate with the highest mean pixel CE is not the one with the most wrong pixels."""
    if not (isinstance(loss_fn, nn.CrossEntropyLoss) and outputs.ndim == 4 and labels.ndim == 3):
        return None
    valid = labels != loss_fn.ignore_index
    correct = (outputs.argmax(1) == labels) & valid
    return correct.flatten(1).sum(1).float() / valid.flatten(1).sum(1).clamp(min=1).float()


def _project_linf(x, x0, epsilon):
    return (x0 + torch.clamp(x - x0, -epsilon, epsilon)).detach()


def _bcast(mask, ref):
    """(N,) bool mask -> broadcastable against ref (N, ...)."""
    return mask.view(-1, *[1] * (ref.ndim - 1))


class _gradients_through_model:
    """Context manager used by PGD/APGD: temporarily sets every `finetune` flag to True (forward passes are
    gated behind `if not self.finetune: torch.no_grad()`) so input gradients exist for frozen-encoder
    checkpoints too, and sets requires_grad=False on all parameters: an attack needs only d(loss)/d(input),
    which does not depend on the parameters' flags, so weight gradients (as much memory as the model itself,
    e.g. 2.8 GB for CROMA-joint, plus their compute) are skipped. Restores everything on exit."""

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        self.ft = {}
        for name, mod in (("model", self.model), ("encoder", getattr(self.model, "encoder", None)),
                          ("decoder", getattr(self.model, "decoder", None))):
            if mod is not None and getattr(mod, "finetune", None) is not None:
                self.ft[name] = (mod, mod.finetune)
                mod.finetune = True
        self.req = {n: p.requires_grad for n, p in self.model.named_parameters()}
        for p in self.model.parameters():
            p.requires_grad_(False)  # input gradients only (see class docstring)
        return self

    def __exit__(self, *exc):
        for n, p in self.model.named_parameters():
            p.requires_grad_(self.req[n])
        for mod, value in self.ft.values():
            mod.finetune = value
        return False


class _ForwardingModel(nn.Module):
    """Base for attack-side model wrappers: forwards `finetune`, `encoder` and `decoder` to the wrapped model so
    the attacks' finetune/requires_grad toggles act on it."""

    def __init__(self, model):
        super().__init__()
        self.inner = model

    @property
    def finetune(self):
        return self.inner.finetune

    @finetune.setter
    def finetune(self, value):
        self.inner.finetune = value

    @property
    def encoder(self):
        return self.inner.encoder

    @property
    def decoder(self):
        return self.inner.decoder


class SlidingWindowModel(_ForwardingModel):
    """Full-resolution image -> full-resolution logits for an encoder with a fixed input size: the same crop grid
    and raw-logit averaging as Evaluator.sliding_inference (stride None), as one differentiable forward pass.
    Attacking through it optimises the perturbation of the WHOLE image as it is later scored, instead of
    attacking each crop separately and averaging the adversarial crops (which weakens the perturbation wherever
    crops overlap)."""

    def __init__(self, model, input_size):
        super().__init__(model)
        self.input_size = input_size

    def forward(self, images, output_shape=None):
        s = self.input_size
        ref = next(iter(images.values()))
        b, (height, width) = ref.shape[0], ref.shape[-2:]
        h_grid = torch.linspace(0, height - s, math.ceil(height / s)).round().long().tolist()
        w_grid = torch.linspace(0, width - s, math.ceil(width / s)).round().long().tolist()
        coords = [(h0, w0) for h0 in h_grid for w0 in w_grid]
        crops = {k: torch.cat([v[..., h0:h0 + s, w0:w0 + s] for h0, w0 in coords], 0) for k, v in images.items()}
        # SLIDING_CKPT_CHUNK=n (>0): forward the crops n at a time under activation checkpointing when gradients are
        # needed. Same outputs and gradients (up to float rounding); activation memory ~n/len(crops) of the one-shot pass, at the cost of
        # one extra forward per backward. Needed for CROMA-joint on Sen1Floods11 (25 crops/image), which OOMs on a
        # 12 GB GPU even at fp16. Default 0 = original one-shot pass.
        chunk = int(os.environ.get("SLIDING_CKPT_CHUNK", "0"))
        n_rows = next(iter(crops.values())).shape[0]
        if chunk > 0 and torch.is_grad_enabled() and n_rows > chunk:
            keys = list(crops)

            def _run(*vals):
                return self.inner(dict(zip(keys, vals)), output_shape=(s, s))

            pred = torch.cat([
                torch.utils.checkpoint.checkpoint(_run, *[crops[k][i:i + chunk] for k in keys], use_reentrant=False)
                for i in range(0, n_rows, chunk)
            ], 0)
        else:
            pred = self.inner(crops, output_shape=(s, s))
        pred = pred.view(len(coords), b, *pred.shape[1:])  # crops were concatenated crop-major
        ones = torch.ones((1, 1, s, s), device=pred.device, dtype=pred.dtype)
        merged, count = 0, 0
        for i, (h0, w0) in enumerate(coords):
            pad = (w0, width - w0 - s, h0, height - h0 - s)
            merged = merged + F.pad(pred[i], pad)
            count = count + F.pad(ones, pad)
        merged = merged / count
        if output_shape is not None and tuple(output_shape) != (height, width):
            merged = F.interpolate(merged, size=tuple(output_shape), mode="bilinear")
        return merged


FP16_GRAD_SCALE = float(os.environ.get("ATTACK_FP16_SCALE", 2.0 ** 14))


class _GradScale(torch.autograd.Function):
    """Identity forward; backward multiplies the gradient by `scale`."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.scale, None


class _GradScaleModel(_ForwardingModel):
    """fp16 crafting: per-pixel CE averaged over ~10^5-10^6 pixels gives logit gradients ~1e-6, in fp16's
    subnormal range, so they lose precision or flush to zero on the way back through the fp16 network. Scaling
    the gradient at the logits by a constant (static loss scaling) keeps it in range; the attacks use only
    sign(grad), and the forward pass / loss values are unchanged. Also counts zero and non-finite input-gradient
    entries (printed at exit) to show whether fp16 still underflows or overflows."""

    stats = {"entries": 0, "zero": 0, "nonfinite": 0}

    def __init__(self, model, scale):
        super().__init__(model)
        self.scale = scale

    @classmethod
    def _count(cls, g):
        cls.stats["entries"] += g.numel()
        cls.stats["zero"] += int((g == 0).sum())
        cls.stats["nonfinite"] += int((~torch.isfinite(g)).sum())
        # guard: NaN -> 0 (no step on that entry); +-inf keep their sign, which is all the attacks use
        return torch.nan_to_num(g, nan=0.0)

    def forward(self, images, output_shape=None):
        for v in images.values():
            if v.requires_grad:
                v.register_hook(self._count)
        return _GradScale.apply(self.inner(images, output_shape=output_shape), self.scale)


def _crafting_amp():
    """Segmentation attack crafting precision: ATTACK_AMP (fp16 default | bf16 | fp32); ATTACK_BF16=0 = fp32."""
    return os.environ.get("ATTACK_AMP", "fp32" if os.environ.get("ATTACK_BF16", "1") == "0" else "fp16")


def _print_fp16_grad_stats():
    s = _GradScaleModel.stats
    if s["entries"]:
        print(f"[fp16 grad stats] scale={FP16_GRAD_SCALE:g} input-grad entries={s['entries']} "
              f"zero={s['zero'] / s['entries']:.4%} nonfinite={s['nonfinite'] / s['entries']:.4%}", flush=True)


import atexit
atexit.register(_print_fp16_grad_stats)


class _RestrictedInputModel(_ForwardingModel):
    """The model as seen by an attack that may perturb only part of the input (band-subset or
    single-modality attacks). The forward pass resets every non-perturbable entry to its clean value,
    x_eff = clean + mask * (x - clean), so the input gradient there is exactly zero and every loss the attack
    computes (step direction, step-size control, best-iterate selection) is the loss of the restricted input.
    The attack therefore optimises the restricted threat model itself, instead of a full-input perturbation
    that is cut down afterwards (which under-estimates multi-step attacks, APGD most). `finetune`, `encoder`
    and `decoder` are forwarded so the attacks' finetune/requires_grad toggles act on the wrapped model."""

    def __init__(self, model, clean, mask):
        super().__init__(model)
        self._clean = clean
        self._mask = mask

    def restrict(self, images):
        return {k: (self._clean[k] + self._mask[k] * (v - self._clean[k])) if k in self._mask else v
                for k, v in images.items()}

    def forward(self, images, output_shape=None):
        return self.inner(self.restrict(images), output_shape=output_shape)

class FGSM:
    """
    Fast Gradient Sign Method (FGSM) attack.

    Args:
        model (torch.nn.Module): The target model.
        epsilon (float): Perturbation magnitude.
        mask_ratio (float): Ratio of pixels to perturb (0.0 to 1.0). Defaults to 1.0 (all pixels).
        device (torch.device): Device on which tensors should be.
    """
    def __init__(self, model: torch.nn.Module, epsilon: float, mask_ratio: float = 1.0, device=None):
        self.model = model
        self.epsilon = epsilon
        self.mask_ratio = mask_ratio
        self.device = device or next(model.parameters()).device
        self.model.eval()

    def config(self):
        return {"attack": "fgsm", "epsilon": self.epsilon, "alpha": self.epsilon, "steps": 1,
                "random_start": False, "restarts": 1, "mask_ratio": self.mask_ratio}

    def perturb(self, images, labels, loss_fn):
        """
        Args:
            images (dict): Dictionary of input images, each tensor shape (N, C, H, W).
            labels (torch.Tensor): True labels for the images, shape (N, H, W) or (N,).
                                   Shape (N, H, W) is expected for segmentation.
            loss_fn (torch.nn.modules.loss._Loss): Loss used to compute gradients (e.g., nn.CrossEntropyLoss).

        Returns:
            dict: Dictionary of perturbed images, clipped to [0,1].
        """
        original_requires_grad = {}
        
        # Store original finetune statuses
        original_model_finetune_status = None
        original_encoder_finetune_status = None
        original_decoder_finetune_status = None

        # Attempt to temporarily set finetune attributes to True
        # This is to bypass potential torch.no_grad() blocks in forward passes
        if hasattr(self.model, 'finetune'):
            original_model_finetune_status = self.model.finetune
            self.model.finetune = True
            # print(f"[FGSM.perturb] Temporarily set model.finetune to True. Original: {original_model_finetune_status}")

        if hasattr(self.model, 'encoder') and hasattr(self.model.encoder, 'finetune'):
            original_encoder_finetune_status = self.model.encoder.finetune
            self.model.encoder.finetune = True
            # print(f"[FGSM.perturb] Temporarily set model.encoder.finetune to True. Original: {original_encoder_finetune_status}")
            
        if hasattr(self.model, 'decoder') and hasattr(self.model.decoder, 'finetune'):
            original_decoder_finetune_status = self.model.decoder.finetune
            self.model.decoder.finetune = True
            # print(f"[FGSM.perturb] Temporarily set model.decoder.finetune to True. Original: {original_decoder_finetune_status}")

        for name, param in self.model.named_parameters():
            original_requires_grad[name] = param.requires_grad
            param.requires_grad_(False)  # input gradients only: no weight-gradient memory or compute
        
        try:
            with torch.enable_grad():
                images_adv = {k: v.to(self.device).clone().requires_grad_(True) for k, v in images.items()}
                labels = labels.to(self.device)
                
                model_output_shape = labels.shape[-2:] # Get (H, W) from labels (N, H, W)
                
                # print(f"[FGSM.perturb] Input images_adv keys: {list(images_adv.keys())}")
                # if images_adv:
                #     first_key = list(images_adv.keys())[0]
                #     print(f"[FGSM.perturb] Shape of first image_adv element ({first_key}): {images_adv[first_key].shape}")
                # print(f"[FGSM.perturb] Labels shape: {labels.shape}")
                # print(f"[FGSM.perturb] Target model_output_shape: {model_output_shape}")

                outputs = self.model(images_adv, output_shape=model_output_shape)
                # print(f"[FGSM.perturb] Outputs shape after model call: {outputs.shape}")
                
                loss = loss_fn(outputs, labels)
                # print(f"[FGSM.perturb] Calculated loss: {loss.item()}")

                self.model.zero_grad()
                loss.backward()
                # print(f"[FGSM.perturb] Called loss.backward()")

                adv_images = {}
                for k, v_img_adv in images_adv.items():
                    if v_img_adv.grad is not None and v_img_adv.grad.abs().max().item() > 0: # Check if grad is not None and non-zero
                        # print(f"[FGSM.perturb] Gradients found for image key '{k}'. Max grad abs: {v_img_adv.grad.abs().max().item()}, Min grad abs: {v_img_adv.grad.abs().min().item()}")
                        grad_sign = v_img_adv.grad.sign()

                        perturbation_base = self.epsilon * grad_sign
                        
                        # Apply mask_ratio if it's less than 1.0
                        # self.mask_ratio is guaranteed to exist due to __init__ default
                        if self.mask_ratio < 1.0:
                            # Ensure v_img_adv is a 5D tensor (N, C, D, H, W) for typical image data
                            # print(v_img_adv.shape)
                            if v_img_adv.ndim == 5:
                                # Create a random mask for spatial dimensions (H, W) for each image in the batch.
                                # Mask shape will be (N, 1, H, W) to broadcast across channels.
                                # torch.rand produces float values between 0 and 1.
                                random_values = torch.rand(v_img_adv.shape[0], v_img_adv.shape[1], 1, v_img_adv.shape[3], v_img_adv.shape[4],
                                                           device=v_img_adv.device)
                                # Create a boolean mask and then convert to the dtype of perturbation_base (0.0 or 1.0)
                                mask = (random_values < self.mask_ratio).to(perturbation_base.dtype)
                                perturbation = perturbation_base * mask
                            else:
                                # Fallback for unexpected tensor dimensions
                                print(f"[FGSM.perturb] Warning: mask_ratio ({self.mask_ratio}) < 1.0 but image tensor for key '{k}' has unexpected ndim: {v_img_adv.ndim}. Applying full perturbation.")
                                perturbation = perturbation_base
                        else:
                            # If mask_ratio is 1.0 or greater, apply full perturbation
                            perturbation = perturbation_base
                        
                        # User's debug print, message adapted as clamping was removed
                        print(f"Min/Max of v_img_adv for key '{k}' BEFORE attack: {v_img_adv.min().item()}, {v_img_adv.max().item()}")
                        adv_images[k] = (v_img_adv + perturbation).detach()
                        # User's debug print
                        print(f"Min/Max of adv_images['{k}'] AFTER attack: {adv_images[k].min().item()}, {adv_images[k].max().item()}")
                    else:
                        print(f"[FGSM.perturb] No gradients or zero gradients found for image key '{k}'. Returning original image for this key.")
                        adv_images[k] = v_img_adv.detach()

                return adv_images
        
        finally:
            for name, param in self.model.named_parameters():
                if name in original_requires_grad:
                    param.requires_grad_(original_requires_grad[name])
            
            # Restore original finetune statuses
            if hasattr(self.model, 'finetune') and original_model_finetune_status is not None:
                self.model.finetune = original_model_finetune_status
                # print(f"[FGSM.perturb] Restored model.finetune to: {original_model_finetune_status}")

            if hasattr(self.model, 'encoder') and hasattr(self.model.encoder, 'finetune') and original_encoder_finetune_status is not None:
                self.model.encoder.finetune = original_encoder_finetune_status
                # print(f"[FGSM.perturb] Restored model.encoder.finetune to: {original_encoder_finetune_status}")

            if hasattr(self.model, 'decoder') and hasattr(self.model.decoder, 'finetune') and original_decoder_finetune_status is not None:
                self.model.decoder.finetune = original_decoder_finetune_status
                # print(f"[FGSM.perturb] Restored model.decoder.finetune to: {original_decoder_finetune_status}")


class IFGSM:
    """
    Iterative Fast Gradient Sign Method (I-FGSM) attack.

    Args:
        model (torch.nn.Module): The target model.
        epsilon (float): Maximum total perturbation (L∞ norm).
        alpha (float): Step size per iteration.
        steps (int): Number of iterations.
        mask_ratio (float): Ratio of pixels to perturb (0.0 to 1.0). Defaults to 1.0 (all pixels).
        device (torch.device): Device on which tensors should be.
    """
    def __init__(
        self,
        model: torch.nn.Module,
        epsilon: float,
        alpha: float = 0.1,
        steps: int = 20,
        mask_ratio: float = 1.0,
        device=None
    ):
        self.model = model
        self.epsilon = epsilon
        self.steps = steps
        self.alpha = self.epsilon / self.steps
        self.mask_ratio = mask_ratio
        self.device = device or next(model.parameters()).device
        self.model.eval()

    def config(self):
        return {"attack": "ifgsm", "epsilon": self.epsilon, "alpha": self.alpha, "steps": self.steps,
                "random_start": False, "restarts": 1, "returns": "last iterate", "mask_ratio": self.mask_ratio}

    def perturb(self, images, labels, loss_fn):
        """
        Args:
            images (dict): Dictionary of input images, each tensor shape (N, C, H, W).
            labels (torch.Tensor): True labels, shape (N,) or (N, H, W).
            loss_fn (torch.nn.modules.loss._Loss): Loss used to compute gradients.

        Returns:
            dict: Dictionary of perturbed images, clipped to [0,1].
        """
        orig_model_ft = getattr(self.model, 'finetune', None)
        if orig_model_ft is not None:
            self.model.finetune = True

        orig_enc_ft = None
        if hasattr(self.model, 'encoder'):
            orig_enc_ft = getattr(self.model.encoder, 'finetune', None)
            if orig_enc_ft is not None:
                self.model.encoder.finetune = True

        orig_dec_ft = None
        if hasattr(self.model, 'decoder'):
            orig_dec_ft = getattr(self.model.decoder, 'finetune', None)
            if orig_dec_ft is not None:
                self.model.decoder.finetune = True

        original_requires_grad = {}
        for name, p in self.model.named_parameters():
            original_requires_grad[name] = p.requires_grad
            p.requires_grad_(False)  # input gradients only

        try:
            orig_images = {k: v.to(self.device).clone().detach() for k, v in images.items()}
            adv_images = {k: v.clone().detach() for k, v in orig_images.items()}
            labels = labels.to(self.device)
            output_shape = labels.shape[-2:] if labels.ndim == 3 else None

            for n in range(self.steps):
                # set grads
                adv_images = {k: v.clone().detach().requires_grad_(True) for k, v in adv_images.items()}

                with torch.enable_grad():
                    outputs = self.model(adv_images, output_shape=output_shape)
                    loss = loss_fn(outputs, labels)
                    self.model.zero_grad()
                    loss.backward()

                new_adv = {}
                for k, v in adv_images.items():
                    grad = v.grad
                    if grad is None or grad.abs().max().item() == 0:
                        new_adv[k] = v.detach()
                        continue

                    step = self.alpha * grad.sign()

                    if self.mask_ratio < 1.0 and v.ndim == 4:
                        mask = (torch.rand_like(v[:, :1, :, :]) < self.mask_ratio).to(step.dtype)
                        step = step * mask

                    tentative = v + step

                    # project into epsilon-ball around orig_images[k]
                    delta = torch.clamp(tentative - orig_images[k], -self.epsilon, self.epsilon)
                    # new_adv[k] = torch.clamp(orig_images[k] + delta, 0.0, 1.0).detach()
                    new_adv[k] = (orig_images[k] + delta).detach()

                    if n == 19:
                        print(f"Min/Max of adv_images BEFORE attack: {orig_images[k].min().item()}, {orig_images[k].max().item()}")
                        print(f"Min/Max of adv_images AFTER attack: {new_adv[k].min().item()}, {new_adv[k].max().item()}")


                # print(f"Min/Max of adv_images BEFORE attack: {new_adv.min().item()}, {new_adv.max().item()}")
                adv_images = new_adv
            return adv_images

        finally:
            for name, p in self.model.named_parameters():
                p.requires_grad_(original_requires_grad[name])

            if orig_model_ft is not None:
                self.model.finetune = orig_model_ft
            if orig_enc_ft is not None:
                self.model.encoder.finetune = orig_enc_ft
            if orig_dec_ft is not None:
                self.model.decoder.finetune = orig_dec_ft


class MIFGSM:
    """
    Momentum Iterative Fast Gradient Sign Method (MI-FGSM) attack.

    Args:
        model (torch.nn.Module): The target model.
        epsilon (float): Maximum total perturbation (L∞ norm).
        alpha (float): Step size per iteration.
        steps (int): Number of iterations.
        decay (float): Momentum decay factor (0.0 to 1.0).
        mask_ratio (float): Ratio of pixels to perturb (0.0 to 1.0). Defaults to 1.0.
        device (torch.device): Device on which tensors should be.
    """
    def __init__(
        self,
        model: torch.nn.Module,
        epsilon: float,
        alpha: float = 0.1,
        steps: int = 20,
        decay: float = 1.0,
        mask_ratio: float = 1.0,
        device=None
    ):
        self.model = model
        self.epsilon = epsilon
        self.steps = steps
        self.alpha = self.epsilon / self.steps
        self.decay = decay
        self.mask_ratio = mask_ratio
        self.device = device or next(model.parameters()).device
        self.model.eval()

    def config(self):
        return {"attack": "mi-fgsm", "epsilon": self.epsilon, "alpha": self.alpha, "steps": self.steps,
                "decay": self.decay, "random_start": False, "restarts": 1, "returns": "last iterate",
                "mask_ratio": self.mask_ratio}

    def perturb(self, images, labels, loss_fn):
        """
        Args:
            images (dict): Dictionary of input images, each tensor shape (N, C, H, W).
            labels (torch.Tensor): True labels, shape (N,) or (N, H, W).
            loss_fn (torch.nn.modules.loss._Loss): Loss used to compute gradients.

        Returns:
            dict: Dictionary of perturbed images, clipped to [0,1].
        """
        orig_model_ft = getattr(self.model, 'finetune', None)
        if orig_model_ft is not None:
            self.model.finetune = True

        orig_enc_ft = None
        if hasattr(self.model, 'encoder'):
            orig_enc_ft = getattr(self.model.encoder, 'finetune', None)
            if orig_enc_ft is not None:
                self.model.encoder.finetune = True

        orig_dec_ft = None
        if hasattr(self.model, 'decoder'):
            orig_dec_ft = getattr(self.model.decoder, 'finetune', None)
            if orig_dec_ft is not None:
                self.model.decoder.finetune = True

        original_requires_grad = {}
        for name, p in self.model.named_parameters():
            original_requires_grad[name] = p.requires_grad
            p.requires_grad_(False)  # input gradients only

        try:
            orig_images = {k: v.to(self.device).clone().detach() for k, v in images.items()}
            adv_images = {k: v.clone().detach() for k, v in orig_images.items()}
            labels = labels.to(self.device)
            output_shape = labels.shape[-2:] if labels.ndim == 3 else None

            # initialize momentum buffer
            momentum = {k: torch.zeros_like(v) for k, v in orig_images.items()}

            for n in range(self.steps):
                # print(n)
                adv_images = {k: v.clone().detach().requires_grad_(True) for k, v in adv_images.items()}

                with torch.enable_grad():
                    outputs = self.model(adv_images, output_shape=output_shape)
                    loss = loss_fn(outputs, labels)
                    self.model.zero_grad()
                    loss.backward()

                new_adv = {}
                for k, v in adv_images.items():
                    grad = v.grad
                    if grad is None or grad.abs().max().item() == 0:
                        new_adv[k] = v.detach()
                        continue

                    # normalize grad
                    grad_norm = grad / (grad.abs().mean(dim=tuple(range(1, grad.ndim)), keepdim=True) + 1e-12)

                    # update momentum
                    momentum[k] = self.decay * momentum[k] + grad_norm

                    # compute step
                    step = self.alpha * momentum[k].sign()

                    if self.mask_ratio < 1.0 and v.ndim == 4:
                        mask = (torch.rand_like(v[:, :1, :, :]) < self.mask_ratio).to(step.dtype)
                        step = step * mask

                    tentative = v + step

                    # project into epsilon-ball and clamp
                    delta = torch.clamp(tentative - orig_images[k], -self.epsilon, self.epsilon)
                    # new_adv[k] = torch.clamp(orig_images[k] + delta, 0.0, 1.0).detach()
                    new_adv[k] = (orig_images[k] + delta).detach()

                    if n == 19:
                        print(f"Min/Max of adv_images BEFORE attack: {orig_images[k].min().item()}, {orig_images[k].max().item()}")
                        print(f"Min/Max of adv_images AFTER attack: {new_adv[k].min().item()}, {new_adv[k].max().item()}")

                adv_images = new_adv

            return adv_images

        finally:
            for name, p in self.model.named_parameters():
                p.requires_grad_(original_requires_grad[name])

            if orig_model_ft is not None:
                self.model.finetune = orig_model_ft
            if orig_enc_ft is not None:
                self.model.encoder.finetune = orig_enc_ft
            if orig_dec_ft is not None:
                self.model.decoder.finetune = orig_dec_ft



class PGD:
    """
    Projected Gradient Descent (PGD) attack (Madry et al., 2018), untargeted, L∞ norm.

    Args:
        model (torch.nn.Module): The target model.
        epsilon (float): Maximum total perturbation (L∞ norm).
        alpha (float, optional): Step size per iteration. Defaults to 2.5 * epsilon / steps, so the iterate can
            reach the boundary of the ε-ball and keep moving along it.
        steps (int): Number of iterations.
        random_start (bool): Whether to initialize with a random perturbation within the ε‐ball.
        mask_ratio (float): Ratio of pixels to perturb (0.0 to 1.0). Defaults to 1.0 (all pixels).
        device (torch.device): Device on which tensors should be.

    Returns the per-sample iterate with the highest loss (not the last iterate).
    """
    def __init__(
        self,
        model: torch.nn.Module,
        epsilon: float,
        alpha: float = None,
        steps: int = 20,
        random_start: bool = True,
        mask_ratio: float = 1.0,
        device=None
    ):
        self.model = model
        self.epsilon = epsilon
        self.steps = steps
        self.alpha = alpha if alpha is not None else 2.5 * epsilon / steps
        self.random_start = random_start
        self.mask_ratio = mask_ratio
        self.device = device or next(model.parameters()).device
        self.model.eval()

    def config(self):
        return {"attack": "pgd", "epsilon": self.epsilon, "alpha": self.alpha, "steps": self.steps,
                "random_start": self.random_start, "restarts": 1, "returns": "per-sample max-loss iterate",
                "segmentation_alt_outputs": "minacc (per-sample min pixel-accuracy iterate), last",
                "mask_ratio": self.mask_ratio}

    def perturb(self, images, labels, loss_fn):
        """
        Args:
            images (dict): Dictionary of input images, each tensor shape (N, C, T, H, W).
            labels (torch.Tensor): True labels, shape (N,), (N, K) or (N, H, W).
            loss_fn (torch.nn.modules.loss._Loss): Loss used to compute gradients.

        Returns:
            dict: Dictionary of perturbed images (z-space, no value-range clamp).
        """
        with _gradients_through_model(self.model):
            orig_images = {k: v.to(self.device).clone().detach() for k, v in images.items()}
            adv_images = {k: v.clone().detach() for k, v in orig_images.items()}
            labels = labels.to(self.device)
            output_shape = labels.shape[-2:] if labels.ndim == 3 else None

            if self.random_start:
                for k in adv_images:
                    noise = torch.empty_like(adv_images[k]).uniform_(-self.epsilon, self.epsilon)
                    adv_images[k] = (orig_images[k] + noise).detach()

            best_adv = {k: v.clone() for k, v in adv_images.items()}
            best_loss = torch.full((labels.shape[0],), -float("inf"), device=self.device)
            # segmentation only: also track the per-sample lowest pixel-accuracy iterate (does not change the
            # optimisation path or the returned max-loss iterate; see _pixel_accuracy)
            self.alt_outputs = {}
            minacc_adv, best_acc = None, None

            # steps + 1 evaluations: the last one only scores the final iterate
            for n in range(self.steps + 1):
                outputs, loss_indiv, grads = _loss_and_grad(self.model, adv_images, labels, loss_fn, output_shape)

                improved = loss_indiv > best_loss
                best_loss = torch.where(improved, loss_indiv, best_loss)
                for k in adv_images:
                    best_adv[k][improved] = adv_images[k][improved]

                acc = _pixel_accuracy(outputs, labels, loss_fn)
                if acc is not None:
                    if minacc_adv is None:
                        minacc_adv, best_acc = {k: v.clone() for k, v in adv_images.items()}, acc
                    else:
                        lower = acc < best_acc
                        best_acc = torch.where(lower, acc, best_acc)
                        for k in adv_images:
                            minacc_adv[k][lower] = adv_images[k][lower]

                if n == self.steps:
                    if minacc_adv is not None:
                        self.alt_outputs = {"minacc": minacc_adv, "last": {k: v.clone() for k, v in adv_images.items()}}
                    break

                new_adv = {}
                for k, v in adv_images.items():
                    grad = grads[k]
                    if grad.abs().max().item() == 0:
                        new_adv[k] = v
                        continue

                    step = self.alpha * grad.sign()

                    if self.mask_ratio < 1.0 and v.ndim == 4:
                        mask = (torch.rand_like(v[:, :1, :, :]) < self.mask_ratio).to(step.dtype)
                        step = step * mask

                    # project into epsilon‐ball around original (data is z-score normalized,
                    # not in [0,1], so no value-range clamp is applied here)
                    new_adv[k] = _project_linf(v + step, orig_images[k], self.epsilon)

                adv_images = new_adv

            return best_adv




class APGD:
    """
    Auto Projected Gradient Descent (APGD-CE) attack (untargeted, L∞ norm).

    Follows Algorithm 1 of “Reliable evaluation of adversarial robustness with an ensemble of diverse
    parameter-free attacks” (Croce & Hein, 2020) and its reference implementation
    (autoattack/autopgd_base.py, attack_single_run): per-sample step size starting at 2ε, momentum 0.75,
    checkpoint-based step halving with restart from the best point, per-sample best-loss bookkeeping.
    The only intended difference is that no [0, 1] value-range clamp is applied, because inputs here are
    z-score normalized (see tools/reconcile_attacks.py for the equivalence check).

    Generalized from (N, C, H, W) -> (N, num_classes) to dict-of-modality inputs and to any loss
    supported by `_per_sample_loss` (per-pixel CE for segmentation is averaged per sample).

    Args:
        model (torch.nn.Module): The target model.
        epsilon (float): Maximum total perturbation (L∞ norm).
        steps (int): Number of iterations per restart (reference default: 100).
        restarts (int): Number of random restarts (reference APGD-CE in AutoAttack "standard": 1).
        rho (float): Oscillation threshold for step-size halving (reference: 0.75).
        mask_ratio (float): Ratio of pixels to perturb (0.0 to 1.0). Defaults to 1.0.
        device (torch.device, optional): Device to run on (defaults to model’s device).
    """
    def __init__(
        self,
        model: torch.nn.Module,
        epsilon: float,
        steps: int = 100,
        restarts: int = 1,
        rho: float = 0.75,
        mask_ratio: float = 1.0,
        device=None
    ):
        self.model = model.eval()
        self.epsilon = epsilon
        self.steps = steps
        self.restarts = restarts
        self.rho = rho
        self.mask_ratio = mask_ratio
        self.device = device or next(model.parameters()).device

    def config(self):
        return {"attack": "apgd-ce", "epsilon": self.epsilon, "initial_step": 2 * self.epsilon,
                "steps": self.steps, "restarts": self.restarts, "rho": self.rho, "momentum": 0.75,
                "returns": "first misclassified iterate (single-label cls) else per-sample max-loss iterate",
                "segmentation_alt_outputs": "minacc (per-sample min pixel-accuracy iterate over all restarts), last",
                "mask_ratio": self.mask_ratio}

    @staticmethod
    def _check_oscillation(loss_steps, j, k, k3):
        # autopgd_base.APGDAttack.check_oscillation (negative indices wrap exactly as there)
        t = torch.zeros(loss_steps.shape[1], device=loss_steps.device)
        for c in range(k):
            t += (loss_steps[j - c] > loss_steps[j - c - 1]).float()
        return t <= k * k3

    def _single_run(self, x0, labels, loss_fn, output_shape):
        eps = self.epsilon
        n = labels.shape[0]
        n_iter_2 = max(int(0.22 * self.steps), 1)
        n_iter_min = max(int(0.06 * self.steps), 1)
        size_decr = max(int(0.03 * self.steps), 1)

        x_adv = {}
        for k, v in x0.items():
            t = 2 * torch.rand_like(v) - 1
            x_adv[k] = v + eps * t / t.flatten(1).abs().max(1).values.view(-1, *[1] * (v.ndim - 1))

        out, loss, grad = _loss_and_grad(self.model, x_adv, labels, loss_fn, output_shape)
        self._track_minacc(out, x_adv, labels, loss_fn)
        single_label = isinstance(loss_fn, nn.CrossEntropyLoss) and out.ndim == 2
        fooled = (out.argmax(1) != labels) if single_label else torch.zeros(n, dtype=torch.bool, device=self.device)

        x_best = {k: v.clone() for k, v in x_adv.items()}
        x_best_adv = {k: v.clone() for k, v in x_adv.items()}
        grad_best = {k: v.clone() for k, v in grad.items()}
        loss_best = loss.clone()
        step_size = torch.full((n,), 2 * eps, device=self.device)
        loss_steps = torch.zeros(self.steps, n, device=self.device)
        loss_best_last_check = loss_best.clone()
        reduced_last_check = torch.ones(n, dtype=torch.bool, device=self.device)
        x_adv_old = {k: v.clone() for k, v in x_adv.items()}
        k_check, counter = n_iter_2, 0

        for i in range(self.steps):
            a = 0.75 if i > 0 else 1.0
            new_adv = {}
            for k, v in x_adv.items():
                s = step_size.view(-1, *[1] * (v.ndim - 1))
                step = s * grad[k].sign()
                if self.mask_ratio < 1.0 and v.ndim == 4:
                    step = step * (torch.rand_like(v[:, :1, :, :]) < self.mask_ratio).to(step.dtype)
                z = _project_linf(v + step, x0[k], eps)
                new_adv[k] = _project_linf(v + (z - v) * a + (v - x_adv_old[k]) * (1 - a), x0[k], eps)
            x_adv_old, x_adv = x_adv, new_adv

            out, loss, grad = _loss_and_grad(self.model, x_adv, labels, loss_fn, output_shape)
            self._track_minacc(out, x_adv, labels, loss_fn)
            if single_label:
                now_fooled = out.argmax(1) != labels
                for k in x_adv:
                    x_best_adv[k][now_fooled] = x_adv[k][now_fooled]
                fooled |= now_fooled

            loss_steps[i] = loss
            improved = loss > loss_best
            for k in x_adv:
                x_best[k][improved] = x_adv[k][improved]
                grad_best[k][improved] = grad[k][improved]
            loss_best = torch.where(improved, loss, loss_best)

            counter += 1
            if counter == k_check:
                osc = self._check_oscillation(loss_steps, i, k_check, self.rho)
                no_improvement = (~reduced_last_check) & (loss_best_last_check >= loss_best)
                osc = osc | no_improvement
                reduced_last_check = osc.clone()
                loss_best_last_check = loss_best.clone()
                if osc.any():
                    step_size[osc] /= 2.0
                    for k in x_adv:
                        x_adv[k][osc] = x_best[k][osc]
                        grad[k][osc] = grad_best[k][osc]
                k_check = max(k_check - size_decr, n_iter_min)
                counter = 0

        self._last_iterate = {k: v.clone() for k, v in x_adv.items()}
        return x_best, loss_best, x_best_adv, fooled

    def _track_minacc(self, out, x_adv, labels, loss_fn):
        """Segmentation only: keep the per-sample lowest pixel-accuracy iterate seen so far (across restarts).
        Read-only with respect to the attack: the optimisation path and the returned point are unchanged."""
        acc = _pixel_accuracy(out, labels, loss_fn)
        if acc is None:
            return
        if self._minacc_adv is None:
            self._minacc_adv, self._best_acc = {k: v.clone() for k, v in x_adv.items()}, acc
            return
        lower = acc < self._best_acc
        self._best_acc = torch.where(lower, acc, self._best_acc)
        for k in x_adv:
            self._minacc_adv[k][lower] = x_adv[k][lower]

    def perturb(self, images, labels, loss_fn):
        """
        Args:
            images (dict): Dictionary of input images, each tensor shape (N, C, T, H, W).
            labels (torch.Tensor): True labels, shape (N,), (N, K) or (N, H, W).
            loss_fn (torch.nn.modules.loss._Loss): Loss used to compute gradients.

        Returns:
            dict: Dictionary of adversarial images (z-space, no value-range clamp).
        """
        with _gradients_through_model(self.model):
            orig_images = {k: v.to(self.device).clone().detach() for k, v in images.items()}
            labels = labels.to(self.device)
            output_shape = labels.shape[-2:] if labels.ndim == 3 else None

            out_adv, out_loss, out_fooled = None, None, None
            self.alt_outputs, self._minacc_adv, self._best_acc, self._last_iterate = {}, None, None, None
            for _ in range(self.restarts):
                x_best, loss_best, x_best_adv, fooled = self._single_run(orig_images, labels, loss_fn, output_shape)
                if out_adv is None:
                    out_adv = {k: torch.where(_bcast(fooled, v), x_best_adv[k], v) for k, v in x_best.items()}
                    out_loss, out_fooled = loss_best, fooled
                    continue
                # keep a misclassified point once found; otherwise keep the higher-loss point
                take = (fooled & ~out_fooled) | (~out_fooled & ~fooled & (loss_best > out_loss))
                cand = {k: torch.where(_bcast(fooled, v), x_best_adv[k], v) for k, v in x_best.items()}
                for k in out_adv:
                    out_adv[k][take] = cand[k][take]
                out_loss = torch.where(take, loss_best, out_loss)
                out_fooled = out_fooled | fooled

            if self._minacc_adv is not None:
                # "last" = final iterate of the last restart (APGD resets to its best point on step halving, so
                # this is less meaningful than for PGD; logged for completeness)
                self.alt_outputs = {"minacc": self._minacc_adv, "last": self._last_iterate}
            return out_adv


class JSMA:
    """
    Jacobian-based Saliency Map Attack (JSMA) – targeted L0 attack.

    Based on: “The Jacobian Saliency Map Approach for Crafting Adversarial Samples” (Papernot et al., 2016).

    Args:
        model (torch.nn.Module): The target model.
        theta (float): Amount to perturb each selected feature (e.g. 1.0 for full–scale).
        gamma (float): Maximum fraction of features (pixels×channels) to perturb (0 < γ ≤ 1).
        mask_ratio (float): Further fraction of those selected features to actually perturb.
                            Defaults to 1.0 (all chosen features).
        device (torch.device): Device on which tensors should be.
    """
    def __init__(
        self,
        model: torch.nn.Module,
        theta: float = 1.0,
        gamma: float = 0.1,
        mask_ratio: float = 1.0,
        device=None
    ):
        self.model = model.eval()
        self.theta = theta
        self.gamma = gamma
        self.mask_ratio = mask_ratio
        self.device = device or next(model.parameters()).device

    def perturb(self, images, labels, loss_fn):
        """
        Args:
            images (dict): Dict of input tensors, each (N, C, H, W).
            labels (torch.Tensor): Target class indices, shape (N,).  # JSMA is classification only.
            loss_fn (ignored): Present to match signature; not used by JSMA.

        Returns:
            dict: Adversarial examples, same keys & shapes as `images`.
        """
        orig_mod_ft = getattr(self.model, "finetune", None)
        if orig_mod_ft is not None:
            self.model.finetune = True

        orig_enc_ft = None
        if hasattr(self.model, "encoder"):
            orig_enc_ft = getattr(self.model.encoder, "finetune", None)
            if orig_enc_ft is not None:
                self.model.encoder.finetune = True

        orig_dec_ft = None
        if hasattr(self.model, "decoder"):
            orig_dec_ft = getattr(self.model.decoder, "finetune", None)
            if orig_dec_ft is not None:
                self.model.decoder.finetune = True

        orig_req_grad = {}
        for n, p in self.model.named_parameters():
            orig_req_grad[n] = p.requires_grad
            p.requires_grad_(False)  # input gradients only

        try:
            # prepare originals & adv copies
            orig_images = {k: v.to(self.device).clone().detach() for k, v in images.items()}
            adv_images  = {k: v.clone().detach() for k, v in orig_images.items()}
            labels = labels.to(self.device)
            if labels.ndim != 1:
                raise ValueError("JSMA only supports classification with labels shape (N,)")

            # for each input key, process sample–by–sample
            out = {}
            for key, batch in orig_images.items():
                N, C, H, W = batch.shape
                # how many features to flip at most?
                max_feats = int(self.gamma * C * H * W * self.mask_ratio)
                batch_adv = []

                for i in range(N):
                    x_orig = batch[i : i+1]
                    x_adv  = x_orig.clone().detach()
                    perturbed = torch.zeros_like(x_orig, dtype=torch.bool)
                    target = labels[i].item()

                    for _ in range(max_feats):
                        x_adv.requires_grad_(True)
                        with torch.enable_grad():
                            # forward on dict interface
                            scores = self.model({key: x_adv}, output_shape=None)
                            # stop if already fooled
                            if scores.argmax(dim=1).item() == target:
                                break

                            # build one–hot for target vs all others
                            one_hot_t = torch.zeros_like(scores)
                            one_hot_t[0, target] = 1.0
                            one_hot_o = 1.0 - one_hot_t

                            # grads
                            grad_t = torch.autograd.grad(
                                scores, x_adv,
                                grad_outputs=one_hot_t,
                                retain_graph=True
                            )[0]
                            grad_o = torch.autograd.grad(
                                scores, x_adv,
                                grad_outputs=one_hot_o,
                                retain_graph=False
                            )[0]

                        # saliency map
                        saliency = torch.zeros_like(x_adv)
                        mask = (~perturbed) & (grad_t > 0) & (grad_o < 0)
                        saliency[mask] = (grad_t * (-grad_o))[mask]

                        if saliency.max() == 0:
                            break

                        # pick highest
                        idx = int(saliency.view(-1).argmax())
                        c, h, w = torch.unravel_index(idx, (C, H, W))
                        with torch.no_grad():
                            # apply perturbation
                            x_adv[0, c, h, w] = torch.clamp(
                                x_adv[0, c, h, w] + self.theta, 0.0, 1.0
                            )
                            perturbed[0, c, h, w] = True

                        x_adv = x_adv.clone().detach()

                    batch_adv.append(x_adv.detach())

                out[key] = torch.cat(batch_adv, dim=0)

            return out

        finally:
            for n, p in self.model.named_parameters():
                p.requires_grad_(orig_req_grad[n])

            if orig_mod_ft is not None:
                self.model.finetune = orig_mod_ft
            if orig_enc_ft is not None:
                self.model.encoder.finetune = orig_enc_ft
            if orig_dec_ft is not None:
                self.model.decoder.finetune = orig_dec_ft



################## FUNCTION TO CHOOSE THE ATTACK TO PERFORM ##################

ATTACKS = {"fgsm": FGSM, "ifgsm": IFGSM, "mi-fgsm": MIFGSM, "pgd": PGD, "apgd": APGD, "jsma": JSMA}


def build_attack(attack_name, model, epsilon, mask_ratio, device, attack_kwargs=None):
    """Instantiates an attack. `attack_kwargs` (e.g. from configs/attack/<name>.yaml) overrides the
    constructor defaults (alpha, steps, restarts, ...); everything not given keeps the class default."""
    if attack_name not in ATTACKS:
        raise ValueError(f"Unknown attack {attack_name!r}; choose among {list(ATTACKS)}")
    kwargs = dict(attack_kwargs or {})
    if attack_name == "jsma":
        return JSMA(model, mask_ratio=mask_ratio, device=device, **kwargs)
    return ATTACKS[attack_name](model, epsilon=epsilon, mask_ratio=mask_ratio, device=device, **kwargs)


def describe_attack(attack):
    """Resolved hyper-parameters of an attack instance, for logging."""
    if hasattr(attack, "config"):
        return attack.config()
    return {"attack": type(attack).__name__.lower(), **{k: v for k, v in vars(attack).items()
                                                        if isinstance(v, (int, float, bool, str))}}


def _resolve_attack_kwargs(attack_name, attack_kwargs, theta, gamma):
    """Evaluator-level attack kwargs: explicit `attack_kwargs` win; JSMA keeps its legacy theta/gamma args."""
    if attack_kwargs:
        return dict(attack_kwargs)
    return {"theta": theta, "gamma": gamma} if attack_name == "jsma" else {}


def perform_attack(ATTACK_NAME, model, epsilon, mask_ratio, device, img_batch_crops, labels_batch_crops, fgsm_criterion, attack_kwargs=None, perturb_mask=None, alt_outputs=None):
    """`perturb_mask` restricts which input entries may be perturbed: {modality: 0/1 tensor broadcastable to
    that modality's (N, C, T, H, W) input}; modalities not in it are perturbed freely. The attack optimises
    under the restriction (see _RestrictedInputModel) and the returned images equal the clean input on every
    masked-out entry.

    `alt_outputs`: optional dict, filled in place with the attack's alternative outputs when it has any
    (PGD/APGD on segmentation: {"minacc": ..., "last": ...}, see PGD.perturb). The return value is unchanged."""
    if perturb_mask is None:
        attack = build_attack(ATTACK_NAME, model, epsilon, mask_ratio, device, attack_kwargs)
        adv = attack.perturb(img_batch_crops, labels_batch_crops, fgsm_criterion)
        if alt_outputs is not None:
            alt_outputs.update(getattr(attack, "alt_outputs", {}) or {})
        return adv
    clean = {k: v.to(device).detach() for k, v in img_batch_crops.items()}
    mask = {k: torch.as_tensor(m).to(device=device, dtype=clean[k].dtype) for k, m in perturb_mask.items()}
    restricted = _RestrictedInputModel(model, clean, mask)
    attack = build_attack(ATTACK_NAME, restricted, epsilon, mask_ratio, device, attack_kwargs)
    adv = attack.perturb(clean, labels_batch_crops, fgsm_criterion)
    if alt_outputs is not None:
        for name, imgs in (getattr(attack, "alt_outputs", {}) or {}).items():
            alt_outputs[name] = {k: v.detach() for k, v in restricted.restrict(imgs).items()}
    return {k: v.detach() for k, v in restricted.restrict(adv).items()}

###############################################################################


    

class Evaluator:
    """
    Evaluator class for evaluating the models.
    Attributes:
        val_loader (DataLoader): DataLoader for the validation dataset.
        exp_dir (str | Path): Directory for experiment outputs.
        device (torch.device): Device to run the evaluation on (e.g., CPU or GPU).
        use_wandb (bool): Flag to indicate if Weights and Biases (wandb) is used for logging.
        logger (logging.Logger): Logger for logging information.
        classes (list): List of class names in the dataset.
        split (str): Dataset split (e.g., 'train', 'val', 'test').
        ignore_index (int): Index to ignore in the dataset.
        num_classes (int): Number of classes in the dataset.
        max_name_len (int): Maximum length of class names.
        wandb (module): Weights and Biases module for logging (if use_wandb is True).
    Methods:
        __init__(val_loader: DataLoader, exp_dir: str | Path, device: torch.device, use_wandb: bool) -> None:
            Initializes the Evaluator with the given parameters.
        evaluate(model: torch.nn.Module, model_name: str, model_ckpt_path: str | Path | None = None) -> None:
            Evaluates the given model. This method should be implemented by subclasses.
        __call__(model: torch.nn.Module) -> None:
            Calls the evaluator on the given model.
        compute_metrics() -> None:
            Computes evaluation metrics. This method should be implemented by subclasses.
        log_metrics(metrics: dict) -> None:
            Logs the computed metrics. This method should be implemented by subclasses.
    """

    def __init__(
            self,
            val_loader: DataLoader,
            exp_dir: str | Path,
            device: torch.device,
            inference_mode: str = 'sliding',
            sliding_inference_batch: int = None,
            use_wandb: bool = False,
    ) -> None:
        self.rank = int(os.environ.get("RANK", 0)) # Added .get with default for safety
        self.val_loader = val_loader
        self.logger = logging.getLogger()
        self.exp_dir = exp_dir
        self.device = device
        self.inference_mode = inference_mode
        self.sliding_inference_batch = sliding_inference_batch
        self.classes = self.val_loader.dataset.classes
        self.split = self.val_loader.dataset.split
        self.ignore_index = self.val_loader.dataset.ignore_index
        self.num_classes = len(self.classes)
        self.max_name_len = max([len(name) for name in self.classes])

        self.use_wandb = use_wandb

    def evaluate(
            self,
            model: torch.nn.Module,
            model_name: str,
            model_ckpt_path: str | Path | None = None,
    ) -> None:
        raise NotImplementedError

    def __call__(self, model):
        pass

    def compute_metrics(self):
        pass

    def log_metrics(self, metrics):
        pass

    # Removed @staticmethod
    def sliding_adversarial_inference(self, model, img, target, input_size, ignore_index, device, output_shape=None, stride=None, max_batch=None): # Added self
        # Determine the primary key for image modalities (e.g., 'optical', 'sar')
        # Assumes all image modalities in the 'img' dict have the same batch size and spatial dimensions
        img_key = list(img.keys())[0]
        b, _, t, height, width = img[img_key].shape # c is not used, replaced with _

        if stride is None:
            # Calculate number of horizontal and vertical crops without stride (default behavior)
            h_crops_count = int(math.ceil(height / input_size))
            w_crops_count = int(math.ceil(width / input_size))
        else:
            # Calculate number of horizontal and vertical crops with stride
            h_crops_count = math.ceil((height - input_size) / stride) + 1
            w_crops_count = math.ceil((width - input_size) / stride) + 1

        # Generate grid coordinates for cropping
        h_grid = torch.linspace(0, height - input_size, h_crops_count).round().long()
        w_grid = torch.linspace(0, width - input_size, w_crops_count).round().long()
        num_crops_per_img = h_crops_count * w_crops_count

        # Crop images for each modality
        img_orig_device = img[img_key].device # Store original device
        
        # Create a new dictionary for cropped images to avoid modifying the input 'img' dict directly
        # if it's used elsewhere, especially if it's on a different device initially.
        # However, FGSM expects inputs on its specified device.
        # Let's ensure all inputs to FGSM are on the target 'device'.
        # The 'img' dict itself is modified here by replacing full images with crops.
        # This is generally fine if 'img' is a local copy within the batch loop of 'evaluate'.

        for k, v_img_modality in img.items():
            img_crops_modality = []
            # Ensure modality tensor is on the correct device before cropping
            v_img_modality_on_device = v_img_modality.to(device)
            for i in range(h_crops_count):
                for j in range(w_crops_count):
                    crop = v_img_modality_on_device[:, :, :, h_grid[i]:h_grid[i] + input_size, w_grid[j]:w_grid[j] + input_size]
                    img_crops_modality.append(crop)
            img[k] = torch.cat(img_crops_modality, dim=0)


        all_target_crops = []
        target_on_device = target.to(device) # Ensure target is on the correct device
        for i in range(h_crops_count):
            for j in range(w_crops_count):
                target_crop = target_on_device[:, h_grid[i]:h_grid[i] + input_size, w_grid[j]:w_grid[j] + input_size]
                all_target_crops.append(target_crop)
        
        all_target_crops = torch.cat(all_target_crops, dim=0) 

        pred_crops_list = [] 
        pred_adv_crops_list = [] 
        alt_crops_lists = {}  # alternative attack outputs (PGD/APGD: minacc, last), scored like the main one
        
        # Use self.epsilon and self.mask_ratio
        # fgsm = FGSM(model, epsilon=self.epsilon, mask_ratio=self.mask_ratio, device=device)

        fgsm_criterion = torch.nn.CrossEntropyLoss(ignore_index=ignore_index) 
        
        max_batch_crops = max_batch if max_batch is not None else b * num_crops_per_img
        num_crop_batches = int(math.ceil(b * num_crops_per_img / max_batch_crops))

        for i in range(num_crop_batches):
            start_idx = max_batch_crops * i
            end_idx = min(max_batch_crops * (i + 1), b * num_crops_per_img)
            
            img_batch_crops = {k: v_crops[start_idx:end_idx] for k, v_crops in img.items()}
            labels_batch_crops = all_target_crops[start_idx:end_idx]
            
            # adv_images_batch_crops = fgsm.perturb(img_batch_crops, labels_batch_crops, fgsm_criterion)
            # bf16 only for crafting (speed); both scored forward passes run in fp32 so the clean metric
            # matches the standard evaluator (bf16 cost DOFA/Sen1Floods11 ~3.6 mIoU on clean data)
            # ATTACK_AMP = fp16 (default) | bf16 | fp32 selects the crafting precision. bf16 weakens the attacks
            # (DOFA/Sen1Floods11 IFGSM: 53.6 mIoU under bf16 vs 28.9 fp32); fp16 + 2^14 grad scale gives 31.6.
            # ATTACK_BF16=0 is the older spelling of fp32.
            amp = _crafting_amp()
            attack_model = _GradScaleModel(model, FP16_GRAD_SCALE) if amp == "fp16" else model
            alt = {}
            with torch.autocast("cuda", dtype=torch.float16 if amp == "fp16" else torch.bfloat16, enabled=amp != "fp32"):
                adv_images_batch_crops = perform_attack(self.attack_name, attack_model, self.epsilon, self.mask_ratio, device, img_batch_crops, labels_batch_crops, fgsm_criterion, self.attack_kwargs, alt_outputs=alt)
            adv_images_batch_crops = {k: v.float() for k, v in adv_images_batch_crops.items()}

            with torch.no_grad():
                clean_crop_logits = model.forward(img_batch_crops, output_shape=(input_size, input_size)).float()
                adv_crop_logits = model.forward(adv_images_batch_crops, output_shape=(input_size, input_size)).float()
                for name, imgs in alt.items():
                    alt_crops_lists.setdefault(name, []).append(model.forward(
                        {k: v.float() for k, v in imgs.items()}, output_shape=(input_size, input_size)).float())
            
            pred_crops_list.append(clean_crop_logits)
            pred_adv_crops_list.append(adv_crop_logits)

        pred_all_crops = torch.cat(pred_crops_list, dim=0) 
        pred_adv_all_crops = torch.cat(pred_adv_crops_list, dim=0)

        num_classes = pred_all_crops.shape[1] 
        # crops were concatenated crop-major ([crop0 of every sample, crop1 of every sample, ...]); a plain
        # view(b, num_crops, ...) mixed samples whenever b > 1 (latent: test_batch_size is 1)
        pred_all_crops = pred_all_crops.view(num_crops_per_img, b, num_classes, input_size, input_size).transpose(0, 1)
        pred_adv_all_crops = pred_adv_all_crops.view(num_crops_per_img, b, num_classes, input_size, input_size).transpose(0, 1)

        merged_pred = torch.zeros((b, pred_all_crops.shape[2], height, width), device=device) # Ensure merged_pred is on target device
        pred_count = torch.zeros((b, height, width), dtype=torch.long, device=device) # Ensure pred_count is on target device

        merged_pred_adv = torch.zeros((b, pred_adv_all_crops.shape[2], height, width), device=device) # Ensure merged_pred_adv is on target device

        crop_idx = 0
        for i_h_crop in range(h_crops_count):
            for j_w_crop in range(w_crops_count):
                current_crop_pred = pred_all_crops[:, crop_idx, :, :, :]
                current_crop_pred_adv = pred_adv_all_crops[:, crop_idx, :, :, :]
                
                h_start, w_start = h_grid[i_h_crop], w_grid[j_w_crop]
                h_end, w_end = h_start + input_size, w_start + input_size

                merged_pred[:, :, h_start:h_end, w_start:w_end] += current_crop_pred
                pred_count[:, h_start:h_end, w_start:w_end] += 1
                
                merged_pred_adv[:, :, h_start:h_end, w_start:w_end] += current_crop_pred_adv
                crop_idx += 1
        
        merged_pred = merged_pred / (pred_count.unsqueeze(1) + 1e-8)
        merged_pred_adv = merged_pred_adv / (pred_count.unsqueeze(1) + 1e-8) 

        if output_shape is not None:
            merged_pred = F.interpolate(merged_pred, size=output_shape, mode="bilinear", align_corners=False)
            merged_pred_adv = F.interpolate(merged_pred_adv, size=output_shape, mode="bilinear", align_corners=False)

        # alternative attack outputs: same crop-major reshape, overlap averaging and resize as merged_pred_adv
        self._alt_adv_logits = {}
        for name, lst in alt_crops_lists.items():
            crops = torch.cat(lst, dim=0).view(num_crops_per_img, b, num_classes, input_size, input_size).transpose(0, 1)
            merged = torch.zeros((b, num_classes, height, width), device=device)
            ci = 0
            for i_h_crop in range(h_crops_count):
                for j_w_crop in range(w_crops_count):
                    h_start, w_start = h_grid[i_h_crop], w_grid[j_w_crop]
                    merged[:, :, h_start:h_start + input_size, w_start:w_start + input_size] += crops[:, ci]
                    ci += 1
            merged = merged / (pred_count.unsqueeze(1) + 1e-8)
            if output_shape is not None:
                merged = F.interpolate(merged, size=output_shape, mode="bilinear", align_corners=False)
            self._alt_adv_logits[name] = merged
        
        # Move results back to original image device if necessary, though evaluator expects them on self.device
        # return merged_pred.to(img_orig_device), merged_pred_adv.to(img_orig_device)
        return merged_pred, merged_pred_adv


class AdvEvaluator(Evaluator):
    """
    SegEvaluator is a class for evaluating segmentation models. It extends the Evaluator class and provides methods
    to evaluate a model, compute metrics, and log the results.
    Attributes:
        val_loader (DataLoader): DataLoader for the validation dataset.
        exp_dir (str | Path): Directory for saving experiment results.
        device (torch.device): Device to run the evaluation on.
        use_wandb (bool): Flag to indicate whether to use Weights and Biases for logging.
    Methods:
        evaluate(model, model_name='model', model_ckpt_path=None):
            Evaluates the given model on the validation dataset and computes metrics.
        __call__(model, model_name, model_ckpt_path=None):
            Calls the evaluate method. This allows the object to be used as a function.
        compute_metrics(confusion_matrix):
            Computes various metrics such as IoU, precision, recall, F1-score, mean IoU, mean F1-score, and mean accuracy
            from the given confusion matrix.
        log_metrics(metrics):
            Logs the computed metrics. If use_wandb is True, logs the metrics to Weights and Biases.
    """

    def __init__(
            self,
            val_loader: DataLoader,
            exp_dir: str | Path,
            device: torch.device,
            inference_mode: str = 'sliding',
            sliding_inference_batch: int = None,
            use_wandb: bool = False,
            attack_name: str = 'fgsm', # Added attack_name
            epsilon: float = 0.00, # Added epsilon
            mask_ratio: float = 0.1, # Added mask_ratio
            theta: float = 1.0, # Added theta for JSMA
            gamma: float = 0.1, # Added gamma for JSMA
            attack_kwargs: dict = None, # attack hyper-parameters, e.g. from configs/attack/<name>.yaml
    ):
        super().__init__(val_loader, exp_dir, device, inference_mode, sliding_inference_batch, use_wandb)
        self.epsilon = epsilon # Store epsilon
        self.mask_ratio = mask_ratio # Store mask_ratio
        self.attack_name = attack_name # Store the attack name
        self.theta = theta # Store theta for JSMA
        self.gamma = gamma # Store gamma for JSMA
        self.attack_kwargs = _resolve_attack_kwargs(attack_name, attack_kwargs, theta, gamma)

    @torch.no_grad() 
    def evaluate(self, model, model_name='model', model_ckpt_path=None):
        t = time.time()
        adv_logits = None 

        if model_ckpt_path is not None:
            # load on CPU: load_state_dict copies into the model's device; end-to-end checkpoints carry optimizer
            # state (CROMA-joint 8.4 GB) that does not fit the 10 GB slice if deserialised onto the GPU
            model_dict = torch.load(model_ckpt_path, map_location="cpu", weights_only=False)
            if hasattr(model, 'module'): 
                model_to_load = model.module
            else:
                model_to_load = model
            
            if "model" in model_dict:
                model_to_load.load_state_dict(model_dict["model"])
            else:
                model_to_load.load_state_dict(model_dict)

            self.logger.info(f"Loaded {os.path.basename(model_ckpt_path)} for evaluation")
        model.eval() # Ensure model is in eval mode
        self.attack_description = describe_attack(
            build_attack(self.attack_name, model, self.epsilon, self.mask_ratio, self.device, self.attack_kwargs))
        self.attack_description = {**self.attack_description, "crafting_precision": _crafting_amp() if self.inference_mode == "sliding" else "fp32"}

        tag = f"Evaluating {model_name} on {self.split} set"
        confusion_matrix = torch.zeros(
            (self.num_classes, self.num_classes), device=self.device
        )
        
        adv_confusion_matrix = torch.zeros(
            (self.num_classes, self.num_classes), device=self.device
        )
        total_prediction_changes = 0
        total_valid_pixels_evaluated = 0
        alt_confusion = {}  # PGD/APGD alternative outputs (minacc, last): one confusion matrix each

        for batch_idx, data in enumerate(tqdm(self.val_loader, desc=tag)):
            self._alt_adv_logits = {}

            image, target = data["image"], data["target"]
            # Move image and target to self.device at the beginning of the batch
            image_on_device = {k: v.to(self.device) for k, v in image.items()}
            target_on_device = target.to(self.device)
            
            input_size_sliding = -1 # Initialize
            if self.inference_mode == "sliding":
                if hasattr(model, 'module') and hasattr(model.module, 'encoder') and hasattr(model.module.encoder, 'input_size'):
                    input_size_sliding = model.module.encoder.input_size
                elif hasattr(model, 'encoder') and hasattr(model.encoder, 'input_size'):
                    input_size_sliding = model.encoder.input_size
                else:
                    self.logger.error("Sliding inference mode: Could not determine input_size from model.encoder.input_size. Please ensure the model has this attribute.")
                    # Potentially raise an error or use a configured default, though this is risky.
                    # For now, this will likely cause an error if not set.
                    # Consider adding a default or configuration for input_size_sliding if models vary.
                    raise ValueError("input_size for sliding window not found on model.")


            if self.inference_mode == "sliding":
                # Pass image_on_device and target_on_device
                logits, adv_logits = self.sliding_adversarial_inference(
                    model, image_on_device, target_on_device, input_size_sliding, 
                    self.ignore_index, self.device, 
                    output_shape=target_on_device.shape[-2:],
                    max_batch=self.sliding_inference_batch
                )
            elif self.inference_mode == "whole":
                segmentation_loss_fn = torch.nn.CrossEntropyLoss(ignore_index=self.ignore_index)
                # Use self.epsilon and self.mask_ratio
                # fgsm = FGSM(model, epsilon=self.epsilon, mask_ratio=self.mask_ratio, device=self.device)
                # Pass image_on_device and target_on_device
                # adv_images = fgsm.perturb(image_on_device, target_on_device, segmentation_loss_fn)
                alt = {}
                adv_images = perform_attack(self.attack_name, model, self.epsilon, self.mask_ratio, self.device, image_on_device, target_on_device, segmentation_loss_fn, self.attack_kwargs, alt_outputs=alt)
                # print(adv_images[k].min().item(), adv_images[k].max().item())
                # adv_images[k] = torch.clamp(v_img_adv + self.epsilon * grad_sign, 0, 1).detach()
                # print(adv_images[k].min().item(), adv_images[k].max().item())
                with torch.no_grad():
                    adv_logits = model(adv_images, output_shape=target_on_device.shape[-2:])
                    logits = model(image_on_device, output_shape=target_on_device.shape[-2:])
                    self._alt_adv_logits = {name: model(imgs, output_shape=target_on_device.shape[-2:])
                                            for name, imgs in alt.items()}
            else:
                raise NotImplementedError(f"Inference mode {self.inference_mode} is not implemented.")
            
            pred = None
            adv_pred = None

            if logits.shape[1] == 1: 
                pred = (torch.sigmoid(logits) > 0.5).type(torch.int64).squeeze(dim=1)
            else: 
                pred = torch.argmax(logits, dim=1)
            
            if adv_logits is not None:
                if adv_logits.shape[1] == 1: 
                    adv_pred = (torch.sigmoid(adv_logits) > 0.5).type(torch.int64).squeeze(dim=1)
                else: 
                    adv_pred = torch.argmax(adv_logits, dim=1)
            
            valid_mask = target_on_device != self.ignore_index # Use target_on_device for mask
            masked_pred = pred[valid_mask]
            masked_target = target_on_device[valid_mask] 
            
            if masked_pred.numel() > 0: 
                count = torch.bincount(
                    (masked_pred * self.num_classes + masked_target), minlength=self.num_classes ** 2
                )
                confusion_matrix += count.view(self.num_classes, self.num_classes)
            
            if adv_pred is not None:
                masked_adv_pred = adv_pred[valid_mask]
                
                # This sum should happen for every batch, regardless of masked_adv_pred.numel() for this specific batch,
                # as long as there was a valid_mask.
                # total_valid_pixels_evaluated accumulates over all valid pixels in the dataset.
                current_valid_pixels = valid_mask.sum().item()
                if current_valid_pixels > 0 : # Only add if there were valid pixels in this batch
                    total_valid_pixels_evaluated += current_valid_pixels
                    if masked_adv_pred.numel() > 0 and masked_pred.numel() == masked_adv_pred.numel(): # Ensure comparability
                        prediction_changes = (masked_pred != masked_adv_pred).sum().item()
                        total_prediction_changes += prediction_changes
                
                if masked_adv_pred.numel() > 0:
                    adv_count = torch.bincount(
                        (masked_adv_pred * self.num_classes + masked_target), minlength=self.num_classes ** 2
                    )
                    adv_confusion_matrix += adv_count.view(self.num_classes, self.num_classes)

            for name, alt_logits in self._alt_adv_logits.items():
                if alt_logits.shape[1] == 1:
                    alt_pred = (torch.sigmoid(alt_logits) > 0.5).type(torch.int64).squeeze(dim=1)
                else:
                    alt_pred = torch.argmax(alt_logits, dim=1)
                cm = alt_confusion.setdefault(name, torch.zeros((self.num_classes, self.num_classes), device=self.device))
                masked_alt_pred = alt_pred[valid_mask]
                if masked_alt_pred.numel() > 0:
                    cm += torch.bincount(masked_alt_pred * self.num_classes + masked_target,
                                         minlength=self.num_classes ** 2).view(self.num_classes, self.num_classes)

        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(
                confusion_matrix, op=torch.distributed.ReduceOp.SUM
            )
        metrics = self.compute_metrics(confusion_matrix.cpu())
        
        if self.inference_mode == "whole" or self.inference_mode == "sliding":
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(
                    adv_confusion_matrix, op=torch.distributed.ReduceOp.SUM
                )
                
                # Aggregate total_prediction_changes and total_valid_pixels_evaluated across processes
                total_prediction_changes_tensor = torch.tensor(total_prediction_changes, dtype=torch.float32, device=self.device) # Use float for sum if numbers can be large
                torch.distributed.all_reduce(total_prediction_changes_tensor, op=torch.distributed.ReduceOp.SUM)
                total_prediction_changes = total_prediction_changes_tensor.item()

                total_valid_pixels_evaluated_tensor = torch.tensor(total_valid_pixels_evaluated, dtype=torch.float32, device=self.device)
                torch.distributed.all_reduce(total_valid_pixels_evaluated_tensor, op=torch.distributed.ReduceOp.SUM)
                total_valid_pixels_evaluated = total_valid_pixels_evaluated_tensor.item()

            adv_metrics = self.compute_metrics(adv_confusion_matrix.cpu())
            
            attack_success_rate = total_prediction_changes / total_valid_pixels_evaluated if total_valid_pixels_evaluated > 0 else 0.0
            
            robustness_metrics = self.compute_robustness_metrics(metrics, adv_metrics)
            robustness_metrics["attack_success_rate"] = attack_success_rate
            # Ensure these are integers if they represent counts
            robustness_metrics["total_prediction_changes"] = int(total_prediction_changes)
            robustness_metrics["total_valid_pixels_evaluated"] = int(total_valid_pixels_evaluated)
            
            self.log_robustness_metrics(robustness_metrics, metrics, adv_metrics)

            # Alternative outputs of the same attack run (PGD/APGD on segmentation). The main "Adversarial mIoU"
            # above is unchanged (per-sample max-loss iterate); these lines use a different label so existing
            # log parsers ("Adversarial mIoU:") do not pick them up.
            for name, cm in sorted(alt_confusion.items()):
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(cm, op=torch.distributed.ReduceOp.SUM)
                alt_metrics = self.compute_metrics(cm.cpu())
                robustness_metrics[f"alt_{name}"] = alt_metrics
                self.logger.info(f"  Alt-select [{name}] mIoU: {alt_metrics['mIoU']:.4f}  mF1: {alt_metrics['mF1']:.4f}  "
                                 f"mAcc: {alt_metrics['mAcc']:.4f}")
        else:
            self.log_metrics(metrics)

        used_time = time.time() - t
        # Consider returning adv_metrics and robustness_metrics if needed by the caller
        if self.inference_mode == "whole" or self.inference_mode == "sliding":
            return metrics, adv_metrics, robustness_metrics, used_time
        else:
            return metrics, used_time

    @torch.no_grad()
    def __call__(self, model, model_name, model_ckpt_path=None):
        return self.evaluate(model, model_name, model_ckpt_path)

    def compute_metrics(self, confusion_matrix):
        # Calculate IoU for each class
        intersection = torch.diag(confusion_matrix)
        union = confusion_matrix.sum(dim=1) + confusion_matrix.sum(dim=0) - intersection
        iou = (intersection / (union + 1e-6)) * 100

        # Calculate precision and recall for each class
        precision = intersection / (confusion_matrix.sum(dim=0) + 1e-6) * 100
        recall = intersection / (confusion_matrix.sum(dim=1) + 1e-6) * 100

        # Calculate F1-score for each class
        f1 = 2 * (precision * recall) / (precision + recall + 1e-6)

        # Calculate mean IoU, mean F1-score, and mean Accuracy
        miou = iou.mean().item()
        mf1 = f1.mean().item()
        macc = (intersection.sum() / (confusion_matrix.sum() + 1e-6)).item() * 100

        # Convert metrics to CPU and to Python scalars
        iou = iou.cpu()
        f1 = f1.cpu()
        precision = precision.cpu()
        recall = recall.cpu()

        # Prepare the metrics dictionary
        metrics = {
            "IoU": [iou[i].item() for i in range(self.num_classes)],
            "mIoU": miou,
            "F1": [f1[i].item() for i in range(self.num_classes)],
            "mF1": mf1,
            "mAcc": macc,
            "Precision": [precision[i].item() for i in range(self.num_classes)],
            "Recall": [recall[i].item() for i in range(self.num_classes)],
        }

        return metrics
    
    def compute_robustness_metrics(self, clean_metrics, adv_metrics):
        """Compute robustness metrics comparing clean vs adversarial performance."""
        robustness_metrics = {}
        
        # mIoU robustness
        clean_miou = clean_metrics["mIoU"]
        adv_miou = adv_metrics["mIoU"]
        robustness_metrics["mIoU_drop"] = clean_miou - adv_miou
        robustness_metrics["mIoU_robust_ratio"] = adv_miou / clean_miou if clean_miou > 0 else 0.0
        
        # Attack parameters
        robustness_metrics["attack_name"] = self.attack_name
        robustness_metrics["epsilon"] = self.epsilon
        robustness_metrics["mask_ratio"] = self.mask_ratio
        
        # mF1 robustness
        clean_mf1 = clean_metrics["mF1"]
        adv_mf1 = adv_metrics["mF1"]
        robustness_metrics["mF1_drop"] = clean_mf1 - adv_mf1
        robustness_metrics["mF1_robust_ratio"] = adv_mf1 / clean_mf1 if clean_mf1 > 0 else 0.0
        
        # Accuracy robustness
        clean_acc = clean_metrics["mAcc"]
        adv_acc = adv_metrics["mAcc"]
        robustness_metrics["mAcc_drop"] = clean_acc - adv_acc
        robustness_metrics["mAcc_robust_ratio"] = adv_acc / clean_acc if clean_acc > 0 else 0.0
        
        return robustness_metrics

    def log_robustness_metrics(self, robustness_metrics, clean_metrics, adv_metrics):
        """Log comprehensive robustness comparison."""
        self.logger.info("=" * 60)
        self.logger.info("ROBUSTNESS EVALUATION SUMMARY")
        self.logger.info("=" * 60)
        
        # Log attack parameters
        self.logger.info(f"Attack Configuration:")
        self.logger.info(f"  - Attack Name: {robustness_metrics.get('attack_name', 'N/A')}")
        self.logger.info(f"  - Epsilon (ε): {robustness_metrics.get('epsilon', 'N/A')}")
        self.logger.info(f"  - Mask Ratio: {robustness_metrics.get('mask_ratio', 'N/A')}")
        self.logger.info(f"  - Resolved: {getattr(self, 'attack_description', 'N/A')}")
        
        # Log performance comparison
        self.logger.info(f"\nPerformance Comparison:")
        self.logger.info(f"  Clean mIoU:      {clean_metrics['mIoU']:.4f}")
        self.logger.info(f"  Adversarial mIoU: {adv_metrics['mIoU']:.4f}")
        self.logger.info(f"  mIoU Drop:       {robustness_metrics['mIoU_drop']:.4f}")
        self.logger.info(f"  mIoU Ratio:      {robustness_metrics['mIoU_robust_ratio']:.4f}")
        
        self.logger.info(f"\n  Clean mF1:       {clean_metrics['mF1']:.4f}")
        self.logger.info(f"  Adversarial mF1: {adv_metrics['mF1']:.4f}")
        self.logger.info(f"  mF1 Drop:        {robustness_metrics['mF1_drop']:.4f}")
        self.logger.info(f"  mF1 Ratio:       {robustness_metrics['mF1_robust_ratio']:.4f}")
        
        self.logger.info(f"\n  Clean mAcc:      {clean_metrics['mAcc']:.4f}")
        self.logger.info(f"  Adversarial mAcc: {adv_metrics['mAcc']:.4f}")
        self.logger.info(f"  mAcc Drop:       {robustness_metrics['mAcc_drop']:.4f}")
        self.logger.info(f"  mAcc Ratio:      {robustness_metrics['mAcc_robust_ratio']:.4f}")
        
        # Log attack effectiveness if available
        if "attack_success_rate" in robustness_metrics:
            self.logger.info(f"\nAttack Effectiveness:")
            self.logger.info(f"  Attack Success Rate: {robustness_metrics['attack_success_rate']:.4f}")
            self.logger.info(f"  Prediction Changes:  {robustness_metrics.get('total_prediction_changes', 'N/A')}")
            self.logger.info(f"  Total Valid Pixels:  {robustness_metrics.get('total_valid_pixels_evaluated', 'N/A')}")
        
        # Log to wandb if enabled
        if self.use_wandb and self.rank == 0:
            wandb_metrics = {f"{self.split}_robust_{k}": v for k, v in robustness_metrics.items()}
            wandb_metrics.update({f"{self.split}_clean_{k}": v for k, v in clean_metrics.items()})
            wandb_metrics.update({f"{self.split}_adv_{k}": v for k, v in adv_metrics.items()})
            wandb.log(wandb_metrics)

    def log_metrics(self, metrics):
        def format_metric(name, values, mean_value):
            header = f"------- {name} --------\n"
            metric_str = (
                    "\n".join(
                        c.ljust(self.max_name_len, " ") + "\t{:>7}".format("%.3f" % num)
                        for c, num in zip(self.classes, values)
                    )
                    + "\n"
            )
            mean_str = (
                    "-------------------\n"
                    + "Mean".ljust(self.max_name_len, " ")
                    + "\t{:>7}".format("%.3f" % mean_value)
            )
            return header + metric_str + mean_str

        iou_str = format_metric("IoU", metrics["IoU"], metrics["mIoU"])
        f1_str = format_metric("F1-score", metrics["F1"], metrics["mF1"])

        precision_mean = sum(metrics["Precision"]) / len(metrics["Precision"]) if metrics["Precision"] else 0.0
        recall_mean = sum(metrics["Recall"]) / len(metrics["Recall"]) if metrics["Recall"] else 0.0

        precision_str = format_metric("Precision", metrics["Precision"], precision_mean)
        recall_str = format_metric("Recall", metrics["Recall"], recall_mean)

        macc_str = f"Mean Accuracy: {metrics['mAcc']:.3f} \n"

        self.logger.info(iou_str)
        self.logger.info(f1_str)
        self.logger.info(precision_str)
        self.logger.info(recall_str)
        self.logger.info(macc_str)

        if self.use_wandb and self.rank == 0:
            wandb.log(
                {
                    f"{self.split}_mIoU": metrics["mIoU"],
                    f"{self.split}_mF1": metrics["mF1"],
                    f"{self.split}_mAcc": metrics["mAcc"],
                    **{
                        f"{self.split}_IoU_{c}": v
                        for c, v in zip(self.classes, metrics["IoU"])
                    },
                    **{
                        f"{self.split}_F1_{c}": v
                        for c, v in zip(self.classes, metrics["F1"])
                    },
                    **{
                        f"{self.split}_Precision_{c}": v
                        for c, v in zip(self.classes, metrics["Precision"])
                    },
                    **{
                        f"{self.split}_Recall_{c}": v
                        for c, v in zip(self.classes, metrics["Recall"])
                    },
                }
            )


class RegEvaluator(Evaluator):
    """
    RegEvaluator is a subclass of Evaluator designed for regression tasks. It evaluates a given model on a validation dataset and computes metrics such as Mean Squared Error (MSE) and Root Mean Squared Error (RMSE).
    Attributes:
        val_loader (DataLoader): DataLoader for the validation dataset.
        exp_dir (str | Path): Directory for saving experiment results.
        device (torch.device): Device to run the evaluation on (e.g., CPU or GPU).
        use_wandb (bool): Flag to indicate whether to log metrics to Weights and Biases (wandb).
    Methods:
        evaluate(model, model_name='model', model_ckpt_path=None):
            Evaluates the model on the validation dataset and computes MSE and RMSE.
        __call__(model, model_name='model', model_ckpt_path=None):
            Calls the evaluate method. This allows the object to be used as a function.
        log_metrics(metrics):
            Logs the computed metrics (MSE and RMSE) to the logger and optionally to wandb.
    """

    def __init__(
            self,
            val_loader: DataLoader,
            exp_dir: str | Path,
            device: torch.device,
            inference_mode: str = 'sliding',
            sliding_inference_batch: int = None,
            use_wandb: bool = False,
    ):
        super().__init__(val_loader, exp_dir, device, inference_mode, sliding_inference_batch, use_wandb)

    @torch.no_grad()
    def evaluate(self, model, model_name='model', model_ckpt_path=None):
        t = time.time()

        if model_ckpt_path is not None:
            model_dict = torch.load(model_ckpt_path, map_location="cpu")
            model_name = os.path.basename(model_ckpt_path).split('.')[0]
            if 'model' in model_dict:
                model.module.load_state_dict(model_dict["model"])
            else:
                model.module.load_state_dict(model_dict)

            self.logger.info(f"Loaded model from {model_ckpt_path} for evaluation")

        model.eval()

        tag = f'Evaluating {model_name} on {self.split} set'

        mse = torch.zeros(1, device=self.device)

        for batch_idx, data in enumerate(tqdm(self.val_loader, desc=tag)):
            image, target = data['image'], data['target']
            image = {k: v.to(self.device) for k, v in image.items()}
            target = target.to(self.device)

            if self.inference_mode == "sliding":
                input_size = model.module.encoder.input_size
                logits = self.sliding_inference(model, image, input_size, output_shape=target.shape[-2:],
                                                max_batch=self.sliding_inference_batch).squeeze(dim=1)
            elif self.inference_mode == "whole":
                logits = model(image, output_shape=target.shape[-2:]).squeeze(dim=1)
            else:
                raise NotImplementedError((f"Inference mode {self.inference_mode} is not implemented."))

            mse += F.mse_loss(logits, target)

        torch.distributed.all_reduce(mse, op=torch.distributed.ReduceOp.SUM)
        mse = mse / len(self.val_loader)

        metrics = {"MSE": mse.item(), "RMSE": torch.sqrt(mse).item()}
        self.log_metrics(metrics)

        used_time = time.time() - t

        return metrics, used_time

    @torch.no_grad()
    def __call__(self, model, model_name='model', model_ckpt_path=None):
        return self.evaluate(model, model_name, model_ckpt_path)

    def log_metrics(self, metrics):
        header = "------- MSE and RMSE --------\n"
        mse = "-------------------\n" + 'MSE \t{:>7}'.format('%.3f' % metrics['MSE']) + '\n'
        rmse = "-------------------\n" + 'RMSE \t{:>7}'.format('%.3f' % metrics['RMSE'])
        self.logger.info(header + mse + rmse)

        if self.use_wandb and self.rank == 0:
            wandb.log({f"{self.split}_MSE": metrics["MSE"], f"{self.split}_RMSE": metrics["RMSE"]})

    @staticmethod
    def sliding_inference(model, img, input_size, output_shape=None, stride=None, max_batch=None):
        b, c, t, height, width = img[list(img.keys())[0]].shape

        if stride is None:
            h = int(math.ceil(height / input_size))
            w = int(math.ceil(width / input_size))
        else:
            h = math.ceil((height - input_size) / stride) + 1
            w = math.ceil((width - input_size) / stride) + 1

        h_grid = torch.linspace(0, height - input_size, h).round().long()
        w_grid = torch.linspace(0, width - input_size, w).round().long()
        num_crops_per_img = h * w

        for k, v in img.items():
            img_crops = []
            for i in range(h):
                for j in range(w):
                    img_crops.append(v[:, :, :, h_grid[i]:h_grid[i] + input_size, w_grid[j]:w_grid[j] + input_size])
            img[k] = torch.cat(img_crops, dim=0)

        pred = []
        max_batch = max_batch if max_batch is not None else b * num_crops_per_img
        batch_num = int(math.ceil(b * num_crops_per_img / max_batch))
        for i in range(batch_num):
            img_ = {k: v[max_batch * i: min(max_batch * i + max_batch, b * num_crops_per_img)] for k, v in img.items()}
            pred_ = model.forward(img_, output_shape=(input_size, input_size))
            pred.append(pred_)
        pred = torch.cat(pred, dim=0)
        pred = pred.view(num_crops_per_img, b, -1, input_size, input_size).transpose(0, 1)

        merged_pred = torch.zeros((b, pred.shape[2], height, width), device=pred.device)
        pred_count = torch.zeros((b, height, width), dtype=torch.long, device=pred.device)
        for i in range(h):
            for j in range(w):
                merged_pred[:, :, h_grid[i]:h_grid[i] + input_size,
                w_grid[j]:w_grid[j] + input_size] += pred[:, w * i + j]
                pred_count[:, h_grid[i]:h_grid[i] + input_size,
                w_grid[j]:w_grid[j] + input_size] += 1

        merged_pred = merged_pred / pred_count.unsqueeze(1)
        if output_shape is not None:
            merged_pred = F.interpolate(merged_pred, size=output_shape, mode="bilinear")

        return merged_pred


class AdvLinearClassificationEvaluator(Evaluator):
    """
    AdvLinearClassificationEvaluator is a class for evaluating classification models under adversarial attacks.
    It extends the Evaluator class and provides methods to evaluate a model on both clean and adversarial examples,
    compute robustness metrics, and log the results.
    
    Attributes:
        val_loader (DataLoader): DataLoader for the validation dataset.
        exp_dir (str | Path): Directory for saving experiment results.
        device (torch.device): Device to run the evaluation on.
        use_wandb (bool): Flag to indicate whether to use Weights and Biases for logging.
        attack_name (str): Name of the adversarial attack to use.
        epsilon (float): Perturbation magnitude for the attack.
        mask_ratio (float): Ratio of pixels to perturb.
        multi_label (bool): Flag to indicate multi-label evaluation.
        topk (int): For multi-label: if > 1, use top-k selection.
    
    Methods:
        evaluate(model, model_name='model', model_ckpt_path=None):
            Evaluates the given model on both clean and adversarial examples and computes metrics.
        __call__(model, model_name, model_ckpt_path=None):
            Calls the evaluate method. This allows the object to be used as a function.
        compute_robustness_metrics(clean_metrics, adv_metrics):
            Computes robustness metrics comparing clean and adversarial performance.
        log_robustness_metrics(robustness_metrics, clean_metrics, adv_metrics):
            Logs the computed robustness metrics.
    """

    def __init__(
            self,
            val_loader: DataLoader,
            exp_dir: str | Path,
            device: torch.device,
            inference_mode: str = 'whole',
            sliding_inference_batch: int = None,
            use_wandb: bool = False,
            attack_name: str = 'fgsm',
            epsilon: float = 0.01,
            mask_ratio: float = 1.0,
            theta: float = 1.0,
            gamma: float = 0.1,
            multi_label: bool = False,
            topk: int = 1,
            attack_kwargs: dict = None,
    ):
        super().__init__(val_loader, exp_dir, device, inference_mode, sliding_inference_batch, use_wandb)
        self.attack_name = attack_name
        self.epsilon = epsilon
        self.mask_ratio = mask_ratio
        self.theta = theta
        self.gamma = gamma
        self.attack_kwargs = _resolve_attack_kwargs(attack_name, attack_kwargs, theta, gamma)
        self.multi_label = multi_label
        self.topk = topk

    @torch.no_grad()
    def evaluate(self, model, model_name='model', model_ckpt_path=None):
        t = time.time()

        if model_ckpt_path is not None:
            model_dict = torch.load(model_ckpt_path, map_location="cpu", weights_only=False)
            model_name = os.path.basename(model_ckpt_path).split(".")[0]
            if "model" in model_dict:
                if hasattr(model, 'module'):
                    model.module.load_state_dict(model_dict["model"])
                else:
                    model.load_state_dict(model_dict["model"])
            else:
                if hasattr(model, 'module'):
                    model.module.load_state_dict(model_dict)
                else:
                    model.load_state_dict(model_dict)
            self.logger.info(f"Loaded {model_name} for evaluation")

        model.eval()
        self.attack_description = describe_attack(
            build_attack(self.attack_name, model, self.epsilon, self.mask_ratio, self.device, self.attack_kwargs))
        self.attack_description = {**self.attack_description, "crafting_precision": "fp32"}

        # Initialize metrics storage
        clean_all_preds = []
        clean_all_targets = []
        adv_all_preds = []
        adv_all_targets = []
        clean_total_correct = 0
        adv_total_correct = 0
        total_samples = 0
        clean_all_probs = []  # multi-label only: sigmoid scores, for threshold-free mAP
        adv_all_probs = []

        # Define loss function for adversarial attacks
        if self.multi_label:
            criterion = nn.BCEWithLogitsLoss()
        else:
            criterion = nn.CrossEntropyLoss(ignore_index=getattr(self.val_loader.dataset, 'ignore_index', -100))

        tag = f"Evaluating {model_name} on {self.split} set (Clean vs {self.attack_name.upper()})"
        for batch_idx, data in enumerate(tqdm(self.val_loader, desc=tag)):
            image, target = data["image"], data["target"]
            image = {k: v.to(self.device) for k, v in image.items()}
            target = target.to(self.device)

            # Clean evaluation
            with torch.no_grad():
                clean_logits = model(image)

            # Adversarial evaluation
            adv_images = perform_attack(
                self.attack_name, model, self.epsilon, self.mask_ratio, 
                self.device, image, target, criterion, self.attack_kwargs
            )
            
            with torch.no_grad():
                adv_logits = model(adv_images)

            # Process predictions for both clean and adversarial
            if self.multi_label:
                # Multi-label evaluation
                clean_preds_prob = torch.sigmoid(clean_logits)
                adv_preds_prob = torch.sigmoid(adv_logits)
                
                if self.topk > 1:
                    clean_topk_indices = clean_preds_prob.topk(self.topk, dim=1).indices
                    clean_preds = torch.zeros_like(clean_preds_prob, dtype=torch.int)
                    clean_preds.scatter_(1, clean_topk_indices, 1)
                    
                    adv_topk_indices = adv_preds_prob.topk(self.topk, dim=1).indices
                    adv_preds = torch.zeros_like(adv_preds_prob, dtype=torch.int)
                    adv_preds.scatter_(1, adv_topk_indices, 1)
                else:
                    clean_preds = (clean_preds_prob > 0.5).int()
                    adv_preds = (adv_preds_prob > 0.5).int()

                clean_all_preds.append(clean_preds.cpu().numpy())
                adv_all_preds.append(adv_preds.cpu().numpy())
                clean_all_targets.append(target.cpu().numpy())
                adv_all_targets.append(target.cpu().numpy())
                clean_all_probs.append(clean_preds_prob.float().cpu().numpy())
                adv_all_probs.append(adv_preds_prob.float().cpu().numpy())
            else:
                # Single-label classification
                clean_preds = torch.argmax(clean_logits, dim=1)
                adv_preds = torch.argmax(adv_logits, dim=1)

                clean_total_correct += (clean_preds == target).sum().item()
                adv_total_correct += (adv_preds == target).sum().item()
                total_samples += target.numel()

                clean_all_preds.append(clean_preds.cpu().numpy())
                adv_all_preds.append(adv_preds.cpu().numpy())
                clean_all_targets.append(target.cpu().numpy())
                adv_all_targets.append(target.cpu().numpy())

        # Concatenate all predictions and targets
        clean_all_preds = np.concatenate(clean_all_preds, axis=0)
        adv_all_preds = np.concatenate(adv_all_preds, axis=0)
        clean_all_targets = np.concatenate(clean_all_targets, axis=0)
        adv_all_targets = np.concatenate(adv_all_targets, axis=0)

        # Compute metrics
        if self.multi_label:
            # Multi-label metrics
            clean_accuracy = sklearn.metrics.accuracy_score(clean_all_targets, clean_all_preds)
            clean_precision, clean_recall, clean_f1, _ = sklearn.metrics.precision_recall_fscore_support(
                clean_all_targets, clean_all_preds, average="micro", zero_division=0)
            
            adv_accuracy = sklearn.metrics.accuracy_score(adv_all_targets, adv_all_preds)
            adv_precision, adv_recall, adv_f1, _ = sklearn.metrics.precision_recall_fscore_support(
                adv_all_targets, adv_all_preds, average="micro", zero_division=0)
        else:
            # Single-label metrics
            clean_accuracy = clean_total_correct / total_samples if total_samples > 0 else 0
            adv_accuracy = adv_total_correct / total_samples if total_samples > 0 else 0

            clean_precision, clean_recall, clean_f1, _ = sklearn.metrics.precision_recall_fscore_support(
                clean_all_targets, clean_all_preds, labels=list(range(self.num_classes)), average="macro", zero_division=0)
            adv_precision, adv_recall, adv_f1, _ = sklearn.metrics.precision_recall_fscore_support(
                adv_all_targets, adv_all_preds, labels=list(range(self.num_classes)), average="macro", zero_division=0)

        clean_metrics = {
            "accuracy": clean_accuracy,
            "precision": clean_precision,
            "recall": clean_recall,
            "F1": clean_f1,
        }

        adv_metrics = {
            "accuracy": adv_accuracy,
            "precision": adv_precision,
            "recall": adv_recall,
            "F1": adv_f1,
        }

        # Compute robustness metrics
        robustness_metrics = self.compute_robustness_metrics(clean_metrics, adv_metrics)

        # Log all metrics
        self.log_robustness_metrics(robustness_metrics, clean_metrics, adv_metrics)

        if self.multi_label:
            # "F1" above stays micro-F1 (unchanged); these are the extra multi-label diagnostics
            for tag, preds, probs, metrics in (("Clean", clean_all_preds, clean_all_probs, clean_metrics),
                                                ("Adv", adv_all_preds, adv_all_probs, adv_metrics)):
                metrics.update(self.multilabel_diagnostics(clean_all_targets, preds, np.concatenate(probs, axis=0)))
                self.log_multilabel_diagnostics(tag, metrics)

        used_time = time.time() - t
        return clean_metrics, adv_metrics, robustness_metrics, used_time

    @torch.no_grad()
    def __call__(self, model, model_name='model', model_ckpt_path=None):
        return self.evaluate(model, model_name, model_ckpt_path)

    def multilabel_diagnostics(self, targets, preds, probs):
        """Threshold (0.5 on sigmoid, or top-k) and threshold-free multi-label metrics."""
        targets = targets.astype(int)
        has_pos = targets.sum(0) > 0
        per_class_f1 = sklearn.metrics.f1_score(targets, preds, average=None, zero_division=0)
        return {
            "F1_micro": sklearn.metrics.f1_score(targets, preds, average="micro", zero_division=0),
            "F1_macro": sklearn.metrics.f1_score(targets, preds, average="macro", zero_division=0),
            # macro over classes with >=1 positive in the split (absent classes otherwise count as F1=0)
            "F1_macro_present": float(per_class_f1[has_pos].mean()),
            "F1_per_class": per_class_f1.tolist(),
            # classes with no positive in the split have undefined AP and are excluded
            "mAP": sklearn.metrics.average_precision_score(targets[:, has_pos], probs[:, has_pos], average="macro"),
            "true_positives": int((preds * targets).sum()),
            "mean_pred_labels": float(preds.sum(1).mean()),
            "mean_true_labels": float(targets.sum(1).mean()),
            "frac_empty_pred": float((preds.sum(1) == 0).mean()),
            "frac_pred_complement": float(((preds == 1) == (targets == 0)).all(1).mean()),
        }

    def log_multilabel_diagnostics(self, tag, m):
        scores = m["F1_per_class"]
        # some dataset configs (e.g. mbigearthnet) carry a placeholder class list; fall back to indices so no class
        # is silently dropped by zip()
        names = list(self.classes) if len(self.classes) == len(scores) else [f"class_{i}" for i in range(len(scores))]
        width = max(len(n) for n in names)
        per_class = "\n".join(f"[{self.split}]   {c.ljust(width)}\t{f:.3f}" for c, f in zip(names, scores))
        self.logger.info(
            f"[{self.split}] ------- Multi-label diagnostics ({tag}) --------\n"
            f"[{self.split}] F1 micro / macro / macro(present classes)\t{m['F1_micro']:.3f} / {m['F1_macro']:.3f} / {m['F1_macro_present']:.3f}\n"
            f"[{self.split}] mAP (threshold-free)  \t{m['mAP']:.3f}\n"
            f"[{self.split}] true positives        \t{m['true_positives']}\n"
            f"[{self.split}] labels/image pred|true\t{m['mean_pred_labels']:.3f} | {m['mean_true_labels']:.3f}\n"
            f"[{self.split}] images w/ no prediction\t{m['frac_empty_pred']:.3f}\n"
            f"[{self.split}] images predicting exactly the complement\t{m['frac_pred_complement']:.3f}\n"
            f"[{self.split}] per-class F1:\n{per_class}\n"
        )

    def compute_robustness_metrics(self, clean_metrics, adv_metrics):
        """
        Compute robustness metrics comparing clean and adversarial performance.
        """
        robustness_metrics = {}
        
        for metric_name in ["accuracy", "precision", "recall", "F1"]:
            clean_val = clean_metrics[metric_name]
            adv_val = adv_metrics[metric_name]
            
            # Robustness drop (absolute)
            robustness_drop = clean_val - adv_val
            
            # Robustness drop (relative) - percentage decrease
            robustness_drop_rel = (robustness_drop / clean_val * 100) if clean_val > 0 else 0
            
            # Robustness ratio - how much performance is retained
            robustness_ratio = (adv_val / clean_val) if clean_val > 0 else 0
            
            robustness_metrics[f"{metric_name}_drop"] = robustness_drop
            robustness_metrics[f"{metric_name}_drop_rel"] = robustness_drop_rel
            robustness_metrics[f"{metric_name}_ratio"] = robustness_ratio

        return robustness_metrics

    def log_robustness_metrics(self, robustness_metrics, clean_metrics, adv_metrics):
        """
        Log robustness metrics along with clean and adversarial metrics.
        """
        def format_metric(name, clean_val, adv_val, drop, drop_rel, ratio):
            header = f"[{self.split}] ------- {name} --------\n"
            clean_str = f"[{self.split}] Clean".ljust(self.max_name_len, " ") + "\t{:>7}".format("%.3f" % clean_val)
            adv_str = f"[{self.split}] {self.attack_name.upper()}".ljust(self.max_name_len, " ") + "\t{:>7}".format("%.3f" % adv_val)
            drop_str = f"[{self.split}] Drop".ljust(self.max_name_len, " ") + "\t{:>7}".format("%.3f" % drop)
            drop_rel_str = f"[{self.split}] Drop %".ljust(self.max_name_len, " ") + "\t{:>7}".format("%.1f%%" % drop_rel)
            ratio_str = f"[{self.split}] Ratio".ljust(self.max_name_len, " ") + "\t{:>7}".format("%.3f" % ratio)
            
            return header + clean_str + "\n" + adv_str + "\n" + drop_str + "\n" + drop_rel_str + "\n" + ratio_str + "\n"

        # Log each metric
        for metric_name in ["accuracy", "precision", "recall", "F1"]:
            metric_str = format_metric(
                metric_name.capitalize(),
                clean_metrics[metric_name],
                adv_metrics[metric_name],
                robustness_metrics[f"{metric_name}_drop"],
                robustness_metrics[f"{metric_name}_drop_rel"],
                robustness_metrics[f"{metric_name}_ratio"]
            )
            self.logger.info(metric_str)

        # Log attack parameters
        attack_info = (
            f"[{self.split}] ------- Attack Info --------\n"
            f"[{self.split}] Attack: {self.attack_name}\n"
            f"[{self.split}] Epsilon: {self.epsilon}\n"
            f"[{self.split}] Mask Ratio: {self.mask_ratio}\n"
            f"[{self.split}] Resolved: {getattr(self, 'attack_description', 'N/A')}\n"
        )
        self.logger.info(attack_info)

        # Log to wandb if enabled
        if self.use_wandb and self.rank == 0:
            wandb_logs = {}
            
            # Clean metrics
            for metric_name, value in clean_metrics.items():
                wandb_logs[f"{self.split}_clean_{metric_name}"] = value
            
            # Adversarial metrics
            for metric_name, value in adv_metrics.items():
                wandb_logs[f"{self.split}_{self.attack_name}_{metric_name}"] = value
            
            # Robustness metrics
            for metric_name, value in robustness_metrics.items():
                wandb_logs[f"{self.split}_robustness_{metric_name}"] = value
            
            # Attack parameters
            wandb_logs[f"{self.split}_attack_epsilon"] = self.epsilon
            wandb_logs[f"{self.split}_attack_mask_ratio"] = self.mask_ratio
            
            wandb.log(wandb_logs)
