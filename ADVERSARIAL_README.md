# Adversarial evaluation guide

How the adversarial experiments in this repository work. Installation, data and the standard PANGAEA train/test
commands are in [README.md](README.md); the commands behind each result of the paper are in
[REPRODUCE.md](REPRODUCE.md).

## Threat model and budget

- **White-box, L-infinity, untargeted.** Attacks maximise the task loss (cross-entropy, or binary cross-entropy for
  multi-label BigEarthNet) with full access to the model.
- **Budget space.** Every attack perturbs the model input *after* `NormalizeMeanStd`, i.e. per-band z-scores computed
  with the statistics in `configs/dataset/*.yaml`. `epsilon` is therefore in z-score units; the physical radius is
  `epsilon * data_std[band]` (reflectance, dB or DN depending on the dataset), different per band and dataset.
  `tools/eps_physical_units.py` prints the conversion. No value-range clamp is applied.
- **Default budget:** `epsilon = 0.1` for every attack.

## Attacks

Implemented in `pangaea/engine/adv_evaluator.py`; settings in `configs/attack/<name>.yaml`, copied into the evaluator
at run time and printed in every log (`Resolved: ...`).

| attack | step | steps | restarts | random start | returned iterate |
|---|---|---|---|---|---|
| `fgsm` | eps | 1 | – | no | – |
| `ifgsm` | eps/steps | 20 | – | no | last |
| `mi-fgsm` | eps/steps, momentum 1.0 | 20 | – | no | last |
| `pgd` | 2.5·eps/steps | 20 | 1 | uniform in the ball | per-sample max loss |
| `apgd` (APGD-CE, Croce & Hein 2020) | 2·eps initial, adaptive | 100 | 1 | uniform in the ball | per-sample best (misclassified, else max loss) |

`apgd` matches AutoAttack's APGD-CE (checked by `tests/test_attacks.py` and `tools/reconcile_attacks.py`).
`jsma` is also implemented in the evaluator but not used in the paper.

## Two evaluation paths

**1. White-box evaluation inside the evaluator** (`simple_experiments.py`, wrapped by `scripts/whitebox.sh`).
For each attack, `simple_experiments.py` backs up `<run_dir>/configs/config.yaml`, switches its evaluator to
`AdvEvaluator` (segmentation) or `AdvLinearClassificationEvaluator` (classification) with the attack settings, runs
`pangaea/run.py --config-name=test ckpt_dir=<run_dir>`, saves the log as
`<attack>_eps<eps>_mask<mask>_<tag>_test.log` and restores the config at the end (also on Ctrl-C / SIGTERM).
Each log reports the clean and the adversarial metric on the same test images.

```bash
python simple_experiments.py results/<run_dir> classification --attacks=fgsm,pgd,apgd [--eps=0.05] [--tag=v2]
python simple_experiments.py results/<run_dir> segmentation   # all five attacks
```

Segmentation test images are evaluated with sliding-window inference; in this path each window (crop) is attacked
independently and the logits are stitched back, which is a slight upper bound on the full-image attack.

**2. Cached adversarial inputs** (`generate_adversarial_samples.py`, then `pangaea/run.py ... adv_cache_dir=`).
Needed whenever the attack is crafted on something other than the scored model and input: band/modality-restricted
attacks, black-box transfer, static adversarial training, clean ablations. The generator writes one `.pt` per test
sample; the standard test command then scores the checkpoint on those inputs:

```bash
python generate_adversarial_samples.py --ckpt-dir results/<run_dir> --attack apgd --attack-config configs/attack/apgd.yaml \
  --epsilon 0.1 --split test --output-dir <cache>/test [--target-bands optical:B4,B3,B2 | --target-modality sar]
python pangaea/run.py --config-name=test ckpt_dir=results/<run_dir> adv_cache_dir=<cache>/test adv_ratio=1.0 \
  test_log_name=<name>_test.log
```

In the resulting `<name>_test.log-0`, the clean metric line is the model's metric **on the cached inputs**. The
run's stored evaluator must be the standard one; the `scripts/` helpers refuse to score a cache if
`configs/config.yaml` still points at the adversarial evaluator (e.g. after an interrupted white-box run).
Segmentation test images larger than the encoder input are attacked as **one full image** through the same
sliding-window grid used for scoring (`SlidingWindowModel`), so the cached image is exactly the one optimised.

- **Restricted attacks** (`--target-bands`, `--target-modality`): the restriction is part of the attack's forward
  pass, so the attack is optimised under it (not attacked everywhere and reset afterwards).
- **Black-box transfer** (`--target-ckpt-dir <target> --compose-onto-clean`): the surrogate's perturbation
  `x_adv - x_clean` is added onto the *target's own* clean sample on the bands both encoders use (rescaled between
  their z-units); every other target band keeps its clean value, so only the perturbation differs from clean.
- **Clean ablation** (`generate_modality_ablation_samples.py --keep optical|sar|optical:B4,B3,B2`): the bands not
  kept are zeroed (= dataset mean); no attack. Same cache format and scoring command.

## Adversarial training

Both variants start from the pretrained initialisation and train for the same number of epochs as the clean
baseline (`scripts/train.sh`):

- **Static:** `adv_cache_dir=<train-split cache> adv_ratio=1.0` replaces every training sample by its cached
  adversarial version (crafted once against the clean checkpoint, `scripts/make_train_cache.sh`).
- **Min-max (Madry):** `adv_train.enabled=true` crafts PGD (default 7 steps, eps 0.1) on every training batch inside
  the training loop (`configs/train.yaml`, `adv_train:` block).

## Precision and memory

- **White-box path:** `ATTACK_AMP=fp16` (default) crafts segmentation attacks under fp16 autocast with a static
  gradient scale of 2^14 at the logits (`ATTACK_FP16_SCALE`); `ATTACK_AMP=fp32` disables autocast. Clean and
  adversarial predictions are always scored in fp32. Do not use bf16: it measurably weakens the attacks
  (DOFA/Sen1Floods11 IFGSM: 53.6 mIoU under bf16 vs 28.9 in fp32 and 31.6 in fp16).
- **Cache path:** `generate_adversarial_samples.py --amp fp32` (default) or `--amp fp16` (same scheme as above).
- **Large multimodal encoders on small GPUs:** `SLIDING_CKPT_CHUNK=n` makes the full-image attack forward the
  sliding-window crops `n` at a time under activation checkpointing. Outputs and gradients are unchanged (up to float rounding); activation
  memory drops to about `n / #crops` of the one-shot pass at the cost of one extra forward per step. CROMA-joint on
  Sen1Floods11 (25 crops of 120 px per 512 px image) needs `--amp fp16` and `SLIDING_CKPT_CHUNK=5` to fit in 12 GB.
- **Single GPU without torchrun:** export `RANK=0 LOCAL_RANK=0 WORLD_SIZE=1` (done by `scripts/lib.sh`).

## Known caveats

- **Cost.** APGD-CE runs 100 iterations (about 5x IFGSM). On one 10-12 GB GPU, a full-image APGD attack on
  CROMA-joint takes about 5 minutes per Sen1Floods11 test image.
- **z-score statistics.** For m-EuroSAT and m-BigEarthNet the GEO-Bench band statistics give z-scored bands with a
  standard deviation of 1.7-3.8 rather than 1, so eps = 0.1 is about 0.03-0.05 of a real per-band standard deviation
  on these two datasets (the same for every model, so model comparisons are unaffected). `tools/zstats.py <run_dir>`
  measures it.
- **AutoAttack** clamps inputs to [0, 1]; `run_autoattack.py` feeds it `u = z/scale + 0.5` (eps rescaled to match)
  so the clamp never binds, and logs the realised L-inf in z-units.
