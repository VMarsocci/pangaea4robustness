# Reproducing the results

Every experiment of *Adversarial Robustness in Earth Observation* and the command that produces it. All scripts are in
`scripts/` (each prints its usage when run without arguments) and append their logs to the checkpoint's run
directory. How the evaluation works: [ADVERSARIAL_README.md](ADVERSARIAL_README.md).

> Table and figure numbers refer to the camera-ready paper. <!-- TODO: fill in the table/figure numbers -->

## 0. Setup

Install as in [README.md](README.md#install), activate the environment (the scripts call `python` and `torchrun`
from `PATH`), then:

```bash
export GEO_BENCH_DIR=/path/to/data      # holds classification_v1.0/, sen1floods11_v1.1/, mados/, hlsburnscars/
mkdir -p pretrained_models              # encoder weights, see README.md
python -m pytest tests/test_attacks.py -q
```

All results were produced serially on a single 10-12 GB GPU. A run counts as complete only when its log contains
the final metrics; every script skips work whose log is already complete, so it can be re-run after an interruption.

## 1. Checkpoints

Every experiment attacks a trained checkpoint. `scripts/train.sh ENCODER DATASET REGIME [SEED]` trains one
(seed 234 for all baselines) and writes `results/<timestamp>_<id>_<encoder>_<decoder>_<dataset>/`; that directory is
the `CKPT_DIR` passed to every other script.

| | |
|---|---|
| Datasets | classification: `meurosat`, `mbigearthnet`, `mpv4ger`; segmentation: `sen1floods11`, `mados`, `hlsburnscars` |
| Regimes | `frozen` (decoder only) and `ft` (end-to-end fine-tuning) |
| Encoders | `resnet50_pretrained`, `resnet50_scratch`, `resnet18_pretrained`, `resnet18_scratch`, `vit`, `vit_scratch`, `dofa`, `remoteclip`, `croma_optical` (`croma_joint` on Sen1Floods11), `terramind_optical_tiny` (`terramind_tiny` on Sen1Floods11), `terramind_optical_base`, `unet_encoder` (with `DECODER=seg_unet`, segmentation) |

```bash
scripts/train.sh dofa meurosat ft
scripts/train.sh croma_joint sen1floods11 frozen
DECODER=seg_unet scripts/train.sh unet_encoder hlsburnscars ft
```

## 2. White-box robustness (main tables)

FGSM, I-FGSM, MI-FGSM, PGD and APGD-CE at eps = 0.1 on every checkpoint of section 1:

```bash
scripts/whitebox.sh results/<run_dir> [results/<run_dir> ...]
```

Output: `<attack>_eps0p1_mask1p0_v2_test.log` per attack, each with the clean and the adversarial metric.
Segmentation attacks are crafted in fp16 (`ATTACK_AMP=fp16`, the default).

## 3. Attack budget

PGD at eps 0.05 / 0.02 / 0.01 and APGD-CE at eps 0.05 / 0.02, on the EuroSAT and Sen1Floods11 checkpoints:

```bash
for e in 0.05 0.02; do EPS=$e ATTACKS=pgd,apgd scripts/whitebox.sh results/<run_dir> ...; done
EPS=0.01 ATTACKS=pgd scripts/whitebox.sh results/<run_dir> ...
```

What eps means physically (reflectance / dB per band): `python tools/eps_physical_units.py`.

## 4. Reference check against AutoAttack

In-house PGD / APGD-CE vs AutoAttack's APGD-CE on the same 1000 test images (with realised L-inf), plus standard
AutoAttack, on the EuroSAT fine-tuned DOFA, ResNet50 and RemoteCLIP checkpoints:

```bash
scripts/autoattack_check.sh results/<run_dir>
```

## 5. Band-restricted attacks

DOFA (13-band optical) on EuroSAT and Sen1Floods11, fine-tuned and frozen; I-FGSM, PGD, APGD-CE at eps 0.1 with only
the non-RGB bands, only the RGB bands, or all bands perturbed (same cache-based protocol for the three):

```bash
for m in nonrgb rgbonly fullband; do scripts/restricted.sh $m results/<dofa_run_dir>; done
scripts/clean_ablation.sh results/<dofa_run_dir> optical:B4,B3,B2      # RGB-only input, no attack (context)
```

## 6. Modality-restricted (cross-modal) attacks, Sen1Floods11

Optical-only, SAR-only and all-modality attacks on the multimodal checkpoints (DOFA fine-tuned, CROMA-joint frozen),
with the clean single-modality ablation as context:

```bash
scripts/clean_ablation.sh results/<run_dir> optical sar
scripts/restricted.sh modality results/<dofa_run_dir>
# CROMA-joint: fp32 crafting does not fit on a 12 GB GPU; the paper uses fp16 + activation checkpointing
ATTACKS=ifgsm,apgd AMP=fp16 SLIDING_CKPT_CHUNK=5 scripts/restricted.sh modality results/<croma_joint_run_dir>
```

Output: `crossmodal_<attack>_eps0p1_<optical|sar|all>_<fp32|fp16>_test.log-0`; the clean-metric line of each log is
the metric on the attacked inputs. CROMA-joint APGD takes about 5 minutes per test image on one 12 GB GPU (about
8 h per modality setting for the 90 test images).

## 7. Black-box transfer

Perturbations crafted on a surrogate and added onto the target's own clean input (`--compose-onto-clean`):
ResNet50 / RemoteCLIP -> DOFA and DOFA -> ResNet50 / RemoteCLIP, on EuroSAT and Sen1Floods11 (fine-tuned), I-FGSM and
APGD-CE at eps 0.1:

```bash
scripts/transfer.sh results/<surrogate_run_dir> results/<target_run_dir> resnet50
```

Compare with the target's clean metric and its white-box logs (section 2).

## 8. Adversarial training

DOFA fine-tuned on EuroSAT and Sen1Floods11, from the pretrained initialisation, same epochs as the clean baseline,
seeds 234-236 (clean baselines for seeds 235/236 trained the same way without adversarial training):

```bash
# static: train on I-FGSM examples crafted once against the clean seed-234 checkpoint
cache=$(scripts/make_train_cache.sh results/<clean_dofa_run_dir> ifgsm)
for s in 234 235 236; do STATIC_AT_CACHE=$cache WORK_DIR=results/static_at_s$s scripts/train.sh dofa meurosat ft $s; done
# min-max (Madry): PGD-7 at eps 0.1 on every training batch
for s in 234 235 236; do MINMAX_AT=1 WORK_DIR=results/minmax_at_s$s scripts/train.sh dofa meurosat ft $s; done
# clean seeds
for s in 235 236; do WORK_DIR=results/clean_s$s scripts/train.sh dofa meurosat ft $s; done
# the same with sen1floods11 in place of meurosat; then evaluate every model as in section 2
scripts/whitebox.sh results/{static_at,minmax_at,clean}_s*/*_dofa_*
```

## 9. Decoder capacity

Frozen DOFA and ResNet50 on Sen1Floods11 with a linear head vs UPerNet, seeds 234-236:

```bash
for s in 234 235 236; do for enc in dofa resnet50_pretrained; do for dec in seg_linear seg_upernet; do
  DECODER=$dec WORK_DIR=results/decoder_${enc}_${dec}_s$s scripts/train.sh $enc sen1floods11 frozen $s
done; done; done
scripts/whitebox.sh results/decoder_*/*_sen1floods11
```

## 10. Figures

```bash
CLS_CKPT=results/<dofa_eurosat_ft_run_dir> SEG_CKPT=results/<dofa_sen1floods11_ft_run_dir> python visualize_attacks.py
```

## Collecting the numbers

```bash
python tools/parse_logs.py results results/all_results.csv
```

One row per evaluation log, with the run's training regime (read from its `train.log-0`) and the metrics found in the log.
