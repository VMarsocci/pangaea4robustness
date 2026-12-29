# pangaea4sec: adversarial robustness of geospatial foundation models

Code for **"Adversarial Robustness in Earth Observation"**: white-box, band- and modality-restricted, black-box
transfer and adversarial-training experiments on geospatial foundation models (GFMs) for classification and
segmentation. Built on the [PANGAEA](https://github.com/VMarsocci/pangaea-bench) benchmark, whose README follows
below.

## What is in this repository

| Capability | Entry point |
|---|---|
| White-box evaluation of a trained checkpoint (FGSM, I-FGSM, MI-FGSM, PGD, APGD-CE) | `simple_experiments.py` -> `pangaea/engine/adv_evaluator.py` |
| Attack hyper-parameters (one file per attack, logged at run time) | `configs/attack/*.yaml` |
| Cached adversarial inputs: band-subset (`--target-bands`), single-modality (`--target-modality`) and black-box transfer (`--target-ckpt-dir --compose-onto-clean`) attacks | `generate_adversarial_samples.py` |
| Scoring a checkpoint on cached inputs | `pangaea/run.py --config-name=test ... adv_cache_dir=<cache> adv_ratio=1.0` |
| Clean band/modality ablation (no attack) | `generate_modality_ablation_samples.py` |
| Adversarial training: static (train on a cache) and min-max (PGD in the training loop) | `adv_cache_dir=...` / `adv_train.enabled=true` (`configs/train.yaml`) |
| Reference check against AutoAttack | `run_autoattack.py`, `tools/reconcile_attacks.py` |
| One script per experiment of the paper | `scripts/` (see [REPRODUCE.md](REPRODUCE.md)) |
| Unit tests for the attacks | `tests/test_attacks.py` |
| Analysis helpers (log parsing, eps in physical units, z-score statistics) | `tools/` |

Models: ResNet18/50 (ImageNet-pretrained and from scratch), ViT-B (pretrained and from scratch), UNet, DOFA,
RemoteCLIP, CROMA, TerraMind (tiny, base). Datasets: m-EuroSAT, m-BigEarthNet, m-pv4ger (GEO-Bench
classification), Sen1Floods11, MADOS, HLS Burn Scars (segmentation).

| Document | Content |
|---|---|
| [ADVERSARIAL_README.md](ADVERSARIAL_README.md) | How the adversarial evaluation works: threat model, attacks, the two evaluation paths, precision/memory options, caveats |
| [REPRODUCE.md](REPRODUCE.md) | Every experiment of the paper and the command that produces it |
| [DATASET_GUIDE.md](DATASET_GUIDE.md) | Dataset details (from PANGAEA) |

## Install

Tested with Python 3.12 and torch 2.11.0 (CUDA 13.0) on a single 10-12 GB GPU.

```bash
python3.12 -m venv .venv && source .venv/bin/activate      # or: uv venv --python 3.12 .venv
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130   # CUDA build for your driver
pip install -r requirements.txt
pip install geobench==1.0.0 --no-deps      # its pandas<2 pin conflicts with xarray; works with pandas 2
pip install -e . --no-deps
python -m pytest tests/test_attacks.py -q -p no:cacheprovider   # CPU, under a minute
```

**Data.** Dataset configs read `${GEO_BENCH_DIR}` or `./data` (see `configs/dataset/*.yaml`, `root_path`): export
`GEO_BENCH_DIR` to the folder holding `classification_v1.0/`, `sen1floods11_v1.1/`, `mados/`, `hlsburnscars/`, or
symlink it as `./data`. `python tools/download_geobench_cls.py` fetches m-BigEarthNet and m-pv4ger.

**Weights.** Encoder configs load from `./pretrained_models/`:

```bash
mkdir -p pretrained_models && cd pretrained_models
wget -nc https://huggingface.co/XShadow/DOFA/resolve/main/DOFA_ViT_base_e100.pth
wget -nc https://huggingface.co/chendelong/RemoteCLIP/resolve/main/RemoteCLIP-ViT-B-32.pt
wget -nc https://huggingface.co/antofuller/CROMA/resolve/main/CROMA_large.pt
wget -nc https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-tiny/resolve/main/TerraMind_v1_tiny.pt
wget -nc https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base/resolve/main/TerraMind_v1_base.pt
cd ..
```

ResNet and ViT ImageNet weights are downloaded automatically on first use.

**Single GPU.** Without `torchrun`, export `RANK=0 LOCAL_RANK=0 WORLD_SIZE=1` (the `scripts/` helpers do it).

## Quick start

```bash
# 1. train a checkpoint (writes results/<run_dir>/)
scripts/train.sh dofa meurosat ft

# 2. white-box attacks on it (one log per attack in the run directory)
scripts/whitebox.sh results/<run_dir>

# 3. attack only the non-RGB optical bands (cached, then scored)
scripts/restricted.sh nonrgb results/<run_dir>

# 4. min-max adversarial training (PGD-7 at eps 0.1 in the training loop)
MINMAX_AT=1 scripts/train.sh dofa meurosat ft
```

`epsilon` is an L-infinity radius in **z-score units** (per-band standard deviations after `NormalizeMeanStd`);
`tools/eps_physical_units.py` converts it to reflectance / dB per band.

## Citation

Please also cite PANGAEA when using the benchmark.

```bibtex
@misc{TODO,
  title  = {Adversarial Robustness in Earth Observation},
  note   = {TODO}
}

@article{marsocci2026pangaea,
  title   = {{PANGAEA}: Assessing Geospatial Foundation Models Capabilities through a Global and Inclusive Benchmark},
  author  = {Marsocci, Valerio and Jia, Yuru and Le Bellier, Georges and Kerekes, David and Zeng, Liang and Hafner, Sebastian and Gerard, Sebastian and Brune, Eric and Yadav, Ritu and Shibli, Ali and Fang, Heng and Ban, Yifang and Vergauwen, Maarten and Audebert, Nicolas and Nascetti, Andrea},
  journal = {IEEE Geoscience and Remote Sensing Magazine},
  volume  = {14},
  number  = {1},
  pages   = {245--285},
  year    = {2026},
  doi     = {10.1109/MGRS.2025.3628194}
}
```

Refer to the original [PANGAEA](https://github.com/VMarsocci/pangaea-bench) for any other info about the original repo (e.g. how to run other experiments out of this benchmark)
