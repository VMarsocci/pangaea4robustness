#!/usr/bin/env bash
# Training-split adversarial cache for static adversarial training (crafted against a clean checkpoint).
#
#   scripts/make_train_cache.sh CLEAN_CKPT [ATTACK]     (ATTACK default ifgsm, eps 0.1, as in the paper)
#
# Prints the cache directory; pass it to scripts/train.sh as STATIC_AT_CACHE=<dir>.
source "$(dirname "$0")/lib.sh"
[ $# -ge 1 ] || { sed -n '2,6p' "$0"; exit 1; }
ck=$1 atk=${2:-ifgsm}
require_ckpt "$ck"
out=$ck/adv_cache/${atk}_eps$(echo "${EPS:-0.1}" | tr . p)_mask1p0/train
note "craft train split $atk -> $out"
python generate_adversarial_samples.py --ckpt-dir "$ck" --attack "$atk" --attack-config "configs/attack/$atk.yaml" \
  --epsilon "${EPS:-0.1}" --split train --batch-size "${GEN_BATCH:-8}" --output-dir "$out" \
  > "$ck/train_cache_${atk}.stdout" 2>&1 || die "crafting failed (see $ck/train_cache_${atk}.stdout)"
echo "$out"
