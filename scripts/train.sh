#!/usr/bin/env bash
# Train one checkpoint (clean, static adversarial training, or min-max adversarial training).
#
#   scripts/train.sh ENCODER DATASET REGIME [SEED] [extra Hydra overrides...]
#     ENCODER  any configs/encoder/<name>.yaml. Paper models: resnet50_pretrained, resnet50_scratch, dofa,
#              remoteclip, croma_optical (croma_joint for Sen1Floods11), terramind_optical_tiny (terramind_tiny
#              for Sen1Floods11), vit / vit_scratch, unet_encoder (with DECODER=seg_unet)
#     DATASET  meurosat | mbigearthnet | mpv4ger | sen1floods11 | mados | hlsburnscars
#     REGIME   ft (end-to-end fine-tuning) | frozen (frozen encoder, decoder only)
#     SEED     default 234 (all paper baselines)
#
# Variants (environment):
#   DECODER=seg_linear      linear segmentation head instead of UPerNet (decoder-capacity experiment)
#   STATIC_AT_CACHE=<dir>   static adversarial training: every training sample replaced by its cached adversarial
#                           version (adv_ratio=1.0). Make the cache with scripts/make_train_cache.sh.
#   MINMAX_AT=1             min-max (Madry) adversarial training: PGD-7 at eps 0.1 on every training batch
#   WORK_DIR=<dir>          output root (default results/)
# Adversarially trained models start from the pretrained init with the same number of epochs as the clean baseline.
#
# Output: $WORK_DIR/<timestamp>_<id>_<encoder>_<decoder>_<dataset>/ with checkpoint__best.pth and configs/config.yaml.
source "$(dirname "$0")/lib.sh"
[ $# -ge 3 ] || { sed -n '2,22p' "$0"; exit 1; }
enc=$1 ds=$2 regime=$3 seed=234; shift 3
if [[ ${1:-} =~ ^[0-9]+$ ]]; then seed=$1; shift; fi

case $regime in ft) ft=true ;; frozen) ft=false ;; *) die "REGIME must be ft or frozen" ;; esac
case $ds in
  meurosat|mpv4ger) task="decoder=cls_linear preprocessing=cls_resize criterion=cross_entropy task=linear_classification" ;;
  mbigearthnet)     task="decoder=cls_linear preprocessing=cls_resize criterion=binary_cross_entropy task=linear_classification_multi_label" ;;
  sen1floods11|hlsburnscars) task="decoder=${DECODER:-seg_upernet} preprocessing=seg_default criterion=cross_entropy task=segmentation" ;;
  mados)            task="decoder=${DECODER:-seg_upernet} preprocessing=seg_focus_crop criterion=cross_entropy task=segmentation" ;;
  *) die "unknown dataset $ds" ;;
esac

extra=()
[ -n "${STATIC_AT_CACHE:-}" ] && extra+=(adv_cache_dir="$STATIC_AT_CACHE" adv_ratio=1.0)
[ "${MINMAX_AT:-0}" = 1 ] && extra+=(adv_train.enabled=true adv_train.attack=pgd adv_train.epsilon=0.1 \
                                     adv_train.kwargs.steps=7 adv_train.mix=replace)
[ -n "${STATIC_AT_CACHE:-}" ] && [ "${MINMAX_AT:-0}" = 1 ] && die "STATIC_AT_CACHE and MINMAX_AT are mutually exclusive"

note "train encoder=$enc dataset=$ds finetune=$ft seed=$seed ${extra[*]}"
# shellcheck disable=SC2086
python pangaea/run.py --config-name=train work_dir="${WORK_DIR:-results}" dataset="$ds" encoder="$enc" $task \
  finetune=$ft seed="$seed" "${extra[@]}" "$@"
