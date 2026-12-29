#!/usr/bin/env bash
# Band- and modality-restricted attacks (the restriction is part of the attack, so the attack is optimised under it).
#
#   scripts/restricted.sh MODE CKPT_DIR
#     MODE nonrgb    only the non-RGB optical bands B1,B5-B12 are perturbed (13-band optical models, e.g. DOFA)
#          rgbonly   only B4,B3,B2 are perturbed
#          fullband  every band perturbed, same cache-based protocol (reference for the two above)
#          modality  optical-only, SAR-only and all-modality attacks (multimodal Sen1Floods11 checkpoints:
#                    DOFA, CROMA-joint)
#
# Environment: ATTACKS (default ifgsm,pgd,apgd), EPS (default 0.1), GEN_BATCH (default 4), plus
#   AMP=fp16 + SLIDING_CKPT_CHUNK=5  needed for CROMA-joint on a <=12 GB GPU (fp32 does not fit). Used for the paper's
#                                    CROMA cross-modal results: ATTACKS=ifgsm,apgd AMP=fp16 SLIDING_CKPT_CHUNK=5
#
# Output: CKPT_DIR/<mode>_<attack>_eps<eps>[_<modality>]_<amp>_test.log-0 (the "Clean mIoU"/accuracy line in that log
# is the model's metric on the cached adversarial inputs).
source "$(dirname "$0")/lib.sh"
[ $# -eq 2 ] || { sed -n '2,17p' "$0"; exit 1; }
mode=$1 ck=$2; amp=${AMP:-fp32}
eps_tag=eps$(echo "${EPS:-0.1}" | tr . p)
IFS=, read -r -a attacks <<< "${ATTACKS:-ifgsm,pgd,apgd}"
rc=0
for atk in "${attacks[@]}"; do
  base=(--attack "$atk" --attack-config "configs/attack/$atk.yaml" --amp "$amp")
  case $mode in
    nonrgb)   cache_attack_and_eval "$ck" "nonrgb_${atk}_${eps_tag}_${amp}" "${base[@]}" \
                --target-bands optical:B1,B5,B6,B7,B8,B8A,B9,B10,B11,B12 || rc=1 ;;
    rgbonly)  cache_attack_and_eval "$ck" "rgbonly_${atk}_${eps_tag}_${amp}" "${base[@]}" \
                --target-bands optical:B4,B3,B2 || rc=1 ;;
    fullband) cache_attack_and_eval "$ck" "fullband_${atk}_${eps_tag}_${amp}" "${base[@]}" || rc=1 ;;
    modality)
      for m in optical sar all; do
        extra=(); [ "$m" != all ] && extra=(--target-modality "$m")
        cache_attack_and_eval "$ck" "crossmodal_${atk}_${eps_tag}_${m}_${amp}" "${base[@]}" "${extra[@]}" || rc=1
      done ;;
    *) die "unknown MODE $mode" ;;
  esac
done
exit $rc
