#!/usr/bin/env bash
# Black-box transfer: craft on a surrogate checkpoint, score on a different target checkpoint (same dataset).
# The surrogate's perturbation is added onto the target's own clean sample (--compose-onto-clean), so only the
# perturbation differs from the target's clean input, whatever bands the two encoders use.
#
#   scripts/transfer.sh SURROGATE_CKPT TARGET_CKPT [SHORT_NAME]
#     e.g. surrogate ResNet50 or RemoteCLIP -> target DOFA, and DOFA -> ResNet50 / RemoteCLIP
#
# Environment: ATTACKS (default ifgsm,apgd), EPS (default 0.1), GEN_BATCH (default 4)
# Output: TARGET_CKPT/transfer_from_<SHORT_NAME>_<attack>_eps<eps>_test.log-0 ("Clean ..." line = metric on the
# transferred adversarial inputs). Compare with the target's clean metric and its white-box logs.
source "$(dirname "$0")/lib.sh"
[ $# -ge 2 ] || { sed -n '2,12p' "$0"; exit 1; }
sur=$1 tgt=$2 short=${3:-$(basename "$1" | cut -d_ -f4-5)}
eps_tag=eps$(echo "${EPS:-0.1}" | tr . p)
IFS=, read -r -a attacks <<< "${ATTACKS:-ifgsm,apgd}"
rc=0
for atk in "${attacks[@]}"; do
  EVAL_CKPT=$tgt cache_attack_and_eval "$sur" "transfer_from_${short}_${atk}_${eps_tag}" \
    --attack "$atk" --attack-config "configs/attack/$atk.yaml" --target-ckpt-dir "$tgt" --compose-onto-clean || rc=1
done
exit $rc
