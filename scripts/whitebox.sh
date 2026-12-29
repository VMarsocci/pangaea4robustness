#!/usr/bin/env bash
# White-box attacks on trained checkpoints (main robustness tables, budget sweep).
#
#   scripts/whitebox.sh CKPT_DIR [CKPT_DIR...]
#
# Environment:
#   ATTACKS   comma list (default fgsm,ifgsm,mi-fgsm,pgd,apgd); settings in configs/attack/<name>.yaml
#   EPS       L-inf budget in z-score units (default: each attack's config value, 0.1)
#   ATTACK_AMP  segmentation crafting precision, fp16 (default) | fp32
#
# Budget sweep used in the paper:
#   EPS=0.05 scripts/whitebox.sh ...; EPS=0.02 ...; EPS=0.01 ATTACKS=pgd ...   (PGD at 0.05/0.02/0.01, APGD at 0.05/0.02)
#
# Output: one log per attack in each run directory, <attack>_eps<eps>_mask1p0_<tag>_test.log (tag v2 by default).
# Segmentation runs attack each sliding-window crop independently (see ADVERSARIAL_README.md).
source "$(dirname "$0")/lib.sh"
[ $# -ge 1 ] || { sed -n '2,16p' "$0"; exit 1; }
args=(--attacks="${ATTACKS:-fgsm,ifgsm,mi-fgsm,pgd,apgd}")
[ -n "${EPS:-}" ] && args+=(--eps="$EPS")
[ -n "${LOG_TAG:-}" ] && args+=(--tag="$LOG_TAG")
rc=0
for ck in "$@"; do
  require_ckpt "$ck"; mode=$(task_mode "$ck")
  note "white-box $mode $ck ${args[*]} (ATTACK_AMP=$ATTACK_AMP)"
  python simple_experiments.py "$ck" "$mode" "${args[@]}" > "$ck/whitebox_${EPS:-default}.stdout" 2>&1 \
    || { note "  FAILED (see $ck/whitebox_${EPS:-default}.stdout)"; rc=1; }
done
exit $rc
