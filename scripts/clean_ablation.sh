#!/usr/bin/env bash
# Clean (no attack) band/modality ablation: every band not kept is zeroed (= the dataset mean after z-scoring).
# Tells how much a model loses by not having a modality or band subset, as context for the restricted attacks.
#
#   scripts/clean_ablation.sh CKPT_DIR KEEP [KEEP...]
#     KEEP optical | sar | optical:B4,B3,B2   (e.g. "optical sar" for Sen1Floods11, "optical:B4,B3,B2" for RGB-only)
#
# Output: CKPT_DIR/clean_<keep>_only_test.log-0
source "$(dirname "$0")/lib.sh"
[ $# -ge 2 ] || { sed -n '2,9p' "$0"; exit 1; }
ck=$1; shift
require_ckpt "$ck"; check_clean_evaluator "$ck"
rc=0
for keep in "$@"; do
  tag=$(echo "$keep" | sed 's/optical:B4,B3,B2/rgb/; s/[:,]/_/g')
  name=clean_${tag}_only
  if grep -q "Mean" "$ck/${name}_test.log-0" 2>/dev/null; then note "skip $name (done)"; continue; fi
  cache=${CACHE_ROOT:-$ck/adv_cache}/$name/test
  note "ablate $name"
  python generate_modality_ablation_samples.py --ckpt-dir "$ck" --keep "$keep" --split test --output-dir "$cache" \
    > "$ck/${name}_gen.stdout" 2>&1 || { note "  FAILED (see $ck/${name}_gen.stdout)"; rc=1; continue; }
  python pangaea/run.py --config-name=test ckpt_dir="$ck" adv_cache_dir="$cache" adv_ratio=1.0 \
    test_log_name="${name}_test.log" > "$ck/${name}_test.stdout" 2>&1
  [ "${KEEP_CACHE:-0}" = 1 ] || rm -rf "$(dirname "$cache")"
  grep -q "Mean" "$ck/${name}_test.log-0" 2>/dev/null && note "  ok $name" || { note "  FAILED (see $ck/${name}_test.stdout)"; rc=1; }
done
exit $rc
