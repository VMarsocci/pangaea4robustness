#!/usr/bin/env bash
# Shared environment and helpers for the reproduction scripts. Sourced, not run.
#
# Environment (all optional):
#   GEO_BENCH_DIR   data root holding classification_v1.0/, sen1floods11_v1.1/, mados/, hlsburnscars/ (default ./data)
#   ATTACK_AMP      white-box crafting precision in the evaluator: fp16 (default) | fp32. Never bf16.
#   CACHE_ROOT      where adversarial caches are written (default <ckpt_dir>/adv_cache). Caches are large; they are
#                   deleted after evaluation unless KEEP_CACHE=1.
#   LOG_TAG         suffix of the white-box log names (default v2, as in simple_experiments.py)

set -o pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export GEO_BENCH_DIR=${GEO_BENCH_DIR:-$REPO_ROOT/data}
export ATTACK_AMP=${ATTACK_AMP:-fp16}
# Single-process runs without torchrun: the trainer and evaluators read these.
export RANK=${RANK:-0} LOCAL_RANK=${LOCAL_RANK:-0} WORLD_SIZE=${WORLD_SIZE:-1}

die() { echo "ERROR: $*" >&2; exit 1; }
note() { echo "[$(date -u '+%F %H:%M')] $*"; }

require_ckpt() {  # ckpt_dir
  [ -f "$1/checkpoint__best.pth" ] && [ -f "$1/configs/config.yaml" ] \
    || die "$1 is not a run directory (needs checkpoint__best.pth and configs/config.yaml)"
}

task_mode() {  # ckpt_dir -> classification | segmentation
  if grep -qE "^\s*_target_: pangaea\.engine\.trainer\.(LinearClassificationTrainer|KNN)" "$1/configs/config.yaml" \
     || grep -qE "^\s*_target_: pangaea\.decoders\.[a-z_]*\.(LinearClassifier|KNN)" "$1/configs/config.yaml"; then
    echo classification
  else
    echo segmentation
  fi
}

check_clean_evaluator() {  # ckpt_dir
  # A cache is scored with the evaluator stored in the run's config. If a white-box run was interrupted, that config
  # can still point at the adversarial evaluator, which would silently attack the cached inputs a second time.
  if grep -qE "^\s*_target_: pangaea\.engine\.adv_evaluator\.Adv" "$1/configs/config.yaml"; then
    die "$1/configs/config.yaml still uses the adversarial evaluator (interrupted white-box run?). Restore it from \
configs/config.yaml.backup or set task.evaluator._target_ back to the standard evaluator before scoring caches."
  fi
}

# cache_attack_and_eval CKPT NAME [generate_adversarial_samples.py args...]
#   Crafts the test split with generate_adversarial_samples.py, scores CKPT on the cache, writes
#   CKPT/NAME_test.log-0 and CKPT/NAME_{gen,test}.stdout. Skips NAME if its log already has the final metrics.
#   For a transfer attack pass --target-ckpt-dir; the cache is then scored on that target (EVAL_CKPT).
cache_attack_and_eval() {
  local ck=$1 name=$2; shift 2
  local eval_ck=${EVAL_CKPT:-$ck}
  require_ckpt "$ck"; require_ckpt "$eval_ck"; check_clean_evaluator "$eval_ck"
  if grep -q "Mean" "$eval_ck/${name}_test.log-0" 2>/dev/null; then note "skip $name (done)"; return 0; fi
  local cache=${CACHE_ROOT:-$ck/adv_cache}/$name/test
  rm -rf "$(dirname "$cache")"
  note "craft $name"
  python generate_adversarial_samples.py --ckpt-dir "$ck" --epsilon "${EPS:-0.1}" --split test \
    --batch-size "${GEN_BATCH:-4}" --output-dir "$cache" "$@" > "$eval_ck/${name}_gen.stdout" 2>&1 \
    || { note "  FAILED crafting $name (see $eval_ck/${name}_gen.stdout)"; return 1; }
  note "score $name"
  python pangaea/run.py --config-name=test ckpt_dir="$eval_ck" adv_cache_dir="$cache" adv_ratio=1.0 \
    test_log_name="${name}_test.log" > "$eval_ck/${name}_test.stdout" 2>&1
  [ "${KEEP_CACHE:-0}" = 1 ] || rm -rf "$(dirname "$cache")"
  if grep -q "Mean" "$eval_ck/${name}_test.log-0" 2>/dev/null; then note "  ok $name"
  else note "  FAILED scoring $name (see $eval_ck/${name}_test.stdout)"; return 1; fi
}
