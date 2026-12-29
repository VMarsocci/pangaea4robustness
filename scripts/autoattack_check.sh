#!/usr/bin/env bash
# Reference check of the in-house attacks against AutoAttack (Croce & Hein), classification checkpoints.
#   1. in-house PGD/APGD-CE vs AutoAttack's APGD-CE on the same n test images, with the realised L-inf norm
#   2. full standard AutoAttack
#
#   scripts/autoattack_check.sh CKPT_DIR [N]     (N default 1000)
source "$(dirname "$0")/lib.sh"
[ $# -ge 1 ] || { sed -n '2,7p' "$0"; exit 1; }
ck=$1 n=${2:-1000}
require_ckpt "$ck"
note "reconcile in-house vs AutoAttack APGD-CE, n=$n"
python -u tools/reconcile_attacks.py --ckpt-dir "$ck" --n "$n" --eps 0.1 --bs 8 > "$ck/reconcile_n${n}.txt" 2>&1 \
  || die "reconcile failed (see $ck/reconcile_n${n}.txt)"
note "standard AutoAttack"
python -u run_autoattack.py --ckpt-dir "$ck" --epsilon 0.1 --batch-size 8 --log-name autoattack_eps0p1_test.log \
  > "$ck/autoattack.stdout" 2>&1 || die "AutoAttack failed (see $ck/autoattack.stdout)"
note "done: $ck/reconcile_n${n}.txt, $ck/autoattack_eps0p1_test.log"
