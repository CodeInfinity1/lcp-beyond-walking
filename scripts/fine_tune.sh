#!/usr/bin/env bash
# The experiment in docs/note.md: every method gets the released kicker and 100 more training
# iterations. About six minutes per policy on two cores. Finished policies are skipped.
#
#   scripts/fine_tune.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(getconf _NPROCESSORS_ONLN)}
released=third_party/g1-penalty-kick/models/policy.pt

train() {  # method, weight, seed
    local out=runs/$1_$2_s$3
    if [ -e "$out/policy.pt" ]; then return; fi
    python -m smoothkick.train --method "$1" --weight "$2" --seed "$3" --out "$out" \
        --init $released --iterations 100
}

for seed in 0 1; do
    train lcp 0.002 $seed
    train scaled 0.01 $seed
    train scaled 0.03 $seed
    train temporal 0.05 $seed
done
train lcp 0.005 0
train lcp 0.01 0
train masked 0.01 0
train local 0.15 0
train none 0 0

rm -f results/results.csv results/responses.csv  # compare.py skips the policies in them
python -m smoothkick.diagnose $released
python -m smoothkick.compare runs
python -m smoothkick.plot results
scripts/check_cpp.sh
