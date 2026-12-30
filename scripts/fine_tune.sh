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

train none 0 0
for weight in 0.0005 0.002 0.01; do train lcp $weight 0; done
for weight in 0.01 0.03; do train scaled $weight 0; done
train temporal 0.05 0
train masked 0.01 0
for method in "lcp 0.002" "scaled 0.01" "temporal 0.05"; do train $method 1; done

python -m smoothkick.diagnose $released
python -m smoothkick.compare runs
python -m smoothkick.plot results
