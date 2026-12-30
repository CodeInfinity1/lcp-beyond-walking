#!/usr/bin/env bash
# The paper's protocol: every policy learns from nothing, through the kicker's three stages.
# About 45 minutes per policy on two cores. Finished policies are skipped, so it can be
# stopped and started again.
#
#   scripts/from_scratch.sh 0 1 2             (random seeds)
#   QUICK=1 scripts/from_scratch.sh 0         (one tiny iteration per stage, to test the setup)
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(getconf _NPROCESSORS_ONLN)}
configs=third_party/g1-penalty-kick/configs
runs=runs_scratch size=() shots=1000
if [ -n "${QUICK:-}" ]; then runs=runs_quick size=(--iterations 1 --robots 16) shots=16; fi

train() {  # method, weight, seed
    local out=$runs/$1_$2_s$3 folder init=()
    if [ -e "$out/policy.pt" ]; then return; fi
    for stage in reach kick penalty; do
        folder=$out/$stage
        if [ $stage = penalty ]; then folder=$out; fi
        # ${x[@]+"${x[@]}"} because the bash of macOS does not accept empty arrays
        python -m smoothkick.train --method "$1" --weight "$2" --seed "$3" \
            --config $configs/$stage.yaml --out "$folder" \
            ${init[@]+"${init[@]}"} ${size[@]+"${size[@]}"}
        init=(--init "$folder/policy.pt")
    done
}

for seed in "${@:-0}"; do
    train none 0 "$seed"
    train lcp 0.0005 "$seed"
    train lcp 0.002 "$seed"
    train scaled 0.01 "$seed"
    train scaled 0.03 "$seed"
    train temporal 0.05 "$seed"
    train local 0.15 "$seed"
done
python -m smoothkick.compare $runs --out results_${runs#runs_} --shots $shots
