#!/usr/bin/env bash
# Repeats the aim test of every policy in the C++ program and compares it with results.csv.
# The random starts differ, so the numbers agree up to chance.
#
#   scripts/check_cpp.sh
set -euo pipefail
shopt -s nullglob
cd "$(dirname "$0")/.."
kicker=third_party/g1-penalty-kick
cmake -S cpp -B cpp/build > /dev/null
cmake --build cpp/build > /dev/null
echo "run,within_half_metre,within_half_metre_cpp,target_jitter,target_jitter_cpp" > results/cpp.csv
for policy in $kicker/models/policy.pt runs/*/policy.pt; do
    run=$(basename "$(dirname "$policy")")
    if [ "$run" = models ]; then run=released; fi
    PYTHONPATH=$kicker python -m g1kick.export "$policy" $kicker/models/aim.pt --out cpp/models
    cpp/build/smoothness cpp/models 1000 | python -c '
import csv, json, sys
cpp = json.load(sys.stdin)
with open("results/results.csv") as f:
    row = next(row for row in csv.DictReader(f) if row["run"] == sys.argv[1])
names = ("within_half_metre", "target_jitter")
print(sys.argv[1], *(value for name in names for value in (row[name], cpp[name])), sep=",")
' "$run" | tee -a results/cpp.csv
done
