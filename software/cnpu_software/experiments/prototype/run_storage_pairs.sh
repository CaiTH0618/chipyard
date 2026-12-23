#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
d=../../build/cnpu_software/budget/fixed/private-256k-pool-512k
test ! -e prototype.sock
cli=(python3 -B -m online.host.serve --socket prototype.sock)
"${cli[@]}" start --build "$d" --data "$HOME/proj/SimpleNNs/for_npu" --config "$d/config.json" &
pid=$!
until test -S prototype.sock; do kill -0 "$pid"; sleep 2; done
trap '"${cli[@]}" stop' EXIT
python3 -B - "${1:-1280}" <<'PY'
import sys
rate = int(sys.argv[1])
assert rate in (512, 1280)
from experiments.prototype.storage import run
from experiments.prototype.coverage import output
for model, quota in [('vit_b_16',512), ('resnet50',256)]:
    if rate == 512 and model != "vit_b_16":
        continue
    run(output('storage-pairs',model), rate, 8, [quota], rate == 512, ('pointnet', model),
        pool=512, shared_profile='private-256k-pool-512k')
PY
"${cli[@]}" stop
trap - EXIT
wait "$pid"
