#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
test ! -e prototype.sock
cli=(python3 -B -m online.host.serve --socket prototype.sock)
"${cli[@]}" start --build ../../build/cnpu_software/validation/fixed/serve \
    --data "$HOME/proj/SimpleNNs/for_npu" --config configs/serve-mixed.json &
pid=$!
until test -S prototype.sock; do kill -0 "$pid"; sleep 2; done
trap '"${cli[@]}" stop; wait "$pid"' EXIT
python3 -B -m experiments.prototype.scheduling
