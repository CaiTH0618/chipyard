#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
dest=experiments/prototype/results/correctness/$(date +%Y%m%d-%H%M%S)
mkdir -p "$dest"
cli=(python3 -B -m online.host.serve --socket prototype.sock)
policy=fixed
test ! -e prototype.sock
"${cli[@]}" start --build "../../build/cnpu_software/validation/$policy/serve" \
    --data "$HOME/proj/SimpleNNs/for_npu" --config configs/serve-mixed.json &
pid=$!
until test -S prototype.sock; do kill -0 "$pid"; sleep 2; done
trap '"${cli[@]}" stop' EXIT
python3 -B -m experiments.prototype.correctness "$dest" "$policy"
"${cli[@]}" stop
trap - EXIT
wait "$pid"
