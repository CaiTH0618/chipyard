#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
shape=$1
profile=$2
shift 2
d="../../build/cnpu_software/budget/$shape/$profile"
test ! -e prototype.sock
cli=(python3 -B -m online.host.serve --socket prototype.sock)
"${cli[@]}" start --build "$d" --data "$HOME/proj/SimpleNNs/for_npu" --config "$d/config.json" &
pid=$!
until test -S prototype.sock; do kill -0 "$pid"; sleep 2; done
if [[ ${1:-} == deadlines ]]; then
    shift
    python3 -B -m experiments.prototype.deadline_replay "$shape" "$@"
elif [[ $# == 0 ]]; then
    python3 -B -m experiments.prototype.budget_run llama "$profile"
else
    python3 -B -m experiments.prototype.budget_run "$shape" "$profile" "$@"
fi
"${cli[@]}" stop
wait "$pid"
