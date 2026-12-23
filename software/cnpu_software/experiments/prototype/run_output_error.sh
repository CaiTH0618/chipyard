#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
bash experiments/prototype/build_first_token.sh
set -e; test ! -e prototype.sock
python3 -B -m online.host.serve --socket prototype.sock start --build ../../build/cnpu_software/first-token/serve --data "$HOME/proj/SimpleNNs/for_npu" --config configs/serve-mixed.json &
pid=$!
until test -S prototype.sock; do kill -0 "$pid"; sleep 3; done
trap 'python3 -B -m online.host.serve --socket prototype.sock stop' EXIT
python3 -B -m experiments.prototype.output_error "$1"
