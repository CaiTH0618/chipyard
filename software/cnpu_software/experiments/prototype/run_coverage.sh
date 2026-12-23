#!/bin/bash
# Requires the Chipyard environment and Python 3.11+ with numpy and pyelftools.
set -eu
cd "$(dirname "$0")/../.."
cli=(python3 -B -m online.host.serve --socket prototype.sock)
run_service() {
    local shape=$1 kind=$2
    test ! -e prototype.sock
    "${cli[@]}" start --build "../../build/cnpu_software/validation/$shape/serve" \
        --data "$HOME/proj/SimpleNNs/for_npu" --config "configs/serve-$kind.json" &
    local pid=$!
    until test -S prototype.sock; do kill -0 "$pid"; sleep 2; done
    if [[ $kind == mixed ]]; then
        python3 -B -m experiments.prototype.coverage "$shape"
        if [[ $shape == fixed ]]; then
            sleep 1
            python3 -B -m experiments.prototype.multistream mixed fixed
        fi
    else
        if [[ $shape == fixed ]]; then
            python3 -B -c 'from experiments.prototype.multistream import storage; storage()'
        fi
        python3 -B -m experiments.prototype.multistream joint "$shape"
    fi
    "${cli[@]}" stop
    wait "$pid"
}
for stage in "$@"; do
    case "$stage" in
        fixed|adaptive) run_service "$stage" mixed ;;
        operators) python3 -B -m experiments.prototype.operators run ;;
        vision-fixed|vision-adaptive) run_service "${stage#vision-}" vision-storage ;;
        *) echo "Unknown stage $stage" >&2; exit 1 ;;
    esac
done
