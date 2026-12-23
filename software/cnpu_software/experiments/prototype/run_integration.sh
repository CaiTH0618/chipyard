#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
cli=(python3 -B -m online.host.serve --socket prototype.sock)
pool=private-256k-pool-512k
private=private-384k
serve_case() (
    local d=../../build/cnpu_software/$1
    shift
    test ! -e prototype.sock
    "${cli[@]}" start --build "$d" --data "$HOME/proj/SimpleNNs/for_npu" --config "$d/config.json" &
    pid=$!
    until test -S prototype.sock; do kill -0 "$pid"; sleep 2; done
    trap '"${cli[@]}" stop; wait "$pid"' EXIT
    python3 -B -m experiments.prototype.integration "$name" "$shape" "$@"
)
for name in "$@"; do
    for shape in adaptive fixed; do
        case "$name" in
            vision-poisson) serve_case "budget/$shape/$pool" "$pool" "$private" ;;
            compact-periodic) serve_case "integration/$shape/private-only-256k" shared-512k private-only-256k ;;
            mixed-chat|mixed-capped)
                serve_case "integration/$shape/$pool" "$pool"
                serve_case "budget/$shape/$private" "$private" ;;
            *) exit 2 ;;
        esac
    done
done
