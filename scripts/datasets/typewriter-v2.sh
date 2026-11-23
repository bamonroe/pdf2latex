#!/bin/sh
# Rebuilds state/equations/typewriter-v2, the random grammar's equations typed; run from anywhere.
cd "$(dirname "$0")/../.." || exit 1
run() { scripts/dev.sh run python3 scripts/equations.py build --renderer typewriter --jobs 6 "$@"; }
run --split train --count 100000 --out state/equations/typewriter-v2 > state/logs/equations-typewriter-v2.log 2>&1; echo "grammar train $?"
run --split val --count 2000 --out state/equations/typewriter-v2 >> state/logs/equations-typewriter-v2.log 2>&1; echo "grammar val $?"
