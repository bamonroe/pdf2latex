#!/bin/sh
# Judge the teacher's readings (state/judges/taught.jsonl) with a Codex judge until every one is answered,
# waiting out Codex's usage limit (a one-word probe every 15 minutes), then keep the passed ones as a training
# set and, given a run directory, train the equation reader on it. Run on the host (systemd-run, see README).
#   scripts/judge-taught.sh JUDGE TAUGHT_ROOT KEPT_ROOT [MIX RUN_DIR]   (TAUGHT_ROOT: the set taught.jsonl came from)
# FIXED="fixed-gpt-6.2-sol-high ..." in the environment also keeps the judge-passed corrections of those fixers.
set -u
judge=$1 taught=$2 kept=$3 mix=${4:-} run=${5:-}
log=state/logs/judge-taught-terra.log
cd "$(dirname "$0")/.."
total=$(wc -l < state/judges/taught.jsonl)
answered() { python3 scripts/judge-readings.py passed --judge "$judge" | sed 's/.*: \([0-9]*\) of.*/\1/'; }
while [ "$(answered)" -lt "$total" ]; do
    if echo "Reply with the single word OK." | timeout 300 codex exec --skip-git-repo-check -s read-only - 2>&1 \
            | grep -q "usage limit"; then
        echo "$(date) codex at its usage limit; waiting" >> $log
        sleep 900
        continue
    fi
    python3 scripts/judge-readings.py run --judge "$judge" --cases taught --jobs 2 >> $log 2>&1
done
python3 scripts/judge-readings.py passed --judge "$judge" >> $log 2>&1
python3 scripts/judge-readings.py keep --judge "$judge" --root "$taught" --out "$kept" --fixed ${FIXED:-} >> $log 2>&1
[ -n "$run" ] && DEV_GPU=1 scripts/dev.sh run /opt/doclayout-yolo/bin/python scripts/equation-reader.py train \
    --out "$run" --init state/models/eqreader/run6/best.pt --mix "$mix" --lr 6e-5 --warmup 500 --steps 10000 \
    > "state/logs/eqreader-$(basename "$run").log" 2>&1
