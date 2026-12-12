#!/bin/sh
# Judge the teacher's readings (state/judges/CASES.jsonl, CASES=taught by default) until every one is answered,
# then keep the passed ones as a training set. Codex judges wait out Codex's usage limit (a one-word probe every
# 15 minutes); other judges wait 15 minutes whenever a pass answers nothing new (a rate limit or an outage).
# Run on the host, detached (systemd-run, see README); train on the result through the GPU queue.
#   scripts/judge-taught.sh JUDGE TAUGHT_ROOT KEPT_ROOT   (TAUGHT_ROOT: the set the cases came from)
# TAUGHT_ROOT "-" only judges (a set with no equation crops to keep, such as inline-lines.py's).
# FIXED="fixed-gpt-6.2-sol-high ..." in the environment also keeps the judge-passed corrections of those fixers.
set -u
judge=$1 taught=$2 kept=$3 cases=${CASES:-taught} jobs=${JOBS:-2}
cd "$(dirname "$0")/.."
log=state/logs/judge-$cases-$judge.log
mkdir -p state/logs
total=$(wc -l < "state/judges/$cases.jsonl")
answered() { python3 scripts/judge-readings.py passed --judge "$judge" --cases "$cases" | sed 's/.*: \([0-9]*\) of.*/\1/'; }
while [ "$(answered)" -lt "$total" ]; do
    case $judge in gpt-*)
        if echo "Reply with the single word OK." | timeout 300 codex exec --skip-git-repo-check -s read-only - 2>&1 \
                | grep -q "usage limit"; then
            echo "$(date) codex at its usage limit; waiting" >> "$log"
            sleep 900
            continue
        fi;;
    esac
    before=$(answered)
    python3 scripts/judge-readings.py run --judge "$judge" --cases "$cases" --jobs "$jobs" >> "$log" 2>&1
    if [ "$(answered)" -eq "$before" ]; then
        echo "$(date) no new answers; waiting" >> "$log"
        sleep 900
    fi
done
python3 scripts/judge-readings.py passed --judge "$judge" --cases "$cases" >> "$log" 2>&1
[ "$taught" = - ] && exit 0
python3 scripts/judge-readings.py keep --judge "$judge" --cases "$cases" --root "$taught" --out "$kept" \
    --fixed ${FIXED:-} >> "$log" 2>&1
