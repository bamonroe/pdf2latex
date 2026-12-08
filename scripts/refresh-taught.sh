#!/bin/sh
# While a judge runs unattended (judge-taught.sh as the systemd user unit UNIT), rebuild its kept set from the
# readings passed so far every EVERY seconds (an hour by default) and push it to the queue's data volume, so a
# reader already training on it (scripts/queue-train.py) picks up the newly passed readings at its next chunk.
# When the judge has answered every case its own final keep stands, and that is pushed once more.
#   scripts/refresh-taught.sh UNIT JUDGE CASES TAUGHT_ROOT KEPT_ROOT [EVERY]
set -eu
unit=$1 judge=$2 cases=$3 taught=$4 kept=$5 every=${6:-3600}
cd "$(dirname "$0")/.."
log=state/logs/refresh-$cases-$judge.log
total=$(wc -l < "state/judges/$cases.jsonl")
answered() { python3 scripts/judge-readings.py passed --judge "$judge" --cases "$cases" | sed 's/.*: \([0-9]*\) of.*/\1/'; }
push() { gpuq push "$kept" pdf2latex-data "$kept" --replace >> "$log" 2>&1; echo "$(date) pushed $kept" >> "$log"; }
while systemctl --user is-active -q "$unit"; do
    sleep "$every"
    [ "$(answered)" -lt "$total" ] || break      # the judge's final keep is writing kept itself
    python3 scripts/judge-readings.py keep --judge "$judge" --cases "$cases" --root "$taught" --out "$kept.new" >> "$log" 2>&1
    rm -rf "$kept" && mv "$kept.new" "$kept"
    push
done
while systemctl --user is-active -q "$unit"; do sleep 60; done
push
