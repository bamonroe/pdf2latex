#!/bin/sh
# Finish a held-out line test once `inline-lines.py cases --held --name NAME` has cut its lines: judge the maths
# lines, correct the failed ones, judge the corrections, build the test and compare two readers on it.
# Every step keeps its answers, so rerun it after a stop. Run on the host, detached (see README).
#   scripts/held-test.sh NAME JUDGE FIXER RUN RUN
set -eu
name=$1 judge=$2 fixer=$3 one=$4 two=$5 jobs=${JOBS:-4}
cd "$(dirname "$0")/.."
log=state/logs/held-test-$name.log
mended=fixed-$fixer-$name
[ -s "state/judges/$name.jsonl" ] || { echo "no lines cut for $name yet" >&2; exit 1; }
CASES=$name JOBS=$jobs scripts/judge-taught.sh "$judge" - -
# The fixer caches no refusals, so ask again (after a wait) while a pass still corrects more: a usage limit
# leaves lines uncorrected, and they would drop out of the test.
before=-1
while :; do
    python3 scripts/judge-readings.py fix --fixer "$fixer" --judge "$judge" --cases "$name" --jobs "$jobs" >> "$log" 2>&1
    now=$(find "state/judges/$fixer-fix" -name "${name}__*.json" | wc -l)
    failed=$(($(wc -l < "state/judges/$name.jsonl") - $(wc -l < "state/judges/$name-passed-$judge.txt")))
    echo "$(date) $now of $failed failed lines answered by the fixer" >> "$log"
    [ "$now" -ge "$failed" ] && break
    if [ "$now" -eq "$before" ] && echo "Reply with the single word OK." | timeout 300 codex exec \
            --skip-git-repo-check -s read-only - 2>&1 | grep -qx "OK"; then
        break                                    # Codex answers, and still nothing new: it cannot fix the rest
    fi
    before=$now
    sleep 900
done
CASES=$mended JOBS=$jobs scripts/judge-taught.sh "$judge" - -
scripts/dev.sh run python3 scripts/inline-lines.py test --judge "$judge" --fixer "$fixer" --name "$name" >> "$log" 2>&1
# Read with both at once (each keeps its readings), then compare them.
scripts/dev.sh run python3 scripts/inline-lines.py compare "$one" --name "$name" > /dev/null 2>> "$log" &
first=$!
scripts/dev.sh run python3 scripts/inline-lines.py compare "$two" --name "$name" > /dev/null 2>> "$log"
wait "$first"
scripts/dev.sh run python3 scripts/inline-lines.py compare "$one" "$two" --name "$name" | tee -a "$log"
echo "$(date) done" >> "$log"
