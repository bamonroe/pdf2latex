#!/bin/sh
# Rebuilds state/equations' arxiv-v4 and several-v2 sets from state/arxiv/equations-v4 (six RedPajama files, with
# binomials, over/under-sets, braces, substacks, fraktur and words with maths in them); run from anywhere.
# Logs go to state/logs/.
cd "$(dirname "$0")/../.." || exit 1
summary() {
  echo "$1 exit $2 written $(grep -o '"written": [0-9]*' "$3" | awk '{s+=$2} END {print s}'), failed $(grep -o '"failed": [0-9]*' "$3" | awk '{s+=$2} END {print s}'), errors $(grep -c '"error": "' "$3")"
}
for r in typewriter pdflatex hotmetal libreoffice; do
  for sc in "train 250000" "val 2000"; do
    set -- $sc
    log=state/logs/equations-arxiv-$r-v4-$1.log
    scripts/dev.sh run python3 scripts/equations.py build --source state/arxiv/equations-v4 --renderer $r --split $1 --count $2 --jobs 10 --out state/equations/arxiv-$r-v4 > $log 2>&1
    summary "arxiv $r $1" $? $log
  done
  for sc in "train 50000" "val 500"; do
    set -- $sc
    log=state/logs/equations-several-$r-v2-$1.log
    scripts/dev.sh run python3 scripts/equations.py build --source state/arxiv/equations-v4/several --renderer $r --split $1 --count $2 --jobs 10 --out state/equations/several-$r-v2 > $log 2>&1
    summary "several $r $1" $? $log
  done
done
echo done
