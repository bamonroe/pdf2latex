#!/bin/sh
# Rebuilds state/equations' arxiv-v3 set(s); run from anywhere. Logs go to state/logs/.
cd "$(dirname "$0")/../.." || exit 1
for r in typewriter pdflatex hotmetal libreoffice; do
  for sc in "train 250000" "val 2000"; do
    set -- $sc
    scripts/dev.sh run python3 scripts/equations.py build --source state/arxiv/equations-v2 --renderer $r --split $1 --count $2 --jobs 6 --out state/equations/arxiv-$r-v3 > state/logs/equations-arxiv-$r-v3-$1.log 2>&1
    echo "$r $1 exit $? written $(grep -o '"written": [0-9]*' state/logs/equations-arxiv-$r-v3-$1.log | awk '{s+=$2} END {print s}'), failed $(grep -o '"failed": [0-9]*' state/logs/equations-arxiv-$r-v3-$1.log | awk '{s+=$2} END {print s}'), errors $(grep -c '"error": "' state/logs/equations-arxiv-$r-v3-$1.log)"
  done
done
echo done
