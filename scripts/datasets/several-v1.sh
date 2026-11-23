#!/bin/sh
# Rebuilds state/equations' several-v1 set(s); run from anywhere. Logs go to state/logs/.
# The several-line displays of state/arxiv/equations-v3 drawn in every look (a quarter each).
cd "$(dirname "$0")/../.." || exit 1
for r in typewriter pdflatex hotmetal libreoffice; do
  for sc in "train 34000" "val 500"; do
    set -- $sc
    scripts/dev.sh run python3 scripts/equations.py build --source state/arxiv/equations-v3/several --renderer $r --split $1 --count $2 --jobs 6 --out state/equations/several-$r-v1 > state/logs/equations-several-$r-v1-$1.log 2>&1
    echo "$r $1 exit $? written $(grep -o '"written": [0-9]*' state/logs/equations-several-$r-v1-$1.log | awk '{s+=$2} END {print s}'), failed $(grep -o '"failed": [0-9]*' state/logs/equations-several-$r-v1-$1.log | awk '{s+=$2} END {print s}'), errors $(grep -c '"error": "' state/logs/equations-several-$r-v1-$1.log)"
  done
done
echo done
