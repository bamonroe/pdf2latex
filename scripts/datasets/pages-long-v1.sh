#!/bin/sh
# Rebuilds state/equations/pages-long-v1: pages-v1's crops of two lines or more; run from anywhere.
cd "$(dirname "$0")/../.." || exit 1
scripts/dev.sh run python3 scripts/equations.py pages-long > state/logs/pages-long-v1.log 2>&1; echo "exit $?"
