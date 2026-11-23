#!/bin/sh
# Rebuilds state/equations' pages-v1 set(s); run from anywhere. Logs go to state/logs/.
# Detector-cut crops, pages-v1: validation from shard3's papers, training from shard0's (needs the GPU).
cd "$(dirname "$0")/../.." || exit 1
DEV_GPU=1 scripts/dev.sh run python3 scripts/equations.py pages --shard state/arxiv/rp-sample/shard3.jsonl --split val --count 2000 > state/logs/pages-v1-val.log 2>&1
echo "val exit $?"
DEV_GPU=1 scripts/dev.sh run python3 scripts/equations.py pages --shard state/arxiv/rp-sample/shard0.jsonl --count 60000 > state/logs/pages-v1-train.log 2>&1
echo "train exit $?"
