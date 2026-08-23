#!/usr/bin/env bash
set -euo pipefail
cd /workspaces/ai-dev-control-plane/.targets/biohub-claude
PY=.venv/bin/python
echo "=== $(date +%T) TRAIN aug (mixup+div, steps=8000, early-stop) ==="
$PY experiments/sot3038/train_aug_lineage.py --steps 8000 --early-stop --eval-every 250 --patience 8 --tag aug
echo "=== $(date +%T) SCORE aug vs baseline(converged) vs champion ==="
$PY experiments/sot3038/run_ab_aug.py --arms aug,baseline --threshold 0.5 --sweep 0.3,0.5,0.7
echo "=== $(date +%T) ALL DONE ==="
