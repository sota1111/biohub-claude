#!/usr/bin/env bash
set -euo pipefail
cd /workspaces/ai-dev-control-plane/.targets/biohub-claude
PY=.venv/bin/python
echo "=== $(date +%T) TRAIN converged (steps=8000, early-stop) ==="
$PY experiments/sot3036/train_lineage.py --steps 8000 --early-stop --eval-every 250 --patience 8 --tag converged
echo "=== $(date +%T) TRAIN undertrained (steps=1500, no early-stop, matches SOT-2993) ==="
$PY experiments/sot3036/train_lineage.py --steps 1500 --tag undertrained
echo "=== $(date +%T) SCORE both arms (full timepoints, thr sweep 0.3/0.5/0.7) ==="
$PY experiments/sot3036/run_ab_lineage.py --arms converged,undertrained --threshold 0.5 --sweep 0.3,0.5,0.7
echo "=== $(date +%T) ALL DONE ==="
