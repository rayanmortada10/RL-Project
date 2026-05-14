#!/bin/bash
# Master runner - reproduces everything end to end:
#   1. DQN custom envs       (300 runs, ~12h)
#   2. DDPG Gymnasium        (32 runs, ~few hours, resumable)
#   3. Ablation studies      (~9h)
#   4. Plots + analyses      (~1 min)
#
# Total: ~24 hours on CPU. Run this in a tmux/screen session.
# To run any single step instead, call the individual scripts directly.

# cd to project root (parent of scripts/) regardless of where this is called from
cd "$(dirname "$0")/.."

start_total=$(date +%s)

echo "######################################################################"
echo "#  REPRODUCE EVERYTHING - START                                       "
echo "#  $(date)"
echo "######################################################################"
echo ""

echo "=== Step 1/4: DQN custom environments (300 runs) ==="
bash scripts/run_dqn.sh || { echo "DQN step failed"; exit 1; }

echo ""
echo "=== Step 2/4: DDPG Gymnasium (32 runs) ==="
bash scripts/run_ddpg.sh || { echo "DDPG step failed (resumable - just re-run scripts/run_all.sh)"; exit 1; }

echo ""
echo "=== Step 3/4: Ablation studies ==="
bash scripts/run_ablations.sh || { echo "Ablations step failed"; exit 1; }

echo ""
echo "=== Step 4/4: Plots and analyses ==="
bash scripts/make_plots.sh || { echo "Plots step failed"; exit 1; }

end_total=$(date +%s)
duration=$((end_total - start_total))
hours=$((duration / 3600))
minutes=$(((duration % 3600) / 60))

echo ""
echo "######################################################################"
echo "#  ALL DONE  -  $(date)"
echo "#  Total time: ${hours}h ${minutes}m"
echo "######################################################################"
