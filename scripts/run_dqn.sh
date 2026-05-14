#!/bin/bash
# DQN custom-environment experiments
# 3 environments × 5 strategies × 4 distances × 5 seeds = 300 runs
# Estimated time: ~12 hours on CPU

echo "======================================================================"
echo "  DQN EXPERIMENTS - HER Strategy Comparison (Custom Environments)"
echo "======================================================================"
echo ""
echo "  Environments: SimpleReach, PushObject, PickAndPlace"
echo "  Strategies:   none, future, episode, final, random"
echo "  Distances:    5, 10, 15, 20"
echo "  Seeds:        0, 1, 2, 3, 4"
echo "  Total:        300 runs (~12 hours on CPU)"
echo ""

# cd to project root (parent of scripts/) regardless of where this is called from
cd "$(dirname "$0")/.."

start_time=$(date +%s)
echo "Started at: $(date)"
echo ""

# SimpleReach (~3 hours)
echo "======================================================================"
echo "  [1/3] SIMPLEREACH ENVIRONMENT"
echo "======================================================================"
echo ""
python experiments/run_all_experiments.py \
    --strategies none future episode final random \
    --distances 5 10 15 20 \
    --seeds 0 1 2 3 4 \
    --environment reach \
    --episodes 500 \
    --output_dir results/main_reach

# PushObject (~4 hours)
echo ""
echo "======================================================================"
echo "  [2/3] PUSHOBJECT ENVIRONMENT"
echo "======================================================================"
echo ""
python experiments/run_all_experiments.py \
    --strategies none future episode final random \
    --distances 5 10 15 20 \
    --seeds 0 1 2 3 4 \
    --environment push \
    --episodes 500 \
    --output_dir results/main_push

# PickAndPlace (~5 hours)
echo ""
echo "======================================================================"
echo "  [3/3] PICKANDPLACE ENVIRONMENT"
echo "======================================================================"
echo ""
python experiments/run_all_experiments.py \
    --strategies none future episode final random \
    --distances 5 10 15 20 \
    --seeds 0 1 2 3 4 \
    --environment pick \
    --episodes 1000 \
    --output_dir results/main_pick

end_time=$(date +%s)
duration=$((end_time - start_time))
hours=$((duration / 3600))
minutes=$(((duration % 3600) / 60))

echo ""
echo "======================================================================"
echo "  DQN EXPERIMENTS COMPLETE!"
echo "======================================================================"
echo "Finished at: $(date)"
echo "Total time: ${hours}h ${minutes}m"
echo ""
echo "Results saved to:"
echo "  - results/main_reach/"
echo "  - results/main_push/"
echo "  - results/main_pick/"
echo ""
echo "Next steps:"
echo "  bash scripts/run_ddpg.sh        # DDPG on Gymnasium Robotics"
echo "  bash scripts/run_ablations.sh   # Ablation studies"
echo "  bash scripts/make_plots.sh      # Generate plots + analyses"
echo "======================================================================"
