#!/bin/bash
# Ablation studies for HER components
# Studies k-values, strategies, and replay ratio across all 3 custom environments
# Estimated time: ~9 hours

echo "======================================================================"
echo "  HER ABLATION STUDIES"
echo "======================================================================"
echo ""
echo "  Studies:      k-values, strategies, replay ratio"
echo "  Environments: SimpleReach, PushObject, PickAndPlace"
echo "  Total:        ~150 runs (~9 hours)"
echo ""

# cd to project root (parent of scripts/) regardless of where this is called from
cd "$(dirname "$0")/.."

start_time=$(date +%s)
echo "Started at: $(date)"
echo ""

# SimpleReach ablations (~2 hours)
echo "======================================================================"
echo "  [1/3] SIMPLEREACH ABLATIONS"
echo "======================================================================"
python experiments/ablation_studies.py \
    --study all \
    --environment reach \
    --goal_distance 10 \
    --episodes 500 \
    --output_dir results/ablation_reach

# PushObject ablations (~3 hours)
echo ""
echo "======================================================================"
echo "  [2/3] PUSHOBJECT ABLATIONS"
echo "======================================================================"
python experiments/ablation_studies.py \
    --study all \
    --environment push \
    --goal_distance 10 \
    --episodes 500 \
    --output_dir results/ablation_push

# PickAndPlace ablations (~4 hours)
echo ""
echo "======================================================================"
echo "  [3/3] PICKANDPLACE ABLATIONS"
echo "======================================================================"
python experiments/ablation_studies.py \
    --study all \
    --environment pick \
    --goal_distance 10 \
    --episodes 1000 \
    --output_dir results/ablation_pick

end_time=$(date +%s)
duration=$((end_time - start_time))
hours=$((duration / 3600))
minutes=$(((duration % 3600) / 60))

echo ""
echo "======================================================================"
echo "  ABLATION STUDIES COMPLETE!"
echo "======================================================================"
echo "Finished at: $(date)"
echo "Total time: ${hours}h ${minutes}m"
echo ""
echo "Results saved to:"
echo "  - results/ablation_reach/"
echo "  - results/ablation_push/"
echo "  - results/ablation_pick/"
echo ""
echo "Next step: bash scripts/make_plots.sh"
echo "======================================================================"
