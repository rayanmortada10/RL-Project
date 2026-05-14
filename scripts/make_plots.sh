#!/bin/bash
# Generate all plots and statistical analyses from saved results.
# Covers DQN custom envs + DDPG Gymnasium.
# Run this after the experiment scripts have produced data under results/.

echo "======================================================================"
echo "  GENERATING ALL PLOTS AND ANALYSES"
echo "======================================================================"
echo ""

# cd to project root (parent of scripts/) regardless of where this is called from
cd "$(dirname "$0")/.."

# ----------------------------------------------------------------------
# DQN CUSTOM ENVIRONMENTS
# ----------------------------------------------------------------------
if [ ! -f "results/main_reach/all_results.json" ]; then
    echo "ERROR: DQN results not found at results/main_reach/."
    echo "Run scripts/run_dqn.sh first."
    exit 1
fi

echo "Step 1: DQN plots (custom environments)"
echo ""

echo "  [1/3] SimpleReach plots..."
python utils/visualization.py results/main_reach/all_results.json --output results/main_reach/plots
echo "  ✓ results/main_reach/plots/"

if [ -f "results/main_push/all_results.json" ]; then
    echo "  [2/3] PushObject plots..."
    python utils/visualization.py results/main_push/all_results.json --output results/main_push/plots
    echo "  ✓ results/main_push/plots/"
fi

if [ -f "results/main_pick/all_results.json" ]; then
    echo "  [3/3] PickAndPlace plots..."
    python utils/visualization.py results/main_pick/all_results.json --output results/main_pick/plots
    echo "  ✓ results/main_pick/plots/"
fi

echo ""
echo "Step 2: DQN statistical analysis"
echo ""

mkdir -p results/analysis

echo "  [1/3] SimpleReach analysis..."
python utils/analysis.py results/main_reach/all_results.json > results/analysis/analysis_reach.txt
echo "  ✓ results/analysis/analysis_reach.txt"

if [ -f "results/main_push/all_results.json" ]; then
    echo "  [2/3] PushObject analysis..."
    python utils/analysis.py results/main_push/all_results.json > results/analysis/analysis_push.txt
    echo "  ✓ results/analysis/analysis_push.txt"
fi

if [ -f "results/main_pick/all_results.json" ]; then
    echo "  [3/3] PickAndPlace analysis..."
    python utils/analysis.py results/main_pick/all_results.json > results/analysis/analysis_pick.txt
    echo "  ✓ results/analysis/analysis_pick.txt"
fi

# ----------------------------------------------------------------------
# DDPG GYMNASIUM
# ----------------------------------------------------------------------
echo ""
echo "Step 3: Gymnasium DDPG plots + analysis"
echo ""

# Prefer fresh-run dir (gymnasium_final) if present; otherwise fall back to curated (gymnasium_ddpg)
if [ -d "results/gymnasium_final" ] && [ "$(ls -A results/gymnasium_final 2>/dev/null)" ]; then
    GYM_DIR="results/gymnasium_final"
elif [ -d "results/gymnasium_ddpg" ] && [ "$(ls -A results/gymnasium_ddpg 2>/dev/null)" ]; then
    GYM_DIR="results/gymnasium_ddpg"
else
    GYM_DIR=""
fi

if [ -n "$GYM_DIR" ]; then
    echo "  Using Gymnasium results from: $GYM_DIR"
    mkdir -p results/plots/gymnasium

    echo "  Generating Gymnasium plots..."
    python utils/visualize_gymnasium_results.py "$GYM_DIR" results/plots/gymnasium
    echo "  ✓ results/plots/gymnasium/"

    echo "  Generating Gymnasium analysis..."
    python utils/analyze_gymnasium_results.py "$GYM_DIR" > results/analysis/gymnasium_analysis.txt
    echo "  ✓ results/analysis/gymnasium_analysis.txt"
else
    echo "  ⚠️  No Gymnasium results found - skipping (run scripts/run_ddpg.sh first)"
fi

echo ""
echo "======================================================================"
echo "  PLOTS AND ANALYSIS COMPLETE"
echo "======================================================================"
echo ""
echo "Outputs:"
echo "  - results/main_*/plots/*.png         DQN learning curves and comparisons"
echo "  - results/plots/gymnasium/*.png      DDPG curves and comparisons"
echo "  - results/analysis/*.txt             Statistical summaries (mean ± std)"
echo "======================================================================"
