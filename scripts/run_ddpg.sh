#!/bin/bash
# DDPG + HER experiments on Gymnasium Robotics
# Covers FetchReach, FetchPush, FetchPickAndPlace across multiple seeds and strategies.
# Resumable: progress tracked in .ddpg_progress; safe to Ctrl+C and re-run.
# Total: 32 runs (~few hours).

# cd to project root (parent of scripts/) regardless of where this is called from
cd "$(dirname "$0")/.."

OUTPUT_DIR="results/gymnasium_final"
LOG_FILE="gymnasium_experiments.log"
PROGRESS_FILE=".ddpg_progress"

mkdir -p "$OUTPUT_DIR"

if [ ! -f "$PROGRESS_FILE" ]; then
    echo "0" > "$PROGRESS_FILE"
fi
CURRENT=$(cat "$PROGRESS_FILE")

echo "======================================================================" | tee -a "$LOG_FILE"
echo "  DDPG + HER on Gymnasium Robotics - RESUMABLE" | tee -a "$LOG_FILE"
echo "======================================================================" | tee -a "$LOG_FILE"
echo "Starting from experiment $CURRENT" | tee -a "$LOG_FILE"
echo "Progress file: $PROGRESS_FILE" | tee -a "$LOG_FILE"
echo "Log file: $LOG_FILE" | tee -a "$LOG_FILE"
echo "======================================================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Format: "env strategy episodes seed"
EXPERIMENTS=(
    # FetchReach-v4: 3 seeds × 4 strategies = 12 runs
    "FetchReach-v4 none 1000 0"
    "FetchReach-v4 future 1000 0"
    "FetchReach-v4 episode 1000 0"
    "FetchReach-v4 final 1000 0"
    "FetchReach-v4 none 1000 1"
    "FetchReach-v4 future 1000 1"
    "FetchReach-v4 episode 1000 1"
    "FetchReach-v4 final 1000 1"
    "FetchReach-v4 none 1000 2"
    "FetchReach-v4 future 1000 2"
    "FetchReach-v4 episode 1000 2"
    "FetchReach-v4 final 1000 2"

    # FetchPush-v4: 3 seeds × 2 strategies (per report: only none + future, compute-limited)
    "FetchPush-v4 none 1000 0"
    "FetchPush-v4 future 1000 0"
    "FetchPush-v4 none 1000 1"
    "FetchPush-v4 future 1000 1"
    "FetchPush-v4 none 1000 2"
    "FetchPush-v4 future 1000 2"

    # FetchPickAndPlace-v4: 3 seeds × 4 strategies = 12 runs
    "FetchPickAndPlace-v4 none 1000 0"
    "FetchPickAndPlace-v4 future 1000 0"
    "FetchPickAndPlace-v4 episode 1000 0"
    "FetchPickAndPlace-v4 final 1000 0"
    "FetchPickAndPlace-v4 none 1000 1"
    "FetchPickAndPlace-v4 future 1000 1"
    "FetchPickAndPlace-v4 episode 1000 1"
    "FetchPickAndPlace-v4 final 1000 1"
    "FetchPickAndPlace-v4 none 1000 2"
    "FetchPickAndPlace-v4 future 1000 2"
    "FetchPickAndPlace-v4 episode 1000 2"
    "FetchPickAndPlace-v4 final 1000 2"

    # Extended training for FetchReach (instability analysis)
    "FetchReach-v4 future 3000 0"
    "FetchReach-v4 future 3000 1"
)

TOTAL=${#EXPERIMENTS[@]}

run_experiment() {
    local INDEX=$1
    local ENV=$2
    local STRATEGY=$3
    local EPISODES=$4
    local SEED=$5

    echo "" | tee -a "$LOG_FILE"
    echo "======================================================================" | tee -a "$LOG_FILE"
    echo "Experiment $((INDEX + 1))/$TOTAL" | tee -a "$LOG_FILE"
    echo "Environment: $ENV | Strategy: $STRATEGY | Episodes: $EPISODES | Seed: $SEED" | tee -a "$LOG_FILE"
    echo "Started: $(date)" | tee -a "$LOG_FILE"
    echo "======================================================================" | tee -a "$LOG_FILE"

    python experiments/train_ddpg_gymnasium.py \
        --env "$ENV" \
        --strategy "$STRATEGY" \
        --episodes "$EPISODES" \
        --seed "$SEED" \
        --output "$OUTPUT_DIR" 2>&1 | tee -a "$LOG_FILE"

    local EXIT_CODE=${PIPESTATUS[0]}

    if [ $EXIT_CODE -eq 0 ]; then
        echo "✅ Completed: $(date)" | tee -a "$LOG_FILE"
        return 0
    else
        echo "❌ Failed (exit $EXIT_CODE): $(date)" | tee -a "$LOG_FILE"
        return $EXIT_CODE
    fi
}

for i in $(seq $CURRENT $((TOTAL - 1))); do
    EXP=(${EXPERIMENTS[$i]})
    ENV=${EXP[0]}
    STRATEGY=${EXP[1]}
    EPISODES=${EXP[2]}
    SEED=${EXP[3]}

    run_experiment $i "$ENV" "$STRATEGY" "$EPISODES" "$SEED"

    if [ $? -ne 0 ]; then
        echo "" | tee -a "$LOG_FILE"
        echo "❌ Stopped at experiment $i. Fix the issue and re-run this script to resume." | tee -a "$LOG_FILE"
        exit 1
    fi

    echo $((i + 1)) > "$PROGRESS_FILE"
done

echo "" | tee -a "$LOG_FILE"
echo "======================================================================" | tee -a "$LOG_FILE"
echo "  ALL DDPG EXPERIMENTS COMPLETE!" | tee -a "$LOG_FILE"
echo "======================================================================" | tee -a "$LOG_FILE"
echo "Completed: $(date)" | tee -a "$LOG_FILE"
echo "Total: $TOTAL experiments" | tee -a "$LOG_FILE"
echo "Results: $OUTPUT_DIR/" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

echo "0" > "$PROGRESS_FILE"

echo "Next step: bash scripts/make_plots.sh"
