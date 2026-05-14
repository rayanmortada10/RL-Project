# Hindsight Experience Replay: A Systematic Study

**Course:** CMPS396AK – Reinforcement Learning, Spring 2026
**Institution:** American University of Beirut
**Authors:** Rayan M. Murtada, Mohamad S. Fakhereddin, Mohamad S. Olleik

---

## Overview

This project studies Hindsight Experience Replay (HER) by Andrychowicz et al. (NeurIPS 2017). The main question we looked at is: **does HER's advantage over a vanilla baseline change depending on how hard the task is?**

We ran 332 experiments across 6 environments (3 custom discrete environments with DQN, and 3 Gymnasium Robotics environments with DDPG) and found a consistent pattern we call the **Goldilocks zone**: HER helps the most at moderate task difficulty (vanilla success rate ~20–40%), not uniformly at all difficulty levels.

---

## Project Structure

```
project/
├── agents/
│   ├── dqn_agent.py              # Goal-conditioned DQN
│   └── ddpg_agent.py             # Goal-conditioned DDPG
├── environments/
│   ├── simple_reach.py           # 2D grid navigation (state dim 2)
│   ├── push_object.py            # Push object to a goal (state dim 4)
│   └── pick_and_place.py         # Pick up and place an object (state dim 5)
├── replay_buffers/
│   └── her_buffer.py             # HER + vanilla replay buffers
├── experiments/
│   ├── train_agent.py            # Single DQN training run (any env / strategy / distance)
│   ├── run_all_experiments.py    # Full DQN suite for one environment
│   ├── ablation_studies.py       # k / strategy / replay-ratio ablations
│   └── train_ddpg_gymnasium.py   # DDPG + HER on Gymnasium Robotics
├── utils/
│   ├── analysis.py               # Result aggregation (custom DQN)
│   ├── visualization.py          # Plots (custom DQN)
│   ├── analyze_gymnasium_results.py
│   └── visualize_gymnasium_results.py
├── scripts/
│   ├── run_dqn.sh         # 300 DQN runs across the 3 custom envs
│   ├── run_ddpg.sh        # 32 DDPG runs across the 3 Gymnasium Robotics envs (resumable)
│   ├── run_ablations.sh   # All ablation studies (k, strategies, replay ratio)
│   ├── make_plots.sh      # Generate all plots + analyses (DQN + Gymnasium)
│   └── run_all.sh         # Master: runs all of the above in order
├── results/                                     # Saved final results + plots
└── README.md
```

---

## Installation

```bash
pip install torch numpy matplotlib scipy seaborn gymnasium gymnasium-robotics
```

That covers everything: PyTorch for the agents, NumPy/SciPy/matplotlib/seaborn for analysis and plots, and Gymnasium + Gymnasium-Robotics for the FetchReach / FetchPush / FetchPickAndPlace environments.

---

## How to Run

### Train a single DQN agent (custom environments)

```bash
# HER-future, SimpleReach, goal distance 10, 500 episodes
python experiments/train_agent.py --strategy future --environment reach --goal_distance 10 --episodes 500

# Vanilla baseline (no HER)
python experiments/train_agent.py --strategy none --environment reach --goal_distance 10 --episodes 500

# Options
#   --strategy      [none | future | episode | final | random]
#   --environment   [reach | push | pick]   (SimpleReach / PushObject / PickAndPlace)
#   --goal_distance [5 | 10 | 15 | 20]      (Manhattan distance to goal)
#   --episodes      number of training episodes
#   --batch_size, --k, --seed   defaults: 64, 4, 0
```

### Train a single DDPG agent (Gymnasium Robotics)

```bash
python experiments/train_ddpg_gymnasium.py --env FetchReach-v4 --strategy episode --episodes 1000 --seed 0

# --env [FetchReach-v4 | FetchPush-v4 | FetchPickAndPlace-v4]
# --strategy [none | future | episode | final]
```

### Run the full experiment suite

All shell scripts can be launched from the project root **or** from inside `scripts/` — they automatically `cd` to the project root.

```bash
# All-in-one: reproduce everything end-to-end (~24h on CPU)
bash scripts/run_all.sh

# Or run individual stages:
bash scripts/run_dqn.sh         # 300 DQN runs across SimpleReach / PushObject / PickAndPlace (~12h)
bash scripts/run_ddpg.sh        # 32 DDPG runs across all 3 Fetch envs (resumable, ~few hours)
bash scripts/run_ablations.sh   # All ablation studies (~9h)
bash scripts/make_plots.sh      # All plots + statistical summaries (~1 min)
```

`run_ddpg.sh` is resumable: if interrupted, just re-run and it picks up where it left off via `.ddpg_progress`.

### Analyze Gymnasium results

```bash
# Generate text summary
python utils/analyze_gymnasium_results.py results/gymnasium_ddpg

# Generate plots
python utils/visualize_gymnasium_results.py results/gymnasium_ddpg results/plots/gymnasium
```

---

## HER Strategies

We compare 5 strategies for picking the hindsight goal:

- **none** – no goal relabeling (vanilla baseline)
- **future** – sample $k$ states from later in the same episode *(original paper default)*
- **episode** – sample $k$ states from anywhere in the episode
- **final** – use the terminal state as the hindsight goal
- **random** – sample states from the entire replay buffer *(sanity check)*

Defaults: `k=4` hindsight goals per transition, 80% HER replay ratio.

---

## Environments

### Custom (DQN, discrete actions)

| Environment   | State dim | Actions | Task                       |
|---------------|-----------|---------|----------------------------|
| SimpleReach   | 2         | 4       | Navigate to goal           |
| PushObject    | 4         | 4       | Push object to goal        |
| PickAndPlace  | 5         | 5       | Pick up and place object   |

Difficulty is controlled via Manhattan distance: $d \in \{5, 10, 15, 20\}$.

### Gymnasium Robotics (DDPG, continuous actions)

- **FetchReach-v4** — 10D state, gripper to 3D target
- **FetchPush-v4** — 25D state, push block to target
- **FetchPickAndPlace-v4** — 25D state, grasp and place

All use sparse binary rewards with a 5 cm success threshold.

---

## Main Results

We found three regimes consistent across all six environments:

- **Too Easy** (vanilla > 90%): HER adds little, sometimes slightly hurts (e.g. PickAndPlace at $d{=}5$ shows $-0.6\%$ with HER).
- **Goldilocks Zone** (vanilla 20–40%): HER gives the biggest gains. For example, SimpleReach at $d{=}10$ goes from $25.6\%$ (vanilla) to $97.0\%$ (HER-future), a $+71.4\%$ improvement.
- **Too Hard** (vanilla < 10%): HER cannot compensate for the lack of exploration. FetchPush and FetchPickAndPlace stay near 5–7% with or without HER under a 1000-episode budget.

We also found a **strategy-algorithm interaction** not discussed in the original paper: `future` works best for DQN, while `episode` works best for DDPG. On FetchReach-v4, `episode` reaches 100% success while `future` reaches only 28%.

Full results are saved under `results/` (`custom_dqn/`, `gymnasium_ddpg/`, `ablation_*/`, `plots/`, `analysis/`).

---

## Reproducing Results from Scratch

```bash
# 1. Install dependencies
pip install torch numpy matplotlib scipy seaborn gymnasium gymnasium-robotics

# 2. Reproduce everything with a single command
bash scripts/run_all.sh
```

That runs all 332 experiments (DQN + DDPG + ablations) and then `make_plots.sh` for figures and analyses. Total compute on CPU is roughly 24 hours; each stage can be re-run individually if needed.

---

## References

- Andrychowicz et al. (2017). *Hindsight Experience Replay*. NeurIPS.
- Mnih et al. (2015). *Human-level control through deep reinforcement learning*. Nature.
- Lillicrap et al. (2016). *Continuous control with deep reinforcement learning*. ICLR.
