"""
Visualization Tools

Generate publication-quality plots for HER experiments:
- Learning curves
- Success rate comparisons
- Goal achievement heatmaps
- HER advantage scaling

Usage:
    python utils/visualization.py results/all_results.json --output plots/
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import seaborn as sns
import json
from pathlib import Path
from typing import Dict, List
import sys
import os


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10


def plot_learning_curves(
    results_file: str,
    output_dir: str,
    strategies: List[str] = None,
    distance: int = 10
):
    """
    Plot learning curves for different strategies.

    Args:
        results_file: Path to all_results.json
        output_dir: Output directory for plots
        strategies: Strategies to plot (default: all)
        distance: Goal distance to plot
    """
    # Load results
    with open(results_file, 'r') as f:
        all_results = json.load(f)

    # Filter by distance
    results = [r for r in all_results if r['goal_distance'] == distance]

    if strategies is None:
        strategies = list(set([r['strategy'] for r in results]))

    # Create plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Plot 1: Episode rewards
    ax = axes[0]
    for strategy in strategies:
        strategy_results = [r for r in results if r['strategy'] == strategy]

        # Average across seeds
        all_rewards = []
        min_length = min([len(r['episode_rewards']) for r in strategy_results])

        for r in strategy_results:
            all_rewards.append(r['episode_rewards'][:min_length])

        mean_rewards = np.mean(all_rewards, axis=0)
        std_rewards = np.std(all_rewards, axis=0)

        episodes = np.arange(len(mean_rewards))

        ax.plot(episodes, mean_rewards, label=strategy, linewidth=2)
        ax.fill_between(episodes,
                        mean_rewards - std_rewards,
                        mean_rewards + std_rewards,
                        alpha=0.2)

    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Reward')
    ax.set_title(f'Learning Curves (Distance={distance})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Success rate over time
    ax = axes[1]
    for strategy in strategies:
        strategy_results = [r for r in results if r['strategy'] == strategy]

        # Average across seeds
        all_successes = []
        min_length = min([len(r['episode_successes']) for r in strategy_results])

        for r in strategy_results:
            all_successes.append(r['episode_successes'][:min_length])

        # Compute rolling success rate
        window = 50
        mean_successes = np.mean(all_successes, axis=0)
        rolling_success = np.convolve(mean_successes, np.ones(window)/window, mode='valid')

        episodes = np.arange(len(rolling_success))

        ax.plot(episodes, rolling_success, label=strategy, linewidth=2)

    ax.set_xlabel('Episode')
    ax.set_ylabel(f'Success Rate (Rolling {window} eps)')
    ax.set_title(f'Success Rate Over Time (Distance={distance})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    plt.tight_layout()

    output_file = os.path.join(output_dir, f'learning_curves_distance{distance}.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved: {output_file}")


def plot_success_rate_comparison(
    results_file: str,
    output_dir: str
):
    """
    Plot success rate comparison across strategies and distances.

    Args:
        results_file: Path to all_results.json
        output_dir: Output directory
    """
    # Load results
    with open(results_file, 'r') as f:
        all_results = json.load(f)

    # Get unique strategies and distances
    strategies = sorted(list(set([r['strategy'] for r in all_results])))
    distances = sorted(list(set([r['goal_distance'] for r in all_results])))

    # Prepare data
    data = np.zeros((len(strategies), len(distances)))
    errors = np.zeros((len(strategies), len(distances)))

    for i, strategy in enumerate(strategies):
        for j, distance in enumerate(distances):
            results = [r['final_success_rate'] for r in all_results
                      if r['strategy'] == strategy and r['goal_distance'] == distance]
            if results:
                data[i, j] = np.mean(results)
                errors[i, j] = np.std(results)

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(distances))
    width = 0.15
    colors = plt.cm.Set2(np.linspace(0, 1, len(strategies)))

    for i, strategy in enumerate(strategies):
        offset = (i - len(strategies)/2) * width
        bars = ax.bar(x + offset, data[i], width,
                     label=strategy, color=colors[i],
                     yerr=errors[i], capsize=3)

    ax.set_xlabel('Goal Distance (steps)')
    ax.set_ylabel('Success Rate')
    ax.set_title('Success Rate Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(distances)
    ax.legend()
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    output_file = os.path.join(output_dir, 'success_rate_comparison.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved: {output_file}")


def plot_her_advantage(
    results_file: str,
    output_dir: str
):
    """
    Plot HER advantage vs goal distance.

    Tests hypothesis: advantage grows with distance.

    Args:
        results_file: Path to all_results.json
        output_dir: Output directory
    """
    # Load results
    with open(results_file, 'r') as f:
        all_results = json.load(f)

    distances = sorted(list(set([r['goal_distance'] for r in all_results])))

    # Compute HER advantage (future vs none)
    vanilla_means = []
    her_means = []
    advantages = []

    for distance in distances:
        vanilla_data = [r['final_success_rate'] for r in all_results
                       if r['strategy'] == 'none' and r['goal_distance'] == distance]
        her_data = [r['final_success_rate'] for r in all_results
                   if r['strategy'] == 'future' and r['goal_distance'] == distance]

        if vanilla_data and her_data:
            vanilla_mean = np.mean(vanilla_data)
            her_mean = np.mean(her_data)
            advantage = her_mean - vanilla_mean

            vanilla_means.append(vanilla_mean)
            her_means.append(her_mean)
            advantages.append(advantage)

    # Create plot
    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot both methods
    ax.plot(distances, vanilla_means, 'o-', label='Vanilla DQN', linewidth=2, markersize=8)
    ax.plot(distances, her_means, 's-', label='HER-Future', linewidth=2, markersize=8)

    # Fill area between
    ax.fill_between(distances, vanilla_means, her_means, alpha=0.3, label='HER Advantage')

    ax.set_xlabel('Goal Distance (steps)')
    ax.set_ylabel('Success Rate')
    ax.set_title('HER Advantage vs Goal Distance')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    plt.tight_layout()

    output_file = os.path.join(output_dir, 'her_advantage.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved: {output_file}")

    # Create second plot: advantage only
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(distances, advantages, 'o-', linewidth=2, markersize=10, color='#2ecc71')
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

    ax.set_xlabel('Goal Distance (steps)')
    ax.set_ylabel('HER Advantage (percentage points)')
    ax.set_title('How HER Advantage Scales with Goal Distance')
    ax.grid(True, alpha=0.3)

    # Add annotations
    for i, (d, a) in enumerate(zip(distances, advantages)):
        ax.annotate(f'+{a:.1%}', (d, a), textcoords="offset points",
                   xytext=(0,10), ha='center', fontsize=10, fontweight='bold')

    plt.tight_layout()

    output_file = os.path.join(output_dir, 'advantage_scaling.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved: {output_file}")


def plot_sample_efficiency(
    results_file: str,
    output_dir: str
):
    """
    Plot episodes to first success.

    Args:
        results_file: Path to all_results.json
        output_dir: Output directory
    """
    # Load results
    with open(results_file, 'r') as f:
        all_results = json.load(f)

    strategies = sorted(list(set([r['strategy'] for r in all_results])))
    distances = sorted(list(set([r['goal_distance'] for r in all_results])))

    # Prepare data
    data_dict = {strategy: {distance: [] for distance in distances} for strategy in strategies}

    for r in all_results:
        if r['first_success_episode'] is not None:
            data_dict[r['strategy']][r['goal_distance']].append(r['first_success_episode'])

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(distances))
    width = 0.15
    colors = plt.cm.Set2(np.linspace(0, 1, len(strategies)))

    for i, strategy in enumerate(strategies):
        means = []
        stds = []

        for distance in distances:
            data = data_dict[strategy][distance]
            if data:
                means.append(np.mean(data))
                stds.append(np.std(data))
            else:
                means.append(0)
                stds.append(0)

        offset = (i - len(strategies)/2) * width
        bars = ax.bar(x + offset, means, width,
                     label=strategy, color=colors[i],
                     yerr=stds, capsize=3)

    ax.set_xlabel('Goal Distance (steps)')
    ax.set_ylabel('Episodes to First Success')
    ax.set_title('Sample Efficiency Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(distances)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    output_file = os.path.join(output_dir, 'sample_efficiency.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved: {output_file}")


def generate_all_plots(results_file: str, output_dir: str):
    """
    Generate all plots.

    Args:
        results_file: Path to all_results.json
        output_dir: Output directory for plots
    """
    os.makedirs(output_dir, exist_ok=True)

    print("="*70)
    print("  GENERATING PLOTS")
    print("="*70)

    # Learning curves for each distance
    with open(results_file, 'r') as f:
        all_results = json.load(f)

    distances = sorted(list(set([r['goal_distance'] for r in all_results])))

    for distance in distances:
        print(f"\nLearning curves (distance={distance})...")
        plot_learning_curves(results_file, output_dir, distance=distance)

    print("\nSuccess rate comparison...")
    plot_success_rate_comparison(results_file, output_dir)

    print("\nHER advantage scaling...")
    plot_her_advantage(results_file, output_dir)

    print("\nSample efficiency...")
    plot_sample_efficiency(results_file, output_dir)

    print("\n" + "="*70)
    print(f"✅ All plots saved to: {output_dir}")
    print("="*70)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python utils/visualization.py <results_file> [--output <output_dir>]")
        sys.exit(1)

    results_file = sys.argv[1]

    # Parse output directory
    if '--output' in sys.argv:
        idx = sys.argv.index('--output')
        output_dir = sys.argv[idx + 1]
    else:
        output_dir = os.path.join(os.path.dirname(results_file), 'plots')

    # Generate all plots
    generate_all_plots(results_file, output_dir)
