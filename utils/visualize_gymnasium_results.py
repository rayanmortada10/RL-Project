"""
Visualize Gymnasium Robotics Results
Generate plots for DDPG+HER experiments
"""

import json
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from collections import defaultdict
import os

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10

def load_results(results_dir='results/gymnasium_final'):
    """Load all JSON results"""
    files = glob.glob(f'{results_dir}/*.json')

    data = defaultdict(lambda: defaultdict(list))

    for filepath in files:
        with open(filepath) as f:
            result = json.load(f)
            env = result['environment']
            strategy = result['strategy']
            episodes = result['num_episodes']
            seed = result['seed']

            # Only use 1000 episode runs for main comparison
            if episodes == 1000:
                data[env][strategy].append(result)

    return data


def plot_success_rate_comparison(data, output_dir):
    """Bar chart comparing strategies"""

    for env in sorted(data.keys()):
        strategies = data[env]

        # Calculate stats
        strategy_names = []
        means = []
        stds = []

        for strategy in ['none', 'future', 'episode', 'final', 'random']:
            if strategy in strategies:
                success_rates = [r['final_success_rate'] for r in strategies[strategy]]
                strategy_names.append(strategy)
                means.append(np.mean(success_rates))
                stds.append(np.std(success_rates))

        # Create plot
        fig, ax = plt.subplots(figsize=(10, 6))

        x = np.arange(len(strategy_names))
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']

        bars = ax.bar(x, means, color=colors[:len(strategy_names)],
                     yerr=stds, capsize=5, alpha=0.8, edgecolor='black')

        # Add value labels
        for i, (m, s) in enumerate(zip(means, stds)):
            ax.text(i, m + s + 0.02, f'{m:.1%}', ha='center', va='bottom', fontweight='bold')

        ax.set_xlabel('Strategy', fontsize=12)
        ax.set_ylabel('Success Rate', fontsize=12)
        ax.set_title(f'{env} - Success Rate Comparison (mean ± std, 3 seeds)', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(strategy_names)
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        output_file = f'{output_dir}/{env}_success_comparison.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ {output_file}")


def plot_learning_curves(data, output_dir):
    """Learning curves showing success rate over episodes"""

    for env in sorted(data.keys()):
        strategies = data[env]

        fig, ax = plt.subplots(figsize=(12, 6))

        colors = {'none': '#e74c3c', 'future': '#3498db', 'episode': '#2ecc71',
                 'final': '#f39c12', 'random': '#9b59b6'}

        for strategy in ['none', 'future', 'episode', 'final', 'random']:
            if strategy not in strategies:
                continue

            # Collect all success curves
            all_curves = []
            for result in strategies[strategy]:
                if 'episode_successes' in result:
                    all_curves.append(result['episode_successes'])

            if not all_curves:
                continue

            # Average across seeds
            min_len = min([len(c) for c in all_curves])
            all_curves = [c[:min_len] for c in all_curves]

            mean_curve = np.mean(all_curves, axis=0)
            std_curve = np.std(all_curves, axis=0)

            # Rolling average
            window = 50
            if len(mean_curve) >= window:
                rolling_mean = np.convolve(mean_curve, np.ones(window)/window, mode='valid')
                rolling_std = np.convolve(std_curve, np.ones(window)/window, mode='valid')
                episodes = np.arange(len(rolling_mean))

                ax.plot(episodes, rolling_mean, label=strategy,
                       linewidth=2, color=colors.get(strategy, 'gray'))
                ax.fill_between(episodes,
                               rolling_mean - rolling_std,
                               rolling_mean + rolling_std,
                               alpha=0.2, color=colors.get(strategy, 'gray'))

        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel(f'Success Rate (rolling window={window})', fontsize=12)
        ax.set_title(f'{env} - Learning Curves', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.05])

        plt.tight_layout()
        output_file = f'{output_dir}/{env}_learning_curves.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ {output_file}")


def plot_her_advantage(data, output_dir):
    """Plot HER advantage (future vs none)"""

    for env in sorted(data.keys()):
        strategies = data[env]

        if 'none' not in strategies or 'future' not in strategies:
            continue

        vanilla_rates = [r['final_success_rate'] for r in strategies['none']]
        her_rates = [r['final_success_rate'] for r in strategies['future']]

        vanilla_mean = np.mean(vanilla_rates)
        her_mean = np.mean(her_rates)
        advantage = her_mean - vanilla_mean

        fig, ax = plt.subplots(figsize=(8, 6))

        # Bar plot
        categories = ['Vanilla\n(none)', 'HER\n(future)']
        values = [vanilla_mean, her_mean]
        colors = ['#e74c3c', '#3498db']

        bars = ax.bar(categories, values, color=colors, alpha=0.8, edgecolor='black')

        # Add value labels
        ax.text(0, vanilla_mean + 0.02, f'{vanilla_mean:.1%}',
               ha='center', va='bottom', fontsize=12, fontweight='bold')
        ax.text(1, her_mean + 0.02, f'{her_mean:.1%}',
               ha='center', va='bottom', fontsize=12, fontweight='bold')

        # Add advantage annotation
        ax.annotate('', xy=(1, vanilla_mean), xytext=(1, her_mean),
                   arrowprops=dict(arrowstyle='<->', lw=2, color='green'))
        ax.text(1.15, (vanilla_mean + her_mean) / 2,
               f'+{advantage:.1%}\nadvantage',
               fontsize=11, fontweight='bold', color='green')

        ax.set_ylabel('Success Rate', fontsize=12)
        ax.set_title(f'{env} - HER Advantage', fontsize=14)
        ax.set_ylim([0, max(values) * 1.2])
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        output_file = f'{output_dir}/{env}_her_advantage.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ {output_file}")


def plot_seed_variance(data, output_dir):
    """Show variance across seeds"""

    for env in sorted(data.keys()):
        strategies = data[env]

        fig, ax = plt.subplots(figsize=(10, 6))

        for i, strategy in enumerate(['none', 'future', 'episode', 'final', 'random']):
            if strategy not in strategies:
                continue

            success_rates = [r['final_success_rate'] for r in strategies[strategy]]
            seeds = [r['seed'] for r in strategies[strategy]]

            # Scatter plot
            x = [i] * len(success_rates)
            ax.scatter(x, success_rates, s=100, alpha=0.6, label=strategy)

            # Mean line
            mean = np.mean(success_rates)
            ax.plot([i-0.2, i+0.2], [mean, mean], 'k-', linewidth=2)

        ax.set_xlabel('Strategy', fontsize=12)
        ax.set_ylabel('Success Rate', fontsize=12)
        ax.set_title(f'{env} - Seed Variance', fontsize=14)
        ax.set_xticks(range(5))
        ax.set_xticklabels(['none', 'future', 'episode', 'final', 'random'])
        ax.set_ylim([0, 1.05])
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend()

        plt.tight_layout()
        output_file = f'{output_dir}/{env}_seed_variance.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ {output_file}")


def generate_all_plots(results_dir='results/gymnasium_final',
                       output_dir='results/gymnasium_final/plots'):
    """Generate all plots"""

    os.makedirs(output_dir, exist_ok=True)

    print("="*70)
    print("  GENERATING GYMNASIUM PLOTS")
    print("="*70)

    # Load data
    data = load_results(results_dir)

    if not data:
        print(f"❌ No results found in {results_dir}")
        return

    # Generate plots
    print("\n1. Success rate comparison...")
    plot_success_rate_comparison(data, output_dir)

    print("\n2. Learning curves...")
    plot_learning_curves(data, output_dir)

    print("\n3. HER advantage...")
    plot_her_advantage(data, output_dir)

    print("\n4. Seed variance...")
    plot_seed_variance(data, output_dir)

    print("\n" + "="*70)
    print(f"✅ All plots saved to: {output_dir}")
    print("="*70)


if __name__ == '__main__':
    import sys
    results_dir = sys.argv[1] if len(sys.argv) > 1 else 'results/gymnasium_final'
    output_dir = sys.argv[2] if len(sys.argv) > 2 else f'{results_dir}/plots'
    generate_all_plots(results_dir, output_dir)
