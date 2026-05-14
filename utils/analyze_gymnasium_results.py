"""
Analyze Gymnasium Robotics Experiments
Generates statistics and comparisons for DDPG+HER results
"""

import json
import glob
import numpy as np
from collections import defaultdict
import os

def analyze_gymnasium_results(results_dir='results/gymnasium_final'):
    """Analyze all Gymnasium experiments"""

    files = glob.glob(f'{results_dir}/*.json')

    if not files:
        print(f"No results found in {results_dir}")
        return

    print("="*70)
    print("  GYMNASIUM ROBOTICS ANALYSIS")
    print("="*70)
    print()

    # Group by environment and strategy
    data = defaultdict(lambda: defaultdict(list))

    for filepath in files:
        with open(filepath) as f:
            result = json.load(f)
            env = result['environment']
            strategy = result['strategy']
            episodes = result['num_episodes']
            seed = result['seed']
            success_rate = result['final_success_rate']

            # Only use 1000 episode runs for main comparison
            if episodes == 1000:
                data[env][strategy].append({
                    'seed': seed,
                    'success_rate': success_rate,
                    'episodes': episodes
                })

    # Analyze each environment
    for env in sorted(data.keys()):
        print(f"\n{'='*70}")
        print(f"Environment: {env}")
        print('='*70)

        strategies = data[env]

        # Calculate statistics for each strategy
        stats = {}
        for strategy in sorted(strategies.keys()):
            runs = strategies[strategy]
            success_rates = [r['success_rate'] for r in runs]

            stats[strategy] = {
                'mean': np.mean(success_rates),
                'std': np.std(success_rates),
                'n': len(success_rates),
                'seeds': [r['seed'] for r in runs]
            }

        # Print comparison table
        print(f"\nStrategy Comparison ({len(runs)} seeds):")
        print("-"*70)
        print(f"{'Strategy':<15} {'Success Rate':>20} {'N':>5} {'Seeds':>15}")
        print("-"*70)

        for strategy in ['none', 'future', 'episode', 'final', 'random']:
            if strategy in stats:
                s = stats[strategy]
                print(f"{strategy:<15} {s['mean']*100:>7.1f}% ± {s['std']*100:>5.1f}% {s['n']:>5} {str(s['seeds']):>15}")

        # HER advantage calculation
        if 'none' in stats and 'future' in stats:
            vanilla = stats['none']['mean']
            her = stats['future']['mean']
            advantage = her - vanilla
            factor = her / vanilla if vanilla > 0 else float('inf')

            print()
            print("HER Advantage (future vs none):")
            print("-"*70)
            print(f"  Vanilla (none):  {vanilla*100:>6.1f}% ± {stats['none']['std']*100:>5.1f}%")
            print(f"  HER (future):    {her*100:>6.1f}% ± {stats['future']['std']*100:>5.1f}%")
            print(f"  Advantage:       +{advantage*100:>5.1f}%")
            if vanilla > 0:
                print(f"  Improvement:     {factor:>6.1f}×")

        # Strategy rankings
        print()
        print("Strategy Rankings:")
        print("-"*70)
        ranked = sorted(stats.items(), key=lambda x: x[1]['mean'], reverse=True)
        for i, (strategy, s) in enumerate(ranked, 1):
            print(f"  {i}. {strategy:<10} {s['mean']*100:>6.1f}%")

    print()
    print("="*70)
    print("  ANALYSIS COMPLETE")
    print("="*70)

if __name__ == '__main__':
    import sys
    results_dir = sys.argv[1] if len(sys.argv) > 1 else 'results/gymnasium_final'
    analyze_gymnasium_results(results_dir)
