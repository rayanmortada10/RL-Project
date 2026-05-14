"""
Run All Experiments

Automated experiment runner for comprehensive HER evaluation.

Runs all combinations of:
- Strategies: none, future, episode, final, random
- Goal distances: 5, 10, 15, 20 steps
- Seeds: 0, 1, 2, 3, 4

Total: 5 strategies × 4 distances × 5 seeds = 100 runs

Usage:
    python experiments/run_all_experiments.py --episodes 500 --output_dir results/
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import time
from datetime import datetime
from typing import Dict, List
import numpy as np

from experiments.train_agent import train


def run_all_experiments(
    strategies: List[str] = None,
    goal_distances: List[int] = None,
    seeds: List[int] = None,
    environment: str = 'reach',
    num_episodes: int = 500,
    output_dir: str = None,
    verbose: bool = True
):
    """
    Run complete experimental suite.

    Args:
        strategies: List of HER strategies to test
        goal_distances: List of goal distances to test
        seeds: List of random seeds
        num_episodes: Episodes per run
        output_dir: Directory to save results
        verbose: Print progress
    """
    # Default configurations
    if strategies is None:
        strategies = ['none', 'future', 'episode', 'final', 'random']

    if goal_distances is None:
        goal_distances = [5, 10, 15, 20]

    if seeds is None:
        seeds = [0, 1, 2, 3, 4]

    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"results/experiment_{timestamp}"

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Calculate total runs
    total_runs = len(strategies) * len(goal_distances) * len(seeds)

    if verbose:
        print("="*70)
        print("  HER EXPERIMENTAL SUITE")
        print("="*70)
        print(f"Environment: {environment}")
        print(f"Strategies: {strategies}")
        print(f"Goal distances: {goal_distances}")
        print(f"Seeds: {seeds}")
        print(f"Episodes per run: {num_episodes}")
        print(f"Total runs: {total_runs}")
        print(f"Output directory: {output_dir}")
        print(f"Estimated time: {total_runs * 2:.0f}-{total_runs * 3:.0f} minutes")
        print("="*70)

    # Storage for all results
    all_results = []

    # Run experiments
    run_counter = 0
    start_time = time.time()

    for strategy in strategies:
        for distance in goal_distances:
            for seed in seeds:
                run_counter += 1

                if verbose:
                    print(f"\n[{run_counter}/{total_runs}] Running:")
                    print(f"  Strategy: {strategy}")
                    print(f"  Distance: {distance}")
                    print(f"  Seed: {seed}")

                # Run single experiment
                run_start = time.time()

                result = train(
                    strategy=strategy,
                    environment=environment,
                    goal_distance=distance,
                    num_episodes=num_episodes,
                    batch_size=64,
                    k=4,
                    seed=seed,
                    verbose=False  # Don't print during run
                )

                run_time = time.time() - run_start

                # Add metadata
                result['run_number'] = run_counter
                result['total_runs'] = total_runs
                result['run_time'] = run_time

                all_results.append(result)

                if verbose:
                    print(f"  ✓ Complete in {run_time:.1f}s")
                    print(f"    Success rate: {result['final_success_rate']:.2%}")
                    if result['first_success_episode'] is not None:
                        print(f"    First success: Episode {result['first_success_episode']}")
                    else:
                        print(f"    First success: Never")

    total_time = time.time() - start_time

    # Save results
    results_file = os.path.join(output_dir, 'all_results.json')

    # Convert numpy arrays to lists for JSON serialization
    results_to_save = []
    for result in all_results:
        result_copy = result.copy()
        for key in ['episode_rewards', 'episode_successes', 'episode_lengths', 'training_losses']:
            if key in result_copy and isinstance(result_copy[key], list):
                result_copy[key] = [float(x) for x in result_copy[key]]
        results_to_save.append(result_copy)

    with open(results_file, 'w') as f:
        json.dump(results_to_save, f, indent=2)

    # Save summary statistics
    summary = compute_summary_statistics(all_results, strategies, goal_distances, seeds)
    summary_file = os.path.join(output_dir, 'summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print("\n" + "="*70)
        print("  EXPERIMENTS COMPLETE!")
        print("="*70)
        print(f"Total time: {total_time/60:.1f} minutes ({total_time:.0f} seconds)")
        print(f"Average time per run: {total_time/total_runs:.1f} seconds")
        print(f"Results saved to: {results_file}")
        print(f"Summary saved to: {summary_file}")
        print("="*70)

        print_summary(summary)

    return all_results, summary


def compute_summary_statistics(
    results: List[Dict],
    strategies: List[str],
    goal_distances: List[int],
    seeds: List[int]
) -> Dict:
    """Compute summary statistics across all runs."""

    summary = {
        'strategies': strategies,
        'goal_distances': goal_distances,
        'seeds': seeds,
        'num_runs': len(results),
        'results_by_strategy': {},
        'results_by_distance': {},
        'results_by_strategy_distance': {}
    }

    # Organize results by strategy
    for strategy in strategies:
        strategy_results = [r for r in results if r['strategy'] == strategy]

        success_rates = [r['final_success_rate'] for r in strategy_results]
        first_successes = [r['first_success_episode'] for r in strategy_results
                          if r['first_success_episode'] is not None]

        summary['results_by_strategy'][strategy] = {
            'mean_success_rate': float(np.mean(success_rates)),
            'std_success_rate': float(np.std(success_rates)),
            'mean_first_success': float(np.mean(first_successes)) if first_successes else None,
            'std_first_success': float(np.std(first_successes)) if first_successes else None,
            'num_never_succeeded': len(strategy_results) - len(first_successes)
        }

    # Organize results by goal distance
    for distance in goal_distances:
        distance_results = [r for r in results if r['goal_distance'] == distance]

        success_rates = [r['final_success_rate'] for r in distance_results]

        summary['results_by_distance'][distance] = {
            'mean_success_rate': float(np.mean(success_rates)),
            'std_success_rate': float(np.std(success_rates))
        }

    # Organize results by strategy × distance
    for strategy in strategies:
        summary['results_by_strategy_distance'][strategy] = {}

        for distance in goal_distances:
            cond_results = [r for r in results
                           if r['strategy'] == strategy and r['goal_distance'] == distance]

            success_rates = [r['final_success_rate'] for r in cond_results]
            first_successes = [r['first_success_episode'] for r in cond_results
                              if r['first_success_episode'] is not None]

            summary['results_by_strategy_distance'][strategy][distance] = {
                'mean_success_rate': float(np.mean(success_rates)),
                'std_success_rate': float(np.std(success_rates)),
                'mean_first_success': float(np.mean(first_successes)) if first_successes else None,
                'num_seeds': len(cond_results)
            }

    return summary


def print_summary(summary: Dict):
    """Print summary statistics in readable format."""

    print("\n" + "="*70)
    print("  SUMMARY STATISTICS")
    print("="*70)

    # By strategy
    print("\n📊 Results by Strategy:")
    print("-"*70)
    print(f"{'Strategy':<15} {'Success Rate':<20} {'First Success':<20}")
    print("-"*70)

    for strategy, stats in summary['results_by_strategy'].items():
        success_str = f"{stats['mean_success_rate']:.2%} ± {stats['std_success_rate']:.2%}"

        if stats['mean_first_success'] is not None:
            first_str = f"{stats['mean_first_success']:.0f} ± {stats['std_first_success']:.0f} eps"
        else:
            first_str = "Never"

        print(f"{strategy:<15} {success_str:<20} {first_str:<20}")

    # By goal distance
    print("\n📏 Results by Goal Distance:")
    print("-"*70)
    print(f"{'Distance':<15} {'Success Rate':<20}")
    print("-"*70)

    for distance, stats in summary['results_by_distance'].items():
        success_str = f"{stats['mean_success_rate']:.2%} ± {stats['std_success_rate']:.2%}"
        print(f"{distance:<15} {success_str:<20}")

    # Hypothesis test: HER advantage vs goal distance
    print("\n🎯 Hypothesis Test (HER Advantage vs Goal Distance):")
    print("-"*70)

    distances = summary['goal_distances']

    # Compare 'future' vs 'none' at each distance
    if 'future' in summary['results_by_strategy_distance'] and 'none' in summary['results_by_strategy_distance']:
        print(f"{'Distance':<12} {'Vanilla':<15} {'HER-Future':<15} {'Advantage':<12}")
        print("-"*70)

        for dist in distances:
            vanilla = summary['results_by_strategy_distance']['none'][dist]['mean_success_rate']
            her = summary['results_by_strategy_distance']['future'][dist]['mean_success_rate']
            advantage = her - vanilla

            print(f"{dist:<12} {vanilla:.2%}{'':>9} {her:.2%}{'':>9} +{advantage:.2%}{'':>6}")

    print("="*70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run all HER experiments')

    parser.add_argument('--strategies', nargs='+',
                       default=['none', 'future', 'episode', 'final', 'random'],
                       help='HER strategies to test')
    parser.add_argument('--distances', nargs='+', type=int,
                       default=[5, 10, 15, 20],
                       help='Goal distances to test')
    parser.add_argument('--seeds', nargs='+', type=int,
                       default=[0, 1, 2, 3, 4],
                       help='Random seeds')
    parser.add_argument('--environment', type=str, default='reach',
                       choices=['reach', 'push', 'pick'],
                       help='Environment type (reach=SimpleReach, push=PushObject, pick=PickAndPlace)')
    parser.add_argument('--episodes', type=int, default=500,
                       help='Episodes per run')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory')
    parser.add_argument('--quick', action='store_true',
                       help='Quick test (fewer runs)')

    args = parser.parse_args()

    # Quick test mode
    if args.quick:
        print("🚀 Quick test mode enabled")
        strategies = ['none', 'future']
        distances = [5, 10]
        seeds = [0, 1]
        episodes = 200
    else:
        strategies = args.strategies
        distances = args.distances
        seeds = args.seeds
        episodes = args.episodes

    # Run experiments
    results, summary = run_all_experiments(
        strategies=strategies,
        goal_distances=distances,
        seeds=seeds,
        environment=args.environment,
        num_episodes=episodes,
        output_dir=args.output_dir,
        verbose=True
    )

    print("\n✅ All experiments complete!")
    print(f"📁 Results saved to: {args.output_dir or 'results/'}")
