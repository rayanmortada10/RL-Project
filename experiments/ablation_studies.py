"""
Ablation Studies for HER

Systematic analysis of HER components to understand what makes it work:

1. k-value sensitivity: How does number of HER goals affect performance?
2. Strategy comparison: Detailed analysis of different HER strategies
3. Replay ratio effects: What happens with different HER/real ratios?

Usage:
    python experiments/ablation_studies.py --study k_values --environment reach
    python experiments/ablation_studies.py --study strategies --environment push
    python experiments/ablation_studies.py --study all --environment pick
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


def ablation_k_values(
    environment: str = 'reach',
    goal_distance: int = 10,
    k_values: List[int] = None,
    num_episodes: int = 500,
    seeds: List[int] = None,
    output_dir: str = None,
    verbose: bool = True
):
    """
    Ablation study: k-value sensitivity.

    Tests how the number of HER goals (k) affects performance.

    Args:
        environment: Environment type
        goal_distance: Goal distance
        k_values: List of k values to test
        num_episodes: Episodes per run
        seeds: Random seeds
        output_dir: Output directory
        verbose: Print progress

    Returns:
        Results dict
    """
    if k_values is None:
        k_values = [1, 2, 4, 8, 16]

    if seeds is None:
        seeds = [0, 1, 2]

    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"results/ablation_k_values_{timestamp}"

    os.makedirs(output_dir, exist_ok=True)

    if verbose:
        print("="*70)
        print("  ABLATION STUDY: k-VALUE SENSITIVITY")
        print("="*70)
        print(f"Environment: {environment}")
        print(f"Goal distance: {goal_distance}")
        print(f"k-values: {k_values}")
        print(f"Seeds: {seeds}")
        print(f"Total runs: {len(k_values) * len(seeds)}")
        print("="*70)

    all_results = []
    run_counter = 0
    total_runs = len(k_values) * len(seeds)
    start_time = time.time()

    for k in k_values:
        for seed in seeds:
            run_counter += 1

            if verbose:
                print(f"\n[{run_counter}/{total_runs}] k={k}, seed={seed}")

            result = train(
                strategy='future',  # Use 'future' strategy
                environment=environment,
                goal_distance=goal_distance,
                num_episodes=num_episodes,
                k=k,
                seed=seed,
                verbose=False
            )

            result['k_value'] = k
            all_results.append(result)

            if verbose:
                print(f"  Success rate: {result['final_success_rate']:.2%}")
                if result['first_success_episode'] is not None:
                    print(f"  First success: Episode {result['first_success_episode']}")

    total_time = time.time() - start_time

    # Save results
    results_file = os.path.join(output_dir, 'k_values_results.json')
    results_to_save = []
    for result in all_results:
        result_copy = result.copy()
        for key in ['episode_rewards', 'episode_successes', 'episode_lengths', 'training_losses']:
            if key in result_copy and isinstance(result_copy[key], list):
                result_copy[key] = [float(x) for x in result_copy[key]]
        results_to_save.append(result_copy)

    with open(results_file, 'w') as f:
        json.dump(results_to_save, f, indent=2)

    # Compute summary
    summary = {}
    for k in k_values:
        k_results = [r for r in all_results if r['k_value'] == k]
        success_rates = [r['final_success_rate'] for r in k_results]
        first_successes = [r['first_success_episode'] for r in k_results
                          if r['first_success_episode'] is not None]

        summary[f'k={k}'] = {
            'mean_success_rate': float(np.mean(success_rates)),
            'std_success_rate': float(np.std(success_rates)),
            'mean_first_success': float(np.mean(first_successes)) if first_successes else None,
            'num_seeds': len(k_results)
        }

    summary_file = os.path.join(output_dir, 'k_values_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print("\n" + "="*70)
        print("  RESULTS: k-VALUE SENSITIVITY")
        print("="*70)
        print(f"{'k-value':<10} {'Success Rate':<20} {'First Success':<15}")
        print("-"*70)

        for k in k_values:
            stats = summary[f'k={k}']
            success_str = f"{stats['mean_success_rate']:.2%} ± {stats['std_success_rate']:.2%}"

            if stats['mean_first_success'] is not None:
                first_str = f"{stats['mean_first_success']:.0f} eps"
            else:
                first_str = "Never"

            print(f"{k:<10} {success_str:<20} {first_str:<15}")

        print("="*70)
        print(f"Total time: {total_time/60:.1f} minutes")
        print(f"Results saved to: {results_file}")

    return all_results, summary


def ablation_strategies(
    environment: str = 'reach',
    goal_distance: int = 10,
    strategies: List[str] = None,
    num_episodes: int = 500,
    seeds: List[int] = None,
    output_dir: str = None,
    verbose: bool = True
):
    """
    Ablation study: Strategy comparison.

    Detailed comparison of HER strategies.

    Args:
        environment: Environment type
        goal_distance: Goal distance
        strategies: List of strategies to test
        num_episodes: Episodes per run
        seeds: Random seeds
        output_dir: Output directory
        verbose: Print progress

    Returns:
        Results dict
    """
    if strategies is None:
        strategies = ['none', 'future', 'episode', 'final', 'random']

    if seeds is None:
        seeds = [0, 1, 2, 3, 4]

    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"results/ablation_strategies_{timestamp}"

    os.makedirs(output_dir, exist_ok=True)

    if verbose:
        print("="*70)
        print("  ABLATION STUDY: STRATEGY COMPARISON")
        print("="*70)
        print(f"Environment: {environment}")
        print(f"Goal distance: {goal_distance}")
        print(f"Strategies: {strategies}")
        print(f"Seeds: {seeds}")
        print(f"Total runs: {len(strategies) * len(seeds)}")
        print("="*70)

    all_results = []
    run_counter = 0
    total_runs = len(strategies) * len(seeds)
    start_time = time.time()

    for strategy in strategies:
        for seed in seeds:
            run_counter += 1

            if verbose:
                print(f"\n[{run_counter}/{total_runs}] strategy={strategy}, seed={seed}")

            result = train(
                strategy=strategy,
                environment=environment,
                goal_distance=goal_distance,
                num_episodes=num_episodes,
                k=4,
                seed=seed,
                verbose=False
            )

            all_results.append(result)

            if verbose:
                print(f"  Success rate: {result['final_success_rate']:.2%}")
                if result['first_success_episode'] is not None:
                    print(f"  First success: Episode {result['first_success_episode']}")

    total_time = time.time() - start_time

    # Save results
    results_file = os.path.join(output_dir, 'strategies_results.json')
    results_to_save = []
    for result in all_results:
        result_copy = result.copy()
        for key in ['episode_rewards', 'episode_successes', 'episode_lengths', 'training_losses']:
            if key in result_copy and isinstance(result_copy[key], list):
                result_copy[key] = [float(x) for x in result_copy[key]]
        results_to_save.append(result_copy)

    with open(results_file, 'w') as f:
        json.dump(results_to_save, f, indent=2)

    # Compute summary
    summary = {}
    for strategy in strategies:
        strategy_results = [r for r in all_results if r['strategy'] == strategy]
        success_rates = [r['final_success_rate'] for r in strategy_results]
        first_successes = [r['first_success_episode'] for r in strategy_results
                          if r['first_success_episode'] is not None]

        summary[strategy] = {
            'mean_success_rate': float(np.mean(success_rates)),
            'std_success_rate': float(np.std(success_rates)),
            'mean_first_success': float(np.mean(first_successes)) if first_successes else None,
            'num_seeds': len(strategy_results)
        }

    summary_file = os.path.join(output_dir, 'strategies_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print("\n" + "="*70)
        print("  RESULTS: STRATEGY COMPARISON")
        print("="*70)
        print(f"{'Strategy':<15} {'Success Rate':<20} {'First Success':<15}")
        print("-"*70)

        for strategy in strategies:
            stats = summary[strategy]
            success_str = f"{stats['mean_success_rate']:.2%} ± {stats['std_success_rate']:.2%}"

            if stats['mean_first_success'] is not None:
                first_str = f"{stats['mean_first_success']:.0f} eps"
            else:
                first_str = "Never"

            print(f"{strategy:<15} {success_str:<20} {first_str:<15}")

        # Compute HER advantages
        if 'none' in summary:
            print("\n" + "-"*70)
            print("HER Advantages (vs Vanilla):")
            print("-"*70)
            vanilla_rate = summary['none']['mean_success_rate']

            for strategy in strategies:
                if strategy != 'none':
                    advantage = summary[strategy]['mean_success_rate'] - vanilla_rate
                    print(f"{strategy:<15} +{advantage:.2%}")

        print("="*70)
        print(f"Total time: {total_time/60:.1f} minutes")
        print(f"Results saved to: {results_file}")

    return all_results, summary


def ablation_replay_ratio(
    environment: str = 'reach',
    goal_distance: int = 10,
    k_values: List[int] = None,
    num_episodes: int = 500,
    seeds: List[int] = None,
    output_dir: str = None,
    verbose: bool = True
):
    """
    Ablation study: Replay ratio effects.

    Studies how HER ratio (HER transitions / total transitions) affects learning.
    By varying k, we change the ratio of HER to real transitions.

    Args:
        environment: Environment type
        goal_distance: Goal distance
        k_values: List of k values (affects replay ratio)
        num_episodes: Episodes per run
        seeds: Random seeds
        output_dir: Output directory
        verbose: Print progress

    Returns:
        Results dict
    """
    if k_values is None:
        # k controls ratio: k=0 is 0% HER, k=1 is 50%, k=4 is 80%, k=8 is 89%
        k_values = [0, 1, 2, 4, 8, 16]

    if seeds is None:
        seeds = [0, 1, 2]

    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"results/ablation_replay_ratio_{timestamp}"

    os.makedirs(output_dir, exist_ok=True)

    if verbose:
        print("="*70)
        print("  ABLATION STUDY: REPLAY RATIO EFFECTS")
        print("="*70)
        print(f"Environment: {environment}")
        print(f"Goal distance: {goal_distance}")
        print(f"k-values: {k_values}")
        print(f"Seeds: {seeds}")
        print("\nExpected HER ratios:")
        for k in k_values:
            ratio = k / (1 + k) if k > 0 else 0
            print(f"  k={k:2d} → {ratio:.1%} HER transitions")
        print("="*70)

    all_results = []
    run_counter = 0
    total_runs = len(k_values) * len(seeds)
    start_time = time.time()

    for k in k_values:
        for seed in seeds:
            run_counter += 1

            if verbose:
                expected_ratio = k / (1 + k) if k > 0 else 0
                print(f"\n[{run_counter}/{total_runs}] k={k} (HER ratio ~{expected_ratio:.1%}), seed={seed}")

            # Use 'none' strategy if k=0, otherwise 'future'
            strategy = 'none' if k == 0 else 'future'

            result = train(
                strategy=strategy,
                environment=environment,
                goal_distance=goal_distance,
                num_episodes=num_episodes,
                k=k if k > 0 else 4,  # k doesn't matter for 'none'
                seed=seed,
                verbose=False
            )

            result['k_value'] = k
            all_results.append(result)

            if verbose:
                print(f"  Success rate: {result['final_success_rate']:.2%}")
                if 'buffer_stats' in result and 'her_ratio' in result['buffer_stats']:
                    actual_ratio = result['buffer_stats']['her_ratio']
                    print(f"  Actual HER ratio: {actual_ratio:.1%}")

    total_time = time.time() - start_time

    # Save results
    results_file = os.path.join(output_dir, 'replay_ratio_results.json')
    results_to_save = []
    for result in all_results:
        result_copy = result.copy()
        for key in ['episode_rewards', 'episode_successes', 'episode_lengths', 'training_losses']:
            if key in result_copy and isinstance(result_copy[key], list):
                result_copy[key] = [float(x) for x in result_copy[key]]
        results_to_save.append(result_copy)

    with open(results_file, 'w') as f:
        json.dump(results_to_save, f, indent=2)

    # Compute summary
    summary = {}
    for k in k_values:
        k_results = [r for r in all_results if r['k_value'] == k]
        success_rates = [r['final_success_rate'] for r in k_results]
        expected_ratio = k / (1 + k) if k > 0 else 0

        summary[f'k={k}'] = {
            'k_value': k,
            'expected_her_ratio': expected_ratio,
            'mean_success_rate': float(np.mean(success_rates)),
            'std_success_rate': float(np.std(success_rates)),
            'num_seeds': len(k_results)
        }

    summary_file = os.path.join(output_dir, 'replay_ratio_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print("\n" + "="*70)
        print("  RESULTS: REPLAY RATIO EFFECTS")
        print("="*70)
        print(f"{'k':<5} {'HER Ratio':<12} {'Success Rate':<20}")
        print("-"*70)

        for k in k_values:
            stats = summary[f'k={k}']
            ratio_str = f"{stats['expected_her_ratio']:.1%}"
            success_str = f"{stats['mean_success_rate']:.2%} ± {stats['std_success_rate']:.2%}"

            print(f"{k:<5} {ratio_str:<12} {success_str:<20}")

        print("="*70)
        print(f"Total time: {total_time/60:.1f} minutes")
        print(f"Results saved to: {results_file}")

    return all_results, summary


def run_all_ablations(
    environment: str = 'reach',
    goal_distance: int = 10,
    num_episodes: int = 500,
    output_dir: str = None,
    verbose: bool = True
):
    """
    Run all ablation studies.

    Args:
        environment: Environment type
        goal_distance: Goal distance
        num_episodes: Episodes per run
        output_dir: Output directory
        verbose: Print progress

    Returns:
        All results
    """
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"results/ablations_{environment}_{timestamp}"

    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "="*70)
    print("  RUNNING ALL ABLATION STUDIES")
    print("="*70)
    print(f"Environment: {environment}")
    print(f"Goal distance: {goal_distance}")
    print(f"Episodes per run: {num_episodes}")
    print(f"Output directory: {output_dir}")
    print("="*70)

    results = {}

    # Study 1: k-values
    print("\n\n1. k-VALUE SENSITIVITY STUDY")
    print("-"*70)
    k_results, k_summary = ablation_k_values(
        environment=environment,
        goal_distance=goal_distance,
        num_episodes=num_episodes,
        output_dir=os.path.join(output_dir, 'k_values'),
        verbose=verbose
    )
    results['k_values'] = {'results': k_results, 'summary': k_summary}

    # Study 2: Strategies
    print("\n\n2. STRATEGY COMPARISON STUDY")
    print("-"*70)
    strategy_results, strategy_summary = ablation_strategies(
        environment=environment,
        goal_distance=goal_distance,
        num_episodes=num_episodes,
        output_dir=os.path.join(output_dir, 'strategies'),
        verbose=verbose
    )
    results['strategies'] = {'results': strategy_results, 'summary': strategy_summary}

    # Study 3: Replay ratio
    print("\n\n3. REPLAY RATIO EFFECTS STUDY")
    print("-"*70)
    ratio_results, ratio_summary = ablation_replay_ratio(
        environment=environment,
        goal_distance=goal_distance,
        num_episodes=num_episodes,
        output_dir=os.path.join(output_dir, 'replay_ratio'),
        verbose=verbose
    )
    results['replay_ratio'] = {'results': ratio_results, 'summary': ratio_summary}

    print("\n" + "="*70)
    print("  ALL ABLATION STUDIES COMPLETE!")
    print("="*70)
    print(f"Results saved to: {output_dir}")
    print("="*70)

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run HER ablation studies')

    parser.add_argument('--study', type=str, default='all',
                       choices=['k_values', 'strategies', 'replay_ratio', 'all'],
                       help='Which ablation study to run')
    parser.add_argument('--environment', type=str, default='reach',
                       choices=['reach', 'push', 'pick'],
                       help='Environment type')
    parser.add_argument('--goal_distance', type=int, default=10,
                       help='Goal distance')
    parser.add_argument('--episodes', type=int, default=500,
                       help='Episodes per run')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory')

    args = parser.parse_args()

    # Run selected study
    if args.study == 'all':
        run_all_ablations(
            environment=args.environment,
            goal_distance=args.goal_distance,
            num_episodes=args.episodes,
            output_dir=args.output_dir,
            verbose=True
        )
    elif args.study == 'k_values':
        ablation_k_values(
            environment=args.environment,
            goal_distance=args.goal_distance,
            num_episodes=args.episodes,
            output_dir=args.output_dir,
            verbose=True
        )
    elif args.study == 'strategies':
        ablation_strategies(
            environment=args.environment,
            goal_distance=args.goal_distance,
            num_episodes=args.episodes,
            output_dir=args.output_dir,
            verbose=True
        )
    elif args.study == 'replay_ratio':
        ablation_replay_ratio(
            environment=args.environment,
            goal_distance=args.goal_distance,
            num_episodes=args.episodes,
            output_dir=args.output_dir,
            verbose=True
        )

    print("\n✅ Ablation study complete!")
