"""
Statistical Analysis Tools

Provides functions for analyzing experimental results:
- T-tests for comparing methods
- Effect sizes (Cohen's d)
- Confidence intervals
- Convergence analysis

Usage:
    from utils.analysis import compare_methods, compute_effect_size
"""

import numpy as np
from scipy import stats
from typing import Dict, List, Tuple
import json


def compare_methods(
    results_file: str,
    method1: str,
    method2: str,
    metric: str = 'final_success_rate'
) -> Dict:
    """
    Compare two methods using t-test.

    Args:
        results_file: Path to all_results.json
        method1: First method name (e.g., 'future')
        method2: Second method name (e.g., 'none')
        metric: Metric to compare

    Returns:
        Dict with t-statistic, p-value, Cohen's d
    """
    # Load results
    with open(results_file, 'r') as f:
        all_results = json.load(f)

    # Extract data for each method
    data1 = [r[metric] for r in all_results if r['strategy'] == method1]
    data2 = [r[metric] for r in all_results if r['strategy'] == method2]

    # Perform t-test
    t_stat, p_value = stats.ttest_ind(data1, data2)

    # Compute effect size (Cohen's d)
    cohens_d = compute_effect_size(data1, data2)

    # Compute confidence intervals
    ci1 = compute_confidence_interval(data1)
    ci2 = compute_confidence_interval(data2)

    return {
        'method1': method1,
        'method2': method2,
        'metric': metric,
        'mean1': np.mean(data1),
        'std1': np.std(data1),
        'mean2': np.mean(data2),
        'std2': np.std(data2),
        't_statistic': t_stat,
        'p_value': p_value,
        'cohens_d': cohens_d,
        'ci1_lower': ci1[0],
        'ci1_upper': ci1[1],
        'ci2_lower': ci2[0],
        'ci2_upper': ci2[1],
        'significant': p_value < 0.05,
        'effect_size_interpretation': interpret_effect_size(cohens_d)
    }


def compute_effect_size(data1: List[float], data2: List[float]) -> float:
    """
    Compute Cohen's d effect size.

    Args:
        data1: First group data
        data2: Second group data

    Returns:
        Cohen's d
    """
    mean1, mean2 = np.mean(data1), np.mean(data2)
    std1, std2 = np.std(data1, ddof=1), np.std(data2, ddof=1)
    n1, n2 = len(data1), len(data2)

    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / (n1 + n2 - 2))

    # Cohen's d
    d = (mean1 - mean2) / pooled_std

    return d


def interpret_effect_size(d: float) -> str:
    """
    Interpret Cohen's d effect size.

    Args:
        d: Cohen's d value

    Returns:
        Interpretation string
    """
    abs_d = abs(d)

    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    elif abs_d < 1.2:
        return "large"
    elif abs_d < 2.0:
        return "very large"
    else:
        return "huge"


def compute_confidence_interval(
    data: List[float],
    confidence: float = 0.95
) -> Tuple[float, float]:
    """
    Compute confidence interval for mean.

    Args:
        data: Data points
        confidence: Confidence level (default 0.95)

    Returns:
        (lower_bound, upper_bound)
    """
    mean = np.mean(data)
    sem = stats.sem(data)  # Standard error of mean
    interval = sem * stats.t.ppf((1 + confidence) / 2, len(data) - 1)

    return (mean - interval, mean + interval)


def analyze_all_comparisons(results_file: str, output_file: str = None) -> Dict:
    """
    Perform all pairwise comparisons between methods.

    Args:
        results_file: Path to all_results.json
        output_file: Optional path to save analysis

    Returns:
        Dict with all comparison results
    """
    # Load results
    with open(results_file, 'r') as f:
        all_results = json.load(f)

    # Get unique strategies
    strategies = list(set([r['strategy'] for r in all_results]))

    print("="*70)
    print("  STATISTICAL ANALYSIS")
    print("="*70)
    print(f"Comparing {len(strategies)} strategies: {strategies}")
    print()

    # Storage for all comparisons
    comparisons = {}

    # Compare each pair
    for i, method1 in enumerate(strategies):
        for method2 in strategies[i+1:]:
            print(f"Comparing: {method1} vs {method2}")

            result = compare_methods(results_file, method1, method2)

            comparison_key = f"{method1}_vs_{method2}"
            comparisons[comparison_key] = result

            # Print results
            print(f"  {method1}: {result['mean1']:.3f} ± {result['std1']:.3f}")
            print(f"  {method2}: {result['mean2']:.3f} ± {result['std2']:.3f}")
            print(f"  Difference: {result['mean1'] - result['mean2']:.3f}")
            print(f"  t-statistic: {result['t_statistic']:.3f}")
            print(f"  p-value: {result['p_value']:.4f} {'**' if result['p_value'] < 0.01 else '*' if result['p_value'] < 0.05 else ''}")
            print(f"  Cohen's d: {result['cohens_d']:.3f} ({result['effect_size_interpretation']})")
            print()

    # Save analysis
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(comparisons, f, indent=2)
        print(f"Analysis saved to: {output_file}")

    print("="*70)

    return comparisons


def analyze_by_distance(results_file: str) -> Dict:
    """
    Analyze how HER advantage changes with goal distance.

    Tests hypothesis: HER advantage grows with goal distance.

    Args:
        results_file: Path to all_results.json

    Returns:
        Analysis results
    """
    # Load results
    with open(results_file, 'r') as f:
        all_results = json.load(f)

    # Get distances
    distances = sorted(list(set([r['goal_distance'] for r in all_results])))

    print("="*70)
    print("  HYPOTHESIS TEST: HER ADVANTAGE VS GOAL DISTANCE")
    print("="*70)

    # Compare HER-future vs vanilla at each distance
    analysis = {}

    for distance in distances:
        print(f"\nDistance = {distance} steps:")
        print("-"*70)

        # Get data
        vanilla_data = [r['final_success_rate'] for r in all_results
                       if r['strategy'] == 'none' and r['goal_distance'] == distance]
        her_data = [r['final_success_rate'] for r in all_results
                   if r['strategy'] == 'future' and r['goal_distance'] == distance]

        if len(vanilla_data) == 0 or len(her_data) == 0:
            print(f"  No data for distance {distance}")
            continue

        # Statistics
        vanilla_mean = np.mean(vanilla_data)
        vanilla_std = np.std(vanilla_data)
        her_mean = np.mean(her_data)
        her_std = np.std(her_data)
        advantage = her_mean - vanilla_mean

        # T-test
        t_stat, p_value = stats.ttest_ind(her_data, vanilla_data)
        cohens_d = compute_effect_size(her_data, vanilla_data)

        analysis[distance] = {
            'vanilla_mean': vanilla_mean,
            'vanilla_std': vanilla_std,
            'her_mean': her_mean,
            'her_std': her_std,
            'advantage': advantage,
            't_statistic': t_stat,
            'p_value': p_value,
            'cohens_d': cohens_d
        }

        print(f"  Vanilla DQN:  {vanilla_mean:.2%} ± {vanilla_std:.2%}")
        print(f"  HER-Future:   {her_mean:.2%} ± {her_std:.2%}")
        print(f"  Advantage:    +{advantage:.2%}")
        print(f"  p-value:      {p_value:.4f} {'**' if p_value < 0.01 else '*' if p_value < 0.05 else ''}")
        print(f"  Cohen's d:    {cohens_d:.3f} ({interpret_effect_size(cohens_d)})")

    # Test if advantage grows with distance
    print("\n" + "="*70)
    print("  SCALING ANALYSIS")
    print("="*70)

    advantages = [analysis[d]['advantage'] for d in distances if d in analysis]
    vanilla_means = [analysis[d]['vanilla_mean'] for d in distances if d in analysis]
    her_means = [analysis[d]['her_mean'] for d in distances if d in analysis]

    if len(advantages) > 1:
        # Compute correlation between distance and advantage
        correlation = np.corrcoef(distances, advantages)[0, 1]
        print(f"\nCorrelation (distance vs advantage): {correlation:.3f}")

        if correlation > 0.5:
            print("✓ Strong positive correlation - hypothesis supported!")
        elif correlation > 0:
            print("~ Weak positive correlation - hypothesis partially supported")
        else:
            print("✗ Negative correlation - hypothesis not supported")

        # Compute advantage growth
        first_advantage = advantages[0]
        last_advantage = advantages[-1]
        growth_factor = last_advantage / first_advantage if first_advantage > 0 else float('inf')

        print(f"\nAdvantage growth:")
        print(f"  Distance {distances[0]}: +{first_advantage:.2%}")
        print(f"  Distance {distances[-1]}: +{last_advantage:.2%}")
        print(f"  Growth factor: {growth_factor:.1f}×")

        # Goldilocks Zone Analysis
        print("\n" + "="*70)
        print("  GOLDILOCKS ZONE ANALYSIS")
        print("="*70)
        print("\nRegime Classification:")

        for i, distance in enumerate(distances):
            if distance not in analysis:
                continue

            vanilla = vanilla_means[i]
            her = her_means[i]
            adv = advantages[i]

            # Classify regime
            if vanilla > 0.90:
                regime = "TOO EASY"
                explanation = "Vanilla succeeds (>90%) - HER unnecessary"
            elif vanilla >= 0.20 and vanilla <= 0.40:
                regime = "GOLDILOCKS ZONE ⭐"
                explanation = "Vanilla struggles (20-40%) - HER critical!"
            elif vanilla < 0.20:
                if adv > 0.50:
                    regime = "GOLDILOCKS ZONE ⭐"
                    explanation = "Very sparse - HER provides huge benefit"
                else:
                    regime = "TOO HARD"
                    explanation = "Both methods struggle - diminishing returns"
            else:  # vanilla between 0.40 and 0.90
                if adv > 0.60:
                    regime = "GOLDILOCKS ZONE ⭐"
                    explanation = "HER shows strong advantage"
                else:
                    regime = "MODERATE"
                    explanation = "HER helps but not peak benefit"

            print(f"\nDistance {distance}: {regime}")
            print(f"  Vanilla: {vanilla:.1%}, HER: {her:.1%}, Advantage: {adv:+.1%}")
            print(f"  → {explanation}")

        # Find peak advantage
        max_adv_idx = np.argmax(advantages)
        peak_distance = distances[max_adv_idx]
        peak_advantage = advantages[max_adv_idx]

        print(f"\nPeak HER Advantage: +{peak_advantage:.1%} at distance {peak_distance}")

        # Check for decline
        if max_adv_idx < len(advantages) - 1:
            decline_exists = False
            for i in range(max_adv_idx + 1, len(advantages)):
                if advantages[i] < peak_advantage * 0.9:  # >10% decline
                    decline_exists = True
                    print(f"⚠️  Advantage declines after distance {peak_distance} (from {peak_advantage:.1%} to {advantages[i]:.1%})")
                    print("   → Suggests non-linear 'Goldilocks zone' pattern, not exponential growth")
                    break

            if not decline_exists:
                # Check if vanilla outperforms HER anywhere
                for i, distance in enumerate(distances):
                    if distance in analysis and advantages[i] < 0:
                        print(f"⚠️  Vanilla OUTPERFORMS HER at distance {distance} (vanilla {vanilla_means[i]:.1%} vs HER {her_means[i]:.1%})")
                        print("   → Task too easy - HER provides no benefit")

    print("="*70)

    return analysis


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print("Usage: python utils/analysis.py <results_file>")
        sys.exit(1)

    results_file = sys.argv[1]

    # Run all analyses
    print("\n1. Pairwise comparisons:")
    comparisons = analyze_all_comparisons(results_file)

    print("\n2. Distance analysis:")
    distance_analysis = analyze_by_distance(results_file)

    print("\n✅ Analysis complete!")
