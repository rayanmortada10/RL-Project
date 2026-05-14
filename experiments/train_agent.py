"""
Train HER Agent

Main training script for comparing different HER strategies.

Usage:
    python experiments/train_agent.py --strategy future --goal_distance 10 --episodes 500
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import argparse
from typing import List, Dict
import time

from environments.simple_reach import SimpleReachEnv
from environments.push_object import PushObjectEnv
from environments.pick_and_place import PickAndPlaceEnv
from agents.dqn_agent import GoalConditionedDQN
from replay_buffers.her_buffer import HERReplayBuffer, VanillaReplayBuffer


def collect_episode(env, agent, epsilon: float = 0.1) -> List[Dict]:
    """
    Collect one episode of experience.

    Returns:
        List of transition dicts
    """
    episode = []
    obs = env.reset()
    done = False

    while not done:
        # Select action
        action = agent.select_action(
            obs['observation'],
            obs['desired_goal'],
            epsilon=epsilon
        )

        # Take step
        next_obs, reward, done, info = env.step(action)

        # Store transition
        transition = {
            'state': obs['observation'],
            'action': action,
            'reward': reward,
            'next_state': next_obs['observation'],
            'done': float(done),
            'achieved_goal': next_obs['achieved_goal'],
            'desired_goal': obs['desired_goal']
        }
        episode.append(transition)

        obs = next_obs

    return episode, info['is_success']


def train(
    strategy: str = 'future',
    environment: str = 'reach',
    goal_distance: int = 10,
    num_episodes: int = 500,
    batch_size: int = 64,
    buffer_capacity: int = 10000,
    k: int = 4,
    seed: int = 0,
    verbose: bool = True
):
    """
    Train agent with specified HER strategy.

    Args:
        strategy: HER strategy ('future', 'episode', 'final', 'random', 'none')
        environment: Environment type ('reach', 'push', 'pick')
        goal_distance: Manhattan distance to goal
        num_episodes: Number of training episodes
        batch_size: Batch size for training
        buffer_capacity: Replay buffer capacity
        k: Number of HER goals per transition
        seed: Random seed
        verbose: Whether to print progress

    Returns:
        Training statistics
    """
    # Set random seeds
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)

    # Create environment based on type
    if environment == 'reach':
        env = SimpleReachEnv(
            size=15,
            goal_distance=goal_distance,
            max_steps=50
        )
        state_dim = 2  # agent position
        goal_dim = 2   # goal position
        action_dim = 4  # up, down, left, right
    elif environment == 'push':
        env = PushObjectEnv(
            size=15,
            goal_distance=goal_distance,
            max_steps=100  # Longer for pushing task
        )
        state_dim = 4  # agent position + object position
        goal_dim = 2   # goal position (for object)
        action_dim = 4  # up, down, left, right
    elif environment == 'pick':
        env = PickAndPlaceEnv(
            size=15,
            goal_distance=goal_distance,
            max_steps=150  # Longest for pick-and-place
        )
        state_dim = 5  # agent position + object position + holding flag
        goal_dim = 2   # goal position (for object)
        action_dim = 5  # up, down, left, right, pick/place
    else:
        raise ValueError(f"Unknown environment: {environment}. Use 'reach', 'push', or 'pick'")

    # Create agent
    agent = GoalConditionedDQN(
        state_dim=state_dim,
        goal_dim=goal_dim,
        action_dim=action_dim,
        lr=1e-3,
        gamma=0.98,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,  
        target_update_freq=100,
        device='cpu'
    )

    # Create replay buffer
    if strategy == 'none':
        buffer = VanillaReplayBuffer(capacity=buffer_capacity)
    else:
        buffer = HERReplayBuffer(
            capacity=buffer_capacity,
            strategy=strategy,
            k=k
        )

    # Training loop
    episode_rewards = []
    episode_successes = []
    episode_lengths = []
    training_losses = []
    first_success_episode = None

    start_time = time.time()

    for episode_idx in range(num_episodes):
        # Collect episode
        episode, success = collect_episode(env, agent, epsilon=agent.epsilon)

        # Store in replay buffer
        buffer.store_episode(episode, env)

        # Train if enough samples
        if len(buffer) >= batch_size:
            # Multiple training updates per episode
            num_updates = len(episode)  # Train as many times as episode length
            for _ in range(num_updates):
                batch = buffer.sample(batch_size)
                loss = agent.train_step(batch)
                training_losses.append(loss)

        # Per-episode multiplicative epsilon decay (epsilon *= 0.995)
        agent.decay_epsilon()

        # Record statistics
        episode_reward = sum([t['reward'] for t in episode])
        episode_rewards.append(episode_reward)
        episode_successes.append(float(success))
        episode_lengths.append(len(episode))

        # Track first success
        if success and first_success_episode is None:
            first_success_episode = episode_idx

        # Print progress
        if verbose and (episode_idx + 1) % 50 == 0:
            recent_success_rate = np.mean(episode_successes[-50:])
            recent_reward = np.mean(episode_rewards[-50:])
            print(f"Episode {episode_idx+1}/{num_episodes} | "
                  f"Success Rate: {recent_success_rate:.2%} | "
                  f"Avg Reward: {recent_reward:.2f} | "
                  f"ε: {agent.epsilon:.3f} | "
                  f"Buffer: {len(buffer)}")

    elapsed_time = time.time() - start_time

    # Final statistics
    final_success_rate = np.mean(episode_successes[-100:])

    if verbose:
        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"{'='*60}")
        print(f"Environment: {environment}")
        print(f"Strategy: {strategy}")
        print(f"Goal Distance: {goal_distance}")
        print(f"Final Success Rate (last 100 eps): {final_success_rate:.2%}")
        if first_success_episode is not None:
            print(f"First Success at Episode: {first_success_episode}")
        else:
            print(f"First Success: Never")
        print(f"Total Time: {elapsed_time:.1f}s")
        print(f"Buffer Stats:")
        for key, value in buffer.get_statistics().items():
            print(f"  {key}: {value}")

    return {
        'environment': environment,
        'strategy': strategy,
        'goal_distance': goal_distance,
        'seed': seed,
        'episode_rewards': episode_rewards,
        'episode_successes': episode_successes,
        'episode_lengths': episode_lengths,
        'training_losses': training_losses,
        'final_success_rate': final_success_rate,
        'first_success_episode': first_success_episode,
        'training_time': elapsed_time,
        'buffer_stats': buffer.get_statistics()
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train HER agent')
    parser.add_argument('--strategy', type=str, default='future',
                        choices=['future', 'episode', 'final', 'random', 'none'],
                        help='HER strategy')
    parser.add_argument('--environment', type=str, default='reach',
                        choices=['reach', 'push', 'pick'],
                        help='Environment type (reach=SimpleReach, push=PushObject, pick=PickAndPlace)')
    parser.add_argument('--goal_distance', type=int, default=10,
                        help='Goal distance in steps')
    parser.add_argument('--episodes', type=int, default=500,
                        help='Number of training episodes')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--k', type=int, default=4,
                        help='Number of HER goals per transition')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed')

    args = parser.parse_args()

    # Train
    results = train(
        strategy=args.strategy,
        environment=args.environment,
        goal_distance=args.goal_distance,
        num_episodes=args.episodes,
        batch_size=args.batch_size,
        k=args.k,
        seed=args.seed,
        verbose=True
    )

    print(f"\nResults summary:")
    print(f"Final success rate: {results['final_success_rate']:.2%}")
    if results['first_success_episode'] is not None:
        print(f"Episodes to first success: {results['first_success_episode']}")
