"""
Train DDPG Agent on Gymnasium Robotics Environments with HER

Tests DDPG + HER on standard benchmarks (FetchReach, FetchPush, etc.)
to complement custom environment experiments.

Usage:
    python experiments/train_ddpg_gymnasium.py --env FetchReach-v4 --strategy future --episodes 100
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import gymnasium as gym
import gymnasium_robotics
import numpy as np
from typing import Dict
import json
from datetime import datetime

from agents.ddpg_agent import DDPGAgent
from replay_buffers.her_buffer import HERReplayBuffer


def train_ddpg_her(
    env_name: str = 'FetchReach-v4',
    strategy: str = 'future',
    num_episodes: int = 100,
    max_steps: int = 50,
    batch_size: int = 128,
    buffer_size: int = 1000000,
    k: int = 4,
    seed: int = 0,
    save_freq: int = 50,
    output_dir: str = None,
    verbose: bool = True
) -> Dict:
    """
    Train DDPG agent with HER on Gymnasium Robotics environment.

    Args:
        env_name: Gymnasium environment name
        strategy: HER strategy ('none', 'future', 'episode', 'final', 'random')
        num_episodes: Number of episodes to train
        max_steps: Max steps per episode
        batch_size: Batch size for updates
        buffer_size: Replay buffer size
        k: Number of HER relabelings
        seed: Random seed
        save_freq: Save checkpoint every N episodes
        output_dir: Output directory
        verbose: Print progress

    Returns:
        Dictionary with training results
    """
    # Set seeds
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)

    # Create environment
    env = gym.make(env_name, render_mode=None, max_episode_steps=max_steps)
    obs, info = env.reset(seed=seed)

    # Get dimensions
    obs_dim = obs['observation'].shape[0]
    goal_dim = obs['desired_goal'].shape[0]
    action_dim = env.action_space.shape[0]
    action_bounds = (float(env.action_space.low[0]), float(env.action_space.high[0]))

    if verbose:
        print("="*70)
        print("  DDPG + HER on Gymnasium Robotics")
        print("="*70)
        print(f"Environment: {env_name}")
        print(f"Strategy: {strategy}")
        print(f"Observation dim: {obs_dim}")
        print(f"Goal dim: {goal_dim}")
        print(f"Action dim: {action_dim}")
        print(f"Action bounds: {action_bounds}")
        print(f"Episodes: {num_episodes}")
        print(f"Seed: {seed}")
        print("="*70)

    # Create agent
    agent = DDPGAgent(
        obs_dim=obs_dim,
        goal_dim=goal_dim,
        action_dim=action_dim,
        action_bounds=action_bounds,
        lr_actor=1e-3,
        lr_critic=1e-3,
        gamma=0.98,
        tau=0.005
    )

    # Create HER buffer (using standard HER buffer interface)
    her_buffer = HERReplayBuffer(
        capacity=buffer_size,
        strategy=strategy,
        k=k,
        reward_func=lambda achieved, desired: 0.0 if np.linalg.norm(achieved - desired) < 0.05 else -1.0
    )

    # Training loop
    episode_rewards = []
    episode_successes = []
    critic_losses = []
    actor_losses = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        agent.reset_noise()

        episode_obs = []
        episode_next_obs = []
        episode_actions = []
        episode_rewards_list = []
        episode_achieved_goals = []

        episode_reward = 0
        episode_success = False

        for step in range(max_steps):
            # Select action
            observation = obs['observation']
            desired_goal = obs['desired_goal']
            achieved_goal = obs['achieved_goal']

            # Add noise for exploration (decay over time)
            noise_scale = max(0.1, 1.0 - episode / num_episodes)
            action = agent.select_action(observation, desired_goal, add_noise=True, noise_scale=noise_scale)

            # Store for HER
            episode_obs.append(observation)
            episode_actions.append(action)
            episode_achieved_goals.append(achieved_goal)

            # Take action
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_next_obs.append(next_obs['observation'])
            episode_rewards_list.append(reward)
            episode_reward += reward

            # Check success
            if info.get('is_success', 0.0) > 0.5:
                episode_success = True

            obs = next_obs

            if done:
                break

        # Format episode for HER buffer (expects List[Dict])
        episode_transitions = []
        for t in range(len(episode_obs)):
            transition = {
                'state': episode_obs[t],
                'action': episode_actions[t],
                'reward': episode_rewards_list[t],
                'next_state': episode_next_obs[t],
                'achieved_goal': episode_achieved_goals[t],
                'desired_goal': desired_goal,
                'done': 1.0 if t == len(episode_obs) - 1 else 0.0
            }
            episode_transitions.append(transition)

        # Store episode in HER buffer
        her_buffer.store_episode(episode_transitions, env)

        # Update agent
        if len(her_buffer) >= batch_size:
            for _ in range(40):  # 40 updates per episode (standard for DDPG+HER)
                batch = her_buffer.sample(batch_size)

                # Prepare batch for DDPG (rename keys to match DDPG agent)
                ddpg_batch = {
                    'obs': batch['state'],
                    'action': batch['action'],
                    'reward': batch['reward'].reshape(-1, 1),
                    'next_obs': batch['next_state'],
                    'goal': batch['goal'],
                    'done': batch['done'].reshape(-1, 1)
                }

                losses = agent.update(ddpg_batch)
                critic_losses.append(losses['critic_loss'])
                actor_losses.append(losses['actor_loss'])

        # Record stats
        episode_rewards.append(episode_reward)
        episode_successes.append(1.0 if episode_success else 0.0)

        # Print progress
        if verbose and (episode + 1) % 10 == 0:
            recent_success_rate = np.mean(episode_successes[-10:])
            recent_reward = np.mean(episode_rewards[-10:])
            print(f"Episode {episode + 1}/{num_episodes} | "
                  f"Success Rate (last 10): {recent_success_rate:.2%} | "
                  f"Reward: {recent_reward:.1f}")

    # Final statistics
    final_success_rate = np.mean(episode_successes[-50:]) if len(episode_successes) >= 50 else np.mean(episode_successes)

    results = {
        'environment': env_name,
        'strategy': strategy,
        'seed': seed,
        'num_episodes': num_episodes,
        'episode_rewards': episode_rewards,
        'episode_successes': episode_successes,
        'final_success_rate': final_success_rate,
        'critic_losses': critic_losses[-100:] if len(critic_losses) > 100 else critic_losses,
        'actor_losses': actor_losses[-100:] if len(actor_losses) > 100 else actor_losses,
    }

    # Save results
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{output_dir}/{env_name}_{strategy}_seed{seed}_{timestamp}.json"
        with open(filename, 'w') as f:
            # Convert numpy arrays and numpy types to native Python for JSON
            def convert_to_json_serializable(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, (np.integer, np.floating)):
                    return obj.item()
                elif isinstance(obj, list):
                    return [convert_to_json_serializable(item) for item in obj]
                else:
                    return obj

            results_json = {k: convert_to_json_serializable(v) for k, v in results.items()}
            json.dump(results_json, f, indent=2)

        if verbose:
            print(f"\n✅ Results saved to: {filename}")

    if verbose:
        print("="*70)
        print(f"Training complete!")
        print(f"Final success rate (last 50 episodes): {final_success_rate:.2%}")
        print("="*70)

    env.close()
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train DDPG+HER on Gymnasium Robotics')
    parser.add_argument('--env', type=str, default='FetchReach-v4',
                       help='Environment name (e.g., FetchReach-v4, FetchPush-v4)')
    parser.add_argument('--strategy', type=str, default='future',
                       choices=['none', 'future', 'episode', 'final', 'random'],
                       help='HER strategy')
    parser.add_argument('--episodes', type=int, default=100,
                       help='Number of episodes')
    parser.add_argument('--seed', type=int, default=0,
                       help='Random seed')
    parser.add_argument('--output', type=str, default='results/gymnasium',
                       help='Output directory')

    args = parser.parse_args()

    results = train_ddpg_her(
        env_name=args.env,
        strategy=args.strategy,
        num_episodes=args.episodes,
        seed=args.seed,
        output_dir=args.output,
        verbose=True
    )

    print(f"\n✅ Final success rate: {results['final_success_rate']:.2%}")
