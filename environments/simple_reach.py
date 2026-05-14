"""
SimpleReach Environment

Goal-based 2D gridworld where agent must navigate to a goal position.
Supports variable goal distances to test HER's scaling properties.

State: (x, y) position normalized to [0, 1]
Goal: (x, y) target position normalized to [0, 1]
Actions: 0=up, 1=down, 2=left, 3=right
Reward: 0 if goal reached, -1 otherwise (sparse!)

Usage:
    env = SimpleReachEnv(size=15, goal_distance=10)
    obs = env.reset()  # Returns {'observation': state, 'achieved_goal': state, 'desired_goal': goal}
"""

import numpy as np
from typing import Dict, Tuple


class SimpleReachEnv:
    """
    2D gridworld navigation with goal-based sparse rewards.

    Agent starts at (0, 0) and must reach a goal at specified distance.
    Perfect for testing HER's advantage as goal distance increases.
    """

    def __init__(
        self,
        size: int = 15,
        goal_distance: int = 10,
        max_steps: int = 100,
        sparse_reward: bool = True
    ):
        """
        Args:
            size: Grid size (size × size)
            goal_distance: Manhattan distance from start to goal
            max_steps: Maximum episode length
            sparse_reward: If True, only reward at goal. If False, shaped reward.
        """
        self.size = size
        self.goal_distance = goal_distance
        self.max_steps = max_steps
        self.sparse_reward = sparse_reward

        # Action effects: up, down, left, right
        self.action_effects = {
            0: (-1, 0),  # up
            1: (1, 0),   # down
            2: (0, -1),  # left
            3: (0, 1)    # right
        }

        self.action_space_dim = 4
        self.observation_space_dim = 2  # (x, y)
        self.goal_space_dim = 2  # (x, y)

        # State
        self.state = None
        self.goal = None
        self.step_count = 0

    def reset(self) -> Dict[str, np.ndarray]:
        """Reset environment and return initial observation."""
        # Always start at (0, 0)
        self.state = np.array([0, 0])

        # Sample goal at specified Manhattan distance
        self.goal = self._sample_goal_at_distance(self.goal_distance)

        self.step_count = 0

        return self._get_obs()

    def _sample_goal_at_distance(self, distance: int) -> np.ndarray:
        """
        Sample a goal at approximately the specified Manhattan distance.

        Strategy: Pick random split of distance between x and y dimensions,
        then randomly assign signs.
        """
        if distance == 0:
            return np.array([0, 0])

        # Split distance between x and y
        # e.g., distance=10 could be (7,3), (5,5), (8,2), etc.
        x_dist = np.random.randint(0, distance + 1)
        y_dist = distance - x_dist

        # Randomly assign signs (but ensure we don't go out of bounds)
        # From (0,0), we can only go positive
        x = min(x_dist, self.size - 1)
        y = min(y_dist, self.size - 1)

        # Add small random perturbation to avoid always same goals
        if x < self.size - 1 and np.random.random() < 0.3:
            x = min(x + np.random.randint(-1, 2), self.size - 1)
        if y < self.size - 1 and np.random.random() < 0.3:
            y = min(y + np.random.randint(-1, 2), self.size - 1)

        x = max(0, x)
        y = max(0, y)

        return np.array([x, y])

    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, dict]:
        """
        Execute action and return (observation, reward, done, info).

        Returns observation dict with:
            - 'observation': current state
            - 'achieved_goal': current state (what we achieved)
            - 'desired_goal': target goal
        """
        # Get action effect
        dx, dy = self.action_effects[action]

        # Compute new position (clip to grid boundaries)
        new_x = np.clip(self.state[0] + dx, 0, self.size - 1)
        new_y = np.clip(self.state[1] + dy, 0, self.size - 1)

        self.state = np.array([new_x, new_y])
        self.step_count += 1

        # Compute reward
        reward = self.compute_reward(self.state, self.goal)

        # Check if goal reached
        done = self._is_success(self.state, self.goal)

        # Check step limit
        if self.step_count >= self.max_steps:
            done = True

        info = {
            'is_success': self._is_success(self.state, self.goal),
            'distance_to_goal': self._manhattan_distance(self.state, self.goal),
            'steps': self.step_count
        }

        return self._get_obs(), reward, done, info

    def compute_reward(
        self,
        achieved_goal: np.ndarray,
        desired_goal: np.ndarray
    ) -> float:
        """
        Compute reward for reaching achieved_goal when desired_goal was target.

        This is used both for normal rewards and for HER goal relabeling.

        Args:
            achieved_goal: State that was actually reached
            desired_goal: Goal that was desired

        Returns:
            Reward value
        """
        if self.sparse_reward:
            # Sparse binary reward: 0 if success, -1 otherwise
            return 0.0 if self._is_success(achieved_goal, desired_goal) else -1.0
        else:
            # Shaped reward based on distance (for comparison)
            distance = self._manhattan_distance(achieved_goal, desired_goal)
            return -distance

    def _is_success(self, achieved_goal: np.ndarray, desired_goal: np.ndarray) -> bool:
        """Check if achieved_goal matches desired_goal."""
        return np.allclose(achieved_goal, desired_goal, atol=0.5)

    def _manhattan_distance(self, pos1: np.ndarray, pos2: np.ndarray) -> float:
        """Compute Manhattan distance between two positions."""
        return np.abs(pos1[0] - pos2[0]) + np.abs(pos1[1] - pos2[1])

    def _get_obs(self) -> Dict[str, np.ndarray]:
        """
        Return observation in goal-conditioned format.

        Returns dict with:
            - 'observation': current state (normalized)
            - 'achieved_goal': current state (what we've achieved so far)
            - 'desired_goal': target goal
        """
        # Normalize positions to [0, 1]
        norm_state = self.state.astype(np.float32) / (self.size - 1)
        norm_goal = self.goal.astype(np.float32) / (self.size - 1)

        return {
            'observation': norm_state,
            'achieved_goal': norm_state.copy(),  # What we've achieved (current position)
            'desired_goal': norm_goal  # What we want to achieve
        }

    def render(self) -> str:
        """Render environment as ASCII grid."""
        grid = [['.' for _ in range(self.size)] for _ in range(self.size)]

        # Mark goal
        grid[self.goal[0]][self.goal[1]] = 'G'

        # Mark agent
        grid[self.state[0]][self.state[1]] = 'A'

        # If agent on goal, show both
        if np.allclose(self.state, self.goal):
            grid[self.state[0]][self.state[1]] = '*'

        # Convert to string
        result = '\n'.join([''.join(row) for row in grid])
        return result


# Test the environment
if __name__ == '__main__':
    print("Testing SimpleReach Environment\n")
    print("="*60)

    # Test different goal distances
    for distance in [5, 10, 15, 20]:
        print(f"\nGoal Distance: {distance} steps")
        print("-"*60)

        env = SimpleReachEnv(size=15, goal_distance=distance)
        obs = env.reset()

        print(f"Initial state: {obs['observation']}")
        print(f"Goal: {obs['desired_goal']}")
        print(f"Actual distance: {env._manhattan_distance(env.state, env.goal):.1f}")

        print("\nInitial grid:")
        print(env.render())

        # Try random actions
        total_reward = 0
        for step in range(50):
            action = np.random.randint(4)
            obs, reward, done, info = env.step(action)
            total_reward += reward

            if done:
                print(f"\nEpisode finished after {step+1} steps")
                print(f"Success: {info['is_success']}")
                print(f"Total reward: {total_reward}")
                if info['is_success']:
                    print("\nFinal grid:")
                    print(env.render())
                break

        if not done:
            print(f"\nDid not reach goal in 50 steps")
            print(f"Final distance: {info['distance_to_goal']}")

    print("\n" + "="*60)
    print("Environment test complete!")
    print("\nKey observations:")
    print("- Longer goal distances are much harder")
    print("- Random exploration rarely succeeds")
    print("- This is perfect for testing HER!")
