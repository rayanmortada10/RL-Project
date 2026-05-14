"""
PushObject Environment

Goal-conditioned environment where agent must push an object to a goal location.

Key features:
- State: agent position (2D) + object position (2D) = 4D state space
- Goal: object should be at goal position
- Action: 4 directions (up, down, left, right)
- Mechanics: pushing - when agent moves into object, object is pushed
- Reward: sparse binary (0 when object at goal, -1 otherwise)

More complex than SimpleReach:
- Larger state space (4D vs 2D)
- Indirect control (must push object, not move to goal directly)
- Requires planning (agent must position itself to push correctly)

Usage:
    env = PushObjectEnv(size=15, goal_distance=10)
    obs = env.reset()
    obs, reward, done, info = env.step(action)
"""

import numpy as np
from typing import Dict, Tuple


class PushObjectEnv:
    """
    Environment where agent pushes an object to a goal location.

    Observation space:
        - observation: [agent_x, agent_y, object_x, object_y] (normalized to [0,1])
        - achieved_goal: [object_x, object_y] (current object position)
        - desired_goal: [goal_x, goal_y] (target object position)

    Action space:
        0: up
        1: down
        2: left
        3: right
    """

    def __init__(
        self,
        size: int = 15,
        goal_distance: int = 10,
        max_steps: int = 100,
        sparse_reward: bool = True
    ):
        """
        Initialize PushObject environment.

        Args:
            size: Grid size (size × size)
            goal_distance: Manhattan distance from object to goal at reset
            max_steps: Maximum steps per episode
            sparse_reward: If True, binary reward (0 or -1), else negative distance
        """
        self.size = size
        self.goal_distance = goal_distance
        self.max_steps = max_steps
        self.sparse_reward = sparse_reward

        # State
        self.agent_pos = None  # Agent position [x, y]
        self.object_pos = None  # Object position [x, y]
        self.goal = None  # Goal position [x, y]
        self.steps = 0

        # Action mapping
        self.action_to_direction = {
            0: np.array([0, 1]),   # up
            1: np.array([0, -1]),  # down
            2: np.array([-1, 0]),  # left
            3: np.array([1, 0])    # right
        }

    def reset(self) -> Dict[str, np.ndarray]:
        """
        Reset environment.

        Returns:
            observation dict with keys:
                - observation: [agent_x, agent_y, object_x, object_y]
                - achieved_goal: [object_x, object_y]
                - desired_goal: [goal_x, goal_y]
        """
        # Place object at random position
        self.object_pos = np.random.randint(2, self.size - 2, size=2)

        # Place goal at specified distance from object
        self.goal = self._sample_goal_at_distance(
            self.object_pos,
            self.goal_distance
        )

        # Place agent near object (within distance 3)
        # This ensures agent can reach object quickly
        self.agent_pos = self._sample_agent_position(self.object_pos)

        self.steps = 0

        return self._get_obs()

    def step(self, action: int) -> Tuple[Dict, float, bool, dict]:
        """
        Take a step in the environment.

        Args:
            action: 0 (up), 1 (down), 2 (left), 3 (right)

        Returns:
            observation: dict with observation, achieved_goal, desired_goal
            reward: float
            done: bool
            info: dict with success flag
        """
        # Get movement direction
        direction = self.action_to_direction[action]

        # Compute new agent position
        new_agent_pos = self.agent_pos + direction

        # Clip to grid boundaries
        new_agent_pos = np.clip(new_agent_pos, 0, self.size - 1)

        # Check if agent is moving into object
        if np.array_equal(new_agent_pos, self.object_pos):
            # Agent pushes object
            new_object_pos = self.object_pos + direction

            # Clip object to boundaries
            new_object_pos = np.clip(new_object_pos, 0, self.size - 1)

            # Only move agent if object can be pushed
            # (if object hits wall, agent doesn't move either)
            if not np.array_equal(new_object_pos, self.object_pos):
                self.object_pos = new_object_pos
                self.agent_pos = new_agent_pos
        else:
            # Normal agent movement (no pushing)
            self.agent_pos = new_agent_pos

        self.steps += 1

        # Get observation
        obs = self._get_obs()

        # Compute reward
        reward = self.compute_reward(
            obs['achieved_goal'],
            obs['desired_goal'],
            None
        )

        # Check if done
        success = self._is_success(obs['achieved_goal'], obs['desired_goal'])
        done = success or (self.steps >= self.max_steps)

        info = {'is_success': success}

        return obs, reward, done, info

    def compute_reward(
        self,
        achieved_goal: np.ndarray,
        desired_goal: np.ndarray,
        info: dict = None
    ) -> float:
        """
        Compute reward for achieving goal.

        This method is used by HER for goal relabeling.

        Args:
            achieved_goal: Current object position [x, y]
            desired_goal: Target object position [x, y]
            info: Optional info dict (not used)

        Returns:
            reward: 0.0 if object at goal, -1.0 otherwise
        """
        distance = self._manhattan_distance(achieved_goal, desired_goal)

        if self.sparse_reward:
            # Binary sparse reward
            return 0.0 if distance == 0 else -1.0
        else:
            # Dense reward (negative distance)
            return -float(distance)

    def _get_obs(self) -> Dict[str, np.ndarray]:
        """Get current observation."""
        # Normalize positions to [0, 1]
        agent_norm = self.agent_pos / (self.size - 1)
        object_norm = self.object_pos / (self.size - 1)
        goal_norm = self.goal / (self.size - 1)

        return {
            'observation': np.concatenate([agent_norm, object_norm]).astype(np.float32),
            'achieved_goal': object_norm.astype(np.float32),
            'desired_goal': goal_norm.astype(np.float32)
        }

    def _is_success(
        self,
        achieved_goal: np.ndarray,
        desired_goal: np.ndarray
    ) -> bool:
        """Check if object is at goal."""
        distance = self._manhattan_distance(achieved_goal, desired_goal)
        return distance == 0

    def _manhattan_distance(self, pos1: np.ndarray, pos2: np.ndarray) -> int:
        """Compute Manhattan distance between two positions."""
        # Denormalize if needed
        if np.max(pos1) <= 1.0:
            pos1 = pos1 * (self.size - 1)
        if np.max(pos2) <= 1.0:
            pos2 = pos2 * (self.size - 1)

        return int(np.sum(np.abs(pos1 - pos2)))

    def _sample_goal_at_distance(
        self,
        origin: np.ndarray,
        distance: int
    ) -> np.ndarray:
        """
        Sample a goal position at specified Manhattan distance from origin.

        Args:
            origin: Starting position [x, y]
            distance: Target Manhattan distance

        Returns:
            goal position [x, y]
        """
        max_attempts = 100

        for _ in range(max_attempts):
            # Sample random direction
            dx = np.random.randint(-distance, distance + 1)
            dy_abs = distance - abs(dx)
            dy = dy_abs if np.random.rand() < 0.5 else -dy_abs

            goal = origin + np.array([dx, dy])

            # Check if valid
            if (goal[0] >= 0 and goal[0] < self.size and
                goal[1] >= 0 and goal[1] < self.size):
                return goal

        # Fallback: just return clamped position
        goal = origin + np.array([distance, 0])
        return np.clip(goal, 0, self.size - 1)

    def _sample_agent_position(self, object_pos: np.ndarray) -> np.ndarray:
        """
        Sample agent position near object.

        Places agent within Manhattan distance 3 of object so it can
        quickly reach the object and start pushing.

        Args:
            object_pos: Object position [x, y]

        Returns:
            agent position [x, y]
        """
        max_attempts = 50

        for _ in range(max_attempts):
            # Sample nearby position
            offset = np.random.randint(-3, 4, size=2)
            agent_pos = object_pos + offset

            # Check if valid and not on object
            if (agent_pos[0] >= 0 and agent_pos[0] < self.size and
                agent_pos[1] >= 0 and agent_pos[1] < self.size and
                not np.array_equal(agent_pos, object_pos)):
                return agent_pos

        # Fallback: place to the left of object
        agent_pos = object_pos + np.array([-1, 0])
        return np.clip(agent_pos, 0, self.size - 1)

    def render(self, mode='human'):
        """
        Render the environment (simple text-based).

        A = agent
        O = object
        G = goal
        . = empty
        """
        grid = np.full((self.size, self.size), '.', dtype=str)

        # Place goal
        grid[self.goal[1], self.goal[0]] = 'G'

        # Place object (overwrites goal if they overlap)
        grid[self.object_pos[1], self.object_pos[0]] = 'O'

        # Place agent (overwrites others if they overlap)
        grid[self.agent_pos[1], self.agent_pos[0]] = 'A'

        # Print grid (flip y-axis for intuitive display)
        print("\n" + "=" * (self.size * 2 + 1))
        for row in reversed(grid):
            print(" ".join(row))
        print("=" * (self.size * 2 + 1))
        print(f"Agent: {self.agent_pos}, Object: {self.object_pos}, Goal: {self.goal}")
        print(f"Steps: {self.steps}/{self.max_steps}")


if __name__ == '__main__':
    # Quick test
    print("Testing PushObject Environment...")

    env = PushObjectEnv(size=10, goal_distance=5)
    obs = env.reset()

    print("\nInitial state:")
    env.render()

    print("\nObservation:")
    print(f"  observation: {obs['observation']}")
    print(f"  achieved_goal: {obs['achieved_goal']}")
    print(f"  desired_goal: {obs['desired_goal']}")

    print("\nTaking 10 random steps...")
    for i in range(10):
        action = np.random.randint(4)
        obs, reward, done, info = env.step(action)

        if i % 3 == 0:
            env.render()
            print(f"Action: {action}, Reward: {reward}, Done: {done}, Success: {info['is_success']}")

        if done:
            print("\nEpisode finished!")
            break

    print("\n✓ PushObject environment working!")
