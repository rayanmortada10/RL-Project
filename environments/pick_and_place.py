"""
PickAndPlace Environment

Goal-conditioned environment where agent must pick up an object and place it at a goal.

Key features:
- State: agent position (2D) + object position (2D) + holding flag (1D) = 5D state
- Goal: object should be at goal position
- Actions: 5 actions (up, down, left, right, pick/place)
- Mechanics:
  * Agent can pick up object when at same position
  * Object moves with agent when held
  * Agent can place object when at goal position
- Reward: sparse binary (0 when object at goal, -1 otherwise)

Most complex environment:
- Largest state space (5D)
- Compositional task (pick THEN place)
- Requires multi-step planning
- Tests HER on hierarchical goals

Usage:
    env = PickAndPlaceEnv(size=15, goal_distance=10)
    obs = env.reset()
    obs, reward, done, info = env.step(action)
"""

import numpy as np
from typing import Dict, Tuple


class PickAndPlaceEnv:
    """
    Environment where agent picks up and places an object at a goal.

    Observation space:
        - observation: [agent_x, agent_y, object_x, object_y, holding]
        - achieved_goal: [object_x, object_y]
        - desired_goal: [goal_x, goal_y]

    Action space:
        0: up
        1: down
        2: left
        3: right
        4: pick/place (pick if at object and not holding, place if holding)
    """

    def __init__(
        self,
        size: int = 15,
        goal_distance: int = 10,
        max_steps: int = 150,
        sparse_reward: bool = True
    ):
        """
        Initialize PickAndPlace environment.

        Args:
            size: Grid size (size × size)
            goal_distance: Manhattan distance from object to goal at reset
            max_steps: Maximum steps per episode (longer than other envs)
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
        self.holding = False  # Whether agent is holding object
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
                - observation: [agent_x, agent_y, object_x, object_y, holding]
                - achieved_goal: [object_x, object_y]
                - desired_goal: [goal_x, goal_y]
        """
        # Place object at random position
        self.object_pos = np.random.randint(2, self.size - 2, size=2).astype(float)

        # Place goal at specified distance from object
        self.goal = self._sample_goal_at_distance(
            self.object_pos,
            self.goal_distance
        ).astype(float)

        # Place agent at object location (ready to pick up)
        # This reduces randomness and focuses on the pick-and-place task
        self.agent_pos = self.object_pos.copy()

        self.holding = False
        self.steps = 0

        return self._get_obs()

    def step(self, action: int) -> Tuple[Dict, float, bool, dict]:
        """
        Take a step in the environment.

        Args:
            action: 0-3 (movement), 4 (pick/place)

        Returns:
            observation: dict with observation, achieved_goal, desired_goal
            reward: float
            done: bool
            info: dict with success flag
        """
        if action < 4:
            # Movement action
            direction = self.action_to_direction[action]
            new_agent_pos = self.agent_pos + direction

            # Clip to grid boundaries
            new_agent_pos = np.clip(new_agent_pos, 0, self.size - 1)

            self.agent_pos = new_agent_pos

            # If holding object, move it with agent
            if self.holding:
                self.object_pos = self.agent_pos.copy()

        elif action == 4:
            # Pick/place action
            if self.holding:
                # Try to place object
                # Can place anywhere (realistic: place at current position)
                self.holding = False
                self.object_pos = self.agent_pos.copy()
            else:
                # Try to pick up object
                if np.array_equal(self.agent_pos, self.object_pos):
                    self.holding = True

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

        info = {
            'is_success': success,
            'is_holding': self.holding
        }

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

        # Holding flag (0 or 1)
        holding_flag = np.array([1.0 if self.holding else 0.0])

        return {
            'observation': np.concatenate([
                agent_norm,
                object_norm,
                holding_flag
            ]).astype(np.float32),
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

    def render(self, mode='human'):
        """
        Render the environment (simple text-based).

        A = agent (not holding)
        @ = agent holding object
        O = object (when not held)
        G = goal
        . = empty
        """
        grid = np.full((self.size, self.size), '.', dtype=str)

        # Place goal
        gx, gy = int(self.goal[0]), int(self.goal[1])
        grid[gy, gx] = 'G'

        # Place object if not being held
        if not self.holding:
            ox, oy = int(self.object_pos[0]), int(self.object_pos[1])
            grid[oy, ox] = 'O'

        # Place agent
        ax, ay = int(self.agent_pos[0]), int(self.agent_pos[1])
        if self.holding:
            grid[ay, ax] = '@'  # Agent holding object
        else:
            grid[ay, ax] = 'A'  # Agent without object

        # Print grid (flip y-axis for intuitive display)
        print("\n" + "=" * (self.size * 2 + 1))
        for row in reversed(grid):
            print(" ".join(row))
        print("=" * (self.size * 2 + 1))
        print(f"Agent: {self.agent_pos}, Object: {self.object_pos}, Goal: {self.goal}")
        print(f"Holding: {self.holding}, Steps: {self.steps}/{self.max_steps}")


if __name__ == '__main__':
    # Quick test
    print("Testing PickAndPlace Environment...")

    env = PickAndPlaceEnv(size=10, goal_distance=5)
    obs = env.reset()

    print("\nInitial state:")
    env.render()

    print("\nObservation:")
    print(f"  observation: {obs['observation']}")
    print(f"  achieved_goal: {obs['achieved_goal']}")
    print(f"  desired_goal: {obs['desired_goal']}")

    print("\nTaking steps: pick up, move, place...")

    # Pick up object
    print("\n1. Pick up object (action 4):")
    obs, reward, done, info = env.step(4)
    env.render()
    print(f"Reward: {reward}, Holding: {info['is_holding']}")

    # Move right a few times
    for i in range(3):
        print(f"\n2.{i+1} Move right (action 3):")
        obs, reward, done, info = env.step(3)
        env.render()
        print(f"Reward: {reward}, Holding: {info['is_holding']}")

    # Place object
    print("\n3. Place object (action 4):")
    obs, reward, done, info = env.step(4)
    env.render()
    print(f"Reward: {reward}, Holding: {info['is_holding']}, Success: {info['is_success']}")

    print("\n✓ PickAndPlace environment working!")
