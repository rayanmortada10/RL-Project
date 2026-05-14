"""
Hindsight Experience Replay (HER) Buffer

Implements HER with multiple goal sampling strategies:
- future: Sample goals from future states in the episode
- episode: Sample goals uniformly from all states in episode
- final: Use final achieved state as goal
- random: Sample goals uniformly from goal space (baseline)

The key insight: Even failed episodes provide useful learning signal
by relabeling "what you wanted" to match "what you got".

Usage:
    buffer = HERReplayBuffer(
        capacity=10000,
        strategy='future',
        k=4
    )
    buffer.store_episode(episode, env)
    batch = buffer.sample(batch_size)
"""

import numpy as np
from typing import List, Dict, Tuple
from collections import deque
import random


class HERReplayBuffer:
    """
    Hindsight Experience Replay buffer with multiple sampling strategies.

    Stores episodes and generates additional training samples by relabeling goals.
    """

    def __init__(
        self,
        capacity: int,
        strategy: str = 'future',
        k: int = 4,
        reward_func=None
    ):
        """
        Args:
            capacity: Maximum number of transitions to store
            strategy: Goal sampling strategy - 'future', 'episode', 'final', 'random', 'none'
            k: Number of additional goals to sample per transition
            reward_func: Function to recompute rewards: reward_func(achieved_goal, desired_goal)
        """
        self.capacity = capacity
        self.strategy = strategy
        self.k = k
        self.reward_func = reward_func

        # Storage for transitions
        self.buffer = deque(maxlen=capacity)

        # Statistics
        self.num_episodes_stored = 0
        self.num_her_transitions = 0
        self.num_real_transitions = 0

    def store_episode(self, episode: List[Dict], env) -> None:
        """
        Store an episode and generate HER transitions.

        Args:
            episode: List of transition dicts with keys:
                - 'state': observed state
                - 'action': action taken
                - 'reward': reward received
                - 'next_state': next state
                - 'done': whether episode ended
                - 'achieved_goal': achieved goal (usually same as next_state)
                - 'desired_goal': intended goal
            env: Environment (for computing rewards with new goals)
        """
        if len(episode) == 0:
            return

        episode_length = len(episode)
        self.num_episodes_stored += 1

        # Store original transitions (with original goals)
        for transition in episode:
            self._store_transition(transition)
            self.num_real_transitions += 1

        # Generate HER transitions (with relabeled goals)
        if self.strategy != 'none':
            for t, transition in enumerate(episode):
                # Sample k additional goals per transition
                for _ in range(self.k):
                    # Sample new goal based on strategy
                    new_goal = self._sample_goal(episode, t)

                    if new_goal is None:
                        continue

                    # Create modified transition with new goal
                    her_transition = self._relabel_transition(
                        transition,
                        new_goal,
                        env
                    )

                    self._store_transition(her_transition)
                    self.num_her_transitions += 1

    def _sample_goal(self, episode: List[Dict], t: int) -> np.ndarray:
        """
        Sample a goal according to the strategy.

        Args:
            episode: Full episode
            t: Current transition index in episode

        Returns:
            Sampled goal (or None if strategy is 'none')
        """
        if self.strategy == 'future':
            # Sample from future states in this episode
            future_indices = list(range(t, len(episode)))
            if len(future_indices) == 0:
                return None
            idx = np.random.choice(future_indices)
            return episode[idx]['achieved_goal'].copy()

        elif self.strategy == 'episode':
            # Sample from any state in this episode
            idx = np.random.randint(len(episode))
            return episode[idx]['achieved_goal'].copy()

        elif self.strategy == 'final':
            # Use final achieved state
            return episode[-1]['achieved_goal'].copy()

        elif self.strategy == 'random':
            # Sample random goal from goal space
            # This is a baseline - should perform poorly
            # We approximate by sampling from achieved goals in buffer
            if len(self.buffer) == 0:
                return episode[-1]['achieved_goal'].copy()

            random_transition = random.choice(list(self.buffer))
            return random_transition['achieved_goal'].copy()

        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def _relabel_transition(
        self,
        transition: Dict,
        new_goal: np.ndarray,
        env
    ) -> Dict:
        """
        Create a new transition with relabeled goal.

        Args:
            transition: Original transition
            new_goal: New goal to use
            env: Environment (for computing reward)

        Returns:
            Modified transition with new goal and reward
        """
        # Recompute reward with new goal
        if self.reward_func is not None:
            new_reward = self.reward_func(
                transition['achieved_goal'],
                new_goal
            )
        else:
            # Use environment's reward function
            new_reward = env.compute_reward(
                transition['achieved_goal'],
                new_goal
            )

        # Create new transition
        new_transition = {
            'state': transition['state'].copy(),
            'action': transition['action'],
            'reward': new_reward,
            'next_state': transition['next_state'].copy(),
            'done': transition['done'],
            'achieved_goal': transition['achieved_goal'].copy(),
            'desired_goal': new_goal.copy()
        }

        return new_transition

    def _store_transition(self, transition: Dict) -> None:
        """Store a single transition in the buffer."""
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        """
        Sample a batch of transitions.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Batch dict with keys:
                - 'state': (batch_size, state_dim)
                - 'goal': (batch_size, goal_dim)
                - 'action': (batch_size,)
                - 'reward': (batch_size,)
                - 'next_state': (batch_size, state_dim)
                - 'next_goal': (batch_size, goal_dim)
                - 'done': (batch_size,)
        """
        batch = random.sample(list(self.buffer), min(batch_size, len(self.buffer)))

        return {
            'state': np.array([t['state'] for t in batch]),
            'goal': np.array([t['desired_goal'] for t in batch]),
            'action': np.array([t['action'] for t in batch]),
            'reward': np.array([t['reward'] for t in batch]),
            'next_state': np.array([t['next_state'] for t in batch]),
            'next_goal': np.array([t['desired_goal'] for t in batch]),  # Goal doesn't change
            'done': np.array([t['done'] for t in batch])
        }

    def __len__(self) -> int:
        """Return number of transitions in buffer."""
        return len(self.buffer)

    def get_statistics(self) -> Dict:
        """Return buffer statistics."""
        return {
            'size': len(self.buffer),
            'capacity': self.capacity,
            'num_episodes_stored': self.num_episodes_stored,
            'num_real_transitions': self.num_real_transitions,
            'num_her_transitions': self.num_her_transitions,
            'her_ratio': self.num_her_transitions / max(1, self.num_real_transitions + self.num_her_transitions),
            'strategy': self.strategy,
            'k': self.k
        }


class VanillaReplayBuffer:
    """
    Standard replay buffer without HER (baseline).

    Stores transitions with original goals only.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.num_episodes_stored = 0

    def store_episode(self, episode: List[Dict], env=None) -> None:
        """Store episode transitions (ignores env argument for compatibility)."""
        for transition in episode:
            self.buffer.append(transition)
        self.num_episodes_stored += 1

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        """Sample batch of transitions."""
        batch = random.sample(list(self.buffer), min(batch_size, len(self.buffer)))

        return {
            'state': np.array([t['state'] for t in batch]),
            'goal': np.array([t['desired_goal'] for t in batch]),
            'action': np.array([t['action'] for t in batch]),
            'reward': np.array([t['reward'] for t in batch]),
            'next_state': np.array([t['next_state'] for t in batch]),
            'next_goal': np.array([t['desired_goal'] for t in batch]),
            'done': np.array([t['done'] for t in batch])
        }

    def __len__(self) -> int:
        return len(self.buffer)

    def get_statistics(self) -> Dict:
        return {
            'size': len(self.buffer),
            'capacity': self.capacity,
            'num_episodes_stored': self.num_episodes_stored,
            'strategy': 'none'
        }


# Test the buffers
if __name__ == '__main__':
    print("Testing HER Replay Buffers\n")
    print("="*60)

    # Create mock environment
    class MockEnv:
        def compute_reward(self, achieved, desired):
            # Binary sparse reward
            dist = np.linalg.norm(achieved - desired)
            return 0.0 if dist < 0.1 else -1.0

    env = MockEnv()

    # Create fake episode (failed to reach goal)
    episode = []
    for t in range(10):
        transition = {
            'state': np.array([t/10, t/10]),
            'action': np.random.randint(4),
            'reward': -1.0,  # All negative (didn't reach goal)
            'next_state': np.array([(t+1)/10, (t+1)/10]),
            'done': t == 9,
            'achieved_goal': np.array([(t+1)/10, (t+1)/10]),  # Where we actually went
            'desired_goal': np.array([1.0, 1.0])  # Where we wanted to go
        }
        episode.append(transition)

    print("Created test episode:")
    print(f"  Length: {len(episode)}")
    print(f"  Intended goal: [1.0, 1.0]")
    print(f"  Final achieved: {episode[-1]['achieved_goal']}")
    print(f"  Original rewards: all -1.0 (failed)")

    # Test different HER strategies
    strategies = ['future', 'episode', 'final', 'none']

    for strategy in strategies:
        print("\n" + "-"*60)
        print(f"Strategy: {strategy}")

        if strategy == 'none':
            buffer = VanillaReplayBuffer(capacity=10000)
        else:
            buffer = HERReplayBuffer(
                capacity=10000,
                strategy=strategy,
                k=4
            )

        # Store episode
        buffer.store_episode(episode, env)

        # Get statistics
        stats = buffer.get_statistics()
        print(f"Buffer size: {stats['size']}")
        print(f"Episodes stored: {stats['num_episodes_stored']}")

        if strategy != 'none':
            print(f"Real transitions: {stats['num_real_transitions']}")
            print(f"HER transitions: {stats['num_her_transitions']}")
            print(f"HER ratio: {stats['her_ratio']:.2%}")

        # Sample a batch
        if len(buffer) >= 32:
            batch = buffer.sample(32)
            print(f"\nSampled batch:")
            print(f"  Batch size: {len(batch['state'])}")
            print(f"  Rewards: min={batch['reward'].min():.1f}, max={batch['reward'].max():.1f}, mean={batch['reward'].mean():.2f}")
            print(f"  Positive rewards: {(batch['reward'] >= 0).sum()}/{len(batch['reward'])}")

            if strategy != 'none':
                print(f"\n  Key insight: HER turned failures into successes!")
                print(f"  Original episode: all -1.0 rewards")
                print(f"  HER buffer: {(batch['reward'] >= 0).sum()} positive rewards (learned something useful!)")

    print("\n" + "="*60)
    print("Buffer tests complete!")
    print("\nKey findings:")
    print("- Vanilla buffer: Only stores original (failed) transitions")
    print("- HER buffers: Generate many successful transitions from failures")
    print("- 'future' strategy: Learns 'how to reach where you ended up'")
    print("- This makes learning from sparse rewards much more efficient!")
