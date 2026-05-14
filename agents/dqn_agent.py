"""
Goal-Conditioned DQN Agent

Standard DQN modified to handle goal-conditioned policies.
Q-network takes concatenation of state and goal as input: Q(s, a | g)

Key modifications from standard DQN:
- Input is [state || goal] concatenation
- Can learn to reach different goals with same network
- Works with HER replay buffer for goal relabeling

Usage:
    agent = GoalConditionedDQN(
        state_dim=2,
        goal_dim=2,
        action_dim=4,
        lr=1e-3
    )
    action = agent.select_action(state, goal, epsilon)
    agent.train_step(batch)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple


class QNetwork(nn.Module):
    """Q-network for goal-conditioned RL."""

    def __init__(self, state_dim: int, goal_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()

        input_dim = state_dim + goal_dim  # Concatenate state and goal

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, state: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            state: (batch_size, state_dim)
            goal: (batch_size, goal_dim)

        Returns:
            Q-values: (batch_size, action_dim)
        """
        # Concatenate state and goal
        x = torch.cat([state, goal], dim=-1)
        return self.network(x)


class GoalConditionedDQN:
    """
    DQN agent for goal-conditioned reinforcement learning.

    Compatible with HER replay buffer.
    """

    def __init__(
        self,
        state_dim: int,
        goal_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        target_update_freq: int = 100,
        device: str = 'cpu'
    ):
        """
        Args:
            state_dim: Dimension of state space
            goal_dim: Dimension of goal space
            action_dim: Number of discrete actions
            lr: Learning rate
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Per-episode multiplicative decay factor (e.g. 0.995)
            target_update_freq: Steps between target network updates
            device: 'cpu' or 'cuda'
        """
        self.state_dim = state_dim
        self.goal_dim = goal_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.device = device

        # Q-network and target network
        self.q_network = QNetwork(state_dim, goal_dim, action_dim).to(device)
        self.target_network = QNetwork(state_dim, goal_dim, action_dim).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)

        # Training state
        self.steps = 0
        self.epsilon = epsilon_start

    def select_action(
        self,
        state: np.ndarray,
        goal: np.ndarray,
        epsilon: float = None
    ) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Current state
            goal: Desired goal
            epsilon: Exploration rate (if None, use current epsilon)

        Returns:
            Selected action
        """
        if epsilon is None:
            epsilon = self.epsilon

        if np.random.random() < epsilon:
            # Random action (exploration)
            return np.random.randint(self.action_dim)
        else:
            # Greedy action (exploitation)
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            goal_tensor = torch.FloatTensor(goal).unsqueeze(0).to(self.device)

            with torch.no_grad():
                q_values = self.q_network(state_tensor, goal_tensor)

            return q_values.argmax(dim=1).item()

    def train_step(self, batch: dict) -> float:
        """
        Perform one training step.

        Args:
            batch: Dictionary with keys:
                - 'state': (batch_size, state_dim)
                - 'goal': (batch_size, goal_dim)
                - 'action': (batch_size,)
                - 'reward': (batch_size,)
                - 'next_state': (batch_size, state_dim)
                - 'next_goal': (batch_size, goal_dim)
                - 'done': (batch_size,)

        Returns:
            TD loss value
        """
        # Convert to tensors
        states = torch.FloatTensor(batch['state']).to(self.device)
        goals = torch.FloatTensor(batch['goal']).to(self.device)
        actions = torch.LongTensor(batch['action']).to(self.device)
        rewards = torch.FloatTensor(batch['reward']).to(self.device)
        next_states = torch.FloatTensor(batch['next_state']).to(self.device)
        next_goals = torch.FloatTensor(batch['next_goal']).to(self.device)
        dones = torch.FloatTensor(batch['done']).to(self.device)

        # Current Q-values: Q(s, a | g)
        current_q = self.q_network(states, goals).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q-values: r + γ * max_a' Q_target(s', a' | g)
        with torch.no_grad():
            next_q = self.target_network(next_states, next_goals).max(dim=1)[0]
            target_q = rewards + (1 - dones) * self.gamma * next_q

        # Compute loss
        loss = nn.MSELoss()(current_q, target_q)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Update training state
        self.steps += 1

        # Note: epsilon is decayed once per episode by the caller via decay_epsilon()

        # Update target network
        if self.steps % self.target_update_freq == 0:
            self.update_target_network()

        return loss.item()

    def decay_epsilon(self):
        """Apply per-episode multiplicative epsilon decay (e.g. epsilon *= 0.995)."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def update_target_network(self):
        """Copy weights from Q-network to target network."""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def save(self, filepath: str):
        """Save model weights."""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'steps': self.steps,
            'epsilon': self.epsilon
        }, filepath)

    def load(self, filepath: str):
        """Load model weights."""
        checkpoint = torch.load(filepath)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.steps = checkpoint['steps']
        self.epsilon = checkpoint['epsilon']


# Test the agent
if __name__ == '__main__':
    print("Testing Goal-Conditioned DQN Agent\n")
    print("="*60)

    # Create agent
    agent = GoalConditionedDQN(
        state_dim=2,
        goal_dim=2,
        action_dim=4,
        lr=1e-3,
        device='cpu'
    )

    print("Agent created successfully!")
    print(f"State dim: {agent.state_dim}")
    print(f"Goal dim: {agent.goal_dim}")
    print(f"Action dim: {agent.action_dim}")
    print(f"Device: {agent.device}")

    # Test action selection
    print("\n" + "-"*60)
    print("Testing action selection...")

    state = np.array([0.5, 0.5])
    goal = np.array([0.8, 0.8])

    print(f"State: {state}")
    print(f"Goal: {goal}")

    # Test with high epsilon (should be mostly random)
    actions = [agent.select_action(state, goal, epsilon=1.0) for _ in range(10)]
    print(f"Actions with ε=1.0 (random): {actions}")

    # Test with low epsilon (should be more greedy)
    actions = [agent.select_action(state, goal, epsilon=0.1) for _ in range(10)]
    print(f"Actions with ε=0.1 (greedy): {actions}")

    # Test training step
    print("\n" + "-"*60)
    print("Testing training step...")

    batch_size = 32
    batch = {
        'state': np.random.randn(batch_size, 2),
        'goal': np.random.randn(batch_size, 2),
        'action': np.random.randint(0, 4, size=batch_size),
        'reward': np.random.randn(batch_size),
        'next_state': np.random.randn(batch_size, 2),
        'next_goal': np.random.randn(batch_size, 2),
        'done': np.random.randint(0, 2, size=batch_size).astype(float)
    }

    loss = agent.train_step(batch)
    print(f"Training loss: {loss:.4f}")
    print(f"Steps: {agent.steps}")
    print(f"Epsilon: {agent.epsilon:.4f}")

    # Train a few more steps
    print("\nTraining for 100 steps...")
    losses = []
    for _ in range(100):
        loss = agent.train_step(batch)
        losses.append(loss)

    print(f"Final loss: {losses[-1]:.4f}")
    print(f"Steps: {agent.steps}")
    print(f"Epsilon: {agent.epsilon:.4f}")

    # Test save/load
    print("\n" + "-"*60)
    print("Testing save/load...")

    import tempfile
    import os

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, 'agent.pt')

        agent.save(filepath)
        print(f"Saved to {filepath}")

        # Create new agent and load
        new_agent = GoalConditionedDQN(
            state_dim=2,
            goal_dim=2,
            action_dim=4
        )
        new_agent.load(filepath)
        print(f"Loaded from {filepath}")
        print(f"Loaded steps: {new_agent.steps}")
        print(f"Loaded epsilon: {new_agent.epsilon:.4f}")

    print("\n" + "="*60)
    print("All tests passed!")
    print("\nAgent is ready to use with HER replay buffer.")
