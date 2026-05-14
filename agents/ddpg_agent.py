"""
DDPG Agent for Continuous Control with HER

Deep Deterministic Policy Gradient (DDPG) with goal-conditioning.
Used for continuous action spaces (e.g., Gymnasium Robotics).

Key components:
- Actor network: outputs continuous actions
- Critic network: Q(s, a, g)
- Target networks for stability
- Ornstein-Uhlenbeck noise for exploration

Usage:
    agent = DDPGAgent(obs_dim=10, goal_dim=3, action_dim=4, action_bounds=(-1, 1))
    action = agent.select_action(obs, goal, noise=True)
    agent.update(batch)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Tuple, Dict


class Actor(nn.Module):
    """Actor network: maps (state, goal) -> action"""

    def __init__(self, obs_dim: int, goal_dim: int, action_dim: int,
                 action_bounds: Tuple[float, float], hidden_dim: int = 256):
        super(Actor, self).__init__()

        input_dim = obs_dim + goal_dim
        self.action_low, self.action_high = action_bounds

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, obs: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            obs: Observation tensor [batch, obs_dim]
            goal: Goal tensor [batch, goal_dim]

        Returns:
            action: Continuous action [batch, action_dim]
        """
        x = torch.cat([obs, goal], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        # Tanh to bound actions, then scale to [action_low, action_high]
        x = torch.tanh(self.fc3(x))

        # Scale from [-1, 1] to [action_low, action_high]
        action = self.action_low + (x + 1.0) * (self.action_high - self.action_low) / 2.0

        return action


class Critic(nn.Module):
    """Critic network: maps (state, action, goal) -> Q-value"""

    def __init__(self, obs_dim: int, goal_dim: int, action_dim: int, hidden_dim: int = 256):
        super(Critic, self).__init__()

        input_dim = obs_dim + goal_dim + action_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor, action: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            obs: Observation tensor [batch, obs_dim]
            action: Action tensor [batch, action_dim]
            goal: Goal tensor [batch, goal_dim]

        Returns:
            q_value: Q(s, a, g) [batch, 1]
        """
        x = torch.cat([obs, action, goal], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        q_value = self.fc3(x)

        return q_value


class OrnsteinUhlenbeckNoise:
    """
    Ornstein-Uhlenbeck process for temporally correlated exploration noise.
    Better than Gaussian noise for continuous control.
    """

    def __init__(self, action_dim: int, mu: float = 0.0, theta: float = 0.15, sigma: float = 0.2):
        self.action_dim = action_dim
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(action_dim) * mu

    def reset(self):
        self.state = np.ones(self.action_dim) * self.mu

    def sample(self) -> np.ndarray:
        """Sample noise"""
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.action_dim)
        self.state += dx
        return self.state


class DDPGAgent:
    """
    DDPG Agent with Goal-Conditioning for HER.

    Designed for continuous action spaces in Gymnasium Robotics environments.
    """

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        action_dim: int,
        action_bounds: Tuple[float, float] = (-1.0, 1.0),
        lr_actor: float = 1e-3,
        lr_critic: float = 1e-3,
        gamma: float = 0.98,
        tau: float = 0.005,
        hidden_dim: int = 256,
        device: str = 'cpu'
    ):
        """
        Args:
            obs_dim: Observation dimension
            goal_dim: Goal dimension
            action_dim: Action dimension
            action_bounds: (low, high) for action clipping
            lr_actor: Actor learning rate
            lr_critic: Critic learning rate
            gamma: Discount factor
            tau: Soft update parameter
            hidden_dim: Hidden layer size
            device: 'cpu' or 'cuda'
        """
        self.obs_dim = obs_dim
        self.goal_dim = goal_dim
        self.action_dim = action_dim
        self.action_bounds = action_bounds
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)

        # Actor networks
        self.actor = Actor(obs_dim, goal_dim, action_dim, action_bounds, hidden_dim).to(self.device)
        self.actor_target = Actor(obs_dim, goal_dim, action_dim, action_bounds, hidden_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)

        # Critic networks
        self.critic = Critic(obs_dim, goal_dim, action_dim, hidden_dim).to(self.device)
        self.critic_target = Critic(obs_dim, goal_dim, action_dim, hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        # Exploration noise
        self.noise = OrnsteinUhlenbeckNoise(action_dim)

        # Training stats
        self.update_count = 0

    def select_action(
        self,
        obs: np.ndarray,
        goal: np.ndarray,
        add_noise: bool = True,
        noise_scale: float = 1.0
    ) -> np.ndarray:
        """
        Select action using current policy.

        Args:
            obs: Current observation
            goal: Desired goal
            add_noise: Whether to add exploration noise
            noise_scale: Scale of noise (for annealing)

        Returns:
            action: Continuous action vector
        """
        # Convert to tensors
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        goal_tensor = torch.FloatTensor(goal).unsqueeze(0).to(self.device)

        # Get action from actor
        with torch.no_grad():
            action = self.actor(obs_tensor, goal_tensor).cpu().numpy()[0]

        # Add exploration noise
        if add_noise:
            noise = self.noise.sample() * noise_scale
            action = action + noise

        # Clip to action bounds
        action = np.clip(action, self.action_bounds[0], self.action_bounds[1])

        return action

    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        Update actor and critic networks.

        Args:
            batch: Dictionary with keys:
                - 'obs': observations [batch, obs_dim]
                - 'action': actions [batch, action_dim]
                - 'reward': rewards [batch, 1]
                - 'next_obs': next observations [batch, obs_dim]
                - 'goal': goals [batch, goal_dim]
                - 'done': done flags [batch, 1]

        Returns:
            Dictionary with loss values
        """
        # Convert to tensors
        obs = torch.FloatTensor(batch['obs']).to(self.device)
        action = torch.FloatTensor(batch['action']).to(self.device)
        reward = torch.FloatTensor(batch['reward']).to(self.device)
        next_obs = torch.FloatTensor(batch['next_obs']).to(self.device)
        goal = torch.FloatTensor(batch['goal']).to(self.device)
        done = torch.FloatTensor(batch['done']).to(self.device)

        # ============ Update Critic ============
        with torch.no_grad():
            # Target action from target actor
            next_action = self.actor_target(next_obs, goal)

            # Target Q-value
            target_q = self.critic_target(next_obs, next_action, goal)
            target_q = reward + (1 - done) * self.gamma * target_q

        # Current Q-value
        current_q = self.critic(obs, action, goal)

        # Critic loss
        critic_loss = F.mse_loss(current_q, target_q)

        # Optimize critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # ============ Update Actor ============
        # Actor loss: maximize Q(s, actor(s, g), g)
        actor_action = self.actor(obs, goal)
        actor_loss = -self.critic(obs, actor_action, goal).mean()

        # Optimize actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # ============ Update Target Networks ============
        self._soft_update(self.actor, self.actor_target)
        self._soft_update(self.critic, self.critic_target)

        self.update_count += 1

        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item(),
            'q_value': current_q.mean().item()
        }

    def _soft_update(self, source: nn.Module, target: nn.Module):
        """Soft update target network parameters."""
        for source_param, target_param in zip(source.parameters(), target.parameters()):
            target_param.data.copy_(
                self.tau * source_param.data + (1.0 - self.tau) * target_param.data
            )

    def reset_noise(self):
        """Reset exploration noise (call at episode start)."""
        self.noise.reset()

    def save(self, filepath: str):
        """Save agent networks."""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
        }, filepath)

    def load(self, filepath: str):
        """Load agent networks."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])


if __name__ == '__main__':
    # Test DDPG agent
    print("Testing DDPG Agent...")

    agent = DDPGAgent(
        obs_dim=10,
        goal_dim=3,
        action_dim=4,
        action_bounds=(-1.0, 1.0)
    )

    # Test action selection
    obs = np.random.randn(10)
    goal = np.random.randn(3)
    action = agent.select_action(obs, goal, add_noise=True)

    print(f"Observation: {obs.shape}")
    print(f"Goal: {goal.shape}")
    print(f"Action: {action.shape}, values: {action}")
    print(f"Action in bounds [{agent.action_bounds[0]}, {agent.action_bounds[1]}]: {(action >= agent.action_bounds[0]).all() and (action <= agent.action_bounds[1]).all()}")

    # Test update
    batch = {
        'obs': np.random.randn(32, 10),
        'action': np.random.randn(32, 4),
        'reward': np.random.randn(32, 1),
        'next_obs': np.random.randn(32, 10),
        'goal': np.random.randn(32, 3),
        'done': np.random.randint(0, 2, (32, 1)).astype(float)
    }

    losses = agent.update(batch)
    print(f"\nUpdate losses: {losses}")
    print("✅ DDPG agent test passed!")
