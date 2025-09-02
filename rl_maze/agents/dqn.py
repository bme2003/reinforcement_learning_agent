import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class ConvQNet(nn.Module):
    def __init__(self, obs_size, n_actions):
        super().__init__()
        c = 1  # single-channel grid
        self.features = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, c, obs_size, obs_size)
            flat = self.features(dummy).shape[1]
        self.head = nn.Sequential(
            nn.Linear(flat, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, n_actions),
        )

    def forward(self, x):
        if x.dim() == 3:  # (B, N, N)
            x = x.unsqueeze(1)  # -> (B,1,N,N)
        return self.head(self.features(x))

class DQNAgent:
    """
    Double DQN:
      a* = argmax_a Q_online(s', a)
      target = r + gamma * Q_target(s', a*)
    """
    def __init__(self, obs_size, n_actions, lr=1e-3, gamma=0.99, device="cpu"):
        self.device = torch.device(device)
        self.gamma = gamma
        self.n_actions = n_actions

        self.q = ConvQNet(obs_size, n_actions).to(self.device)
        self.q_target = ConvQNet(obs_size, n_actions).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()

        self.optim = optim.Adam(self.q.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

    @torch.no_grad()
    def act(self, obs, eps=0.1):
        if np.random.rand() < eps:
            return np.random.randint(self.n_actions)
        obs_t = torch.from_numpy(obs).float().to(self.device).unsqueeze(0)
        qvals = self.q(obs_t)
        return int(torch.argmax(qvals, dim=1).item())

    def update(self, batch, gamma=None):
        obs, actions, rewards, next_obs, dones = batch
        obs_t      = torch.from_numpy(obs).float().to(self.device)
        next_obs_t = torch.from_numpy(next_obs).float().to(self.device)
        actions_t  = torch.from_numpy(actions).long().to(self.device)
        rewards_t  = torch.from_numpy(rewards).float().to(self.device)
        dones_t    = torch.from_numpy(dones).float().to(self.device)

        qvals = self.q(obs_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double DQN: online chooses action, target evaluates it
            next_q_online = self.q(next_obs_t)
            next_actions = torch.argmax(next_q_online, dim=1, keepdim=True)  # (B,1)
            next_q_target = self.q_target(next_obs_t).gather(1, next_actions).squeeze(1)

            g = self.gamma if gamma is None else gamma
            target = rewards_t + (1.0 - dones_t) * g * next_q_target

        loss = self.loss_fn(qvals, target)
        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), max_norm=5.0)
        self.optim.step()

        return float(loss.item())

    def update_target(self):
        self.q_target.load_state_dict(self.q.state_dict())

    def save(self, path):
        torch.save(self.q.state_dict(), path)

    def load(self, path):
        self.q.load_state_dict(torch.load(path, map_location=self.device))
        self.update_target()
