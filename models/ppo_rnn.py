from dataclasses import dataclass
from typing import List
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

@dataclass
class PPORNNConfig:
    obs_dim: int = 1
    act_dim: int = 1
    hidden_size: int = 64
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip_ratio: float = 0.2
    train_iters: int = 10
    batch_size: int = 64
    device: str = "cpu"

class ActorCriticRNN(nn.Module):
    def __init__(self, cfg: PPORNNConfig):
        super().__init__()
        self.cfg = cfg
        self.obs_embed = nn.Linear(cfg.obs_dim, cfg.hidden_size)
        self.gru = nn.GRU(cfg.hidden_size, cfg.hidden_size, batch_first=True)
        self.pi = nn.Linear(cfg.hidden_size, cfg.act_dim)
        self.log_std = nn.Parameter(torch.zeros(cfg.act_dim))
        self.v = nn.Linear(cfg.hidden_size, 1)

    def forward(self, obs_seq: torch.Tensor, h0: torch.Tensor | None = None):
        x = torch.tanh(self.obs_embed(obs_seq))
        out, h = self.gru(x, h0)
        last = out[:, -1, :]
        mean = self.pi(last)
        value = self.v(last).squeeze(-1)
        return mean, self.log_std, value, h

class PPORNNAgent:
    def __init__(self, cfg: PPORNNConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.net = ActorCriticRNN(cfg).to(self.device)
        self.optim = optim.Adam(self.net.parameters(), lr=cfg.lr)

    def act(self, obs: np.ndarray, h: torch.Tensor | None):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).view(1, 1, -1)
        mean, log_std, value, h_new = self.net(obs_t, h)
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        logp = dist.log_prob(action).sum(-1)
        return (
            action.detach().cpu().numpy().reshape(-1),
            logp.detach().cpu().item(),
            value.detach().cpu().item(),
            h_new.detach()
        )

    def update(self, trajectories: List[dict]):
        obs = torch.as_tensor(np.concatenate([t["obs"] for t in trajectories]), dtype=torch.float32, device=self.device)
        act = torch.as_tensor(np.concatenate([t["act"] for t in trajectories]), dtype=torch.float32, device=self.device)
        ret = torch.as_tensor(np.concatenate([t["ret"] for t in trajectories]), dtype=torch.float32, device=self.device)
        adv = torch.as_tensor(np.concatenate([t["adv"] for t in trajectories]), dtype=torch.float32, device=self.device)
        logp_old = torch.as_tensor(np.concatenate([t["logp"] for t in trajectories]), dtype=torch.float32, device=self.device)

        n = obs.shape[0]
        idx = np.arange(n)

        for _ in range(self.cfg.train_iters):
            np.random.shuffle(idx)
            for start in range(0, n, self.cfg.batch_size):
                end = start + self.cfg.batch_size
                batch_idx = idx[start:end]
                if len(batch_idx) == 0:
                    continue
                b_obs = obs[batch_idx].view(-1, 1, self.cfg.obs_dim)
                b_act = act[batch_idx]
                b_ret = ret[batch_idx]
                b_adv = adv[batch_idx]
                b_logp_old = logp_old[batch_idx]

                mean, log_std, v, _ = self.net(b_obs)
                std = torch.exp(log_std)
                dist = torch.distributions.Normal(mean, std)
                logp = dist.log_prob(b_act).sum(-1)
                ratio = torch.exp(logp - b_logp_old)

                clip_adv = torch.clamp(ratio, 1 - self.cfg.clip_ratio, 1 + self.cfg.clip_ratio) * b_adv
                loss_pi = -(torch.min(ratio * b_adv, clip_adv)).mean()
                loss_v = ((v - b_ret) ** 2).mean()
                loss = loss_pi + 0.5 * loss_v

                self.optim.zero_grad()
                loss.backward()
                self.optim.step()
