"""Actor-critic network and running normalisation (from standwalk/ppo.py, which follows rsl_rl)."""
import math

import torch
import torch.nn as nn


class RunningNorm(nn.Module):
    def __init__(self, dim, eps=1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim)); self.register_buffer("var", torch.ones(dim)); self.register_buffer("count", torch.tensor(eps))

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1]); m, v, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d, total = m - self.mean, self.count + n
        self.var.copy_((self.var*self.count + v*n + d**2*self.count*n/total)/total)
        self.mean.copy_(self.mean + d*n/total); self.count.copy_(total)

    def forward(self, x): return torch.clamp((x - self.mean)/torch.sqrt(self.var + 1e-8), -10., 10.)


def mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]): layers += [nn.Linear(a, b), nn.ELU()]
    return nn.Sequential(*layers, nn.Linear(sizes[-2], sizes[-1]))


class ActorCritic(nn.Module):
    """The actor is the network that runs on the robot; the critic only exists during training."""

    def __init__(self, obs_dim, critic_dim, act_dim, hidden=(256, 128, 128), init_std=.3):
        super().__init__()
        self.actor, self.critic = mlp((obs_dim, *hidden, act_dim)), mlp((critic_dim, *hidden, 1))
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(init_std)))

    def dist(self, obs):
        mean = self.actor(obs)
        return torch.distributions.Normal(mean, torch.exp(self.log_std.clamp(-4., 1.)).expand_as(mean))

    @torch.no_grad()
    def act(self, obs):
        d = self.dist(obs); a = d.sample()
        return a, d.log_prob(a).sum(-1), d.mean, d.stddev

    def value(self, critic_obs): return self.critic(critic_obs).squeeze(-1)

    def evaluate(self, obs, critic_obs, actions):
        d = self.dist(obs)
        return d.log_prob(actions).sum(-1), d.entropy().sum(-1), self.value(critic_obs), d.mean, d.stddev
