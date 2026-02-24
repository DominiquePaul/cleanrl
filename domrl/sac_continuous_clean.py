"""
SAC (Soft Actor-Critic) for continuous action spaces.

Based on: https://arxiv.org/abs/1801.01290 (SAC v1)
      and https://arxiv.org/abs/1812.05905 (SAC v2, automatic entropy tuning)

Key ideas:
- Off-policy: stores transitions in a replay buffer, reuses past experience
- Twin Q-networks (clipped double-Q) to combat Q-value overestimation
- Entropy-regularised objective: maximise  E[Σ r_t + α * H(π)]
- Reparameterisation trick lets gradients flow through the stochastic action sampling
- Automatic α tuning keeps the policy's entropy near a target value

Ideas for improvement:
1. Try different network widths / depths
2. Experiment with different target entropy values
3. Add prioritised experience replay
4. Try different environments (HalfCheetah-v4, Walker2d-v4, Ant-v4)
5. Compare Polyak-averaged targets vs periodic hard copy (like Atari SAC)
"""

import random
import time

import wandb
import hydra
from omegaconf import DictConfig, OmegaConf

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from cleanrl_utils.buffers import ReplayBuffer, ReplayBufferSamples

from dotenv import load_dotenv
load_dotenv()


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def seed_everything(seed: int, torch_deterministic: bool):
    """Set seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = torch_deterministic


def make_env_factory(env_id: str, seed: int, idx: int, capture_video: bool, run_name: str):
    """Return a callable that creates and wraps a single environment."""
    def create_env():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env

    return create_env


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class SoftQNetwork(nn.Module):
    """
    Q(s, a) → scalar.

    Takes the concatenation of state and action as input, outputs a single
    Q-value estimate.  We instantiate two of these (twin Q) and take the
    minimum to fight overestimation bias.
    """
    def __init__(self, envs: gym.vector.VectorEnv):
        super().__init__()
        obs_dim = int(np.array(envs.single_observation_space.shape).prod())
        act_dim = int(np.prod(envs.single_action_space.shape))
        self.fc1 = nn.Linear(obs_dim + act_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, action], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


LOG_STD_MAX = 2
LOG_STD_MIN = -5


class Actor(nn.Module):
    """
    Squashed Gaussian policy for continuous actions.

    forward() outputs (mean, log_std).
    get_action() samples via the reparameterisation trick, applies tanh
    squashing, and rescales to [action_low, action_high].

    The log_std is mapped through tanh so it smoothly interpolates between
    LOG_STD_MIN and LOG_STD_MAX (from SpinUp / Denis Yarats), instead of
    hard-clamping which produces zero gradients at the boundary.
    """
    def __init__(self, envs: gym.vector.VectorEnv):
        super().__init__()
        obs_dim = int(np.array(envs.single_observation_space.shape).prod())
        act_dim = int(np.prod(envs.single_action_space.shape))

        self.fc1 = nn.Linear(obs_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc_mean = nn.Linear(256, act_dim)
        self.fc_logstd = nn.Linear(256, act_dim)

        # tanh outputs in [-1, 1]; scale/bias map to the true action range
        self.register_buffer(
            "action_scale",
            torch.tensor((envs.single_action_space.high - envs.single_action_space.low) / 2.0, dtype=torch.float32),
        )
        self.register_buffer(
            "action_bias",
            torch.tensor((envs.single_action_space.high + envs.single_action_space.low) / 2.0, dtype=torch.float32),
        )

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = torch.tanh(log_std)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)
        return mean, log_std

    def get_action(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self(obs)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)

        # Reparameterisation trick: sample = mean + std * ε,  ε ~ N(0,1)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias

        # Log-prob with change-of-variables correction for the tanh squashing
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(dim=1, keepdim=True)

        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean


# ---------------------------------------------------------------------------
# Algorithm components
# ---------------------------------------------------------------------------

def update_critic(
    qf1: SoftQNetwork,
    qf2: SoftQNetwork,
    qf1_target: SoftQNetwork,
    qf2_target: SoftQNetwork,
    actor: Actor,
    q_optimizer: optim.Adam,
    data: ReplayBufferSamples,
    alpha: float,
    gamma: float,
) -> dict[str, float]:
    """
    Update twin Q-networks via clipped double-Q learning.

    Target:  y = r + γ (1-d) (min(Q1_targ, Q2_targ)(s', a') − α log π(a'|s'))
    Loss:    0.5 * [MSE(Q1, y) + MSE(Q2, y)]
    """
    with torch.no_grad():
        next_actions, next_log_pi, _ = actor.get_action(data.next_observations)
        qf1_next = qf1_target(data.next_observations, next_actions)
        qf2_next = qf2_target(data.next_observations, next_actions)
        min_qf_next = torch.min(qf1_next, qf2_next) - alpha * next_log_pi
        target_q = data.rewards.flatten() + (1 - data.dones.flatten()) * gamma * min_qf_next.view(-1)

    qf1_values = qf1(data.observations, data.actions).view(-1)
    qf2_values = qf2(data.observations, data.actions).view(-1)
    qf1_loss = F.mse_loss(qf1_values, target_q)
    qf2_loss = F.mse_loss(qf2_values, target_q)
    qf_loss = qf1_loss + qf2_loss

    q_optimizer.zero_grad()
    qf_loss.backward()
    q_optimizer.step()

    return {
        "qf1_loss": qf1_loss.item(),
        "qf2_loss": qf2_loss.item(),
        "qf_loss": qf_loss.item() / 2.0,
        "qf1_values": qf1_values.mean().item(),
        "qf2_values": qf2_values.mean().item(),
    }


def update_actor(
    actor: Actor,
    qf1: SoftQNetwork,
    qf2: SoftQNetwork,
    actor_optimizer: optim.Adam,
    data: ReplayBufferSamples,
    alpha: float,
) -> float:
    """
    Update policy to maximise  E_π[Q(s,a) − α log π(a|s)].

    Gradients flow through the sampled action thanks to the
    reparameterisation trick (rsample).
    """
    pi, log_pi, _ = actor.get_action(data.observations)
    qf1_pi = qf1(data.observations, pi)
    qf2_pi = qf2(data.observations, pi)
    min_qf_pi = torch.min(qf1_pi, qf2_pi)
    actor_loss = ((alpha * log_pi) - min_qf_pi).mean()

    actor_optimizer.zero_grad()
    actor_loss.backward()
    actor_optimizer.step()

    return actor_loss.item()


def update_alpha(
    log_alpha: torch.Tensor,
    a_optimizer: optim.Adam,
    actor: Actor,
    data: ReplayBufferSamples,
    target_entropy: float,
) -> tuple[float, float]:
    """
    Auto-tune entropy coefficient α.

    The dual-gradient-descent objective adjusts α so the policy's average
    entropy stays near target_entropy (= −dim(action_space) by default).
    Entropy too low  → α increases → policy explores more.
    Entropy too high → α decreases → policy exploits more.

    Returns (new_alpha, alpha_loss).
    """
    with torch.no_grad():
        _, log_pi, _ = actor.get_action(data.observations)
    alpha_loss = (-log_alpha.exp() * (log_pi + target_entropy)).mean()

    a_optimizer.zero_grad()
    alpha_loss.backward()
    a_optimizer.step()

    return log_alpha.exp().item(), alpha_loss.item()


def update_target_networks(
    qf1: SoftQNetwork,
    qf2: SoftQNetwork,
    qf1_target: SoftQNetwork,
    qf2_target: SoftQNetwork,
    tau: float,
):
    """
    Polyak averaging:  θ_target ← τ θ + (1−τ) θ_target

    With small τ (e.g. 0.005) the targets drift slowly, providing stable
    regression targets for the Q-learning update.
    """
    for param, target_param in zip(qf1.parameters(), qf1_target.parameters()):
        target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
    for param, target_param in zip(qf2.parameters(), qf2_target.parameters()):
        target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="../dom_configs", config_name="sac_continuous")
def train(cfg: DictConfig):
    run_name = f"{cfg.env.id}__{cfg.exp.name}__{cfg.exp.seed}__{int(time.time())}"

    if cfg.logging.track:
        wandb.init(
            project=cfg.logging.wandb_project_name,
            entity=cfg.logging.wandb_entity,
            config=OmegaConf.to_container(cfg, resolve=True),
            name=run_name,
            save_code=True,
        )

    seed_everything(cfg.exp.seed, cfg.exp.torch_deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.exp.cuda else "cpu")

    # --- Environment ---
    envs = gym.vector.SyncVectorEnv(
        [make_env_factory(cfg.env.id, cfg.exp.seed + i, i, cfg.logging.capture_video, run_name)
         for i in range(cfg.env.num_envs)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "Only continuous action space is supported"

    # --- Networks ---
    actor = Actor(envs).to(device)
    qf1 = SoftQNetwork(envs).to(device)
    qf2 = SoftQNetwork(envs).to(device)
    qf1_target = SoftQNetwork(envs).to(device)
    qf2_target = SoftQNetwork(envs).to(device)
    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())

    q_optimizer = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=cfg.algo.q_lr)
    actor_optimizer = optim.Adam(list(actor.parameters()), lr=cfg.algo.policy_lr)

    # --- Entropy tuning ---
    # target_entropy = −dim(A) is the standard heuristic from the SAC paper
    if cfg.algo.autotune:
        target_entropy = -torch.prod(torch.Tensor(envs.single_action_space.shape).to(device)).item()
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha = log_alpha.exp().item()
        a_optimizer = optim.Adam([log_alpha], lr=cfg.algo.q_lr)
    else:
        alpha = cfg.algo.alpha

    # --- Replay buffer ---
    envs.single_observation_space.dtype = np.float32
    rb = ReplayBuffer(
        cfg.algo.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        n_envs=cfg.env.num_envs,
        handle_timeout_termination=False,
    )

    # --- Main loop ---
    start_time = time.time()
    obs, _ = envs.reset(seed=cfg.exp.seed)

    last_actor_loss = 0.0
    last_alpha_loss = 0.0

    for global_step in range(cfg.algo.total_timesteps):
        # 1. Select action (random during warmup, from policy after)
        if global_step < cfg.algo.learning_starts:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            actions, _, _ = actor.get_action(torch.Tensor(obs).to(device))
            actions = actions.detach().cpu().numpy()

        # 2. Step environment
        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        if "final_info" in infos:
            for info in infos["final_info"]:
                if info is not None:
                    print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                    if cfg.logging.track:
                        wandb.log({
                            "episodic_return": info["episode"]["r"],
                            "episodic_length": info["episode"]["l"],
                        }, global_step)
                    break

        # 3. Store transition
        # On truncation the true next state is in final_observation, not next_obs
        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc:
                real_next_obs[idx] = infos["final_observation"][idx]
        rb.add(obs, real_next_obs, actions, rewards, terminations, infos)

        obs = next_obs

        # 4. Update networks (after warmup period)
        if global_step > cfg.algo.learning_starts:
            data = rb.sample(cfg.algo.batch_size)

            critic_metrics = update_critic(
                qf1, qf2, qf1_target, qf2_target, actor,
                q_optimizer, data, alpha, cfg.algo.gamma,
            )

            # Delayed actor update (TD3-style): update actor less frequently
            # than critic, and compensate by doing policy_frequency updates in a row
            if global_step % cfg.algo.policy_frequency == 0:
                for _ in range(cfg.algo.policy_frequency):
                    last_actor_loss = update_actor(
                        actor, qf1, qf2, actor_optimizer, data, alpha,
                    )
                    if cfg.algo.autotune:
                        alpha, last_alpha_loss = update_alpha(
                            log_alpha, a_optimizer, actor, data, target_entropy,
                        )

            if global_step % cfg.algo.target_network_frequency == 0:
                update_target_networks(qf1, qf2, qf1_target, qf2_target, cfg.algo.tau)

            # 5. Logging
            if global_step % 100 == 0:
                sps = int(global_step / (time.time() - start_time))
                print(f"SPS: {sps}")
                if cfg.logging.track:
                    log_dict = {
                        **critic_metrics,
                        "actor_loss": last_actor_loss,
                        "alpha": alpha,
                        "SPS": sps,
                    }
                    if cfg.algo.autotune:
                        log_dict["alpha_loss"] = last_alpha_loss
                    wandb.log(log_dict, global_step)

    envs.close()
    if cfg.logging.track:
        wandb.finish()


if __name__ == "__main__":
    train()
