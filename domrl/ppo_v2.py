"""
Ideas for improvement: 
1. Use transformers instead of dense layers
2. Use a Gelu/relu activation function instead of tanh and do a sweep
3. Test effects of different number of parallel environments
4. Test effect of bigger/small minibatch multiple on learning rate
5. Test effect of reuse of data on learning speed. 

Extension ideas:
1. Apply to starcraft2 and atari
"""

import random
import time
from dataclasses import dataclass

import wandb
import hydra
import numpy as np
import torch
import torch.nn as nn

import gymnasium as gym
from torch.distributions.categorical import Categorical
from torch import optim

from omegaconf import DictConfig


# -------------------
# Utilities
# -------------------

def seed_everything(seed: int, torch_manual: bool):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = torch_manual


def make_env_factory(env_id: str, idx: int, capture_video: bool, run_name: str):
    def make_env(env_id: str, idx: int, capture_video: bool, run_name: str):
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        return env
    return make_env



def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_constant: float = 0.0):
    """
    We initialise MLP layers with orthogonal weights. Transformers use normal init N(0, 0.02)
    """
    nn.init.orthogonal_(layer.weights, std)
    nn.init.constant_(layer.bias, bias_constant)
    return layer


#------------------
# Model
#------------------

class Agent(nn.Module):
    def __init__(
        self,
        envs: gym.vector.VectorEnv,
        nrns_critic: list = [64,64],
        nrns_actor: list = [64,64],
        activation: str = "tanh"
        ):
        super().__init__()

        obs_dim = int(np.array(envs.single_observation_space.shape).prod())
        act_dim = int(envs.single_action_space.n)

        activation_dict = {
            "tanh": nn.Tanh,
            "relu": nn.ReLU,
            "leakyRelu": nn.LeakyReLU
        }

        # init critic
        critic_layers = []
        in_dim = obs_dim
        for out_dim in nrns_critic:
            critic_layers.append(layer_init(nn.Linear(in_dim, out_dim)))
            critic_layers.append(activation_dict[activation]())
            in_dim = out_dim
        critic_layers.append(layer_init(nn.Linear(in_dim, 1), std=1.0))
        self.critic = nn.Sequential(*critic_layers)

        # init actor
        # by using a small variance we keep all actions equal likely initially encouraging exploration
        actor_layers = []
        in_dim = obs_dim
        for out_dim in nrns_actor:
            actor_layers.append(layer_init(nn.Linear(in_dim, out_dim)))
            actor_layers.append(activation_dict[activation]())
            in_dim = out_dim
        actor_layers.append(layer_init(nn.Linear(in_dim, act_dim), std=0.01))
        self.actor = nn.Sequential(*actor_layers)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(x)
        probs = Categorical(logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)


# -----------------------------
# Rollout storage
# -----------------------------

@dataclass
class RolloutBuffer:
    """Stores one rollout of experience collected from parallel environments
    """
    obs: torch.Tensor
    actions: torch.Tensor
    logprobs: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    values: torch.Tensor

    # Makes the method pass the class itself not the class itself not the instance as the 
    # first argument.
    @classmethod
    def create(
        cls,
        collection_steps: int,
        num_envs: int,
        envs: gym.vector.VectorEnv,
        device: torch.device
    ) -> "RolloutBuffer":
        """Pre-allocate all storage tensors."""
        return cls(
            obs=torch.zeros((collection_steps, num_envs) + envs.single_observation_space.shape).to(device), # 128, 4, 4 for cartpole
            actions=torch.zeros((collection_steps, num_envs) + envs.single_action_space.shape).to(device), # 128, 4 for cartpole (binary actions)
            logprobs=torch.zeros(collection_steps, num_envs).to(device),
            rewards=torch.zeros(collection_steps, num_envs).to(device),
            dones=torch.zeros(collection_steps, num_envs).to(device),
            values=torch.zeros(collection_steps, num_envs).to(device)
        )

# --------------------------------
# Algorithm components
# --------------------------------
def collect_rollout(
    cfg,
    agent,
    envs, 
    collection_steps,
    buffer,
    next_obs,
    next_done,
    device
    ):
    for step in range(collection_steps):
        global_step += cfg.envs.num_envs
        buffer.obs[step] = next_obs
        buffer.dones[step] = next_done

        with torch.no_grad():
            action, logprob, _, value = agent.get_action_and_value(next_obs)

        buffer.values[step] = value.flatten()
        buffer.actions[step] = action
        buffer.logprobs[step] = logprob

        # Take step in game
        next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
        # termination => agent failure/success; truncation => max steps/timeout
        buffer.rewards[step] = torch.Tensor(reward).to(device).view(-1)
        next_done = np.logical_or(terminations, truncations)
        next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

        if "final_info" in infos: 
            for info in infos["final_info"]:
                if info and "episode" in info:
                    print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                    wandb.log({
                        "episodic_return": info["episode"]["r"],
                        "episodic_lenght": info["episode"]["l"]
                    }, global_step)

    return next_obs, next_done, global_step



def compute_gae(
    buffer: RolloutBuffer,
    agent: Agent,
    computation_steps: int,
    next_obs,
    next_done,
    gamma,
    gae_lambda):
    with torch.no_grad():
        advantages = torch.zeros_like(buffer.rewards)
        last_gae_lambda = 0

        for t in reversed(range(computation_steps)):
            if t == computation_steps - 1:
                nextvalues = agent.get_value(next_obs).reshape(1, -1)
                nextnonterminal = 1.0 - next_done
            else:
                nextvalues = buffer.values[t + 1]
                nextnonterminal = 1.0 - buffer.dones[t + 1]

            # delta_t = r_t + gamma * v_(t+1) - v_t
            delta = buffer.rewards[t] + gamma * nextvalues * nextnonterminal - buffer.values[t]
            # Mathematical: A_t = sum_over_l((gamma * lambda)^l * delta_{t+l}
            # Recursive: A_t = delta + gamma * lambda * A_{t+1}
            advantages[t] = last_gae_lambda = delta + gamma * gae_lambda * nextnonterminal * last_gae_lambda

        rewards = advantages + buffer.values 

        return rewards, advantages


def update_policy(
    agent: Agent,
    optimizer: optim.Adam,
    buffer: RolloutBuffer,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    envs: gym.vector.VectorEnv,
    cfg: DictConfig
):
    """
    Run multiple epochs of minibatch PPO updates on the collected rollout.

    Returns a dict of training metrics.
    """
    # Flatten the batch
    b_obs = buffer.obs.reshape((-1,) + envs.single_observation_space.shape)
    b_actions = buffer.actions.reshape((-1), envs.single_action_space)
    b_logprobs = buffer.logprobs.reshape(-1)
    b_values = buffer.returns.reshape(-1)
    b_advantages = advantages.reshape(-1)
    b_returns = returns.reshape(-1)

    # Optimising the policy
    b_inds = np.arange(cfg.algo.batch_size)
    clipfracs = []

    for epoch in range(cfg.algo.update_epochs):
        np.random.shuffle(b_inds)
        for start in range(0, cfg.algo.batch_size, cfg.algo.minibatch_size):
            end = start + cfg.algo.minibatch_size
            mb_inds = b_inds[start:end]
            _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                b_obs[mb_inds], b_actions.long()[mb_inds]
            )
            logratio = newlogprob - b_logprobs[mb_inds]
            ratio = logratio.exp() # converts to new/old probability ratio

            with torch.no_grad():
                old_approx_kl = (-logratio).mean()
                # kl_approx = (r-1) - log(r)
                approx_kl = ((ratio - 1) - logratio).mean()
                clipfracs += [((ratio - 1).abs() > cfg.algo.clip_coef).float().mean().item()]

            mb_advantages = b_advantages[mb_inds]
            # Policy Loss
            # If the new policy updates into the direction of the advantage, then
            # we limit the update by clipping it. If the gradient is in a direction opposed
            # to the advantage we allow full gradient update.
            # Importantly: Clipping = No gradient.
            pg_loss1 = -mb_advantages * ratio
            pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - cfg.algo.clip_coef, 1 + cfg.algo.clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()


            # Value loss
            # The old value serves as an anchor that's why ???
            newvalue = newvalue.view(-1)
            if cfg.algo.clip_vloss:
                v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                v_clipped = b_values[mb_inds] + torch.clamp(
                    newvalue - b_values[mb_inds],
                    -cfg.algo.clip_coef,
                    cfg.algo.clip_coef
                )
                v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                v_loss = 0.5 * v_loss_max.mean()
            else:
                v_loss = ((newvalue - b_returns[mb_inds]) ** 2).mean()

            # entropy loss
            entropy_loss = entropy.mean()
            loss = pg_loss + cfg.algo.vf_coef * v_loss + cfg.algo.ent_coef * entropy_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), cfg.algo.max_grad_norm)
            optimizer.step()
        
        # If KL-divergence is too big we skip updating the networks and collect new data again
        if cfg.algo.target_kl is not None and approx_kl > cfg.algo.target_kl:
            break
    
    # Compute explained variance
    y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
    var_y = np.var(y_true)
    explained_var = np.nan if var_y == 0 else 1 - np.var(y_true, y_pred) / var_y

    return {
        "value_loss": v_loss.item(),
        "policy_loss": pg_loss.item(),
        "entropy_loss": entropy_loss.item(),
        "old_approx_kl": approx_kl.item(),
        "clipfrac": np.mean(clipfracs),
        "explained_variance": explained_var,
    }