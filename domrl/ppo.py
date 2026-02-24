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

import warnings

# Suppress tensorboard deprecation warnings if needed
warnings.filterwarnings("ignore", category=DeprecationWarning, module="tensorboard")

import os
import random
import time
import wandb
import hydra
from omegaconf import DictConfig, OmegaConf

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.distributions.categorical import Categorical

from dotenv import load_dotenv
load_dotenv()

def make_env_factory(env_id, idx, capture_video, run_name):
    """
    We want to create a dynamic function to create an environment because we will later 
    spawn multiple environments to run them in parallel. 
    We use rgb_array to capture images to save videos to wandb. We'd also need this if we were to 
    feed them into a CNN architecture.
    """
    def create_env():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        # This helps
        env = gym.wrappers.RecordEpisodeStatistics(env)
        return env
    
    return create_env


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    """
    PPO is sensitive to initialisation. We initialise orthogoal weights and scale them by sqrt(2) 

    Makes sense for MLPs with Relu activations.
    Transformers used scaled normal initialisation N(0,0.02) 
    """
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(
        self,
        envs: gym.vector.VectorEnv,
        nrns_critic: list[int] = [64, 64],
        nrns_actor: list[int] = [64, 64],
        activation: str = "tanh"
    ):
        super().__init__()

        activation_dict = {
            "tanh": nn.Tanh,
            "relu": nn.ReLU,
            "leakyRelu": nn.LeakyReLU

        }

        self.critic = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), nrns_critic[0])),
            activation_dict[activation](),
            layer_init(nn.Linear(nrns_critic[0], nrns_critic[1])),
            activation_dict[activation](),
            # we set std. to 1.0 because there's no activation after and we want values to be smaller (conservative) initially
            layer_init(nn.Linear(nrns_critic[1], 1), std=1.0),
        )

        self.actor = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), nrns_actor[0])),
            activation_dict[activation](),
            layer_init(nn.Linear(nrns_actor[0], nrns_actor[1])),
            activation_dict[activation](),
            layer_init(nn.Linear(nrns_actor[1], envs.single_action_space.n), std=0.01)
        )

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)


@hydra.main(version_base=None, config_path="../dom_configs", config_name="base")
def train(cfg: DictConfig):
    # print(OmegaConf.to_yaml(cfg))
    # print(cfg.algo.total_timesteps)
    if cfg.logging.track:
        wandb.init(
            project=cfg.logging.wandb_project_name,
            entity=cfg.logging.wandb_entity,
            config=OmegaConf.to_container(cfg, resolve=True),
            name=cfg.exp.name,
            save_code=True
        )
    random.seed(cfg.exp.seed)
    np.random.seed(cfg.exp.seed)
    torch.manual_seed(cfg.exp.seed)
    torch.backends.cudnn.deterministic = cfg.exp.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and cfg.exp.cuda else "cpu")
    envs = gym.vector.SyncVectorEnv(
        [make_env_factory(cfg.env.id, i, cfg.logging.capture_video, cfg.exp.name) for i in range(cfg.env.num_envs)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "Only discrete action space is supported"
    agent = Agent(envs).to(device)
    # PPO uses larger epsilon (from original PPO paper). 
    # Epsilon is used in the denominator of the update calculation
    #    update = lr * gradient / (sqrt(variance) + epsilon)
    # Larger epsilon => More conservative updates
    optimizer = optim.Adam(agent.parameters(), lr=cfg.algo.lr, eps=1e-5)
   
    
    # I feel like I'd rather want to set batch size than num_steps
    # batch_size -> How many transitions do I collect before updating algo
    # num_minibatches -> How many minibatches do i split my batch_size into
    # minibatch_size -> How big is a batch I use to calculate one update
    # num_iterations / num_collect_train_cycles -> How many collect-train-cycles do I do
    num_collect_train_cycles = int(cfg.algo.total_timesteps // cfg.algo.batch_size)
    collection_steps = int(cfg.algo.batch_size // cfg.env.num_envs)

    # Storage setup
    obs = torch.zeros((collection_steps, cfg.env.num_envs) + envs.single_observation_space.shape).to(device) # 128, 4, 4 (for cartpole)
    actions = torch.zeros((collection_steps, cfg.env.num_envs) + envs.single_action_space.shape).to(device) # 128,4 (for cartpole, bcs cartpole actions are binary and hence action space is () )
    logprobs = torch.zeros((collection_steps, cfg.env.num_envs)).to(device)
    rewards = torch.zeros((collection_steps, cfg.env.num_envs)).to(device)
    dones = torch.zeros((collection_steps, cfg.env.num_envs)).to(device)
    values = torch.zeros((collection_steps, cfg.env.num_envs)).to(device)

    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=cfg.exp.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(cfg.env.num_envs).to(device)


    for iteration in range(1, num_collect_train_cycles):
        # Annealing the lr 
        if cfg.algo.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / num_collect_train_cycles
            optimizer.param_groups[0]["lr"] = frac * cfg.algo.lr

        # Collect a batch of data. 
        for step in range(0, collection_steps):
            global_step += cfg.env.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # We're collecting data here, not training, so no grad
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # Take a step in the game
            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            # termination => Episoide ended naturally; truncation => max steps reached/timeout
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1) # .view(-1) converts (4,1) to (4,) shape
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info and "episode" in info:
                        print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                        if cfg.logging.track:
                            wandb.log({
                                "episodic_return": info["episode"]["r"],
                                "episodic_length": info["episode"]["l"]
                            }, global_step)
            
        # Generalised Advantage Estimation
        with torch.no_grad():
            advantages = torch.zeros_like(rewards).to(device)
            last_gae_lambda = 0

            for t in reversed(range(collection_steps)):
                if t == collection_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    # Get the value estimate of the final value
                    nextvalues = agent.get_value(next_obs).reshape(1, -1) # Shape: (1, 4)  → [[1, 2, 3, 4]] (2D row vector)
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
 
                # δ_t = r_t + γ * V(s_t+1) - V(s_t)
                delta = rewards[t] + cfg.algo.gamma * nextvalues * nextnonterminal - values[t]
                # Mathematical Form:  A_t = Σ_{l=0}^{∞} (γλ)^l * δ_{t+l}
                # Recursive Form:     A_t = δ_t + γλ * A_{t+1}
                advantages[t] = last_gae_lambda = delta + cfg.algo.gamma * cfg.algo.gae_lambda * nextnonterminal * last_gae_lambda
            # Q(s,a) = A(a,s) + V(s) -> Q(a,s) is the target we want to predict
            returns = advantages + values

        # Flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimising the policy
        b_inds = np.arange(cfg.algo.batch_size)
        clipfracs = []
        for epoch in range(cfg.algo.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, cfg.algo.batch_size, cfg.algo.minibatch_size):
                end = start + cfg.algo.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions.long()[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                # r = p(x) / q(x)
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    # we just calculate this for logging purposes
                    old_approx_kl = (-logratio).mean()
                    # kl_approx ​= (r−1) − log(r)
                    approx_kl = ((ratio - 1) - logratio).mean()
                    # we just want to see for how many cases we get a clipping
                    clipfracs += [((ratio-1).abs() > cfg.algo.clip_coef).float().mean().item()]
                
                mb_advantages = b_advantages[mb_inds]
                # The absolute magnitude of the advantage doesn't tell us much
                # because the advantage depends on the environment reward scale
                if cfg.algo.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                # If the old policy's action was good (positive advantage) and the 
                # new policy prefers the same action more than our clipping ratio, 
                # then we prevent gradients for this value flowing through the
                # new policy
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1-cfg.algo.clip_coef, 1+cfg.algo.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                # In the clipped case the old value estimates serve as an anchor because 
                # we don't want to make too big updates. We can only change the value 
                # function estimate by x% from the old value. As with the policy updates,
                # the clipping only becomes active when the gradient moves excesssively
                # in the right direction.
                # When clipping is activated then we the value function receives no update.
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
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()
                
                # entropy loss
                entropy_loss = entropy.mean()
                loss = pg_loss - cfg.algo.ent_coef * entropy_loss + cfg.algo.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.algo.max_grad_norm)
                optimizer.step()
            
            # If KL-divergence is too big we skip updating the networks and collect new 
            # data again.
            if cfg.algo.target_kl is not None and approx_kl > cfg.algo.target_kl:
                break
        
        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        if cfg.logging.track:
            wandb.log({
                "learning_rate": optimizer.param_groups[0]["lr"],
                "value_loss": v_loss.item(),
                "policy_loss": pg_loss.item(),
                "entropy_loss": entropy_loss.item(),
                "old_approx_kl": old_approx_kl.item(),
                "approx_kl": approx_kl.item(),
                "clipfrac": np.mean(clipfracs),
                "explained_variance": explained_var,
                "SPS": int(global_step / (time.time() - start_time))
            }, global_step)
        print(f"SPS: {int(global_step / (time.time() - start_time))}")
    
    envs.close()
    wandb.finish()





if __name__ == "__main__":
    train()