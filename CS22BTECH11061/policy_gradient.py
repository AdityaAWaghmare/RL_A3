
"""
Policy Gradient (REINFORCE) with optional reward-to-go and advantage normalization.
Automatically saves learning curve plots.
"""

import argparse
import os
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from tqdm import tqdm
import matplotlib.pyplot as plt

device = torch.device("cpu") # Faster for simple model architecture

class PolicyNetwork(nn.Module):
    def __init__(self, state_size, action_size, hidden_sizes=(64, 64)):
        super().__init__()
        layers = []
        input_dim = state_size
        for h in hidden_sizes:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.ReLU())
            input_dim = h
        layers.append(nn.Linear(input_dim, action_size))
        self.logits = nn.Sequential(*layers)

    def forward(self, states):
        logits = self.logits(states)
        return torch.softmax(logits, dim=-1)

class PolicyGradientAgent:
    def __init__(self, env_name, hidden_sizes, lr, gamma, reward_to_go, adv_norm, batch_size, iterations):
        self.env = gym.make(env_name)
        self.state_size = self.env.observation_space.shape[0]
        self.action_size = self.env.action_space.n
        self.policy = PolicyNetwork(self.state_size, self.action_size, hidden_sizes).to(device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.gamma = gamma
        self.reward_to_go = reward_to_go
        self.adv_norm = adv_norm
        self.batch_size = batch_size
        self.iterations = iterations

    def _compute_returns(self, rewards):
        T = len(rewards)
        returns = np.zeros(T, dtype=np.float32)
        if self.reward_to_go:
            running = 0.0
            for t in reversed(range(T)):
                running = rewards[t] + self.gamma * running
                returns[t] = running
        else:
            G = sum((self.gamma ** t) * rewards[t] for t in range(T))
            returns[:] = G
        return returns

    def collect_episodes(self):
        all_states, all_actions, all_returns = [], [], []
        ep_returns = []
        for ep in range(self.batch_size):
            states, actions, rewards = [], [], []
            obs, _ = self.env.reset()
            done = False
            while not done:
                state_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    probs = self.policy(state_tensor).squeeze(0)
                dist = Categorical(probs)
                action = dist.sample().item()
                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                states.append(obs)
                actions.append(action)
                rewards.append(reward)
                obs = next_obs
            returns = self._compute_returns(rewards)
            all_states.extend(states)
            all_actions.extend(actions)
            all_returns.extend(returns.tolist())
            ep_returns.append(sum(rewards))
        return (
            np.array(all_states, dtype=np.float32),
            np.array(all_actions, dtype=np.int64),
            np.array(all_returns, dtype=np.float32),
            ep_returns,
        )

    def train(self):
        avg_rewards_history = []
        pbar = tqdm(range(1, self.iterations + 1), desc="Training")
        for it in pbar:
            states_np, actions_np, returns_np, ep_returns = self.collect_episodes()

            # simple baseline = mean return
            baseline = returns_np.mean()
            advantages = returns_np - baseline

            if self.adv_norm:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            states = torch.tensor(states_np, dtype=torch.float32, device=device)
            actions = torch.tensor(actions_np, dtype=torch.int64, device=device)
            advantages = torch.tensor(advantages, dtype=torch.float32, device=device)

            probs = self.policy(states)
            dist = Categorical(probs)
            log_probs = dist.log_prob(actions)

            loss = -(log_probs * advantages).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            avg_reward = float(np.mean(ep_returns))
            avg_rewards_history.append(avg_reward)
            pbar.set_postfix({"AvgEpReturn": f"{avg_reward:.2f}"})

        return avg_rewards_history

def save_plot(avg_rewards, args):
    save_path = os.path.join(args.save_dir, f"{args.env}")
    os.makedirs(save_path, exist_ok=True)

    rtg_flag = "rtg" if args.reward_to_go else "no_rtg"
    adv_flag = "advnorm" if args.adv_norm else "no_advnorm"
    fname = f"{rtg_flag}_{adv_flag}_batch{args.batch_size}_iters{args.iterations}.png"
    fpath = os.path.join(save_path, fname)

    plt.figure(figsize=(8, 5))
    plt.plot(avg_rewards, label="Average Return per Iteration")
    plt.xlabel("Iterations")
    plt.ylabel("Average Episode Return")
    plt.title(f"{args.env} | {rtg_flag}, {adv_flag}, batch={args.batch_size}, iters={args.iterations}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(fpath)
    print(f"Plot saved to {fpath}")

    if args.show_plot:
        plt.show()
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="CartPole-v0")
    parser.add_argument("--hidden_sizes", type=int, nargs="+", default=[64, 64])
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--reward_to_go", action="store_true")
    parser.add_argument("--adv_norm", action="store_true", help="Use advantage normalization")
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--save_dir", type=str, default="plots", help="Directory to save plots")
    parser.add_argument("--show_plot", action="store_true", help="Display plots interactively")
    args = parser.parse_args()

    agent = PolicyGradientAgent(
        env_name=args.env,
        hidden_sizes=tuple(args.hidden_sizes),
        lr=args.lr,
        gamma=args.gamma,
        reward_to_go=args.reward_to_go,
        adv_norm=args.adv_norm,
        batch_size=args.batch_size,
        iterations=args.iterations,
    )

    avg_rewards = agent.train()
    save_plot(avg_rewards, args)

if __name__ == "__main__":
    main()
