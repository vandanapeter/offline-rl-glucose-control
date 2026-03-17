import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import trange

from env.t1d_env import make_env
from models.ppo_rnn import PPORNNConfig, PPORNNAgent

def rollout(env, agent, max_steps=500):
    obs, _ = env.reset()
    h = None
    obs_buf, act_buf, rew_buf, logp_buf, val_buf = [], [], [], [], []
    for _ in range(max_steps):
        action, logp, value, h = agent.act(obs, h)
        next_obs, reward, terminated, truncated, info = env.step(action)
        obs_buf.append(obs.copy())
        act_buf.append(action.copy())
        rew_buf.append(reward)
        logp_buf.append(logp)
        val_buf.append(value)
        obs = next_obs
        if terminated or truncated:
            break
    return {
        "obs": np.array(obs_buf, dtype=np.float32),
        "act": np.array(act_buf, dtype=np.float32),
        "rew": np.array(rew_buf, dtype=np.float32),
        "logp": np.array(logp_buf, dtype=np.float32),
        "val": np.array(val_buf, dtype=np.float32),
    }

def compute_gae(traj, gamma, lam):
    rew = traj["rew"]
    val = traj["val"]
    T = len(rew)
    adv = np.zeros_like(rew)
    lastgaelam = 0
    for t in reversed(range(T)):
        if t == T - 1:
            nextnonterminal = 0.0
            nextvalue = 0.0
        else:
            nextnonterminal = 1.0
            nextvalue = val[t + 1]
        delta = rew[t] + gamma * nextvalue * nextnonterminal - val[t]
        adv[t] = lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
    ret = adv + val
    traj["adv"] = adv
    traj["ret"] = ret

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--out", type=str, default="data/trajectories_ppo.csv")
    parser.add_argument("--model_out", type=str, default="models/ppo_rnn_model.pt")
    args = parser.parse_args()

    env = make_env(seed=0)
    cfg = PPORNNConfig(obs_dim=env.observation_space.shape[0], act_dim=env.action_space.shape[0])
    agent = PPORNNAgent(cfg)

    all_rows = []
    for ep in trange(args.episodes, desc="PPO-RNN episodes"):
        traj = rollout(env, agent, max_steps=args.max_steps)
        compute_gae(traj, cfg.gamma, cfg.lam)
        agent.update([traj])

        for t in range(len(traj["rew"])):
            bg = float(traj["obs"][t][0])
            all_rows.append({
                "bg": bg,
                "action": float(traj["act"][t][0]),
                "reward": float(traj["rew"][t]),
                "terminal": False,
                "timeout": False,
            })

    df = pd.DataFrame(all_rows)
    os.makedirs("data", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Saved PPO trajectories to {args.out}")
    
    # Save trained model
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    torch.save(agent.net.state_dict(), args.model_out)
    print(f"Saved PPO-RNN model weights to {args.model_out}")
    
    # Save config for reproducibility
    config_path = args.model_out.replace('.pt', '_config.pt')
    torch.save(cfg, config_path)
    print(f"Saved model config to {config_path}")

if __name__ == "__main__":
    import os
    main()
