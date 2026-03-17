import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
from tqdm import trange
from collections import deque

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.t1d_env import make_env
from models.pid_if import PIDIFController
from models.ppo_rnn import PPORNNConfig, PPORNNAgent
from models.decision_transformer import DTConfig, DecisionTransformer
from models.trajectory_transformer import TTConfig, TrajectoryTransformer
from utils.metrics import time_in_ranges, clarke_risk_index

class DTInferenceWrapper:
    """Inference wrapper for Decision Transformer."""
    def __init__(self, model, device, context_len=20, target_return=100.0):
        self.model = model
        self.device = device
        self.context_len = context_len
        self.target_return = target_return
        
        # History buffers
        self.bg_history = deque(maxlen=context_len)
        self.action_history = deque(maxlen=context_len)
        self.return_history = deque(maxlen=context_len)
        self.reset()
    
    def reset(self):
        self.bg_history.clear()
        self.action_history.clear()
        self.return_history.clear()
        self.cumulative_reward = 0.0
    
    def act(self, bg_obs, reward=0.0):
        self.cumulative_reward += reward
        
        # Add current observation
        current_bg = float(bg_obs[0])
        self.bg_history.append(current_bg)
        
        # Calculate return-to-go (simplified: use target return minus cumulative)
        rtg = max(0.0, self.target_return - self.cumulative_reward)
        self.return_history.append(rtg)
        
        # For first step, use dummy action and return it
        if len(self.action_history) == 0:
            dummy_action = 0.1  # Small insulin dose as default
            self.action_history.append(dummy_action)
            return np.array([dummy_action])
        
        # Ensure all sequences have same length
        seq_len = min(len(self.bg_history), len(self.return_history), len(self.action_history))
        
        if seq_len == 0:
            return np.array([0.1])
        
        # Get the sequences (truncate to same length)
        bg_seq = list(self.bg_history)[-seq_len:]
        rtg_seq = list(self.return_history)[-seq_len:]
        act_seq = list(self.action_history)[-seq_len:]
        
        # Pad to context_len if needed
        if seq_len < self.context_len:
            pad_len = self.context_len - seq_len
            bg_seq = [bg_seq[0]] * pad_len + bg_seq
            rtg_seq = [rtg_seq[0]] * pad_len + rtg_seq
            act_seq = [act_seq[0]] * pad_len + act_seq
        else:
            # Truncate to context_len
            bg_seq = bg_seq[-self.context_len:]
            rtg_seq = rtg_seq[-self.context_len:]
            act_seq = act_seq[-self.context_len:]
        
        # Convert to tensors
        rtg_tensor = torch.tensor(rtg_seq, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(-1)
        bg_tensor = torch.tensor(bg_seq, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(-1)
        act_tensor = torch.tensor(act_seq, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(-1)
        
        # Get prediction for last timestep
        with torch.no_grad():
            pred_actions = self.model(rtg_tensor, bg_tensor, act_tensor)
            action = float(pred_actions[0, -1, 0])  # Last timestep, first action dim
        
        # Clip to action space
        action = np.clip(action, 0.0, 1.0)
        
        # Add predicted action to history for next step
        self.action_history.append(action)
        
        return np.array([action])


class TTInferenceWrapper:
    """Inference wrapper for Trajectory Transformer."""
    def __init__(self, model, device, context_len=20):
        self.model = model
        self.device = device
        self.context_len = context_len
        
        # History buffers
        self.bg_history = deque(maxlen=context_len)
        self.action_history = deque(maxlen=context_len)
        self.reward_history = deque(maxlen=context_len)
        self.reset()
    
    def reset(self):
        self.bg_history.clear()
        self.action_history.clear() 
        self.reward_history.clear()
    
    def act(self, bg_obs, reward=0.0):
        # Add current observation and reward
        current_bg = float(bg_obs[0])
        self.bg_history.append(current_bg)
        self.reward_history.append(reward)
        
        # For first step, use dummy action and return it
        if len(self.action_history) == 0:
            dummy_action = 0.1
            self.action_history.append(dummy_action)
            return np.array([dummy_action])
        
        # Ensure all sequences have same length
        seq_len = min(len(self.bg_history), len(self.reward_history), len(self.action_history))
        
        if seq_len == 0:
            return np.array([0.1])
            
        # Get sequences (truncate to same length)
        bg_seq = list(self.bg_history)[-seq_len:]
        rew_seq = list(self.reward_history)[-seq_len:]
        act_seq = list(self.action_history)[-seq_len:]
        
        # Pad to context_len if needed
        if seq_len < self.context_len:
            pad_len = self.context_len - seq_len
            bg_seq = [bg_seq[0]] * pad_len + bg_seq
            rew_seq = [rew_seq[0]] * pad_len + rew_seq
            act_seq = [act_seq[0]] * pad_len + act_seq
        else:
            # Truncate to context_len
            bg_seq = bg_seq[-self.context_len:]
            rew_seq = rew_seq[-self.context_len:]
            act_seq = act_seq[-self.context_len:]
        
        # Convert to tensors
        bg_tensor = torch.tensor(bg_seq, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(-1)
        act_tensor = torch.tensor(act_seq, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(-1)
        rew_tensor = torch.tensor(rew_seq, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(-1)
        
        # Get prediction for last timestep
        with torch.no_grad():
            pred_actions = self.model(bg_tensor, act_tensor, rew_tensor)
            action = float(pred_actions[0, -1, 0])  # Last timestep, first action dim
        
        # Clip to action space
        action = np.clip(action, 0.0, 1.0)
        
        # Add predicted action to history
        self.action_history.append(action)
        
        return np.array([action])


def run_episode(env, policy, max_steps=500):
    obs, _ = env.reset()
    bg_hist = []
    insulin_hist = []
    total_reward = 0.0
    prev_reward = 0.0

    state_policy = policy.get("state", None)
    
    # Reset inference wrappers if needed
    if policy["type"] == "dt" and "wrapper" in policy:
        policy["wrapper"].reset()
    elif policy["type"] == "tt" and "wrapper" in policy:
        policy["wrapper"].reset()

    for t in range(max_steps):
        bg = float(obs[0])
        
        if policy["type"] == "pid":
            a = policy["controller"].act(bg)
        elif policy["type"] == "random":
            a = env.action_space.sample()[0]
        elif policy["type"] == "ppo_rnn":
            a_arr, logp, val, state_policy = policy["agent"].act(obs, state_policy)
            a = float(a_arr[0])
        elif policy["type"] == "dt":
            if "wrapper" in policy:
                a_arr = policy["wrapper"].act(obs, prev_reward)
                a = float(a_arr[0])
            else:
                # Fallback if no wrapper
                a = np.clip((bg - 112.5) / 200.0, 0.0, 1.0)
        elif policy["type"] == "tt":
            if "wrapper" in policy:
                a_arr = policy["wrapper"].act(obs, prev_reward)
                a = float(a_arr[0])
            else:
                # Fallback if no wrapper
                a = np.clip((bg - 112.5) / 200.0, 0.0, 1.0)
        else:
            a = np.clip((bg - 112.5) / 200.0, 0.0, 1.0)

        next_obs, r, terminated, truncated, info = env.step(np.array([a], dtype=np.float32))
        bg_hist.append(bg)
        insulin_hist.append(a)
        total_reward += r
        prev_reward = r
        obs = next_obs
        
        if terminated or truncated:
            break

    return {
        "bg": np.array(bg_hist, dtype=np.float32),
        "insulin": np.array(insulin_hist, dtype=np.float32),
        "total_reward": total_reward,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", type=str, choices=["pid", "ppo_rnn", "dt", "tt", "random"], default="pid")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--results_out", type=str, default="results/results.csv")
    parser.add_argument("--device", type=str, default="cpu")
    
    # Model loading arguments
    parser.add_argument("--dt_model", type=str, help="Path to Decision Transformer model weights (.pt file)")
    parser.add_argument("--tt_model", type=str, help="Path to Trajectory Transformer model weights (.pt file)")
    parser.add_argument("--ppo_model", type=str, help="Path to PPO-RNN model weights (.pt file)")
    
    # Model configuration arguments
    parser.add_argument("--context_len", type=int, default=20, help="Context length for transformer models")
    parser.add_argument("--target_return", type=float, default=100.0, help="Target return for Decision Transformer")
    
    args = parser.parse_args()

    env = make_env(seed=0)
    device = torch.device(args.device)

    if args.controller == "pid":
        ctrl = PIDIFController()
        ctrl.reset()
        policy = {"type": "pid", "controller": ctrl}
        
    elif args.controller == "ppo_rnn":
        cfg = PPORNNConfig(
            obs_dim=env.observation_space.shape[0], 
            act_dim=env.action_space.shape[0], 
            device=args.device
        )
        agent = PPORNNAgent(cfg)
        
        # Load model weights if provided
        if args.ppo_model and os.path.exists(args.ppo_model):
            print(f"Loading PPO-RNN weights from {args.ppo_model}")
            agent.net.load_state_dict(torch.load(args.ppo_model, map_location=device))
            agent.net.eval()
        else:
            print("Warning: No PPO model weights provided or file not found. Using random initialization.")
            
        policy = {"type": "ppo_rnn", "agent": agent, "state": None}
        
    elif args.controller == "dt":
        cfg = DTConfig(
            obs_dim=env.observation_space.shape[0],
            act_dim=env.action_space.shape[0], 
            context_len=args.context_len,
            device=args.device
        )
        model = DecisionTransformer(cfg).to(device)
        
        # Load model weights if provided
        if args.dt_model and os.path.exists(args.dt_model):
            print(f"Loading Decision Transformer weights from {args.dt_model}")
            model.load_state_dict(torch.load(args.dt_model, map_location=device))
            model.eval()
            
            # Create inference wrapper
            wrapper = DTInferenceWrapper(
                model=model, 
                device=device, 
                context_len=args.context_len,
                target_return=args.target_return
            )
            policy = {"type": "dt", "model": model, "wrapper": wrapper}
        else:
            print("Warning: No DT model weights provided or file not found. Using random initialization.")
            policy = {"type": "dt", "model": model}
            
    elif args.controller == "tt":
        cfg = TTConfig(
            obs_dim=env.observation_space.shape[0],
            act_dim=env.action_space.shape[0],
            context_len=args.context_len, 
            device=args.device
        )
        model = TrajectoryTransformer(cfg).to(device)
        
        # Load model weights if provided
        if args.tt_model and os.path.exists(args.tt_model):
            print(f"Loading Trajectory Transformer weights from {args.tt_model}")
            model.load_state_dict(torch.load(args.tt_model, map_location=device))
            model.eval()
            
            # Create inference wrapper
            wrapper = TTInferenceWrapper(
                model=model,
                device=device, 
                context_len=args.context_len
            )
            policy = {"type": "tt", "model": model, "wrapper": wrapper}
        else:
            print("Warning: No TT model weights provided or file not found. Using random initialization.")
            policy = {"type": "tt", "model": model}
            
    else:
        policy = {"type": "random"}

    all_rows = []
    for ep in trange(args.episodes, desc=f"Eval {args.controller}"):
        ep_res = run_episode(env, policy, max_steps=args.max_steps)
        tir = time_in_ranges(ep_res["bg"])
        risk = clarke_risk_index(ep_res["bg"])
        row = {
            "episode": ep,
            "total_reward": ep_res["total_reward"],
            "risk_index": risk,
            **{f"tir_{k}": v for k, v in tir.items()},
        }
        all_rows.append(row)

    df = pd.DataFrame(all_rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv(args.results_out, index=False)
    print(df.describe())
    print(f"Saved results to {args.results_out}")

if __name__ == "__main__":
    main()
