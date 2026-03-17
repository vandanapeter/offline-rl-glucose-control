import argparse
import os
import numpy as np
import pandas as pd
from tqdm import trange

from env.t1d_env import make_env
from models.pid_if import PIDIFController

def run_pid(env, episodes=5, max_steps=500, out_path="data/trajectories_pid.csv"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ctrl = PIDIFController()
    all_rows = []

    for ep in trange(episodes, desc="PID episodes"):
        ctrl.reset()
        obs, _ = env.reset()
        for t in range(max_steps):
            bg = float(obs[0])
            action = ctrl.act(bg)
            next_obs, reward, terminated, truncated, info = env.step(np.array([action], dtype=np.float32))
            all_rows.append({
                "episode": ep,
                "timestep": t,
                "bg": bg,
                "action": float(action),
                "reward": float(reward),
                "terminal": bool(terminated),
                "timeout": bool(truncated),
            })
            obs = next_obs
            if terminated or truncated:
                break

    df = pd.DataFrame(all_rows)
    df.to_csv(out_path, index=False)
    print(f"Saved PID trajectories to {out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", type=str, choices=["pid"], default="pid")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max_steps", type=int, default=500)
    args = parser.parse_args()

    env = make_env(seed=0)
    if args.controller == "pid":
        run_pid(env, episodes=args.episodes, max_steps=args.max_steps)

if __name__ == "__main__":
    main()
