"""
Optuna-based Hyperparameter Tuning for Offline RL Models

Implements automated hyperparameter optimization for:
- Decision Transformer (DT)
- Trajectory Transformer (TT)
- PID-IF Controller gains
- Reward function parameters

Usage:
    python training/optuna_tuning.py --model dt --dataset data/trajectories_ppo.csv --n_trials 50
    python training/optuna_tuning.py --model tt --dataset data/trajectories_ppo.csv --n_trials 50
    python training/optuna_tuning.py --model pid --n_trials 30
    python training/optuna_tuning.py --model reward --dataset data/trajectories_ppo.csv --n_trials 20
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Any, Optional
import optuna
from optuna.trial import Trial
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.t1d_env import make_env
from models.decision_transformer import DTConfig, DecisionTransformer
from models.trajectory_transformer import TTConfig, TrajectoryTransformer
from models.pid_if import PIDIFParams, PIDIFController
from utils.metrics import time_in_ranges, clarke_risk_index
from utils.reward_functions import bg_reward


# ============================================================================
# Dataset Classes
# ============================================================================

class DTDataset(Dataset):
    """Dataset for Decision Transformer training."""
    
    def __init__(self, df: pd.DataFrame, context_len: int = 20):
        self.df = df.reset_index(drop=True)
        self.context_len = context_len
        self.bg = self.df["bg"].values.astype(np.float32)
        self.actions = self.df["action"].values.astype(np.float32)
        self.rewards = self.df["reward"].values.astype(np.float32)
        self.returns_to_go = np.flip(np.cumsum(np.flip(self.rewards))).copy().astype(np.float32)

    def __len__(self):
        return max(len(self.bg) - self.context_len, 1)

    def __getitem__(self, idx):
        s, e = idx, idx + self.context_len
        return (
            self.bg[s:e].copy().reshape(-1, 1),
            self.actions[s:e].copy().reshape(-1, 1),
            self.returns_to_go[s:e].copy().reshape(-1, 1),
        )


class TTDataset(Dataset):
    """Dataset for Trajectory Transformer training."""
    
    def __init__(self, df: pd.DataFrame, context_len: int = 20):
        self.df = df.reset_index(drop=True)
        self.context_len = context_len
        self.bg = self.df["bg"].values.astype(np.float32)
        self.actions = self.df["action"].values.astype(np.float32)
        self.rewards = self.df["reward"].values.astype(np.float32)

    def __len__(self):
        return max(len(self.bg) - self.context_len, 1)

    def __getitem__(self, idx):
        s, e = idx, idx + self.context_len
        return (
            self.bg[s:e].copy().reshape(-1, 1),
            self.actions[s:e].copy().reshape(-1, 1),
            self.rewards[s:e].copy().reshape(-1, 1),
        )


# ============================================================================
# Decision Transformer Tuning
# ============================================================================

def train_dt_with_config(
    dataset_path: str,
    d_model: int,
    n_heads: int,
    n_layers: int,
    context_len: int,
    dropout: float,
    lr: float,
    batch_size: int,
    epochs: int,
    device: str = "cpu"
) -> float:
    """Train DT with specific hyperparameters and return validation loss."""
    
    df = pd.read_csv(dataset_path)
    
    # Split into train/val
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]
    
    train_ds = DTDataset(train_df, context_len=context_len)
    val_ds = DTDataset(val_df, context_len=context_len)
    
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    cfg = DTConfig(
        obs_dim=1,
        act_dim=1,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        context_len=context_len,
        dropout=dropout,
        device=device,
    )
    
    model = DecisionTransformer(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Training
        model.train()
        for bg, act, rtg in train_dl:
            bg, act, rtg = bg.to(device), act.to(device), rtg.to(device)
            pred_act = model(rtg, bg, act)
            loss = criterion(pred_act, act)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for bg, act, rtg in val_dl:
                bg, act, rtg = bg.to(device), act.to(device), rtg.to(device)
                pred_act = model(rtg, bg, act)
                val_loss = criterion(pred_act, act)
                val_losses.append(val_loss.item())
        
        avg_val_loss = np.mean(val_losses)
        best_val_loss = min(best_val_loss, avg_val_loss)
    
    return best_val_loss


def objective_dt(trial: Trial, dataset_path: str, device: str = "cpu") -> float:
    """Optuna objective function for Decision Transformer."""
    
    # Hyperparameters to tune
    d_model = trial.suggest_categorical("d_model", [32, 64, 128, 256])
    n_heads = trial.suggest_categorical("n_heads", [2, 4, 8])
    n_layers = trial.suggest_int("n_layers", 1, 6)
    context_len = trial.suggest_categorical("context_len", [10, 20, 30, 50])
    dropout = trial.suggest_float("dropout", 0.0, 0.3)
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
    
    # Ensure n_heads divides d_model
    while d_model % n_heads != 0:
        n_heads = trial.suggest_categorical("n_heads", [2, 4, 8])
        if d_model % n_heads == 0:
            break
        d_model = trial.suggest_categorical("d_model", [32, 64, 128, 256])
    
    try:
        val_loss = train_dt_with_config(
            dataset_path=dataset_path,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            context_len=context_len,
            dropout=dropout,
            lr=lr,
            batch_size=batch_size,
            epochs=10,  # Quick training for tuning
            device=device
        )
        return val_loss
    except Exception as e:
        print(f"Trial failed: {e}")
        return float('inf')


# ============================================================================
# Trajectory Transformer Tuning
# ============================================================================

def train_tt_with_config(
    dataset_path: str,
    d_model: int,
    n_heads: int,
    n_layers: int,
    context_len: int,
    dropout: float,
    lr: float,
    batch_size: int,
    epochs: int,
    device: str = "cpu"
) -> float:
    """Train TT with specific hyperparameters and return validation loss."""
    
    df = pd.read_csv(dataset_path)
    
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]
    
    train_ds = TTDataset(train_df, context_len=context_len)
    val_ds = TTDataset(val_df, context_len=context_len)
    
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    cfg = TTConfig(
        obs_dim=1,
        act_dim=1,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        context_len=context_len,
        dropout=dropout,
        device=device,
    )
    
    model = TrajectoryTransformer(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        for bg, act, rew in train_dl:
            bg, act, rew = bg.to(device), act.to(device), rew.to(device)
            pred_act = model(bg, act, rew)
            loss = criterion(pred_act, act)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        model.eval()
        val_losses = []
        with torch.no_grad():
            for bg, act, rew in val_dl:
                bg, act, rew = bg.to(device), act.to(device), rew.to(device)
                pred_act = model(bg, act, rew)
                val_loss = criterion(pred_act, act)
                val_losses.append(val_loss.item())
        
        avg_val_loss = np.mean(val_losses)
        best_val_loss = min(best_val_loss, avg_val_loss)
    
    return best_val_loss


def objective_tt(trial: Trial, dataset_path: str, device: str = "cpu") -> float:
    """Optuna objective function for Trajectory Transformer."""
    
    d_model = trial.suggest_categorical("d_model", [32, 64, 128, 256])
    n_heads = trial.suggest_categorical("n_heads", [2, 4, 8])
    n_layers = trial.suggest_int("n_layers", 1, 6)
    context_len = trial.suggest_categorical("context_len", [10, 20, 30, 50])
    dropout = trial.suggest_float("dropout", 0.0, 0.3)
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
    
    while d_model % n_heads != 0:
        n_heads = trial.suggest_categorical("n_heads", [2, 4, 8])
        if d_model % n_heads == 0:
            break
        d_model = trial.suggest_categorical("d_model", [32, 64, 128, 256])
    
    try:
        val_loss = train_tt_with_config(
            dataset_path=dataset_path,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            context_len=context_len,
            dropout=dropout,
            lr=lr,
            batch_size=batch_size,
            epochs=10,
            device=device
        )
        return val_loss
    except Exception as e:
        print(f"Trial failed: {e}")
        return float('inf')


# ============================================================================
# PID Controller Tuning
# ============================================================================

def evaluate_pid_controller(
    kp: float, ki: float, kd: float, ki_ins: float, target_bg: float,
    episodes: int = 5, max_steps: int = 200
) -> Dict[str, float]:
    """Evaluate PID controller with given gains."""
    
    env = make_env(seed=42)
    params = PIDIFParams(
        kp=kp, ki=ki, kd=kd, ki_ins=ki_ins, target_bg=target_bg
    )
    controller = PIDIFController(params)
    
    all_bg = []
    total_rewards = []
    
    for ep in range(episodes):
        controller.reset()
        obs, _ = env.reset()
        ep_reward = 0.0
        
        for t in range(max_steps):
            bg = float(obs[0])
            action = controller.act(bg)
            next_obs, reward, terminated, truncated, _ = env.step(
                np.array([action], dtype=np.float32)
            )
            all_bg.append(bg)
            ep_reward += reward
            obs = next_obs
            
            if terminated or truncated:
                break
        
        total_rewards.append(ep_reward)
    
    # Compute metrics
    tir = time_in_ranges(all_bg)
    risk = clarke_risk_index(all_bg)
    
    return {
        "tir_in_range": tir["in_range"],
        "tir_hypo": tir["hypo"] + tir["severe_hypo"],
        "risk_index": risk,
        "mean_reward": np.mean(total_rewards),
    }


def objective_pid(trial: Trial) -> float:
    """Optuna objective for PID controller tuning."""
    
    kp = trial.suggest_float("kp", 0.001, 0.1, log=True)
    ki = trial.suggest_float("ki", 1e-6, 0.01, log=True)
    kd = trial.suggest_float("kd", 0.0, 0.1)
    ki_ins = trial.suggest_float("ki_ins", 0.0, 0.1)
    target_bg = trial.suggest_float("target_bg", 100.0, 130.0)
    
    results = evaluate_pid_controller(kp, ki, kd, ki_ins, target_bg)
    
    # Objective: maximize TIR while minimizing hypoglycemia risk
    # Weighted score (higher is better, so we minimize negative)
    score = (
        results["tir_in_range"] * 1.0  # Maximize time in range
        - results["tir_hypo"] * 2.0     # Heavily penalize hypoglycemia
        - results["risk_index"] * 0.1   # Minimize risk
    )
    
    return -score  # Minimize negative score = maximize score


# ============================================================================
# Reward Function Tuning
# ============================================================================

class ParameterizedReward:
    """Parameterized reward function for optimization."""
    
    def __init__(
        self,
        in_range_reward: float = 1.0,
        hypo_penalty: float = -2.0,
        hyper_penalty: float = -0.5,
        severe_penalty: float = -100.0,
        target_bg: float = 112.5,
        range_low: float = 70.0,
        range_high: float = 180.0,
    ):
        self.in_range_reward = in_range_reward
        self.hypo_penalty = hypo_penalty
        self.hyper_penalty = hyper_penalty
        self.severe_penalty = severe_penalty
        self.target_bg = target_bg
        self.range_low = range_low
        self.range_high = range_high
    
    def __call__(self, bg: float) -> float:
        if bg < 40.0 or bg > 400.0:  # Severe danger
            return self.severe_penalty
        elif bg < self.range_low:  # Hypoglycemia
            return self.hypo_penalty * (self.range_low - bg) / self.range_low
        elif bg > self.range_high:  # Hyperglycemia
            return self.hyper_penalty * (bg - self.range_high) / self.range_high
        else:  # In range
            # Bonus for being close to target
            distance_from_target = abs(bg - self.target_bg) / (self.range_high - self.range_low)
            return self.in_range_reward * (1.0 - 0.5 * distance_from_target)


def evaluate_reward_function(
    reward_fn: ParameterizedReward,
    dataset_path: str,
    device: str = "cpu"
) -> float:
    """Evaluate how well a reward function aligns with clinical outcomes."""
    
    df = pd.read_csv(dataset_path)
    bg_values = df["bg"].values
    
    # Compute rewards using parameterized function
    rewards = np.array([reward_fn(bg) for bg in bg_values])
    
    # Compute clinical metrics
    tir = time_in_ranges(bg_values)
    
    # Reward function should give high rewards when BG is in range
    in_range_mask = (bg_values >= 70.0) & (bg_values <= 180.0)
    out_of_range_mask = ~in_range_mask
    
    # Good reward function should:
    # 1. Have positive mean reward for in-range values
    # 2. Have negative mean reward for out-of-range values
    # 3. Have higher correlation with clinical outcomes
    
    in_range_mean = np.mean(rewards[in_range_mask]) if in_range_mask.any() else 0
    out_range_mean = np.mean(rewards[out_of_range_mask]) if out_of_range_mask.any() else 0
    
    # Score based on reward differentiation
    differentiation = in_range_mean - out_range_mean
    
    # Penalize if hypoglycemia isn't penalized enough
    hypo_mask = bg_values < 70.0
    if hypo_mask.any():
        hypo_penalty_check = np.mean(rewards[hypo_mask])
        if hypo_penalty_check > -0.5:
            differentiation -= 1.0  # Not penalizing hypo enough
    
    return differentiation


def objective_reward(trial: Trial, dataset_path: str, device: str = "cpu") -> float:
    """Optuna objective for reward function design."""
    
    in_range_reward = trial.suggest_float("in_range_reward", 0.5, 2.0)
    hypo_penalty = trial.suggest_float("hypo_penalty", -10.0, -0.5)
    hyper_penalty = trial.suggest_float("hyper_penalty", -5.0, -0.1)
    severe_penalty = trial.suggest_float("severe_penalty", -500.0, -50.0)
    target_bg = trial.suggest_float("target_bg", 100.0, 130.0)
    
    reward_fn = ParameterizedReward(
        in_range_reward=in_range_reward,
        hypo_penalty=hypo_penalty,
        hyper_penalty=hyper_penalty,
        severe_penalty=severe_penalty,
        target_bg=target_bg,
    )
    
    score = evaluate_reward_function(reward_fn, dataset_path, device)
    return -score  # Minimize negative = maximize differentiation


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Optuna Hyperparameter Tuning")
    parser.add_argument("--model", type=str, required=True,
                       choices=["dt", "tt", "pid", "reward"],
                       help="Model type to tune")
    parser.add_argument("--dataset", type=str, default="data/trajectories_ppo.csv",
                       help="Path to trajectory dataset")
    parser.add_argument("--n_trials", type=int, default=50,
                       help="Number of Optuna trials")
    parser.add_argument("--device", type=str, default="cpu",
                       help="Device for training")
    parser.add_argument("--study_name", type=str, default=None,
                       help="Optuna study name")
    parser.add_argument("--output_dir", type=str, default="results/optuna",
                       help="Directory to save results")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    study_name = args.study_name or f"{args.model}_tuning"
    
    # Create Optuna study
    sampler = TPESampler(seed=42)
    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=3)
    
    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
    )
    
    print(f"\n{'='*60}")
    print(f"Starting Optuna Hyperparameter Tuning")
    print(f"{'='*60}")
    print(f"Model: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Trials: {args.n_trials}")
    print(f"Device: {args.device}")
    print(f"{'='*60}\n")
    
    # Run optimization
    if args.model == "dt":
        study.optimize(
            lambda trial: objective_dt(trial, args.dataset, args.device),
            n_trials=args.n_trials,
            show_progress_bar=True
        )
    elif args.model == "tt":
        study.optimize(
            lambda trial: objective_tt(trial, args.dataset, args.device),
            n_trials=args.n_trials,
            show_progress_bar=True
        )
    elif args.model == "pid":
        study.optimize(
            objective_pid,
            n_trials=args.n_trials,
            show_progress_bar=True
        )
    elif args.model == "reward":
        study.optimize(
            lambda trial: objective_reward(trial, args.dataset, args.device),
            n_trials=args.n_trials,
            show_progress_bar=True
        )
    
    # Print results
    print(f"\n{'='*60}")
    print("OPTIMIZATION RESULTS")
    print(f"{'='*60}")
    print(f"Best trial value: {study.best_trial.value:.6f}")
    print(f"\nBest hyperparameters:")
    for key, value in study.best_trial.params.items():
        print(f"  {key}: {value}")
    print(f"{'='*60}\n")
    
    # Save results
    results_df = study.trials_dataframe()
    results_path = os.path.join(args.output_dir, f"{args.model}_tuning_results.csv")
    results_df.to_csv(results_path, index=False)
    print(f"Results saved to: {results_path}")
    
    # Save best parameters as JSON
    import json
    best_params_path = os.path.join(args.output_dir, f"{args.model}_best_params.json")
    with open(best_params_path, "w") as f:
        json.dump(study.best_trial.params, f, indent=2)
    print(f"Best parameters saved to: {best_params_path}")
    
    # Generate visualization if possible
    try:
        import optuna.visualization as vis
        
        # Parameter importance
        fig = vis.plot_param_importances(study)
        fig.write_html(os.path.join(args.output_dir, f"{args.model}_param_importance.html"))
        
        # Optimization history
        fig = vis.plot_optimization_history(study)
        fig.write_html(os.path.join(args.output_dir, f"{args.model}_optimization_history.html"))
        
        print(f"Visualizations saved to: {args.output_dir}")
    except ImportError:
        print("Install plotly for visualization: pip install plotly")


if __name__ == "__main__":
    main()
