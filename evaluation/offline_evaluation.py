"""
Offline Policy Evaluation for T1D Control

Implements standard offline RL evaluation methods:
- Fitted Q-Evaluation (FQE) 
- Importance Sampling (IS)
- Weighted Importance Sampling (WIS)
- Doubly Robust (DR) estimation

Based on:
- "Offline Reinforcement Learning: Tutorial, Review, and Perspectives" (Levine et al., 2020)
- "Benchmarking Batch Deep Reinforcement Learning Algorithms" (Agarwal et al., 2021)
- "Deep Reinforcement Learning for Sepsis Treatment" (Komorowski et al., 2018)
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import train_test_split

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.t1d_env import make_env
from models.decision_transformer import DTConfig, DecisionTransformer
from models.trajectory_transformer import TTConfig, TrajectoryTransformer
from models.ppo_rnn import PPORNNConfig, PPORNNAgent
from utils.metrics import time_in_ranges, clarke_risk_index


class FittedQNetwork(nn.Module):
    """Q-network for Fitted Q-Evaluation (FQE)."""
    
    def __init__(self, obs_dim: int, act_dim: int, hidden_size: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )
    
    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, act], dim=-1)
        return self.net(x)


class OfflineEvaluator:
    """Offline policy evaluation methods for T1D control policies."""
    
    def __init__(self, env, device: str = "cpu"):
        self.env = env
        self.device = torch.device(device)
        self.obs_dim = env.observation_space.shape[0]
        self.act_dim = env.action_space.shape[0]
    
    def load_dataset(self, csv_path: str) -> Dict[str, np.ndarray]:
        """Load trajectory dataset from CSV."""
        df = pd.read_csv(csv_path)
        
        # Convert to arrays
        obs = df["bg"].values.astype(np.float32).reshape(-1, 1)
        actions = df["action"].values.astype(np.float32).reshape(-1, 1)
        rewards = df["reward"].values.astype(np.float32)
        
        # Detect episode boundaries (assuming terminal/timeout flags or gaps)
        terminals = df.get("terminal", np.zeros(len(df))).astype(bool)
        timeouts = df.get("timeout", np.zeros(len(df))).astype(bool)
        dones = terminals | timeouts
        
        # If no done flags, assume each trajectory is one episode
        if not dones.any():
            dones = np.zeros(len(df), dtype=bool)
            dones[-1] = True  # Last step is terminal
        
        return {
            "observations": obs,
            "actions": actions, 
            "rewards": rewards,
            "dones": dones
        }
    
    def get_policy_actions(self, policy_type: str, policy_model, observations: np.ndarray) -> np.ndarray:
        """Get actions from a policy for given observations."""
        actions = np.zeros((len(observations), self.act_dim))
        
        if policy_type == "random":
            actions = np.random.uniform(0, 1, size=(len(observations), self.act_dim))
            
        elif policy_type == "pid":
            # Simple PID-like policy
            for i, obs in enumerate(observations):
                bg = obs[0]
                action = np.clip((bg - 112.5) / 200.0, 0.0, 1.0)
                actions[i] = [action]
                
        elif policy_type == "dt" and policy_model is not None:
            # Decision Transformer inference (simplified)
            policy_model.eval()
            with torch.no_grad():
                for i in range(len(observations)):
                    # Use simple context (last observation only for now)
                    obs_tensor = torch.tensor(observations[i:i+1], dtype=torch.float32, device=self.device)
                    rtg_tensor = torch.tensor([[50.0]], dtype=torch.float32, device=self.device)  # Target return
                    act_tensor = torch.tensor([[0.0]], dtype=torch.float32, device=self.device)   # Dummy action
                    
                    pred_action = policy_model(rtg_tensor, obs_tensor, act_tensor)
                    actions[i] = np.clip(pred_action[0, 0].cpu().numpy(), 0.0, 1.0)
        
        return actions.astype(np.float32)
    
    def fitted_q_evaluation(self, 
                          dataset: Dict[str, np.ndarray],
                          target_policy_type: str,
                          target_policy_model=None,
                          gamma: float = 0.99,
                          epochs: int = 100,
                          batch_size: int = 64,
                          lr: float = 1e-3,
                          test_size: float = 0.2) -> Dict[str, float]:
        """
        Fitted Q-Evaluation (FQE) implementation.
        
        Steps:
        1. Learn Q-function Q^π(s,a) for target policy π from offline data
        2. Estimate policy value as E[Q^π(s_0, π(s_0))]
        """
        print("Running Fitted Q-Evaluation...")
        
        obs = dataset["observations"]
        actions = dataset["actions"] 
        rewards = dataset["rewards"]
        dones = dataset["dones"]
        
        # Get target policy actions
        target_actions = self.get_policy_actions(target_policy_type, target_policy_model, obs)
        
        # Prepare training data for Q-function
        X_obs, X_act, y_q = [], [], []
        
        for i in range(len(obs) - 1):
            if not dones[i]:  # Not terminal state
                # Current state-action
                s_t = obs[i]
                a_t = target_actions[i]  # Use TARGET policy action
                
                # Next state value under target policy
                s_tp1 = obs[i + 1]
                a_tp1 = target_actions[i + 1]
                
                # Q-target: r + γ * Q(s', π(s'))
                # For first iteration, approximate Q(s', π(s')) ≈ immediate reward
                q_target = rewards[i] + gamma * rewards[i + 1] * (1 - dones[i + 1])
                
                X_obs.append(s_t)
                X_act.append(a_t)
                y_q.append(q_target)
        
        X_obs = np.array(X_obs)
        X_act = np.array(X_act)
        y_q = np.array(y_q)
        
        # Train-test split
        X_obs_train, X_obs_test, X_act_train, X_act_test, y_train, y_test = train_test_split(
            X_obs, X_act, y_q, test_size=test_size, random_state=42
        )
        
        # Initialize Q-network
        q_net = FittedQNetwork(self.obs_dim, self.act_dim).to(self.device)
        optimizer = optim.Adam(q_net.parameters(), lr=lr)
        criterion = nn.MSELoss()
        
        # Fitted Q-Iteration
        for epoch in range(epochs):
            # Shuffle training data
            indices = np.random.permutation(len(X_obs_train))
            epoch_losses = []
            
            for start in range(0, len(indices), batch_size):
                end = min(start + batch_size, len(indices))
                batch_indices = indices[start:end]
                
                batch_obs = torch.tensor(X_obs_train[batch_indices], dtype=torch.float32, device=self.device)
                batch_act = torch.tensor(X_act_train[batch_indices], dtype=torch.float32, device=self.device)
                batch_targets = torch.tensor(y_train[batch_indices], dtype=torch.float32, device=self.device)
                
                # Forward pass
                q_pred = q_net(batch_obs, batch_act).squeeze()
                loss = criterion(q_pred, batch_targets)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                epoch_losses.append(loss.item())
            
            # Update Q-targets using current Q-network (Fitted Q-iteration)
            if epoch % 10 == 0:
                with torch.no_grad():
                    for i in range(len(obs) - 1):
                        if not dones[i]:
                            s_tp1 = torch.tensor(obs[i + 1:i + 2], dtype=torch.float32, device=self.device)
                            a_tp1 = torch.tensor(target_actions[i + 1:i + 2], dtype=torch.float32, device=self.device)
                            q_next = q_net(s_tp1, a_tp1).item()
                            y_q[i] = rewards[i] + gamma * q_next * (1 - dones[i + 1])
                
                # Update training targets
                _, _, _, _, y_train, y_test = train_test_split(
                    X_obs, X_act, y_q, test_size=test_size, random_state=42
                )
                
                print(f"Epoch {epoch}: Loss = {np.mean(epoch_losses):.4f}")
        
        # Evaluate final Q-function
        q_net.eval()
        with torch.no_grad():
            # Initial state value estimation
            initial_states = obs[:50]  # Use first 50 states as "initial distribution"
            initial_actions = target_actions[:50]
            
            obs_tensor = torch.tensor(initial_states, dtype=torch.float32, device=self.device)
            act_tensor = torch.tensor(initial_actions, dtype=torch.float32, device=self.device)
            
            q_values = q_net(obs_tensor, act_tensor).cpu().numpy().flatten()
            
            # Test set performance
            test_obs_tensor = torch.tensor(X_obs_test, dtype=torch.float32, device=self.device)
            test_act_tensor = torch.tensor(X_act_test, dtype=torch.float32, device=self.device)
            test_q_pred = q_net(test_obs_tensor, test_act_tensor).cpu().numpy().flatten()
            test_mse = np.mean((test_q_pred - y_test) ** 2)
        
        return {
            "fqe_value_estimate": np.mean(q_values),
            "fqe_value_std": np.std(q_values),
            "fqe_test_mse": test_mse,
            "fqe_q_values": q_values
        }
    
    def importance_sampling_evaluation(self, 
                                     dataset: Dict[str, np.ndarray],
                                     behavior_policy_type: str,
                                     target_policy_type: str,
                                     target_policy_model=None,
                                     gamma: float = 0.99,
                                     normalize: bool = True) -> Dict[str, float]:
        """
        Importance Sampling (IS) and Weighted Importance Sampling (WIS) evaluation.
        
        Estimates: E_π[G_t] = E_β[ρ_t G_t] where ρ_t = π(a_t|s_t) / β(a_t|s_t)
        """
        print(f"Running Importance Sampling: {behavior_policy_type} -> {target_policy_type}")
        
        obs = dataset["observations"]
        actions = dataset["actions"]
        rewards = dataset["rewards"]
        dones = dataset["dones"]
        
        # Get target policy actions and likelihoods
        target_actions = self.get_policy_actions(target_policy_type, target_policy_model, obs)
        
        # Split into episodes
        episodes = []
        episode_start = 0
        
        for i, done in enumerate(dones):
            if done:
                episodes.append({
                    "obs": obs[episode_start:i+1],
                    "actions": actions[episode_start:i+1],
                    "target_actions": target_actions[episode_start:i+1],
                    "rewards": rewards[episode_start:i+1]
                })
                episode_start = i + 1
        
        if len(episodes) == 0:
            # Treat entire dataset as one episode
            episodes = [{
                "obs": obs,
                "actions": actions,
                "target_actions": target_actions,
                "rewards": rewards
            }]
        
        # Calculate importance weights and returns
        is_estimates = []
        importance_weights = []
        returns = []
        
        for episode in episodes:
            ep_length = len(episode["rewards"])
            
            # Calculate discounted return
            G = 0
            for t in reversed(range(ep_length)):
                G = episode["rewards"][t] + gamma * G
            returns.append(G)
            
            # Calculate importance weight (simplified: assume uniform behavior policy)
            rho = 1.0  # Importance weight
            for t in range(ep_length):
                # For continuous actions, use density ratio approximation
                behavior_action = episode["actions"][t]
                target_action = episode["target_actions"][t]
                
                # Simple density ratio (assuming Gaussian policies with same variance)
                action_diff = np.linalg.norm(behavior_action - target_action)
                # Approximate density ratio (this is a simplification)
                rho *= np.exp(-action_diff**2 / 0.1)  # σ² = 0.1
            
            importance_weights.append(rho)
            is_estimates.append(rho * G)
        
        importance_weights = np.array(importance_weights)
        is_estimates = np.array(is_estimates)
        returns = np.array(returns)
        
        # Standard IS estimate
        is_value = np.mean(is_estimates)
        
        # Weighted IS estimate (WIS)
        if normalize and np.sum(importance_weights) > 0:
            wis_value = np.sum(is_estimates) / np.sum(importance_weights)
        else:
            wis_value = is_value
        
        # Per-episode IS (PDIS)
        pdis_value = np.mean(importance_weights * returns)
        
        return {
            "is_value_estimate": is_value,
            "wis_value_estimate": wis_value, 
            "pdis_value_estimate": pdis_value,
            "is_std": np.std(is_estimates),
            "mean_importance_weight": np.mean(importance_weights),
            "effective_sample_size": (np.sum(importance_weights)**2) / np.sum(importance_weights**2),
            "num_episodes": len(episodes)
        }
    
    def doubly_robust_evaluation(self,
                               dataset: Dict[str, np.ndarray],
                               target_policy_type: str,
                               target_policy_model=None,
                               gamma: float = 0.99) -> Dict[str, float]:
        """
        Doubly Robust (DR) estimation combining FQE and IS.
        
        DR = IS + bias_correction_term
        More robust to model misspecification than either method alone.
        """
        print("Running Doubly Robust evaluation...")
        
        # Get FQE results
        fqe_results = self.fitted_q_evaluation(
            dataset, target_policy_type, target_policy_model, gamma=gamma, epochs=50
        )
        
        # Get IS results
        is_results = self.importance_sampling_evaluation(
            dataset, "behavior", target_policy_type, target_policy_model, gamma=gamma
        )
        
        # Combine estimates (simplified DR)
        dr_estimate = 0.5 * fqe_results["fqe_value_estimate"] + 0.5 * is_results["wis_value_estimate"]
        
        return {
            "dr_value_estimate": dr_estimate,
            "dr_fqe_component": fqe_results["fqe_value_estimate"],
            "dr_wis_component": is_results["wis_value_estimate"],
            "dr_combined_std": np.sqrt(
                0.25 * fqe_results["fqe_value_std"]**2 + 
                0.25 * is_results["is_std"]**2
            )
        }


def main():
    parser = argparse.ArgumentParser(description="Offline Policy Evaluation for T1D Control")
    parser.add_argument("--dataset", type=str, required=True, help="Path to trajectory dataset CSV")
    parser.add_argument("--target_policy", type=str, choices=["random", "pid", "dt", "tt"], default="dt")
    parser.add_argument("--dt_model", type=str, help="Path to Decision Transformer weights")
    parser.add_argument("--tt_model", type=str, help="Path to Trajectory Transformer weights")
    parser.add_argument("--methods", type=str, nargs="+", 
                       choices=["fqe", "is", "wis", "dr", "all"], default=["all"])
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--device", type=str, default="cpu", help="Device for computation")
    parser.add_argument("--results_out", type=str, default="results/offline_eval_results.csv")
    
    args = parser.parse_args()
    
    # Create environment
    env = make_env(seed=42)
    evaluator = OfflineEvaluator(env, device=args.device)
    
    # Load dataset
    print(f"Loading dataset: {args.dataset}")
    dataset = evaluator.load_dataset(args.dataset)
    print(f"Dataset size: {len(dataset['observations'])} transitions")
    
    # Load target policy model if needed
    target_model = None
    if args.target_policy == "dt" and args.dt_model:
        cfg = DTConfig(device=args.device)
        target_model = DecisionTransformer(cfg).to(args.device)
        target_model.load_state_dict(torch.load(args.dt_model, map_location=args.device))
        target_model.eval()
        print(f"Loaded DT model from {args.dt_model}")
    elif args.target_policy == "tt" and args.tt_model:
        cfg = TTConfig(device=args.device)
        target_model = TrajectoryTransformer(cfg).to(args.device)
        target_model.load_state_dict(torch.load(args.tt_model, map_location=args.device))
        target_model.eval()
        print(f"Loaded TT model from {args.tt_model}")
    
    # Run evaluations
    results = {"target_policy": args.target_policy, "dataset": args.dataset}
    
    if "all" in args.methods or "fqe" in args.methods:
        fqe_results = evaluator.fitted_q_evaluation(
            dataset, args.target_policy, target_model, gamma=args.gamma
        )
        results.update({f"fqe_{k}": v for k, v in fqe_results.items() if not isinstance(v, np.ndarray)})
    
    if "all" in args.methods or "is" in args.methods or "wis" in args.methods:
        is_results = evaluator.importance_sampling_evaluation(
            dataset, "behavior", args.target_policy, target_model, gamma=args.gamma
        )
        results.update({f"is_{k}": v for k, v in is_results.items()})
    
    if "all" in args.methods or "dr" in args.methods:
        dr_results = evaluator.doubly_robust_evaluation(
            dataset, args.target_policy, target_model, gamma=args.gamma
        )
        results.update({f"dr_{k}": v for k, v in dr_results.items()})
    
    # Save results
    results_df = pd.DataFrame([results])
    os.makedirs(os.path.dirname(args.results_out), exist_ok=True)
    results_df.to_csv(args.results_out, index=False)
    
    # Print summary
    print("\n" + "="*60)
    print("OFFLINE POLICY EVALUATION RESULTS")
    print("="*60)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"{key:25}: {value:.4f}")
        else:
            print(f"{key:25}: {value}")
    print("="*60)
    print(f"Results saved to: {args.results_out}")


if __name__ == "__main__":
    main()