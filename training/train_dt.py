import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.decision_transformer import DTConfig, DecisionTransformer

class TrajectoryDataset(Dataset):
    def __init__(self, df: pd.DataFrame, context_len: int = 20):
        self.df = df.reset_index(drop=True)
        self.context_len = context_len
        self.bg = self.df["bg"].values.astype(np.float32)
        self.actions = self.df["action"].values.astype(np.float32)
        self.rewards = self.df["reward"].values.astype(np.float32)
        # Fix negative stride issue by making a copy
        self.returns_to_go = np.flip(np.cumsum(np.flip(self.rewards))).copy().astype(np.float32)

    def __len__(self):
        return max(len(self.bg) - self.context_len, 1)

    def __getitem__(self, idx):
        s = idx
        e = idx + self.context_len
        bg = self.bg[s:e].copy()
        act = self.actions[s:e].copy()
        rtg = self.returns_to_go[s:e].copy()
        return (
            bg.reshape(-1, 1),
            act.reshape(-1, 1),
            rtg.reshape(-1, 1),
        )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--context_len", type=int, default=20)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--model_out", type=str, default="models/dt_model.pt")
    args = parser.parse_args()

    df = pd.read_csv(args.dataset)
    ds = TrajectoryDataset(df, context_len=args.context_len)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    cfg = DTConfig(
        obs_dim=1,
        act_dim=1,
        context_len=args.context_len,
        device=args.device,
    )
    device = torch.device(cfg.device)
    model = DecisionTransformer(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    mse = torch.nn.MSELoss()

    model.train()
    for epoch in range(args.epochs):
        losses = []
        for bg, act, rtg in dl:
            bg = bg.to(device)
            act = act.to(device)
            rtg = rtg.to(device)
            pred_act = model(rtg, bg, act)
            loss = mse(pred_act, act)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"Epoch {epoch+1}/{args.epochs} - loss={np.mean(losses):.4f}")

    # Create models directory if it doesn't exist
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    torch.save(model.state_dict(), args.model_out)
    print(f"Saved Decision Transformer weights to {args.model_out}")
    
    # Also save the config for reproducibility
    config_path = args.model_out.replace('.pt', '_config.pt')
    torch.save(cfg, config_path)
    print(f"Saved model config to {config_path}")

if __name__ == "__main__":
    main()
