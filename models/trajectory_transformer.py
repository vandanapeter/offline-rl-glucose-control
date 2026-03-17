from dataclasses import dataclass
import torch
import torch.nn as nn

@dataclass
class TTConfig:
    obs_dim: int = 1
    act_dim: int = 1
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    context_len: int = 20
    dropout: float = 0.1
    device: str = "cpu"

class TrajectoryTransformer(nn.Module):
    """Very simplified Trajectory Transformer.

    Treats concatenated (obs, act, reward) as tokens in a sequence.
    """
    def __init__(self, cfg: TTConfig):
        super().__init__()
        self.cfg = cfg
        self.token_dim = cfg.obs_dim + cfg.act_dim + 1
        self.embed = nn.Linear(self.token_dim, cfg.d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=4 * cfg.d_model,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.n_layers)
        self.head = nn.Linear(cfg.d_model, cfg.act_dim)

    def forward(self, obs, act, rew):
        x = torch.cat([obs, act, rew], dim=-1)
        x = self.embed(x)
        h = self.encoder(x)
        return self.head(h)
