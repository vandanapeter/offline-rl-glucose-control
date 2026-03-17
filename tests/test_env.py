
import sys
import os
import pytest
import numpy as np
# Add project root to sys.path for module imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env.t1d_env import make_env

def test_env_reset_and_step():
    env = make_env(seed=123)
    obs, info = env.reset()
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (1,)
    action = np.array([0.5], dtype=np.float32)
    next_obs, reward, terminated, truncated, info = env.step(action)
    assert isinstance(next_obs, np.ndarray)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "bg" in info
