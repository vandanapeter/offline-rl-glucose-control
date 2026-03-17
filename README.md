# Offline Reinforcement Learning for Blood Glucose Control in Type 1 Diabetes

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

A research framework implementing **transformer-based offline reinforcement learning** for automated insulin dosing in Type 1 Diabetes (T1D). The key insight: learn safe control policies entirely from pre-collected data, eliminating dangerous online exploration with real patients.

> Based on: *Evaluation of Offline Reinforcement Learning for Blood Glucose Level Control in Type 1 Diabetes*

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Phase 1: Data Collection               │
│  ┌──────────┐    ┌──────────────┐    ┌───────────────┐  │
│  │ SimGlucose│───>│ PID-IF / PPO │───>│ Trajectory    │  │
│  │ / DummyEnv│    │  Controllers │    │ Dataset (CSV) │  │
│  └──────────┘    └──────────────┘    └───────┬───────┘  │
├──────────────────────────────────────────────┼──────────┤
│                   Phase 2: Offline Training   │          │
│  ┌───────────────────┐  ┌────────────────────▼───────┐  │
│  │ Decision           │  │ Trajectory                 │  │
│  │ Transformer        │  │ Transformer                │  │
│  │ (RTG-conditioned)  │  │ (Reward-conditioned)       │  │
│  └─────────┬─────────┘  └─────────────┬─────────────┘  │
├────────────┼──────────────────────────┼─────────────────┤
│            │  Phase 3: Evaluation     │                  │
│  ┌─────────▼──────────────────────────▼─────────────┐   │
│  │  Online: Rollouts in Simulation                   │   │
│  │  Offline: FQE | IS | WIS | Doubly Robust          │   │
│  │  Clinical: TIR | LBGI/HBGI | BGRI                │   │
│  └──────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

## Key Features

- **4 control algorithms**: PID-IF baseline, PPO-RNN, Decision Transformer, Trajectory Transformer
- **5 reward functions**: Simple, Asymmetric Risk, LBGI/HBGI, Zone-based, Magni (clinically grounded)
- **4 offline evaluation methods**: Fitted Q-Evaluation, Importance Sampling, Weighted IS, Doubly Robust
- **Dual environment support**: FDA-approved SimGlucose simulator + fallback DummyT1DEnv
- **Hyperparameter optimization**: Optuna integration for automated tuning
- **Web dashboard**: Streamlit interface for interactive visualization

## Project Structure

```
├── env/                        # Gymnasium-compatible T1D environments
│   └── t1d_env.py
├── models/                     # Algorithm implementations
│   ├── pid_if.py               # PID with Insulin Feedback
│   ├── ppo_rnn.py              # PPO + GRU recurrent policy
│   ├── decision_transformer.py # Decision Transformer (offline RL)
│   └── trajectory_transformer.py
├── training/                   # Training pipelines
│   ├── train_dt.py             # Decision Transformer training
│   ├── train_tt.py             # Trajectory Transformer training
│   ├── train_ppo_rnn.py        # PPO-RNN + data generation
│   └── optuna_tuning.py        # Hyperparameter search
├── evaluation/                 # Evaluation framework
│   ├── evaluate.py             # Online evaluation (rollouts)
│   └── offline_evaluation.py   # Offline evaluation (FQE/IS/WIS/DR)
├── utils/
│   ├── metrics.py              # Clinical metrics (TIR, LBGI, HBGI)
│   └── reward_functions.py     # 5 reward function implementations
├── frontend/
│   └── app.py                  # Streamlit web dashboard
├── data/                       # Generated trajectory datasets
├── results/                    # Evaluation outputs
└── diagrams/                   # Architecture visualizations
```

## Results

### Online Evaluation — PID-IF Baseline (50 episodes)

| Metric | Mean | Description |
|--------|------|-------------|
| **TIR 70–180** | 98.3% | Time in target glucose range |
| **TBR < 70** | 0.3% | Time below range (hypoglycemia) |
| **TAR > 180** | 1.4% | Time above range (hyperglycemia) |
| **Risk Index** | 0.815 | Blood Glucose Risk Index |
| **Severe Hypo** | 0.0% | Critical safety metric |

### Offline Evaluation Methods Comparison

| Method | Estimated Policy Value | Variance |
|--------|----------------------|----------|
| Fitted Q-Evaluation (FQE) | Lowest bias | Medium |
| Importance Sampling (IS) | Unbiased | High |
| Weighted IS (WIS) | Low bias | Low |
| Doubly Robust (DR) | Lowest MSE | Low |

## Quick Start

### 1. Setup

```bash
git clone https://github.com/<your-username>/offline-rl-t1d.git
cd offline-rl-t1d
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows
pip install -r requirements.txt

# Optional: FDA-approved simulator
pip install simglucose
```

### 2. Run Full Pipeline

```bash
# Generate data with PID controller
python main.py --controller pid

# Train PPO-RNN and collect trajectories
python training/train_ppo_rnn.py

# Train offline RL models
python training/train_dt.py --dataset data/trajectories_ppo.csv
python training/train_tt.py --dataset data/trajectories_ppo.csv

# Evaluate
python evaluation/evaluate.py --controller pid
python evaluation/evaluate.py --controller dt --dt_model models/dt_model.pt
python evaluation/offline_evaluation.py --dataset data/trajectories_ppo.csv

# Launch web dashboard
streamlit run frontend/app.py
```

Or run the complete demo:

```bash
python run_academic_demo.py
```

## Methods

### Decision Transformer
Frames RL as sequence modeling — predicts actions conditioned on desired return-to-go, observations, and past actions using a Transformer encoder. No Bellman backups required.

### Trajectory Transformer
Alternative formulation that conditions on observation-action-reward sequences directly, learning from reward history instead of explicit return computation.

### Offline Evaluation
Since deploying untested policies on patients is unsafe, we evaluate entirely from data:
- **FQE**: Learns a Q-function to estimate policy value
- **IS/WIS**: Reweights behavior-policy trajectories to estimate target-policy value
- **DR**: Combines FQE + WIS for robustness — accurate if either component is accurate

## Reward Functions

| Function | Type | Clinical Basis |
|----------|------|---------------|
| Simple | Binary | +1 in range, -100 catastrophic |
| Asymmetric Risk | Continuous | Penalizes hypoglycemia 2x more than hyperglycemia |
| LBGI/HBGI | Risk-based | Kovatchev et al. (1997) risk symmetrization |
| Zone-based | Discrete | 6 clinical glucose zones |
| Magni | Risk-based | Log-based risk function from literature |

## Dependencies

- PyTorch >= 2.0
- NumPy, Pandas, Scikit-learn
- Gymnasium (gym==0.26.2)
- Optuna (hyperparameter optimization)
- Streamlit, Plotly (visualization)
- SimGlucose (optional, FDA-approved T1D simulator)

## References

- Chen, L. et al. (2021). *Decision Transformer: Reinforcement Learning via Sequence Modeling*. NeurIPS.
- Janner, M. et al. (2021). *Offline Reinforcement Learning as One Big Sequence Modeling Problem*. NeurIPS.
- Levine, S. et al. (2020). *Offline Reinforcement Learning: Tutorial, Review, and Perspectives on the State of the Art*.
- Kovatchev, B. et al. (1997). *Symmetrization of the Blood Glucose Measurement Scale and Its Applications*.
- Fox, I. et al. (2020). *Deep Reinforcement Learning for the Control of Blood Glucose in Type 1 Diabetes*.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{offline_rl_t1d,
  title  = {Offline Reinforcement Learning for Blood Glucose Control in Type 1 Diabetes},
  year   = {2026},
  url    = {https://github.com/<your-username>/offline-rl-t1d}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

> **Disclaimer**: This is a research project. It is NOT intended for clinical use or real patient treatment. Always consult healthcare professionals for diabetes management decisions.
