"""
Interactive Web Interface for T1D Offline RL Project

A Streamlit web application providing:
- Model training and evaluation interface
- Real-time blood glucose visualization
- Policy comparison and analysis
- Academic presentation mode

Run with: streamlit run frontend/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
import sys
import subprocess
import tempfile
import json
from datetime import datetime, timedelta
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Import project modules
try:
    from env.t1d_env import make_env
    from models.decision_transformer import DTConfig, DecisionTransformer
    from models.trajectory_transformer import TTConfig, TrajectoryTransformer
    from evaluation.offline_evaluation import OfflineEvaluator
    from utils.metrics import time_in_ranges, clarke_risk_index
except ImportError as e:
    st.error(f"Import error: {e}")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="T1D Offline RL Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.25rem;
        padding: 0.75rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<div class="main-header">🩺 T1D Offline RL Dashboard</div>', unsafe_allow_html=True)
    st.markdown("**Interactive Interface for Evaluating Offline Reinforcement Learning in Type 1 Diabetes Control**")
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Select Page", [
        "🏠 Overview",
        "📊 Data Explorer", 
        "🚀 Train Models",
        "📈 Evaluate Models",
        "🔬 Compare Policies",
        "📋 Results Dashboard"
    ])
    
    if page == "🏠 Overview":
        show_overview()
    elif page == "📊 Data Explorer":
        show_data_explorer()
    elif page == "🚀 Train Models":
        show_training_interface()
    elif page == "📈 Evaluate Models":
        show_evaluation_interface()
    elif page == "🔬 Compare Policies":
        show_policy_comparison()
    elif page == "📋 Results Dashboard":
        show_results_dashboard()

def show_overview():
    """Project overview and introduction."""
    st.header("Project Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Project Goal")
        st.write("""
        This project evaluates **offline reinforcement learning** methods for 
        **Type 1 Diabetes (T1D) blood glucose control**. 
        
        **Key Research Questions:**
        - How do offline RL methods (DT, TT) compare to traditional controllers (PID)?
        - Can we evaluate policies safely without deploying on real patients?
        - What are the clinical implications (Time-in-Range, safety metrics)?
        """)
        
        st.subheader("🧬 Medical Context")
        st.write("""
        **Type 1 Diabetes** requires continuous insulin management:
        - **Target Range**: 70-180 mg/dL blood glucose
        - **Hypoglycemia Risk**: <70 mg/dL (dangerous)
        - **Hyperglycemia Risk**: >180 mg/dL (long-term complications)
        - **Clinical Goal**: >70% Time-in-Range (TIR)
        """)
    
    with col2:
        st.subheader("🤖 Technical Approach")
        st.write("""
        **Offline RL Methods:**
        - **Decision Transformer (DT)**: Sequence modeling approach
        - **Trajectory Transformer (TT)**: Context-aware policy learning
        - **Fitted Q-Evaluation (FQE)**: Value function estimation
        - **Importance Sampling (IS/WIS)**: Statistical reweighting
        
        **Evaluation Pipeline:**
        1. Train policies on offline trajectory data
        2. Evaluate using multiple offline methods
        3. Compare with online rollouts for validation
        4. Analyze clinical safety and efficacy
        """)
        
        st.subheader("📈 Key Metrics")
        st.write("""
        - **Time-in-Range (TIR)**: % time in 70-180 mg/dL
        - **Clarke Risk Index**: FDA-approved safety metric
        - **Mean Absolute Glucose Error (MAGE)**
        - **Hypoglycemia/Hyperglycemia episodes**
        """)
    
    # Project status
    st.header("📊 Project Status")
    
    progress_data = {
        "Component": ["Data Pipeline", "Model Training", "Offline Evaluation", "Online Validation", "Web Interface"],
        "Status": ["✅ Complete", "✅ Complete", "✅ Complete", "✅ Complete", "🚧 In Progress"],
        "Progress": [100, 100, 100, 100, 80]
    }
    
    progress_df = pd.DataFrame(progress_data)
    
    for _, row in progress_df.iterrows():
        col1, col2, col3 = st.columns([3, 2, 2])
        col1.write(f"**{row['Component']}**")
        col2.write(row['Status'])
        col3.progress(row['Progress'] / 100)

def show_data_explorer():
    """Explore trajectory datasets."""
    st.header("📊 Data Explorer")
    
    # Load available datasets
    data_dir = Path("data")
    if not data_dir.exists():
        st.error("Data directory not found!")
        return
    
    csv_files = list(data_dir.glob("*.csv"))
    if not csv_files:
        st.error("No CSV files found in data directory!")
        return
    
    # Dataset selection
    selected_file = st.selectbox("Select Dataset", csv_files)
    
    if selected_file:
        try:
            df = pd.read_csv(selected_file)
            
            # Dataset overview
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Transitions", len(df))
            col2.metric("Mean BG", f"{df['bg'].mean():.1f} mg/dL")
            col3.metric("Mean Reward", f"{df['reward'].mean():.3f}")
            col4.metric("Action Range", f"{df['action'].min():.2f} - {df['action'].max():.2f}")
            
            # Data preview
            st.subheader("Data Preview")
            st.dataframe(df.head(10))
            
            # Visualizations
            st.subheader("Data Visualizations")
            
            # Create subplots
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=["Blood Glucose Over Time", "Action Distribution", 
                              "Reward Distribution", "BG vs Action Scatter"],
                specs=[[{"secondary_y": True}, {}], [{}, {}]]
            )
            
            # BG over time
            fig.add_trace(
                go.Scatter(x=list(range(len(df))), y=df['bg'], name="Blood Glucose", line=dict(color="red")),
                row=1, col=1
            )
            fig.add_hline(y=70, line_dash="dash", line_color="orange", row=1, col=1)
            fig.add_hline(y=180, line_dash="dash", line_color="orange", row=1, col=1)
            
            # Action distribution
            fig.add_trace(
                go.Histogram(x=df['action'], name="Actions", nbinsx=30),
                row=1, col=2
            )
            
            # Reward distribution
            fig.add_trace(
                go.Histogram(x=df['reward'], name="Rewards", nbinsx=30),
                row=2, col=1
            )
            
            # BG vs Action scatter
            fig.add_trace(
                go.Scatter(x=df['bg'], y=df['action'], mode='markers', name="BG vs Action", 
                          marker=dict(opacity=0.6, color=df['reward'], colorscale='Viridis')),
                row=2, col=2
            )
            
            fig.update_layout(height=600, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            
            # Statistical summary
            st.subheader("Statistical Summary")
            st.dataframe(df.describe())
            
        except Exception as e:
            st.error(f"Error loading dataset: {e}")

def show_training_interface():
    """Interface for training models."""
    st.header("🚀 Model Training")
    
    # Training configuration
    st.subheader("Training Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        model_type = st.selectbox("Model Type", ["Decision Transformer", "Trajectory Transformer"])
        dataset_file = st.selectbox("Training Dataset", ["data/trajectories_ppo.csv", "data/trajectories_pid.csv"])
        epochs = st.slider("Epochs", 1, 50, 10)
        batch_size = st.slider("Batch Size", 8, 128, 32)
    
    with col2:
        context_len = st.slider("Context Length", 5, 50, 20)
        learning_rate = st.select_slider("Learning Rate", options=[1e-4, 3e-4, 1e-3, 3e-3], value=3e-4)
        model_name = st.text_input("Model Name", f"{model_type.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M')}")
    
    # Training button
    if st.button("🚀 Start Training", type="primary"):
        if not Path(dataset_file).exists():
            st.error(f"Dataset file {dataset_file} not found!")
            return
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Prepare training command
            script_name = "train_dt.py" if "Decision" in model_type else "train_tt.py"
            model_out = f"models/{model_name}.pt"
            
            cmd = [
                str(Path("ven/Scripts/python.exe")),
                f"training/{script_name}",
                "--dataset", dataset_file,
                "--epochs", str(epochs),
                "--batch_size", str(batch_size),
                "--context_len", str(context_len),
                "--model_out", model_out
            ]
            
            status_text.text(f"Training {model_type}...")
            progress_bar.progress(0.1)
            
            # Run training
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=".")
            
            progress_bar.progress(1.0)
            
            if result.returncode == 0:
                st.success(f"✅ Training completed successfully!")
                st.text("Training Output:")
                st.code(result.stdout)
                
                # Save training metadata
                metadata = {
                    "model_type": model_type,
                    "dataset": dataset_file,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "context_len": context_len,
                    "learning_rate": learning_rate,
                    "model_file": model_out,
                    "training_time": datetime.now().isoformat()
                }
                
                metadata_file = model_out.replace('.pt', '_metadata.json')
                with open(metadata_file, 'w') as f:
                    json.dump(metadata, f, indent=2)
                
                st.json(metadata)
                
            else:
                st.error("❌ Training failed!")
                st.text("Error Output:")
                st.code(result.stderr)
                
        except Exception as e:
            st.error(f"Error during training: {e}")
            progress_bar.progress(0)

def show_evaluation_interface():
    """Interface for evaluating trained models."""
    st.header("📈 Model Evaluation")
    
    # Model selection
    models_dir = Path("models")
    if not models_dir.exists():
        st.error("Models directory not found!")
        return
    
    model_files = list(models_dir.glob("*.pt"))
    if not model_files:
        st.error("No trained models found!")
        return
    
    # Evaluation configuration
    st.subheader("Evaluation Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        selected_model = st.selectbox("Select Model", model_files)
        eval_type = st.selectbox("Evaluation Type", ["Online Rollouts", "Offline Evaluation", "Both"])
        dataset_file = st.selectbox("Dataset for Offline Eval", ["data/trajectories_ppo.csv", "data/trajectories_pid.csv"])
    
    with col2:
        num_episodes = st.slider("Number of Episodes", 5, 100, 20)
        max_steps = st.slider("Max Steps per Episode", 50, 500, 200)
        target_return = st.slider("Target Return (DT)", 10, 200, 50)
    
    # Evaluation methods for offline evaluation
    if eval_type in ["Offline Evaluation", "Both"]:
        st.subheader("Offline Evaluation Methods")
        methods = st.multiselect(
            "Select Methods",
            ["Fitted Q-Evaluation (FQE)", "Importance Sampling (IS)", "Weighted IS (WIS)", "Doubly Robust (DR)"],
            default=["Fitted Q-Evaluation (FQE)"]
        )
    
    # Run evaluation
    if st.button("🔬 Run Evaluation", type="primary"):
        results_container = st.container()
        
        with results_container:
            if eval_type in ["Online Rollouts", "Both"]:
                st.subheader("🎮 Online Evaluation Results")
                run_online_evaluation(selected_model, num_episodes, max_steps, target_return)
            
            if eval_type in ["Offline Evaluation", "Both"]:
                st.subheader("📊 Offline Evaluation Results")
                run_offline_evaluation(selected_model, dataset_file, methods)

def run_online_evaluation(model_file, num_episodes, max_steps, target_return):
    """Run online evaluation and display results."""
    try:
        # Determine model type from filename
        model_type = "dt" if "dt" in str(model_file).lower() else "tt"
        
        # Prepare command
        cmd = [
            str(Path("ven/Scripts/python.exe")),
            "evaluation/evaluate.py",
            "--controller", model_type,
            f"--{model_type}_model", str(model_file),
            "--episodes", str(num_episodes),
            "--max_steps", str(max_steps),
            "--target_return", str(target_return),
            "--results_out", "results/online_eval_temp.csv"
        ]
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        status_text.text("Running online evaluation...")
        
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=".")
        progress_bar.progress(1.0)
        
        if result.returncode == 0:
            st.success("✅ Online evaluation completed!")
            
            # Load and display results
            if Path("results/online_eval_temp.csv").exists():
                results_df = pd.read_csv("results/online_eval_temp.csv")
                
                # Key metrics
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Mean Reward", f"{results_df['total_reward'].mean():.2f}")
                col2.metric("Time in Range", f"{results_df['tir_in_range'].mean():.1%}")
                col3.metric("Risk Index", f"{results_df['risk_index'].mean():.3f}")
                col4.metric("Episodes", len(results_df))
                
                # Detailed results
                st.dataframe(results_df)
                
                # Visualizations
                fig = make_subplots(rows=1, cols=2, subplot_titles=["Reward Distribution", "Time in Range"])
                
                fig.add_trace(
                    go.Histogram(x=results_df['total_reward'], name="Rewards"),
                    row=1, col=1
                )
                
                fig.add_trace(
                    go.Histogram(x=results_df['tir_in_range'], name="TIR"),
                    row=1, col=2
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
        else:
            st.error("❌ Online evaluation failed!")
            st.code(result.stderr)
            
    except Exception as e:
        st.error(f"Error in online evaluation: {e}")

def run_offline_evaluation(model_file, dataset_file, methods):
    """Run offline evaluation and display results."""
    try:
        # Determine model type and prepare command
        model_type = "dt" if "dt" in str(model_file).lower() else "tt"
        
        # Map method names to command line arguments
        method_map = {
            "Fitted Q-Evaluation (FQE)": "fqe",
            "Importance Sampling (IS)": "is", 
            "Weighted IS (WIS)": "wis",
            "Doubly Robust (DR)": "dr"
        }
        
        cmd_methods = [method_map[m] for m in methods if m in method_map]
        
        cmd = [
            str(Path("ven/Scripts/python.exe")),
            "evaluation/offline_evaluation.py",
            "--dataset", dataset_file,
            "--target_policy", model_type,
            f"--{model_type}_model", str(model_file),
            "--methods"] + cmd_methods + [
            "--results_out", "results/offline_eval_temp.csv"
        ]
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        status_text.text("Running offline evaluation...")
        
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=".")
        progress_bar.progress(1.0)
        
        if result.returncode == 0:
            st.success("✅ Offline evaluation completed!")
            
            # Parse results from stdout
            output_lines = result.stdout.split('\n')
            results_dict = {}
            
            for line in output_lines:
                if ':' in line and any(method in line.lower() for method in ['fqe', 'is', 'wis', 'dr']):
                    try:
                        key, value = line.split(':')
                        key = key.strip()
                        value = float(value.strip())
                        results_dict[key] = value
                    except:
                        continue
            
            if results_dict:
                # Display results
                st.subheader("Evaluation Results")
                
                cols = st.columns(len(results_dict))
                for i, (key, value) in enumerate(results_dict.items()):
                    cols[i % len(cols)].metric(key.replace('_', ' ').title(), f"{value:.4f}")
                
                # Show full output
                with st.expander("Full Output"):
                    st.code(result.stdout)
            
        else:
            st.error("❌ Offline evaluation failed!")
            st.code(result.stderr)
            
    except Exception as e:
        st.error(f"Error in offline evaluation: {e}")

def show_policy_comparison():
    """Compare different policies."""
    st.header("🔬 Policy Comparison")
    
    # Load results files
    results_files = list(Path("results").glob("*.csv")) if Path("results").exists() else []
    
    if not results_files:
        st.warning("No results files found. Please run evaluations first.")
        return
    
    st.subheader("Available Results")
    for file in results_files:
        st.write(f"- {file.name}")
    
    # Policy comparison would go here
    st.info("Policy comparison interface - to be implemented based on available results")

def show_results_dashboard():
    """Display comprehensive results dashboard."""
    st.header("📋 Results Dashboard")
    
    # Load all available results
    results_dir = Path("results")
    if not results_dir.exists():
        st.warning("No results directory found.")
        return
    
    csv_files = list(results_dir.glob("*.csv"))
    if not csv_files:
        st.warning("No results files found.")
        return
    
    st.subheader("Available Results Files")
    for file in csv_files:
        try:
            df = pd.read_csv(file)
            with st.expander(f"📄 {file.name}"):
                st.dataframe(df)
                st.download_button(
                    label=f"Download {file.name}",
                    data=df.to_csv(index=False),
                    file_name=file.name,
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Error loading {file.name}: {e}")

if __name__ == "__main__":
    main()