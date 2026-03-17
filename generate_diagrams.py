"""
Generate System Flow Diagrams for Offline RL T1D Project
Outputs PNG images of all system architecture diagrams
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np
import os

# Create output directory
os.makedirs("diagrams", exist_ok=True)

# Set style
plt.style.use('default')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10


def create_high_level_architecture():
    """Create high-level 3-phase system architecture diagram"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Title
    ax.text(8, 11.5, 'OFFLINE RL FOR T1D BLOOD GLUCOSE CONTROL',
            fontsize=16, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#2C3E50', edgecolor='none'),
            color='white')
    ax.text(8, 10.8, 'System Architecture Overview', fontsize=12, ha='center', style='italic')

    # Phase 1: Data Generation
    phase1_y = 8.5
    ax.text(8, phase1_y + 1, 'PHASE 1: DATA GENERATION', fontsize=12, fontweight='bold',
            ha='center', color='#E74C3C')

    # Environment box
    env_box = FancyBboxPatch((1, phase1_y - 1), 3.5, 1.8, boxstyle="round,pad=0.05",
                              facecolor='#3498DB', edgecolor='#2980B9', linewidth=2)
    ax.add_patch(env_box)
    ax.text(2.75, phase1_y + 0.2, 'T1D Environment', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(2.75, phase1_y - 0.2, 'SimGlucose /', fontsize=9, ha='center', color='white')
    ax.text(2.75, phase1_y - 0.5, 'DummyT1DEnv', fontsize=9, ha='center', color='white')

    # Behavior Policy box
    policy_box = FancyBboxPatch((6, phase1_y - 1), 3.5, 1.8, boxstyle="round,pad=0.05",
                                 facecolor='#9B59B6', edgecolor='#8E44AD', linewidth=2)
    ax.add_patch(policy_box)
    ax.text(7.75, phase1_y + 0.2, 'Behavior Policy', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(7.75, phase1_y - 0.2, 'PID-IF Controller', fontsize=9, ha='center', color='white')
    ax.text(7.75, phase1_y - 0.5, 'PPO-RNN Agent', fontsize=9, ha='center', color='white')

    # Dataset box
    data_box = FancyBboxPatch((11, phase1_y - 1), 3.5, 1.8, boxstyle="round,pad=0.05",
                               facecolor='#27AE60', edgecolor='#1E8449', linewidth=2)
    ax.add_patch(data_box)
    ax.text(12.75, phase1_y + 0.2, 'Trajectory Dataset', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(12.75, phase1_y - 0.2, 'CSV Files', fontsize=9, ha='center', color='white')
    ax.text(12.75, phase1_y - 0.5, '(s, a, r, s\')', fontsize=9, ha='center', color='white')

    # Arrows for Phase 1
    ax.annotate('', xy=(6, phase1_y), xytext=(4.5, phase1_y),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))
    ax.annotate('', xy=(4.5, phase1_y - 0.3), xytext=(6, phase1_y - 0.3),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))
    ax.annotate('', xy=(11, phase1_y), xytext=(9.5, phase1_y),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    ax.text(5.25, phase1_y + 0.3, 'obs', fontsize=8, ha='center')
    ax.text(5.25, phase1_y - 0.6, 'action', fontsize=8, ha='center')
    ax.text(10.25, phase1_y + 0.3, 'trajectories', fontsize=8, ha='center')

    # Phase 2: Offline Training
    phase2_y = 5.5
    ax.text(8, phase2_y + 1, 'PHASE 2: OFFLINE RL TRAINING', fontsize=12, fontweight='bold',
            ha='center', color='#E74C3C')

    # Dataset input
    data_box2 = FancyBboxPatch((1, phase2_y - 1), 3.5, 1.8, boxstyle="round,pad=0.05",
                                facecolor='#27AE60', edgecolor='#1E8449', linewidth=2)
    ax.add_patch(data_box2)
    ax.text(2.75, phase2_y + 0.2, 'Trajectory Dataset', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(2.75, phase2_y - 0.3, 'trajectories_ppo.csv', fontsize=8, ha='center', color='white')

    # Transformer Models
    model_box = FancyBboxPatch((6, phase2_y - 1), 3.5, 1.8, boxstyle="round,pad=0.05",
                                facecolor='#E67E22', edgecolor='#D35400', linewidth=2)
    ax.add_patch(model_box)
    ax.text(7.75, phase2_y + 0.2, 'Transformer Models', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(7.75, phase2_y - 0.2, 'Decision Transformer', fontsize=9, ha='center', color='white')
    ax.text(7.75, phase2_y - 0.5, 'Trajectory Transformer', fontsize=9, ha='center', color='white')

    # Trained Policy
    trained_box = FancyBboxPatch((11, phase2_y - 1), 3.5, 1.8, boxstyle="round,pad=0.05",
                                  facecolor='#1ABC9C', edgecolor='#16A085', linewidth=2)
    ax.add_patch(trained_box)
    ax.text(12.75, phase2_y + 0.2, 'Trained Policy', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(12.75, phase2_y - 0.2, 'DT / TT Models', fontsize=9, ha='center', color='white')
    ax.text(12.75, phase2_y - 0.5, '(.pt weights)', fontsize=9, ha='center', color='white')

    # Arrows for Phase 2
    ax.annotate('', xy=(6, phase2_y), xytext=(4.5, phase2_y),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))
    ax.annotate('', xy=(11, phase2_y), xytext=(9.5, phase2_y),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    # Phase 3: Evaluation
    phase3_y = 2.5
    ax.text(8, phase3_y + 1, 'PHASE 3: POLICY EVALUATION', fontsize=12, fontweight='bold',
            ha='center', color='#E74C3C')

    # Trained Policy input
    policy_box2 = FancyBboxPatch((1, phase3_y - 1), 3.5, 1.8, boxstyle="round,pad=0.05",
                                  facecolor='#1ABC9C', edgecolor='#16A085', linewidth=2)
    ax.add_patch(policy_box2)
    ax.text(2.75, phase3_y + 0.2, 'Trained Policies', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(2.75, phase3_y - 0.3, 'DT / TT / PID', fontsize=9, ha='center', color='white')

    # Evaluation Methods
    eval_box = FancyBboxPatch((6, phase3_y - 1), 3.5, 1.8, boxstyle="round,pad=0.05",
                               facecolor='#E74C3C', edgecolor='#C0392B', linewidth=2)
    ax.add_patch(eval_box)
    ax.text(7.75, phase3_y + 0.2, 'Evaluation Methods', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(7.75, phase3_y - 0.15, 'Online: Rollouts', fontsize=9, ha='center', color='white')
    ax.text(7.75, phase3_y - 0.5, 'Offline: FQE, IS, WIS, DR', fontsize=8, ha='center', color='white')

    # Results
    results_box = FancyBboxPatch((11, phase3_y - 1), 3.5, 1.8, boxstyle="round,pad=0.05",
                                  facecolor='#F39C12', edgecolor='#D68910', linewidth=2)
    ax.add_patch(results_box)
    ax.text(12.75, phase3_y + 0.2, 'Performance Metrics', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(12.75, phase3_y - 0.2, 'TIR, LBGI, HBGI', fontsize=9, ha='center', color='white')
    ax.text(12.75, phase3_y - 0.5, 'Clinical Metrics', fontsize=9, ha='center', color='white')

    # Arrows for Phase 3
    ax.annotate('', xy=(6, phase3_y), xytext=(4.5, phase3_y),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))
    ax.annotate('', xy=(11, phase3_y), xytext=(9.5, phase3_y),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    plt.tight_layout()
    plt.savefig('diagrams/01_high_level_architecture.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Created: diagrams/01_high_level_architecture.png")


def create_control_system_diagram():
    """Create T1D as feedback control system diagram"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # Title
    ax.text(7, 7.5, 'T1D AS A FEEDBACK CONTROL SYSTEM',
            fontsize=14, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#2C3E50', edgecolor='none'),
            color='white')

    # Disturbance (Food)
    ax.text(2, 5.5, 'DISTURBANCE', fontsize=9, ha='center', color='#7F8C8D')
    food_box = FancyBboxPatch((1, 4.5), 2, 0.8, boxstyle="round,pad=0.05",
                               facecolor='#F39C12', edgecolor='#D68910', linewidth=2)
    ax.add_patch(food_box)
    ax.text(2, 4.9, 'Food (Carbs)', fontsize=10, fontweight='bold', ha='center', color='white')

    # Arrow from food to plant
    ax.annotate('', xy=(5, 4.9), xytext=(3, 4.9),
                arrowprops=dict(arrowstyle='->', color='#F39C12', lw=2))
    ax.text(4, 5.2, 'Meal', fontsize=8, ha='center')

    # Plant (Body)
    plant_box = FancyBboxPatch((5, 4), 3, 1.8, boxstyle="round,pad=0.05",
                                facecolor='#3498DB', edgecolor='#2980B9', linewidth=2)
    ax.add_patch(plant_box)
    ax.text(6.5, 5.2, 'PLANT', fontsize=9, ha='center', color='white', alpha=0.8)
    ax.text(6.5, 4.7, 'Human Body', fontsize=11, fontweight='bold', ha='center', color='white')
    ax.text(6.5, 4.3, '(Glucose Dynamics)', fontsize=9, ha='center', color='white')

    # Output (Blood Glucose)
    ax.annotate('', xy=(10, 4.9), xytext=(8, 4.9),
                arrowprops=dict(arrowstyle='->', color='#27AE60', lw=2))

    output_box = FancyBboxPatch((10, 4.2), 3, 1.4, boxstyle="round,pad=0.05",
                                 facecolor='#27AE60', edgecolor='#1E8449', linewidth=2)
    ax.add_patch(output_box)
    ax.text(11.5, 5.1, 'OUTPUT', fontsize=9, ha='center', color='white', alpha=0.8)
    ax.text(11.5, 4.6, 'Blood Glucose', fontsize=10, fontweight='bold', ha='center', color='white')

    # Feedback path
    ax.plot([11.5, 11.5, 6.5, 6.5], [4.2, 2.5, 2.5, 2.8], color='#E74C3C', lw=2)
    ax.annotate('', xy=(6.5, 2.8), xytext=(6.5, 2.5),
                arrowprops=dict(arrowstyle='->', color='#E74C3C', lw=2))

    # Sensor
    sensor_box = FancyBboxPatch((5, 1.8), 3, 1, boxstyle="round,pad=0.05",
                                 facecolor='#E74C3C', edgecolor='#C0392B', linewidth=2)
    ax.add_patch(sensor_box)
    ax.text(6.5, 2.3, 'CGM Sensor', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(6.5, 2.0, '(Continuous Glucose Monitor)', fontsize=8, ha='center', color='white')

    # Controller
    ax.plot([5, 2.5, 2.5], [2.3, 2.3, 4], color='#9B59B6', lw=2)

    controller_box = FancyBboxPatch((1, 4), 3, 1.8, boxstyle="round,pad=0.05",
                                     facecolor='#9B59B6', edgecolor='#8E44AD', linewidth=2)
    ax.add_patch(controller_box)
    ax.text(2.5, 5.2, 'CONTROLLER', fontsize=9, ha='center', color='white', alpha=0.8)
    ax.text(2.5, 4.7, 'RL Algorithm', fontsize=11, fontweight='bold', ha='center', color='white')
    ax.text(2.5, 4.3, '(DT / TT / PID)', fontsize=9, ha='center', color='white')

    # Control input (Insulin)
    ax.annotate('', xy=(5, 4.5), xytext=(4, 4.5),
                arrowprops=dict(arrowstyle='->', color='#9B59B6', lw=2))
    ax.text(4.5, 4.2, 'Insulin', fontsize=9, ha='center', fontweight='bold')
    ax.text(4.5, 3.9, '(Control Input)', fontsize=8, ha='center')

    # Target Range Box
    target_box = FancyBboxPatch((10, 2), 3, 1.5, boxstyle="round,pad=0.05",
                                 facecolor='#ECF0F1', edgecolor='#BDC3C7', linewidth=2)
    ax.add_patch(target_box)
    ax.text(11.5, 3.1, 'Target Range', fontsize=10, fontweight='bold', ha='center')
    ax.text(11.5, 2.7, '70 - 180 mg/dL', fontsize=10, ha='center', color='#27AE60')
    ax.text(11.5, 2.3, '(Time in Range)', fontsize=8, ha='center', color='#7F8C8D')

    plt.tight_layout()
    plt.savefig('diagrams/02_control_system_diagram.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Created: diagrams/02_control_system_diagram.png")


def create_decision_transformer_architecture():
    """Create Decision Transformer architecture diagram"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Title
    ax.text(7, 9.5, 'DECISION TRANSFORMER ARCHITECTURE',
            fontsize=14, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#E67E22', edgecolor='none'),
            color='white')

    # Input Sequence
    ax.text(7, 8.5, 'Input Sequence (Context Length = 20)', fontsize=11, ha='center', fontweight='bold')

    # Input tokens
    tokens = ['RTG₁', 's₁', 'a₁', 'RTG₂', 's₂', 'a₂', '...', 'RTGₜ', 'sₜ', '?']
    colors = ['#E74C3C', '#3498DB', '#27AE60', '#E74C3C', '#3498DB', '#27AE60',
              '#7F8C8D', '#E74C3C', '#3498DB', '#F39C12']

    start_x = 1.5
    for i, (token, color) in enumerate(zip(tokens, colors)):
        box = FancyBboxPatch((start_x + i*1.1, 7.5), 1, 0.6, boxstyle="round,pad=0.02",
                              facecolor=color, edgecolor='none', alpha=0.9)
        ax.add_patch(box)
        ax.text(start_x + i*1.1 + 0.5, 7.8, token, fontsize=9, ha='center', color='white', fontweight='bold')

    # Legend for tokens
    ax.text(13, 8.3, 'Legend:', fontsize=9, fontweight='bold')
    legend_items = [('RTG', '#E74C3C', 'Return-to-Go'),
                    ('s', '#3498DB', 'State (BG)'),
                    ('a', '#27AE60', 'Action (Insulin)')]
    for i, (label, color, desc) in enumerate(legend_items):
        box = FancyBboxPatch((12.5, 7.9 - i*0.4), 0.4, 0.3, boxstyle="round,pad=0.02",
                              facecolor=color, edgecolor='none')
        ax.add_patch(box)
        ax.text(13, 8.0 - i*0.4, f'{label}: {desc}', fontsize=7, va='center')

    # Arrow down
    ax.annotate('', xy=(7, 7.2), xytext=(7, 7.5),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    # Embedding Layer
    embed_box = FancyBboxPatch((4, 6.2), 6, 0.8, boxstyle="round,pad=0.05",
                                facecolor='#9B59B6', edgecolor='#8E44AD', linewidth=2)
    ax.add_patch(embed_box)
    ax.text(7, 6.6, 'Linear Embedding Layer', fontsize=11, fontweight='bold', ha='center', color='white')
    ax.text(7, 6.35, 'token_dim (3) → d_model (64)', fontsize=9, ha='center', color='white')

    # Arrow down
    ax.annotate('', xy=(7, 5.9), xytext=(7, 6.2),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    # Transformer Encoder
    encoder_box = FancyBboxPatch((3, 3.5), 8, 2.2, boxstyle="round,pad=0.05",
                                  facecolor='#3498DB', edgecolor='#2980B9', linewidth=2)
    ax.add_patch(encoder_box)
    ax.text(7, 5.3, 'Transformer Encoder', fontsize=12, fontweight='bold', ha='center', color='white')

    # Encoder components
    components = [
        ('Multi-Head Self-Attention', 4.8),
        ('n_heads = 4', 4.5),
        ('Feed-Forward Network', 4.1),
        ('dim_feedforward = 256', 3.8),
        ('Layer Normalization + Dropout', 3.5)
    ]
    for text, y in components:
        ax.text(7, y, text, fontsize=9, ha='center', color='white')

    ax.text(10.5, 5.3, 'n_layers = 2', fontsize=9, ha='center', color='white',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='#2980B9', edgecolor='none'))

    # Arrow down
    ax.annotate('', xy=(7, 3.2), xytext=(7, 3.5),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    # Action Head
    head_box = FancyBboxPatch((4, 2.2), 6, 0.8, boxstyle="round,pad=0.05",
                               facecolor='#27AE60', edgecolor='#1E8449', linewidth=2)
    ax.add_patch(head_box)
    ax.text(7, 2.6, 'Action Prediction Head', fontsize=11, fontweight='bold', ha='center', color='white')
    ax.text(7, 2.35, 'd_model (64) → act_dim (1)', fontsize=9, ha='center', color='white')

    # Arrow down
    ax.annotate('', xy=(7, 1.9), xytext=(7, 2.2),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    # Output
    output_box = FancyBboxPatch((5, 1), 4, 0.7, boxstyle="round,pad=0.05",
                                 facecolor='#F39C12', edgecolor='#D68910', linewidth=2)
    ax.add_patch(output_box)
    ax.text(7, 1.35, 'Predicted Action (Insulin Dose)', fontsize=10, fontweight='bold', ha='center', color='white')

    # Training info box
    info_box = FancyBboxPatch((0.5, 0.3), 5, 1.5, boxstyle="round,pad=0.05",
                               facecolor='#ECF0F1', edgecolor='#BDC3C7', linewidth=2)
    ax.add_patch(info_box)
    ax.text(3, 1.5, 'Training', fontsize=10, fontweight='bold', ha='center')
    ax.text(3, 1.15, 'Loss: MSE(pred_action, true_action)', fontsize=8, ha='center')
    ax.text(3, 0.85, 'Optimizer: Adam (lr=3e-4)', fontsize=8, ha='center')
    ax.text(3, 0.55, 'Batch Size: 32', fontsize=8, ha='center')

    # Inference info box
    info_box2 = FancyBboxPatch((8.5, 0.3), 5, 1.5, boxstyle="round,pad=0.05",
                                facecolor='#ECF0F1', edgecolor='#BDC3C7', linewidth=2)
    ax.add_patch(info_box2)
    ax.text(11, 1.5, 'Inference', fontsize=10, fontweight='bold', ha='center')
    ax.text(11, 1.15, 'Set target RTG (e.g., 100)', fontsize=8, ha='center')
    ax.text(11, 0.85, 'Model predicts action to', fontsize=8, ha='center')
    ax.text(11, 0.55, 'achieve desired return', fontsize=8, ha='center')

    plt.tight_layout()
    plt.savefig('diagrams/03_decision_transformer_architecture.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Created: diagrams/03_decision_transformer_architecture.png")


def create_data_flow_diagram():
    """Create data flow pipeline diagram"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Title
    ax.text(8, 11.5, 'DATA FLOW PIPELINE',
            fontsize=14, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#2C3E50', edgecolor='none'),
            color='white')

    # Stage 1: Data Collection
    ax.text(8, 10.5, 'STAGE 1: DATA COLLECTION', fontsize=12, fontweight='bold',
            ha='center', color='#E74C3C')

    # Virtual Patient
    box1 = FancyBboxPatch((1, 9), 2.5, 1.2, boxstyle="round,pad=0.05",
                           facecolor='#3498DB', edgecolor='#2980B9', linewidth=2)
    ax.add_patch(box1)
    ax.text(2.25, 9.7, 'Virtual Patient', fontsize=9, fontweight='bold', ha='center', color='white')
    ax.text(2.25, 9.35, 'adult#001-010', fontsize=8, ha='center', color='white')

    # Meal Events
    box2 = FancyBboxPatch((4.5, 9), 2.5, 1.2, boxstyle="round,pad=0.05",
                           facecolor='#F39C12', edgecolor='#D68910', linewidth=2)
    ax.add_patch(box2)
    ax.text(5.75, 9.7, 'Meal Events', fontsize=9, fontweight='bold', ha='center', color='white')
    ax.text(5.75, 9.35, '45g, 70g, 80g, 15g', fontsize=8, ha='center', color='white')

    # Behavior Policy
    box3 = FancyBboxPatch((8, 9), 2.5, 1.2, boxstyle="round,pad=0.05",
                           facecolor='#9B59B6', edgecolor='#8E44AD', linewidth=2)
    ax.add_patch(box3)
    ax.text(9.25, 9.7, 'Behavior Policy', fontsize=9, fontweight='bold', ha='center', color='white')
    ax.text(9.25, 9.35, 'PID / PPO-RNN', fontsize=8, ha='center', color='white')

    # Arrows to simulation
    for x in [2.25, 5.75, 9.25]:
        ax.annotate('', xy=(8, 8.2), xytext=(x, 9),
                    arrowprops=dict(arrowstyle='->', color='#34495E', lw=1.5))

    # T1D Simulation
    sim_box = FancyBboxPatch((5.5, 7), 5, 1.2, boxstyle="round,pad=0.05",
                              facecolor='#1ABC9C', edgecolor='#16A085', linewidth=2)
    ax.add_patch(sim_box)
    ax.text(8, 7.8, 'T1D SIMULATION ENVIRONMENT', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(8, 7.35, 'obs_t, action_t, reward_t, done_t', fontsize=8, ha='center', color='white')

    # Arrow to trajectory storage
    ax.annotate('', xy=(8, 6.5), xytext=(8, 7),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    # Trajectory Storage
    traj_box = FancyBboxPatch((5.5, 5.3), 5, 1.2, boxstyle="round,pad=0.05",
                               facecolor='#27AE60', edgecolor='#1E8449', linewidth=2)
    ax.add_patch(traj_box)
    ax.text(8, 6.1, 'TRAJECTORY STORAGE (CSV)', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(8, 5.65, 'episode | timestep | bg | action | reward', fontsize=8, ha='center', color='white')

    # Stage 2: Offline Training
    ax.text(8, 4.8, 'STAGE 2: OFFLINE TRAINING', fontsize=12, fontweight='bold',
            ha='center', color='#E74C3C')

    # Arrow to dataset class
    ax.annotate('', xy=(8, 4.2), xytext=(8, 4.6),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    # TrajectoryDataset
    dataset_box = FancyBboxPatch((4, 3), 8, 1.2, boxstyle="round,pad=0.05",
                                  facecolor='#E67E22', edgecolor='#D35400', linewidth=2)
    ax.add_patch(dataset_box)
    ax.text(8, 3.8, 'TrajectoryDataset Class', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(8, 3.35, 'Compute RTG, Create context windows, Output: (bg[], act[], rtg[])', fontsize=8, ha='center', color='white')

    # Arrow to training
    ax.annotate('', xy=(8, 2.5), xytext=(8, 3),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    # Training Loop
    train_box = FancyBboxPatch((4, 1.3), 8, 1.2, boxstyle="round,pad=0.05",
                                facecolor='#E74C3C', edgecolor='#C0392B', linewidth=2)
    ax.add_patch(train_box)
    ax.text(8, 2.1, 'TRANSFORMER TRAINING', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(8, 1.65, 'Forward: Embed → Encoder → Head | Loss: MSE | Optimizer: Adam', fontsize=8, ha='center', color='white')

    # Arrow to checkpoint
    ax.annotate('', xy=(8, 0.8), xytext=(8, 1.3),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    # Model Checkpoint
    checkpoint_box = FancyBboxPatch((5, 0.1), 6, 0.7, boxstyle="round,pad=0.05",
                                     facecolor='#2C3E50', edgecolor='#1A252F', linewidth=2)
    ax.add_patch(checkpoint_box)
    ax.text(8, 0.45, 'MODEL CHECKPOINT: dt_model.pt', fontsize=10, fontweight='bold', ha='center', color='white')

    # Side annotations
    ax.text(12.5, 9.5, 'SimGlucose\nUVA/Padova\nSimulator', fontsize=8, ha='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#ECF0F1', edgecolor='#BDC3C7'))

    ax.text(12.5, 7.5, '5-min\nsampling\n288/day', fontsize=8, ha='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#ECF0F1', edgecolor='#BDC3C7'))

    ax.text(1.5, 3.5, 'context_len=20\nbatch_size=32\nepochs=5', fontsize=8, ha='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#ECF0F1', edgecolor='#BDC3C7'))

    plt.tight_layout()
    plt.savefig('diagrams/04_data_flow_pipeline.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Created: diagrams/04_data_flow_pipeline.png")


def create_evaluation_methods_diagram():
    """Create offline evaluation methods diagram"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Title
    ax.text(8, 9.5, 'OFFLINE POLICY EVALUATION METHODS',
            fontsize=14, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#9B59B6', edgecolor='none'),
            color='white')

    # Dataset input
    dataset_box = FancyBboxPatch((6, 8), 4, 1, boxstyle="round,pad=0.05",
                                  facecolor='#27AE60', edgecolor='#1E8449', linewidth=2)
    ax.add_patch(dataset_box)
    ax.text(8, 8.5, 'Offline Dataset D', fontsize=11, fontweight='bold', ha='center', color='white')
    ax.text(8, 8.15, '(s, a, r, s\') tuples', fontsize=9, ha='center', color='white')

    # Arrows to methods
    ax.annotate('', xy=(3, 7), xytext=(6, 8),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))
    ax.annotate('', xy=(8, 7), xytext=(8, 8),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))
    ax.annotate('', xy=(13, 7), xytext=(10, 8),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    # FQE Method
    fqe_box = FancyBboxPatch((0.5, 4.5), 5, 2.5, boxstyle="round,pad=0.05",
                              facecolor='#3498DB', edgecolor='#2980B9', linewidth=2)
    ax.add_patch(fqe_box)
    ax.text(3, 6.7, 'Fitted Q-Evaluation (FQE)', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(3, 6.3, '1. Train Q(s,a) network', fontsize=8, ha='center', color='white')
    ax.text(3, 5.9, '2. Iterate: Q ← r + γQ(s\',π(s\'))', fontsize=8, ha='center', color='white')
    ax.text(3, 5.5, '3. Estimate: V(π) = E[Q(s₀,π(s₀))]', fontsize=8, ha='center', color='white')
    ax.text(3, 5.0, '✓ Model-based estimate', fontsize=8, ha='center', color='#2ECC71')
    ax.text(3, 4.7, '✗ Requires function approx.', fontsize=8, ha='center', color='#E74C3C')

    # IS/WIS Method
    is_box = FancyBboxPatch((5.5, 4.5), 5, 2.5, boxstyle="round,pad=0.05",
                             facecolor='#E67E22', edgecolor='#D35400', linewidth=2)
    ax.add_patch(is_box)
    ax.text(8, 6.7, 'Importance Sampling (IS/WIS)', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(8, 6.3, 'Reweight trajectories:', fontsize=8, ha='center', color='white')
    ax.text(8, 5.9, 'ρ = π(a|s) / β(a|s)', fontsize=9, ha='center', color='white')
    ax.text(8, 5.5, 'V(π) = E_β[ρ · G]', fontsize=9, ha='center', color='white')
    ax.text(8, 5.0, '✓ Unbiased (IS)', fontsize=8, ha='center', color='#2ECC71')
    ax.text(8, 4.7, '✗ High variance', fontsize=8, ha='center', color='#E74C3C')

    # DR Method
    dr_box = FancyBboxPatch((10.5, 4.5), 5, 2.5, boxstyle="round,pad=0.05",
                             facecolor='#1ABC9C', edgecolor='#16A085', linewidth=2)
    ax.add_patch(dr_box)
    ax.text(13, 6.7, 'Doubly Robust (DR)', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(13, 6.3, 'Combines FQE + IS:', fontsize=8, ha='center', color='white')
    ax.text(13, 5.9, 'V_DR = V_FQE + IS correction', fontsize=8, ha='center', color='white')
    ax.text(13, 5.5, '= 0.5·V_FQE + 0.5·V_WIS', fontsize=8, ha='center', color='white')
    ax.text(13, 5.0, '✓ Robust to errors', fontsize=8, ha='center', color='#2ECC71')
    ax.text(13, 4.7, '✓ Lower variance than IS', fontsize=8, ha='center', color='#2ECC71')

    # Arrows to output
    ax.annotate('', xy=(8, 3.5), xytext=(3, 4.5),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))
    ax.annotate('', xy=(8, 3.5), xytext=(8, 4.5),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))
    ax.annotate('', xy=(8, 3.5), xytext=(13, 4.5),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    # Output
    output_box = FancyBboxPatch((5, 2.2), 6, 1.3, boxstyle="round,pad=0.05",
                                 facecolor='#E74C3C', edgecolor='#C0392B', linewidth=2)
    ax.add_patch(output_box)
    ax.text(8, 3.1, 'Policy Value Estimate', fontsize=11, fontweight='bold', ha='center', color='white')
    ax.text(8, 2.65, 'V(π) ± confidence interval', fontsize=9, ha='center', color='white')

    # Clinical Metrics Box
    metrics_box = FancyBboxPatch((2, 0.5), 12, 1.4, boxstyle="round,pad=0.05",
                                  facecolor='#2C3E50', edgecolor='#1A252F', linewidth=2)
    ax.add_patch(metrics_box)
    ax.text(8, 1.5, 'CLINICAL METRICS', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(8, 1.1, 'TIR (70-180): >70%  |  TBR (<70): <4%  |  TAR (>180): <25%  |  LBGI: <2.5  |  HBGI: <5',
            fontsize=9, ha='center', color='white')
    ax.text(8, 0.75, 'Glycemic Variability: CV < 36%', fontsize=8, ha='center', color='#BDC3C7')

    plt.tight_layout()
    plt.savefig('diagrams/05_evaluation_methods.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Created: diagrams/05_evaluation_methods.png")


def create_algorithm_comparison_diagram():
    """Create algorithm comparison diagram"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Title
    ax.text(8, 9.5, 'ALGORITHM COMPARISON: PID vs MPC vs ONLINE RL vs OFFLINE RL',
            fontsize=13, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#2C3E50', edgecolor='none'),
            color='white')

    # Headers
    headers = ['Aspect', 'PID', 'MPC', 'Online RL\n(PPO)', 'Offline RL\n(DT/TT)']
    header_colors = ['#7F8C8D', '#3498DB', '#E67E22', '#9B59B6', '#27AE60']

    for i, (header, color) in enumerate(zip(headers, header_colors)):
        box = FancyBboxPatch((0.3 + i*3.1, 8.2), 2.9, 0.8, boxstyle="round,pad=0.02",
                              facecolor=color, edgecolor='none')
        ax.add_patch(box)
        ax.text(1.75 + i*3.1, 8.6, header, fontsize=9, fontweight='bold', ha='center', va='center', color='white')

    # Data rows
    rows = [
        ['Model Required', 'No', 'Yes (explicit)', 'No', 'No'],
        ['Prediction', 'None', 'Yes', 'Implicit', 'Implicit'],
        ['Safety', 'Limited', 'Constraints', 'Risky exploration', 'Safe (no explore)'],
        ['Adaptability', 'Manual tuning', 'Model update', 'Online learning', 'Fixed policy'],
        ['Computation', 'Very Low', 'High (real-time)', 'Medium', 'Low (inference)'],
        ['Data Efficiency', 'N/A', 'N/A', 'Low', 'High'],
        ['Patient Specific', 'Tuning needed', 'Model fitting', 'Learns from data', 'Learns from data'],
    ]

    row_colors = ['#ECF0F1', '#FFFFFF']

    for row_idx, row in enumerate(rows):
        y = 7.5 - row_idx * 0.9
        bg_color = row_colors[row_idx % 2]

        for col_idx, cell in enumerate(row):
            box = FancyBboxPatch((0.3 + col_idx*3.1, y), 2.9, 0.7, boxstyle="round,pad=0.02",
                                  facecolor=bg_color, edgecolor='#BDC3C7', linewidth=0.5)
            ax.add_patch(box)

            # Color code certain values
            color = '#2C3E50'
            if cell in ['Safe (no explore)', 'High', 'Low (inference)']:
                color = '#27AE60'
            elif cell in ['Risky exploration', 'Low', 'High (real-time)']:
                color = '#E74C3C'
            elif cell == 'Yes (explicit)':
                color = '#E67E22'

            ax.text(1.75 + col_idx*3.1, y + 0.35, cell, fontsize=8, ha='center', va='center', color=color)

    # Summary box
    summary_box = FancyBboxPatch((1, 0.5), 14, 1.5, boxstyle="round,pad=0.05",
                                  facecolor='#27AE60', edgecolor='#1E8449', linewidth=2)
    ax.add_patch(summary_box)
    ax.text(8, 1.7, 'OFFLINE RL ADVANTAGES', fontsize=11, fontweight='bold', ha='center', color='white')
    ax.text(8, 1.25, '✓ No dangerous exploration during training  |  ✓ Learns from existing clinical data  |  ✓ Fast inference',
            fontsize=9, ha='center', color='white')
    ax.text(8, 0.85, '✓ No explicit patient model required  |  ✓ Captures nonlinear dynamics  |  ✓ Regulatory-friendly (fixed policy)',
            fontsize=9, ha='center', color='white')

    plt.tight_layout()
    plt.savefig('diagrams/06_algorithm_comparison.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Created: diagrams/06_algorithm_comparison.png")


def create_clinical_metrics_diagram():
    """Create clinical metrics visualization"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Left: Blood Glucose Zones
    ax1 = axes[0]
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis('off')
    ax1.set_title('Blood Glucose Clinical Zones', fontsize=14, fontweight='bold', pad=20)

    zones = [
        ('>250', 'Severe Hyperglycemia', '#C0392B', '<5%', 0),
        ('180-250', 'Hyperglycemia', '#E74C3C', '<25%', 1.5),
        ('70-180', 'TARGET RANGE', '#27AE60', '>70%', 3),
        ('54-70', 'Hypoglycemia', '#F39C12', '<4%', 5.5),
        ('<54', 'Severe Hypoglycemia', '#8E44AD', '<1%', 7),
    ]

    for i, (bg_range, label, color, target, y) in enumerate(zones):
        height = 1.3 if i == 2 else 1.0
        box = FancyBboxPatch((1, 8.5 - y - height), 8, height, boxstyle="round,pad=0.02",
                              facecolor=color, edgecolor='none', alpha=0.9)
        ax1.add_patch(box)
        ax1.text(2, 8.5 - y - height/2 + 0.1, f'{bg_range} mg/dL', fontsize=10, fontweight='bold',
                va='center', color='white')
        ax1.text(5, 8.5 - y - height/2 + 0.1, label, fontsize=10, va='center', color='white')
        ax1.text(8, 8.5 - y - height/2 + 0.1, f'Target: {target}', fontsize=9, va='center', color='white')

    # Right: Risk Index Scale
    ax2 = axes[1]
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis('off')
    ax2.set_title('LBGI/HBGI Risk Indices', fontsize=14, fontweight='bold', pad=20)

    # LBGI Scale
    ax2.text(5, 9, 'LBGI (Low Blood Glucose Index)', fontsize=11, fontweight='bold', ha='center')
    ax2.text(5, 8.5, 'Hypoglycemia Risk Assessment', fontsize=9, ha='center', color='#7F8C8D')

    lbgi_zones = [
        ('< 2.5', 'Low Risk', '#27AE60'),
        ('2.5 - 5', 'Moderate Risk', '#F39C12'),
        ('> 5', 'High Risk', '#E74C3C'),
    ]

    for i, (value, risk, color) in enumerate(lbgi_zones):
        box = FancyBboxPatch((1 + i*2.7, 7.2), 2.5, 0.8, boxstyle="round,pad=0.02",
                              facecolor=color, edgecolor='none')
        ax2.add_patch(box)
        ax2.text(2.25 + i*2.7, 7.7, value, fontsize=10, fontweight='bold', ha='center', color='white')
        ax2.text(2.25 + i*2.7, 7.4, risk, fontsize=8, ha='center', color='white')

    # HBGI Scale
    ax2.text(5, 6, 'HBGI (High Blood Glucose Index)', fontsize=11, fontweight='bold', ha='center')
    ax2.text(5, 5.5, 'Hyperglycemia Risk Assessment', fontsize=9, ha='center', color='#7F8C8D')

    hbgi_zones = [
        ('< 5', 'Low Risk', '#27AE60'),
        ('5 - 10', 'Moderate Risk', '#F39C12'),
        ('> 10', 'High Risk', '#E74C3C'),
    ]

    for i, (value, risk, color) in enumerate(hbgi_zones):
        box = FancyBboxPatch((1 + i*2.7, 4.2), 2.5, 0.8, boxstyle="round,pad=0.02",
                              facecolor=color, edgecolor='none')
        ax2.add_patch(box)
        ax2.text(2.25 + i*2.7, 4.7, value, fontsize=10, fontweight='bold', ha='center', color='white')
        ax2.text(2.25 + i*2.7, 4.4, risk, fontsize=8, ha='center', color='white')

    # Glycemic Variability
    ax2.text(5, 3, 'Glycemic Variability (CV)', fontsize=11, fontweight='bold', ha='center')
    ax2.text(5, 2.5, 'Coefficient of Variation Target: < 36%', fontsize=9, ha='center', color='#7F8C8D')

    cv_box = FancyBboxPatch((2, 1.5), 6, 0.8, boxstyle="round,pad=0.02",
                             facecolor='#3498DB', edgecolor='#2980B9', linewidth=2)
    ax2.add_patch(cv_box)
    ax2.text(5, 1.9, 'CV = (SD / Mean) × 100%', fontsize=10, ha='center', color='white')

    plt.tight_layout()
    plt.savefig('diagrams/07_clinical_metrics.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Created: diagrams/07_clinical_metrics.png")


def create_complete_pipeline_diagram():
    """Create complete end-to-end pipeline diagram"""
    fig, ax = plt.subplots(1, 1, figsize=(18, 12))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Title
    ax.text(9, 11.5, 'COMPLETE OFFLINE RL PIPELINE FOR T1D GLUCOSE CONTROL',
            fontsize=14, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#2C3E50', edgecolor='none'),
            color='white')

    # Step 1: Environment Setup
    step1_box = FancyBboxPatch((0.5, 9), 4, 2, boxstyle="round,pad=0.05",
                                facecolor='#3498DB', edgecolor='#2980B9', linewidth=2)
    ax.add_patch(step1_box)
    ax.text(2.5, 10.6, '1. ENVIRONMENT', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(2.5, 10.2, 'SimGlucose / DummyT1DEnv', fontsize=8, ha='center', color='white')
    ax.text(2.5, 9.8, 'Virtual Patients', fontsize=8, ha='center', color='white')
    ax.text(2.5, 9.4, 'Meal Scenarios', fontsize=8, ha='center', color='white')

    # Step 2: Behavior Policy
    step2_box = FancyBboxPatch((5, 9), 4, 2, boxstyle="round,pad=0.05",
                                facecolor='#9B59B6', edgecolor='#8E44AD', linewidth=2)
    ax.add_patch(step2_box)
    ax.text(7, 10.6, '2. BEHAVIOR POLICY', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(7, 10.2, 'PID-IF Controller', fontsize=8, ha='center', color='white')
    ax.text(7, 9.8, 'PPO-RNN Agent', fontsize=8, ha='center', color='white')
    ax.text(7, 9.4, 'Safe exploration', fontsize=8, ha='center', color='white')

    # Step 3: Data Collection
    step3_box = FancyBboxPatch((9.5, 9), 4, 2, boxstyle="round,pad=0.05",
                                facecolor='#27AE60', edgecolor='#1E8449', linewidth=2)
    ax.add_patch(step3_box)
    ax.text(11.5, 10.6, '3. DATA COLLECTION', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(11.5, 10.2, 'trajectories_ppo.csv', fontsize=8, ha='center', color='white')
    ax.text(11.5, 9.8, '(s, a, r, s\') tuples', fontsize=8, ha='center', color='white')
    ax.text(11.5, 9.4, '~10,000+ transitions', fontsize=8, ha='center', color='white')

    # Step 4: Offline Training
    step4_box = FancyBboxPatch((14, 9), 3.5, 2, boxstyle="round,pad=0.05",
                                facecolor='#E67E22', edgecolor='#D35400', linewidth=2)
    ax.add_patch(step4_box)
    ax.text(15.75, 10.6, '4. OFFLINE TRAINING', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(15.75, 10.2, 'Decision Transformer', fontsize=8, ha='center', color='white')
    ax.text(15.75, 9.8, 'Trajectory Transformer', fontsize=8, ha='center', color='white')
    ax.text(15.75, 9.4, 'No env interaction!', fontsize=8, ha='center', color='#2ECC71')

    # Arrows between top boxes
    for x in [4.5, 9, 13.5]:
        ax.annotate('', xy=(x + 0.5, 10), xytext=(x, 10),
                    arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    # Step 5: Model Checkpoint
    step5_box = FancyBboxPatch((7, 6.5), 4, 1.5, boxstyle="round,pad=0.05",
                                facecolor='#1ABC9C', edgecolor='#16A085', linewidth=2)
    ax.add_patch(step5_box)
    ax.text(9, 7.5, '5. TRAINED MODEL', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(9, 7.1, 'dt_model.pt / tt_model.pt', fontsize=8, ha='center', color='white')
    ax.text(9, 6.75, 'Ready for evaluation', fontsize=8, ha='center', color='white')

    # Arrow from step 4 to step 5
    ax.annotate('', xy=(11, 7.25), xytext=(14, 9),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2, connectionstyle='arc3,rad=-0.2'))

    # Step 6a: Online Evaluation
    step6a_box = FancyBboxPatch((2, 4), 5, 2, boxstyle="round,pad=0.05",
                                 facecolor='#E74C3C', edgecolor='#C0392B', linewidth=2)
    ax.add_patch(step6a_box)
    ax.text(4.5, 5.6, '6a. ONLINE EVALUATION', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(4.5, 5.2, 'Deploy in simulator', fontsize=8, ha='center', color='white')
    ax.text(4.5, 4.8, 'Run N episodes', fontsize=8, ha='center', color='white')
    ax.text(4.5, 4.4, 'Measure actual BG outcomes', fontsize=8, ha='center', color='white')

    # Step 6b: Offline Evaluation
    step6b_box = FancyBboxPatch((11, 4), 5, 2, boxstyle="round,pad=0.05",
                                 facecolor='#F39C12', edgecolor='#D68910', linewidth=2)
    ax.add_patch(step6b_box)
    ax.text(13.5, 5.6, '6b. OFFLINE EVALUATION', fontsize=10, fontweight='bold', ha='center', color='white')
    ax.text(13.5, 5.2, 'FQE, IS, WIS, DR', fontsize=8, ha='center', color='white')
    ax.text(13.5, 4.8, 'No env needed', fontsize=8, ha='center', color='white')
    ax.text(13.5, 4.4, 'Statistical estimates', fontsize=8, ha='center', color='white')

    # Arrows from step 5 to evaluations
    ax.annotate('', xy=(7, 5), xytext=(9, 6.5),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))
    ax.annotate('', xy=(11, 5), xytext=(9, 6.5),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    # Step 7: Results
    step7_box = FancyBboxPatch((5.5, 1), 7, 2.2, boxstyle="round,pad=0.05",
                                facecolor='#2C3E50', edgecolor='#1A252F', linewidth=2)
    ax.add_patch(step7_box)
    ax.text(9, 2.8, '7. CLINICAL METRICS & RESULTS', fontsize=11, fontweight='bold', ha='center', color='white')
    ax.text(9, 2.35, 'TIR (70-180): >70%  |  TBR (<70): <4%  |  TAR (>180): <25%', fontsize=8, ha='center', color='white')
    ax.text(9, 1.95, 'LBGI: <2.5  |  HBGI: <5  |  CV: <36%', fontsize=8, ha='center', color='white')
    ax.text(9, 1.55, 'Policy comparison & validation', fontsize=8, ha='center', color='#BDC3C7')
    ax.text(9, 1.2, 'results/*.csv', fontsize=8, ha='center', color='#1ABC9C')

    # Arrows to results
    ax.annotate('', xy=(7.5, 3.2), xytext=(4.5, 4),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))
    ax.annotate('', xy=(10.5, 3.2), xytext=(13.5, 4),
                arrowprops=dict(arrowstyle='->', color='#34495E', lw=2))

    # Key files annotation
    files_box = FancyBboxPatch((0.5, 0.5), 4.5, 2.5, boxstyle="round,pad=0.05",
                                facecolor='#ECF0F1', edgecolor='#BDC3C7', linewidth=1)
    ax.add_patch(files_box)
    ax.text(2.75, 2.7, 'Key Scripts:', fontsize=9, fontweight='bold', ha='center')
    ax.text(2.75, 2.3, 'train_ppo_rnn.py', fontsize=8, ha='center', color='#9B59B6')
    ax.text(2.75, 1.95, 'train_dt.py / train_tt.py', fontsize=8, ha='center', color='#E67E22')
    ax.text(2.75, 1.6, 'evaluate.py', fontsize=8, ha='center', color='#E74C3C')
    ax.text(2.75, 1.25, 'offline_evaluation.py', fontsize=8, ha='center', color='#F39C12')
    ax.text(2.75, 0.9, 'run_academic_demo.py', fontsize=8, ha='center', color='#2C3E50')

    plt.tight_layout()
    plt.savefig('diagrams/08_complete_pipeline.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Created: diagrams/08_complete_pipeline.png")


def main():
    print("Generating system flow diagrams...")
    print("=" * 50)

    create_high_level_architecture()
    create_control_system_diagram()
    create_decision_transformer_architecture()
    create_data_flow_diagram()
    create_evaluation_methods_diagram()
    create_algorithm_comparison_diagram()
    create_clinical_metrics_diagram()
    create_complete_pipeline_diagram()

    print("=" * 50)
    print("All diagrams generated successfully!")
    print("Output directory: diagrams/")
    print("\nGenerated files:")
    print("  01_high_level_architecture.png")
    print("  02_control_system_diagram.png")
    print("  03_decision_transformer_architecture.png")
    print("  04_data_flow_pipeline.png")
    print("  05_evaluation_methods.png")
    print("  06_algorithm_comparison.png")
    print("  07_clinical_metrics.png")
    print("  08_complete_pipeline.png")


if __name__ == "__main__":
    main()
