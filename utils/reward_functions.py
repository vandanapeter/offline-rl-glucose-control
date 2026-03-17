"""
Reward Functions for Blood Glucose Control

Implements various reward designs for offline RL:
1. Simple binary reward (baseline)
2. Asymmetric risk-based reward (clinical)
3. LBGI/HBGI-inspired continuous reward
4. Parameterized tunable reward

Based on:
- "Blood Glucose Risk Symmetrization" (Kovatchev et al., 1997)
- "Evaluation of Algorithms for Closed-Loop Control" (Clarke et al.)
"""

from typing import Union
import numpy as np


# ============================================================================
# Simple Reward (Baseline)
# ============================================================================

def bg_reward(bg_mg_dl: Union[float, int]) -> float:
    """Simple reward function from the paper.

    - +1   if BG in [70, 180]
    -  0   if BG in [10, 69] or [181, 1000]
    - -100 otherwise (catastrophic)
    """
    bg = float(bg_mg_dl)
    if 70.0 <= bg <= 180.0:
        return 1.0
    if 10.0 <= bg <= 69.0 or 181.0 <= bg <= 1000.0:
        return 0.0
    return -100.0


# ============================================================================
# Asymmetric Risk Reward (Clinical)
# ============================================================================

def asymmetric_risk_reward(bg_mg_dl: Union[float, int], 
                           target: float = 112.5) -> float:
    """Asymmetric reward that penalizes hypoglycemia MORE than hyperglycemia.
    
    Clinical rationale: Hypoglycemia (<70 mg/dL) is immediately dangerous
    (seizures, death), while hyperglycemia causes long-term damage but is
    less acutely dangerous.
    
    Args:
        bg_mg_dl: Blood glucose in mg/dL
        target: Target glucose (default: 112.5 = midpoint of 70-180 range)
    
    Returns:
        Reward value (higher is better)
    """
    bg = float(bg_mg_dl)
    
    # Severe danger zones
    if bg < 40.0:  # Severe hypoglycemia
        return -100.0
    if bg > 400.0:  # Severe hyperglycemia  
        return -50.0
    
    # Hypoglycemia (<70) - penalize heavily and asymmetrically
    if bg < 70.0:
        # Penalty increases as BG drops below 70
        penalty = -2.0 * ((70.0 - bg) / 30.0) ** 2
        return max(penalty, -10.0)
    
    # Hyperglycemia (>180) - penalize less severely
    if bg > 180.0:
        # Penalty increases as BG rises above 180
        penalty = -0.5 * ((bg - 180.0) / 100.0) ** 1.5
        return max(penalty, -5.0)
    
    # In range [70, 180] - positive reward based on distance from target
    distance = abs(bg - target) / (180.0 - 70.0)  # Normalized distance
    return 1.0 - 0.5 * distance  # Max 1.0 at target, min 0.5 at edges


# ============================================================================
# LBGI/HBGI-Based Reward (Literature Standard)
# ============================================================================

def risk_index_transform(bg_mg_dl: float) -> float:
    """Blood glucose risk function transformation.
    
    Based on Kovatchev et al. (1997) symmetrization:
    f(BG) = 1.509 * (ln(BG)^1.084 - 5.381)
    
    This transforms the asymmetric BG scale into a symmetric risk scale
    centered at ~112.5 mg/dL.
    """
    bg = max(10.0, min(600.0, float(bg_mg_dl)))
    return 1.509 * ((np.log(bg) ** 1.084) - 5.381)


def lbgi(bg_series: np.ndarray) -> float:
    """Low Blood Glucose Index - Risk of hypoglycemia.
    
    LBGI < 2.5: Low risk
    LBGI 2.5-5: Moderate risk  
    LBGI > 5: High risk
    
    Args:
        bg_series: Array of BG values in mg/dL
        
    Returns:
        LBGI value (lower is better)
    """
    bg = np.asarray(bg_series, dtype=float)
    f = np.array([risk_index_transform(b) for b in bg])
    rl = 10 * np.minimum(f, 0) ** 2  # Only negative f values (low BG)
    return float(np.mean(rl))


def hbgi(bg_series: np.ndarray) -> float:
    """High Blood Glucose Index - Risk of hyperglycemia.
    
    HBGI < 5: Low risk
    HBGI 5-10: Moderate risk
    HBGI > 10: High risk
    
    Args:
        bg_series: Array of BG values in mg/dL
        
    Returns:
        HBGI value (lower is better)
    """
    bg = np.asarray(bg_series, dtype=float)
    f = np.array([risk_index_transform(b) for b in bg])
    rh = 10 * np.maximum(f, 0) ** 2  # Only positive f values (high BG)
    return float(np.mean(rh))


def bgri(bg_series: np.ndarray) -> float:
    """Blood Glucose Risk Index - Combined risk.
    
    BGRI = LBGI + HBGI
    
    Lower is better.
    """
    return lbgi(bg_series) + hbgi(bg_series)


def lbgi_hbgi_reward(bg_mg_dl: Union[float, int]) -> float:
    """Reward function based on LBGI/HBGI risk symmetrization.
    
    Converts the clinical risk index to a reward signal.
    Uses instantaneous risk rather than aggregate LBGI/HBGI.
    
    Args:
        bg_mg_dl: Blood glucose in mg/dL
        
    Returns:
        Reward (higher is better, centered around 0)
    """
    bg = float(bg_mg_dl)
    f = risk_index_transform(bg)
    
    # Instantaneous risk
    if f < 0:  # Low BG risk
        risk = 10 * f ** 2
        return -2.0 * risk  # Penalize hypo more
    else:  # High BG risk
        risk = 10 * f ** 2
        return -risk  # Standard penalty for hyper


# ============================================================================
# Zone-Based Clinical Reward
# ============================================================================

def zone_reward(bg_mg_dl: Union[float, int]) -> float:
    """Zone-based reward following clinical guidelines.
    
    Zones:
    - Zone A: 70-140 mg/dL (optimal) → +1.0
    - Zone B: 140-180 mg/dL (acceptable) → +0.5  
    - Zone C: 180-250 mg/dL (elevated) → -0.5
    - Zone D: 250-400 mg/dL (high) → -2.0
    - Zone E: 50-70 mg/dL (low) → -3.0
    - Zone F: <50 or >400 mg/dL (dangerous) → -10.0
    
    Args:
        bg_mg_dl: Blood glucose in mg/dL
        
    Returns:
        Zone-based reward
    """
    bg = float(bg_mg_dl)
    
    if 70.0 <= bg <= 140.0:
        return 1.0  # Optimal
    elif 140.0 < bg <= 180.0:
        return 0.5  # Acceptable
    elif 180.0 < bg <= 250.0:
        return -0.5  # Elevated
    elif 250.0 < bg <= 400.0:
        return -2.0  # High
    elif 50.0 <= bg < 70.0:
        return -3.0  # Low (more dangerous)
    else:
        return -10.0  # Dangerous


# ============================================================================
# Magni Risk Reward (Research Standard)
# ============================================================================

def magni_risk(bg_mg_dl: float) -> float:
    """Magni risk function for glucose variability.
    
    Based on Magni et al. (2007) - commonly used in AP research.
    
    Returns a risk value where:
    - Minimum risk (0) at ~112 mg/dL
    - Asymmetric increase for hypo/hyper
    """
    bg = max(1.0, float(bg_mg_dl))
    
    # Risk function parameters
    a = 1.0
    b = 1.5
    c = 100.0
    
    if bg < 112.5:
        # Hypoglycemia risk (steeper)
        risk = 10 * ((np.log(bg) - np.log(112.5)) ** 2)
    else:
        # Hyperglycemia risk (less steep)
        risk = 5 * ((np.log(bg) - np.log(112.5)) ** 2)
    
    return risk


def magni_reward(bg_mg_dl: Union[float, int]) -> float:
    """Reward based on Magni risk function.
    
    Converts Magni risk to reward signal.
    """
    risk = magni_risk(float(bg_mg_dl))
    # Convert risk to reward: higher risk = lower reward
    return 1.0 / (1.0 + risk) - 0.5  # Range: [-0.5, 0.5]


# ============================================================================
# Configurable Reward Factory
# ============================================================================

REWARD_FUNCTIONS = {
    "simple": bg_reward,
    "asymmetric": asymmetric_risk_reward,
    "lbgi_hbgi": lbgi_hbgi_reward,
    "zone": zone_reward,
    "magni": magni_reward,
}


def get_reward_function(name: str = "asymmetric"):
    """Get reward function by name.
    
    Args:
        name: One of "simple", "asymmetric", "lbgi_hbgi", "zone", "magni"
        
    Returns:
        Reward function callable
    """
    if name not in REWARD_FUNCTIONS:
        raise ValueError(f"Unknown reward function: {name}. "
                        f"Available: {list(REWARD_FUNCTIONS.keys())}")
    return REWARD_FUNCTIONS[name]
