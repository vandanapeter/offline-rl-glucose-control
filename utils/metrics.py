"""
Clinical Metrics for Blood Glucose Control Evaluation

Implements standard clinical metrics for T1D control assessment:
- Time-in-Range (TIR) statistics
- Low/High Blood Glucose Index (LBGI/HBGI)
- Glycemic variability metrics
- Clarke Error Grid Analysis approximation

Based on:
- "Glucose Variability: A Review" (Service, 2013)
- "Blood Glucose Risk Index" (Kovatchev et al., 1997)
- "The Clarke Error Grid" (Clarke et al., 1987)
"""

import numpy as np
from typing import Sequence, Dict, Tuple


# ============================================================================
# Time-in-Range Metrics
# ============================================================================

def time_in_ranges(bg_series: Sequence[float]) -> Dict[str, float]:
    """Compute fraction of time in clinical glucose ranges.
    
    Standard ranges (mg/dL):
    - severe_hypo: < 54 (Level 2 hypoglycemia)
    - hypo:        [54, 70) (Level 1 hypoglycemia)
    - in_range:    [70, 180] (Target range)
    - hyper:       (180, 250] (Level 1 hyperglycemia)
    - severe_hyper: > 250 (Level 2 hyperglycemia)
    
    Clinical targets (ADA/EASD consensus):
    - TIR (70-180): > 70%
    - TBR (<70): < 4%
    - TBR (<54): < 1%
    - TAR (>180): < 25%
    - TAR (>250): < 5%
    
    Args:
        bg_series: Sequence of blood glucose values in mg/dL
        
    Returns:
        Dictionary with fraction of time in each range
    """
    bg = np.asarray(bg_series, dtype=float)
    n = max(len(bg), 1)
    
    return {
        "severe_hypo": float(np.mean(bg < 54.0)),      # Level 2 hypo
        "hypo": float(np.mean((bg >= 54.0) & (bg < 70.0))),  # Level 1 hypo
        "in_range": float(np.mean((bg >= 70.0) & (bg <= 180.0))),  # Target
        "hyper": float(np.mean((bg > 180.0) & (bg <= 250.0))),  # Level 1 hyper
        "severe_hyper": float(np.mean(bg > 250.0)),    # Level 2 hyper
        # Combined metrics
        "below_range": float(np.mean(bg < 70.0)),      # TBR total
        "above_range": float(np.mean(bg > 180.0)),     # TAR total
    }


def tir_summary(bg_series: Sequence[float]) -> Dict[str, float]:
    """Compute summary TIR statistics with clinical targets.
    
    Returns TIR metrics with comparison to clinical targets.
    """
    tir = time_in_ranges(bg_series)
    
    return {
        "TIR_70_180": tir["in_range"],
        "TIR_target_met": tir["in_range"] >= 0.70,
        "TBR_70": tir["below_range"],
        "TBR_target_met": tir["below_range"] < 0.04,
        "TBR_54": tir["severe_hypo"],
        "TBR_54_target_met": tir["severe_hypo"] < 0.01,
        "TAR_180": tir["above_range"],
        "TAR_target_met": tir["above_range"] < 0.25,
        "TAR_250": tir["severe_hyper"],
        "TAR_250_target_met": tir["severe_hyper"] < 0.05,
    }


# ============================================================================
# Blood Glucose Risk Indices (LBGI/HBGI)
# ============================================================================

def risk_function(bg_mg_dl: float) -> float:
    """Kovatchev's blood glucose risk symmetrization function.
    
    Transforms the asymmetric BG scale to a symmetric risk scale:
    f(BG) = 1.509 * (ln(BG)^1.084 - 5.381)
    
    Properties:
    - f(112.5) ≈ 0 (euglycemic center)
    - f(BG) < 0 for BG < 112.5 (hypoglycemia risk)
    - f(BG) > 0 for BG > 112.5 (hyperglycemia risk)
    """
    bg = max(20.0, min(600.0, float(bg_mg_dl)))
    return 1.509 * ((np.log(bg) ** 1.084) - 5.381)


def lbgi(bg_series: Sequence[float]) -> float:
    """Low Blood Glucose Index - quantifies hypoglycemia risk.
    
    Interpretation:
    - LBGI < 2.5: Low risk of hypoglycemia
    - LBGI 2.5-5: Moderate risk
    - LBGI > 5: High risk
    
    Args:
        bg_series: Sequence of BG values in mg/dL
        
    Returns:
        LBGI score (lower is better)
    """
    bg = np.asarray(bg_series, dtype=float)
    f = np.array([risk_function(b) for b in bg])
    # Only count negative risk values (hypoglycemia)
    rl = 10 * np.minimum(f, 0) ** 2
    return float(np.mean(rl))


def hbgi(bg_series: Sequence[float]) -> float:
    """High Blood Glucose Index - quantifies hyperglycemia risk.
    
    Interpretation:
    - HBGI < 5: Low risk of hyperglycemia
    - HBGI 5-10: Moderate risk
    - HBGI > 10: High risk
    
    Args:
        bg_series: Sequence of BG values in mg/dL
        
    Returns:
        HBGI score (lower is better)
    """
    bg = np.asarray(bg_series, dtype=float)
    f = np.array([risk_function(b) for b in bg])
    # Only count positive risk values (hyperglycemia)
    rh = 10 * np.maximum(f, 0) ** 2
    return float(np.mean(rh))


def bgri(bg_series: Sequence[float]) -> float:
    """Blood Glucose Risk Index - total glycemic risk.
    
    BGRI = LBGI + HBGI
    
    Lower values indicate better overall glycemic control.
    """
    return lbgi(bg_series) + hbgi(bg_series)


def clarke_risk_index(bg_series: Sequence[float], target: float = 112.5) -> float:
    """Simplified Clarke-style risk index.
    
    Computes mean squared relative error from target glucose.
    
    Note: This is a simplified surrogate, not the full Clarke Error Grid Analysis.
    For proper CEG analysis, reference glucose values are needed.
    
    Args:
        bg_series: Sequence of BG values in mg/dL
        target: Target glucose level (default: 112.5 mg/dL)
        
    Returns:
        Risk index score (lower is better)
    """
    bg = np.asarray(bg_series, dtype=float)
    eps = 1e-6
    rel_err = (bg - target) / (target + eps)
    return float(np.mean(rel_err ** 2))


# ============================================================================
# Glycemic Variability Metrics
# ============================================================================

def glycemic_variability(bg_series: Sequence[float]) -> Dict[str, float]:
    """Compute glycemic variability metrics.
    
    Includes:
    - Mean glucose
    - Standard deviation (SD)
    - Coefficient of variation (CV)
    - Mean Amplitude of Glycemic Excursions (MAGE) approximation
    - Interquartile range (IQR)
    
    Clinical target: CV < 36% indicates stable glycemic control
    """
    bg = np.asarray(bg_series, dtype=float)
    
    mean_bg = float(np.mean(bg))
    std_bg = float(np.std(bg))
    cv = (std_bg / mean_bg * 100) if mean_bg > 0 else 0.0
    
    # MAGE approximation: mean of excursions > 1 SD
    diffs = np.abs(np.diff(bg))
    excursions = diffs[diffs > std_bg]
    mage = float(np.mean(excursions)) if len(excursions) > 0 else 0.0
    
    # IQR
    q75, q25 = np.percentile(bg, [75, 25])
    iqr = q75 - q25
    
    return {
        "mean_glucose": mean_bg,
        "std_glucose": std_bg,
        "cv_percent": cv,
        "cv_target_met": cv < 36.0,  # Clinical target
        "mage": mage,
        "iqr": float(iqr),
        "min_glucose": float(np.min(bg)),
        "max_glucose": float(np.max(bg)),
        "range": float(np.max(bg) - np.min(bg)),
    }


# ============================================================================
# Clarke Error Grid Analysis (Approximation)
# ============================================================================

def clarke_error_zone(reference_bg: float, predicted_bg: float) -> str:
    """Determine Clarke Error Grid zone for a single point.
    
    Zones:
    - Zone A: Clinically accurate (within 20% or both < 70)
    - Zone B: Benign errors (would not lead to inappropriate treatment)
    - Zone C: Unnecessary treatment errors
    - Zone D: Dangerous failure to detect (hypo or hyper)
    - Zone E: Erroneous treatment (opposite of correct)
    
    Args:
        reference_bg: True/reference blood glucose (mg/dL)
        predicted_bg: Predicted/measured blood glucose (mg/dL)
        
    Returns:
        Zone letter ('A', 'B', 'C', 'D', or 'E')
    """
    ref = float(reference_bg)
    pred = float(predicted_bg)
    
    # Zone A: within 20% or both < 70 mg/dL
    if ref <= 70 and pred <= 70:
        return 'A'
    if ref >= 70 and abs(pred - ref) <= 0.20 * ref:
        return 'A'
    
    # Zone E: erroneous treatment
    if (ref >= 180 and pred <= 70) or (ref <= 70 and pred >= 180):
        return 'E'
    
    # Zone D: dangerous failure to detect
    if (ref > 240 and pred < 70) or (ref < 70 and pred > 180):
        return 'D'
    
    # Zone C: unnecessary treatment
    if (ref >= 70 and ref <= 180 and pred > 180) or \
       (ref >= 70 and ref <= 180 and pred < 70):
        return 'C'
    
    # Zone B: benign errors (catch-all)
    return 'B'


def clarke_error_grid_analysis(
    reference_bg: Sequence[float], 
    predicted_bg: Sequence[float]
) -> Dict[str, float]:
    """Perform Clarke Error Grid Analysis.
    
    Computes the percentage of points in each zone of the Clarke Error Grid.
    
    Clinical interpretation:
    - Zones A+B should contain > 99% of points for acceptable accuracy
    - Zone A alone should contain > 95% for clinical accuracy
    
    Args:
        reference_bg: Sequence of reference/true glucose values (mg/dL)
        predicted_bg: Sequence of predicted/measured glucose values (mg/dL)
        
    Returns:
        Dictionary with percentage in each zone
    """
    ref = np.asarray(reference_bg, dtype=float)
    pred = np.asarray(predicted_bg, dtype=float)
    
    assert len(ref) == len(pred), "Reference and predicted must have same length"
    
    zones = [clarke_error_zone(r, p) for r, p in zip(ref, pred)]
    n = len(zones)
    
    zone_counts = {z: zones.count(z) for z in ['A', 'B', 'C', 'D', 'E']}
    zone_pcts = {f"zone_{z}": count / n for z, count in zone_counts.items()}
    
    # Add clinical accuracy metrics
    zone_pcts["zones_AB"] = zone_pcts["zone_A"] + zone_pcts["zone_B"]
    zone_pcts["clinically_accurate"] = zone_pcts["zone_A"] >= 0.95
    zone_pcts["clinically_acceptable"] = zone_pcts["zones_AB"] >= 0.99
    
    return zone_pcts


# ============================================================================
# Comprehensive Evaluation
# ============================================================================

def comprehensive_glucose_metrics(bg_series: Sequence[float]) -> Dict[str, float]:
    """Compute all standard glucose control metrics.
    
    Returns a comprehensive dictionary of clinical metrics suitable
    for comparing different control policies.
    
    Args:
        bg_series: Sequence of BG values in mg/dL
        
    Returns:
        Dictionary with all metrics
    """
    metrics = {}
    
    # Time-in-range
    tir = time_in_ranges(bg_series)
    metrics.update({f"TIR_{k}": v for k, v in tir.items()})
    
    # Risk indices
    metrics["LBGI"] = lbgi(bg_series)
    metrics["HBGI"] = hbgi(bg_series)
    metrics["BGRI"] = bgri(bg_series)
    
    # Variability
    var_metrics = glycemic_variability(bg_series)
    metrics.update(var_metrics)
    
    # Risk categories
    metrics["hypo_risk"] = "high" if metrics["LBGI"] > 5 else \
                          "moderate" if metrics["LBGI"] > 2.5 else "low"
    metrics["hyper_risk"] = "high" if metrics["HBGI"] > 10 else \
                           "moderate" if metrics["HBGI"] > 5 else "low"
    
    return metrics
