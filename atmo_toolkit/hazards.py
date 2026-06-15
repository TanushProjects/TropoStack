"""
hazards.py — Atmospheric Hazard Diagnostics
===========================================

Functions for determining severe weather risk, fire weather, and winter precipitation types.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from atmo_toolkit.levels import find_dry_layers, find_melting_layer

def fire_weather_index(df: pd.DataFrame, surface_wind_kt: float) -> dict:
    """
    Simple fire weather risk combining low surface RH, dry layers aloft, 
    and surface wind speed. Returns risk category + contributing factors.
    
    Why it matters
    --------------
    Flags dangerous conditions for wildfire spread.
    
    Parameters
    ----------
    df : pd.DataFrame
        Profile data.
    surface_wind_kt : float
        Surface wind speed in knots.
        
    Returns
    -------
    dict
        Risk category and details.
    """
    rh_surf = df['humidity_pct'].iloc[0] if 'humidity_pct' in df.columns else 50.0
    dry_layers = find_dry_layers(df, rh_threshold_pct=25.0)
    
    risk_score = 0
    factors = []
    
    if rh_surf < 30:
        risk_score += 2
        factors.append("Low surface RH")
    if surface_wind_kt > 15:
        risk_score += 2
        factors.append("Gusty surface winds")
    if len(dry_layers) > 0:
        risk_score += 1
        factors.append("Dry air aloft")
        
    if risk_score >= 4:
        category = "Critical"
    elif risk_score >= 2:
        category = "Elevated"
    else:
        category = "Low"
        
    return {
        "risk_category": category,
        "score": risk_score,
        "factors": factors
    }

def downburst_potential(df: pd.DataFrame, stability: dict = None) -> dict:
    """
    Flags dry microburst potential: high DCAPE-like signature 
    (sub-cloud dry layer + steep low-level lapse rate).
    
    Why it matters
    --------------
    Helps identify environments supportive of damaging thunderstorm wind gusts.
    
    Parameters
    ----------
    df : pd.DataFrame
        Profile data.
    stability : dict
        Stability metrics (optional).
        
    Returns
    -------
    dict
        Downburst potential indicator.
    """
    dry_layers = find_dry_layers(df, rh_threshold_pct=40.0)
    # Check if there is a deep dry layer in the low/mid levels
    has_dry_air = any(l['bottom_m'] < 4000 and (l['top_m'] - l['bottom_m']) > 1000 for l in dry_layers)
    
    potential = "Low"
    if has_dry_air:
        potential = "Moderate to High"
        
    return {
        "downburst_potential": potential,
        "dry_air_aloft": has_dry_air
    }

def precip_type_estimate(df: pd.DataFrame) -> str:
    """
    Estimates surface precip type (rain/snow/sleet/freezing rain) from 
    the wet-bulb temperature profile shape. Standard warm-nose / 
    cold-surface layer logic.
    
    Why it matters
    --------------
    Determines whether precipitation will fall as rain, freezing rain, sleet, or snow.
    
    Parameters
    ----------
    df : pd.DataFrame
        Profile data.
        
    Returns
    -------
    str
        Precipitation type (Rain, Snow, Sleet, Freezing Rain).
    """
    if 'wet_bulb_k' in df.columns:
        t_col = 'wet_bulb_k'
    else:
        t_col = 'temperature_k'
        
    t_c = df[t_col].values - 273.15
    z = df['altitude_m'].values
    
    # Analyze lowest 3 km
    mask = z <= 3000
    t_c_low = t_c[mask]
    
    if len(t_c_low) == 0:
        return "Unknown"
        
    surf_t = t_c_low[0]
    max_t_aloft = np.max(t_c_low)
    
    if max_t_aloft <= 0:
        return "Snow"
    elif surf_t > 0:
        return "Rain"
    else:
        # Surface is freezing, but there's a warm nose aloft
        # Find the max temp and depth of the cold layer near surface
        if max_t_aloft > 3.0:
            return "Freezing Rain"
        else:
            return "Sleet"
