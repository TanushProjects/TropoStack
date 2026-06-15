"""
levels.py — Atmospheric Layer Detection
=========================================

Functions to detect critical layers in the atmosphere.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from atmo_toolkit.thermodynamics import potential_temperature

def find_melting_layer(df: pd.DataFrame) -> dict:
    """
    Identifies the wet-bulb 0°C layer (more accurate than dry-bulb freezing 
    level for radar/precip-type work).
    
    Why it matters
    --------------
    Crucial for aviation icing, radar bright band detection, and 
    surface precipitation type estimation.
    
    Parameters
    ----------
    df : pd.DataFrame
        Profile data. Must contain 'altitude_m' and 'temperature_k'.
        If 'wet_bulb_k' is present, it uses it; otherwise falls back to 'temperature_k'.
        
    Returns
    -------
    dict
        Dictionary containing 'melting_level_m' and 'surface_above_freezing'.
    """
    if 'wet_bulb_k' in df.columns:
        t_col = 'wet_bulb_k'
    else:
        t_col = 'temperature_k'
        
    t_c = df[t_col].values - 273.15
    z = df['altitude_m'].values
    
    surface_above_freezing = bool(t_c[0] > 0)
    
    # Find the lowest altitude where temp drops below 0C
    melting_level = np.nan
    for i in range(len(t_c) - 1):
        if t_c[i] > 0 and t_c[i+1] <= 0:
            # Linear interpolation for exact 0C height
            frac = (0 - t_c[i]) / (t_c[i+1] - t_c[i])
            melting_level = z[i] + frac * (z[i+1] - z[i])
            break
            
    return {
        'melting_level_m': float(melting_level),
        'surface_above_freezing': surface_above_freezing
    }

def boundary_layer_height(df: pd.DataFrame, method: str = "parcel") -> dict:
    """
    Estimate PBL height via specific methods.
    
    Why it matters
    --------------
    Estimate PBL height via:
    - 'parcel': height where surface-based parcel becomes neutrally buoyant
    - 'gradient': height of strongest potential temperature gradient
    Relevant to pollution dispersion, daytime convection onset.
    
    Parameters
    ----------
    df : pd.DataFrame
        Profile data.
    method : str
        'parcel' or 'gradient'.
        
    Returns
    -------
    dict
        Dictionary containing 'pbl_height_m' and 'method'.
    """
    z = df['altitude_m'].values
    p = df['pressure_hpa'].values
    t = df['temperature_k'].values
    
    theta = potential_temperature(t, p)
    
    pbl_h = np.nan
    
    if method == "parcel":
        surface_theta = theta[0]
        # Find where environmental theta exceeds surface theta
        for i in range(1, len(theta)):
            if theta[i] >= surface_theta:
                pbl_h = z[i]
                break
    elif method == "gradient":
        dtheta_dz = np.diff(theta) / (np.diff(z) + 1e-6)
        max_idx = np.argmax(dtheta_dz)
        pbl_h = z[max_idx + 1]
        
    return {
        'pbl_height_m': float(pbl_h),
        'method': method
    }

def find_dry_layers(df: pd.DataFrame, rh_threshold_pct: float = 30.0) -> list[dict]:
    """
    Find layers with RH below a specific threshold.
    
    Why it matters
    --------------
    Layers with RH below threshold. Relevant to: wildfire weather (dry air aloft),
    evaporation of precip (virga), entrainment in storms.
    
    Parameters
    ----------
    df : pd.DataFrame
        Profile data containing 'altitude_m' and 'humidity_pct'.
    rh_threshold_pct : float
        The threshold below which air is considered dry.
        
    Returns
    -------
    list of dict
        Each dict has 'bottom_m' and 'top_m' of the dry layer.
    """
    if 'humidity_pct' not in df.columns:
        return []
        
    rh = df['humidity_pct'].values
    z = df['altitude_m'].values
    
    is_dry = rh < rh_threshold_pct
    dry_layers = []
    
    in_layer = False
    bottom = 0
    
    for i in range(len(is_dry)):
        if is_dry[i] and not in_layer:
            in_layer = True
            bottom = z[i]
        elif not is_dry[i] and in_layer:
            in_layer = False
            top = z[i-1] if i > 0 else z[i]
            if top > bottom:
                dry_layers.append({'bottom_m': float(bottom), 'top_m': float(top)})
                
    if in_layer:
        dry_layers.append({'bottom_m': float(bottom), 'top_m': float(z[-1])})
        
    return dry_layers
