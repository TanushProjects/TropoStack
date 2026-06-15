"""
wind_profile.py — Atmospheric Wind Analysis
===========================================

Functions for computing wind shear, mean winds, and directional shifts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

def bulk_shear_multiple_layers(df: pd.DataFrame) -> dict:
    """
    Convenience wrapper: computes shear for standard layers in one call —
    0-500m, 0-1km, 0-3km, 0-6km. Returns dict keyed by layer name.
    
    Why it matters
    --------------
    Used for assessing storm organization and severe weather potential.
    
    Parameters
    ----------
    df : pd.DataFrame
        Profile data containing 'altitude_m', 'u_wind', 'v_wind'.
        
    Returns
    -------
    dict
        Shear magnitudes for standard layers.
    """
    if 'u_wind' not in df.columns or 'v_wind' not in df.columns:
        return {}
        
    z = df['altitude_m'].values
    u = df['u_wind'].values
    v = df['v_wind'].values
    
    u_sfc, v_sfc = u[0], v[0]
    
    layers = {
        '0-500m': 500,
        '0-1km': 1000,
        '0-3km': 3000,
        '0-6km': 6000
    }
    
    shear_results = {}
    
    for name, top_m in layers.items():
        # Find closest level to top_m
        idx = np.abs(z - top_m).argmin()
        if z[idx] < top_m - 500:
            shear_results[name] = np.nan
        else:
            u_top, v_top = u[idx], v[idx]
            shear_mag = np.sqrt((u_top - u_sfc)**2 + (v_top - v_sfc)**2)
            shear_results[name] = float(shear_mag)
            
    return shear_results

def mean_wind_layer(df: pd.DataFrame, layer_bottom_m: float, layer_top_m: float) -> dict:
    """
    Pressure-weighted mean wind in a layer — used for storm motion estimates
    and transport/dispersion calculations.
    
    Why it matters
    --------------
    Essential for predicting storm tracks and pollution dispersion.
    
    Parameters
    ----------
    df : pd.DataFrame
        Profile data.
    layer_bottom_m : float
        Bottom of the layer in meters.
    layer_top_m : float
        Top of the layer in meters.
        
    Returns
    -------
    dict
        Mean u and v components, and magnitude.
    """
    if 'u_wind' not in df.columns or 'v_wind' not in df.columns:
        return {}
        
    mask = (df['altitude_m'] >= layer_bottom_m) & (df['altitude_m'] <= layer_top_m)
    layer_df = df[mask]
    
    if len(layer_df) == 0:
        return {'u_mean': np.nan, 'v_mean': np.nan, 'magnitude': np.nan}
        
    p = layer_df['pressure_hpa'].values
    u = layer_df['u_wind'].values
    v = layer_df['v_wind'].values
    
    dp = np.abs(np.diff(p, prepend=p[0]))
    dp[0] = 1.0 # Give some weight to surface
    
    total_dp = np.sum(dp)
    
    u_mean = np.sum(u * dp) / total_dp
    v_mean = np.sum(v * dp) / total_dp
    
    return {
        'u_mean': float(u_mean),
        'v_mean': float(v_mean),
        'magnitude': float(np.sqrt(u_mean**2 + v_mean**2))
    }

def wind_direction_veer_backing(df: pd.DataFrame, layer_top_m: float = 3000) -> str:
    """
    Classifies whether wind veers (clockwise, warm advection) or backs 
    (counterclockwise, cold advection) with height — basic synoptic diagnosis.
    
    Why it matters
    --------------
    Veering indicates warm air advection (rising motion potential), backing indicates cold air advection.
    
    Parameters
    ----------
    df : pd.DataFrame
        Profile data.
    layer_top_m : float
        Top of the layer to analyze.
        
    Returns
    -------
    str
        'Veering', 'Backing', or 'Variable'.
    """
    if 'u_wind' not in df.columns or 'v_wind' not in df.columns:
        return "Unknown"
        
    mask = df['altitude_m'] <= layer_top_m
    layer_df = df[mask]
    
    if len(layer_df) < 2:
        return "Unknown"
        
    u = layer_df['u_wind'].values
    v = layer_df['v_wind'].values
    
    angles = np.arctan2(u, v) * (180 / np.pi)
    angles = (angles + 360) % 360
    
    diffs = np.diff(angles)
    
    # Adjust for wrap around
    diffs[diffs > 180] -= 360
    diffs[diffs < -180] += 360
    
    mean_diff = np.mean(diffs)
    
    if mean_diff > 5:
        return "Veering"
    elif mean_diff < -5:
        return "Backing"
    else:
        return "Variable"
