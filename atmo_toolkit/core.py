"""
core.py — Main Toolkit Entry Point
==================================

Provides the primary analyze_profile() function tying together thermodynamics, levels, and hazards.
"""

from __future__ import annotations

import pandas as pd
from atmo_toolkit.thermodynamics import potential_temperature, environmental_lapse_rate, identify_unstable_layers
from atmo_toolkit.levels import find_melting_layer, boundary_layer_height, find_dry_layers

def analyze_profile(df: pd.DataFrame) -> dict:
    """
    Main entry point for analyzing an atmospheric profile.
    
    Why it matters
    --------------
    Integrates key metrics (stability, PBL height, melting layer, dry layers) into a single summary
    without excessive computational overhead.
    
    Parameters
    ----------
    df : pd.DataFrame
        Profile data containing 'pressure_hpa', 'altitude_m', 'temperature_k', etc.
        
    Returns
    -------
    dict
        Summary of the profile.
    """
    summary = {}
    
    # 1. Basic Thermodynamics
    if 'temperature_k' in df.columns and 'pressure_hpa' in df.columns:
        theta = potential_temperature(df['temperature_k'].values, df['pressure_hpa'].values)
        summary['surface_theta_k'] = float(theta[0])
        
    # 2. Lapse Rates and Stability
    if 'temperature_k' in df.columns and 'altitude_m' in df.columns:
        elr = environmental_lapse_rate(df['temperature_k'].values, df['altitude_m'].values)
        unstable = identify_unstable_layers(elr, df['altitude_m'].values)
        summary['unstable_layers'] = unstable
        summary['is_unstable'] = len(unstable) > 0
        
    # 3. Layer Detection (Cheap integrations)
    if 'altitude_m' in df.columns:
        if 'temperature_k' in df.columns:
            summary['melting_layer'] = find_melting_layer(df)
            summary['pbl'] = boundary_layer_height(df)
            
        if 'humidity_pct' in df.columns:
            summary['dry_layers'] = find_dry_layers(df)
            
    return summary
