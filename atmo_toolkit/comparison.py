"""
comparison.py — Batch Analysis and Comparison
=============================================

Functions for analyzing multiple profiles and extracting trends.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from atmo_toolkit.core import analyze_profile

def batch_analyze(profiles: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Runs analyze_profile() on multiple profiles (e.g., multiple times/stations)
    and returns a summary DataFrame: one row per profile, columns = 
    CAPE, tropopause height, freezing level, classification, etc.
    
    Why it matters
    --------------
    Enables simple time-series or station-comparison workflows without 
    new infrastructure — just loops the existing analyze_profile().
    
    Parameters
    ----------
    profiles : dict[str, pd.DataFrame]
        A dictionary mapping profile identifiers (like '2024-01-01' or 'Station A') to their DataFrames.
        
    Returns
    -------
    pd.DataFrame
        Summary DataFrame with one row per profile.
    """
    results = []
    
    for identifier, df in profiles.items():
        summary = analyze_profile(df)
        
        # Flatten dictionary for dataframe
        flat_summary = {'identifier': identifier}
        
        if 'surface_theta_k' in summary:
            flat_summary['surface_theta_k'] = summary['surface_theta_k']
            
        if 'is_unstable' in summary:
            flat_summary['is_unstable'] = summary['is_unstable']
            
        if 'melting_layer' in summary:
            flat_summary['melting_level_m'] = summary['melting_layer'].get('melting_level_m')
            
        if 'pbl' in summary:
            flat_summary['pbl_height_m'] = summary['pbl'].get('pbl_height_m')
            
        results.append(flat_summary)
        
    return pd.DataFrame(results)

def time_series_trend(summary_df: pd.DataFrame, variable: str) -> dict:
    """
    Basic trend stats (slope, mean, min/max) for a variable across 
    a batch_analyze() summary DataFrame indexed by time.
    
    Why it matters
    --------------
    Provides quick statistical insight into how a variable (e.g., PBL height) is evolving over time.
    
    Parameters
    ----------
    summary_df : pd.DataFrame
        Output from batch_analyze.
    variable : str
        The column name to analyze.
        
    Returns
    -------
    dict
        Trend statistics.
    """
    if variable not in summary_df.columns:
        return {}
        
    y = summary_df[variable].dropna()
    
    if len(y) < 2:
        return {'mean': float(y.mean()) if len(y) > 0 else None, 'slope': None}
        
    x = range(len(y))
    slope, intercept = np.polyfit(x, y, 1) if len(y) > 1 else (0, 0)
    
    return {
        'mean': float(y.mean()),
        'min': float(y.min()),
        'max': float(y.max()),
        'slope_per_step': float(slope)
    }
