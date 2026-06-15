"""
export.py — Reporting and Data Export
=====================================

Functions to serialize and export analysis results.
"""

from __future__ import annotations

import csv
from atmo_toolkit.core import analyze_profile

def export_summary_to_csv(results: dict, filepath: str) -> None:
    """
    Flatten analyze_profile() output dict into a single-row CSV — for record-keeping/reports.
    
    Why it matters
    --------------
    Provides an easy way to archive analysis results for post-processing or record-keeping.
    
    Parameters
    ----------
    results : dict
        Output from analyze_profile.
    filepath : str
        Path to save the CSV.
    """
    flat = {}
    
    if 'surface_theta_k' in results:
        flat['surface_theta_k'] = results['surface_theta_k']
    if 'is_unstable' in results:
        flat['is_unstable'] = results['is_unstable']
    if 'melting_layer' in results:
        flat['melting_level_m'] = results['melting_layer'].get('melting_level_m')
    if 'pbl' in results:
        flat['pbl_height_m'] = results['pbl'].get('pbl_height_m')
        
    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=flat.keys())
        writer.writeheader()
        writer.writerow(flat)

def export_summary_to_text_report(results: dict, filepath: str) -> None:
    """
    Generate a human-readable .txt report from analyze_profile() output:
    stability classification, key levels, hazards, in plain sentences.
    
    Why it matters
    --------------
    Useful for briefings/logs without needing to read code output.
    
    Parameters
    ----------
    results : dict
        Output from analyze_profile.
    filepath : str
        Path to save the text report.
    """
    with open(filepath, 'w') as f:
        f.write("Atmospheric Profile Summary Report\n")
        f.write("==================================\n\n")
        
        if 'surface_theta_k' in results:
            f.write(f"Surface Potential Temperature: {results['surface_theta_k']:.2f} K\n")
            
        if 'is_unstable' in results:
            f.write(f"Stability: {'Unstable' if results['is_unstable'] else 'Stable'}\n")
            if results['is_unstable'] and 'unstable_layers' in results:
                f.write(f"Number of unstable layers: {len(results['unstable_layers'])}\n")
                
        if 'melting_layer' in results:
            ml = results['melting_layer'].get('melting_level_m')
            if ml is not None and str(ml) != 'nan':
                f.write(f"Melting Level (0°C): {ml:.0f} meters\n")
                
        if 'pbl' in results:
            pbl = results['pbl'].get('pbl_height_m')
            if pbl is not None and str(pbl) != 'nan':
                f.write(f"Boundary Layer Height: {pbl:.0f} meters\n")
                
        f.write("\nEnd of Report.\n")
