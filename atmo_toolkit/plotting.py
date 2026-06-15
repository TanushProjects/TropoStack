"""
plotting.py — Atmospheric Profile Visualisation
=================================================

Textbook-quality matplotlib plots designed for homework, reports, and
presentations.  Every function follows the same pattern:

  1. Accept a DataFrame (or arrays) + optional parameters
  2. Create a standalone figure with proper labels, units, and grid
  3. Optionally save to disk
  4. Return the (fig, ax) tuple for further customisation

Colour palette and styling are inspired by modern meteorology textbooks.
"""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Shared style defaults
# ---------------------------------------------------------------------------

_STYLE = {
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#181b25",
    "axes.edgecolor": "#3a3f55",
    "axes.labelcolor": "#c8cdd8",
    "axes.grid": True,
    "grid.color": "#2a2e3e",
    "grid.alpha": 0.6,
    "text.color": "#e0e4ee",
    "xtick.color": "#9099b0",
    "ytick.color": "#9099b0",
    "font.family": "sans-serif",
    "font.size": 11,
    "lines.linewidth": 2.2,
}

# A small curated palette
_C = {
    "temp": "#60a5fa",       # soft blue
    "dalr": "#f97316",       # orange
    "elr": "#34d399",        # emerald green
    "unstable": "#ef4444",   # red
    "tropopause": "#a78bfa", # violet
    "theta": "#fbbf24",      # amber
    "dewpoint": "#22d3ee",   # cyan
    "adiabat": "#6b7280",    # grey
}


def _apply_style():
    """Apply the dark theme."""
    plt.rcParams.update(_STYLE)


def _save_or_show(fig, save_path: Optional[str]):
    if save_path:
        fig.savefig(save_path, dpi=180, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"[OK] Saved plot -> {save_path}")
    else:
        plt.show()

# ---------------------------------------------------------------------------
# Advanced Plots
# ---------------------------------------------------------------------------

def plot_time_series(summary_df: pd.DataFrame, variable: str, save_path: str = None):
    """
    Simple line plot of a variable (e.g., CAPE or pbl_height_m) across a batch_analyze summary.
    
    Why it matters
    --------------
    Helps visualize trends and evolution of atmospheric parameters over time or across stations.
    
    Parameters
    ----------
    summary_df : pd.DataFrame
        Output from batch_analyze. Must contain 'identifier' and the variable.
    variable : str
        Variable to plot.
    save_path : str, optional
        Path to save the image.
    """
    if variable not in summary_df.columns:
        print(f"Variable {variable} not found in summary.")
        return
        
    plt.figure(figsize=(10, 5))
    x = summary_df['identifier']
    y = summary_df[variable]
    
    plt.plot(x, y, marker='o', linestyle='-', color='#38bdf8', linewidth=2)
    plt.title(f"Time Series: {variable}")
    plt.xlabel("Identifier")
    plt.ylabel(variable)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_wind_barbs(df: pd.DataFrame, save_path: str = None):
    """
    Wind barb plot by altitude alongside temperature profile — standard met chart element.
    
    Why it matters
    --------------
    Essential for visualizing vertical wind shear, directional shifts (veering/backing), and jet streams.
    
    Parameters
    ----------
    df : pd.DataFrame
        Profile data. Must contain 'altitude_m', 'u_wind', 'v_wind', 'temperature_c'.
    save_path : str, optional
        Path to save the image.
    """
    if not all(c in df.columns for c in ['altitude_m', 'u_wind', 'v_wind', 'temperature_c']):
        print("Missing required columns for wind barb plot (u_wind, v_wind, altitude_m, temperature_c)")
        return
        
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 8), gridspec_kw={'width_ratios': [3, 1]}, sharey=True)
    
    z = df['altitude_m'].values
    t = df['temperature_c'].values
    u = df['u_wind'].values
    v = df['v_wind'].values
    
    # Plot Temperature
    ax1.plot(t, z, color='#ef4444', linewidth=2, label='Temperature (°C)')
    ax1.set_xlabel("Temperature (°C)")
    ax1.set_ylabel("Altitude (m)")
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc="upper right")
    
    # Plot Wind Barbs
    # Subsample data to avoid cluttered barbs (e.g., max 20 barbs)
    step = max(1, len(z) // 20)
    
    # Wind barbs require an x-coordinate, we use a constant x
    x_barb = np.zeros_like(z[::step])
    
    ax2.barbs(x_barb, z[::step], u[::step], v[::step], length=6, pivot='middle')
    ax2.set_xlabel("Wind")
    ax2.set_xlim(-1, 1)
    ax2.set_xticks([])
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    plt.suptitle("Temperature Profile and Wind Barbs")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Advanced Plots
# ---------------------------------------------------------------------------

def plot_time_series(summary_df: pd.DataFrame, variable: str, save_path: str = None):
    """
    Simple line plot of a variable (e.g., CAPE or pbl_height_m) across a batch_analyze summary.
    
    Why it matters
    --------------
    Helps visualize trends and evolution of atmospheric parameters over time or across stations.
    
    Parameters
    ----------
    summary_df : pd.DataFrame
        Output from batch_analyze. Must contain 'identifier' and the variable.
    variable : str
        Variable to plot.
    save_path : str, optional
        Path to save the image.
    """
    if variable not in summary_df.columns:
        print(f"Variable {variable} not found in summary.")
        return
        
    plt.figure(figsize=(10, 5))
    x = summary_df['identifier']
    y = summary_df[variable]
    
    plt.plot(x, y, marker='o', linestyle='-', color='#38bdf8', linewidth=2)
    plt.title(f"Time Series: {variable}")
    plt.xlabel("Identifier")
    plt.ylabel(variable)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_wind_barbs(df: pd.DataFrame, save_path: str = None):
    """
    Wind barb plot by altitude alongside temperature profile — standard met chart element.
    
    Why it matters
    --------------
    Essential for visualizing vertical wind shear, directional shifts (veering/backing), and jet streams.
    
    Parameters
    ----------
    df : pd.DataFrame
        Profile data. Must contain 'altitude_m', 'u_wind', 'v_wind', 'temperature_c'.
    save_path : str, optional
        Path to save the image.
    """
    if not all(c in df.columns for c in ['altitude_m', 'u_wind', 'v_wind', 'temperature_c']):
        print("Missing required columns for wind barb plot (u_wind, v_wind, altitude_m, temperature_c)")
        return
        
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 8), gridspec_kw={'width_ratios': [3, 1]}, sharey=True)
    
    z = df['altitude_m'].values
    t = df['temperature_c'].values
    u = df['u_wind'].values
    v = df['v_wind'].values
    
    # Plot Temperature
    ax1.plot(t, z, color='#ef4444', linewidth=2, label='Temperature (°C)')
    ax1.set_xlabel("Temperature (°C)")
    ax1.set_ylabel("Altitude (m)")
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc="upper right")
    
    # Plot Wind Barbs
    # Subsample data to avoid cluttered barbs (e.g., max 20 barbs)
    step = max(1, len(z) // 20)
    
    # Wind barbs require an x-coordinate, we use a constant x
    x_barb = np.zeros_like(z[::step])
    
    ax2.barbs(x_barb, z[::step], u[::step], v[::step], length=6, pivot='middle')
    ax2.set_xlabel("Wind")
    ax2.set_xlim(-1, 1)
    ax2.set_xticks([])
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    plt.suptitle("Temperature Profile and Wind Barbs")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

# ---------------------------------------------------------------------------
# 1. Temperature profile
# ---------------------------------------------------------------------------

def plot_temperature_profile(
    df: pd.DataFrame,
    title: str = "Temperature Profile",
    save_path: Optional[str] = None,
) -> tuple:
    """
    Classic temperature-vs-altitude line plot.

    Parameters
    ----------
    df : DataFrame
        Must contain ``altitude_m`` and ``temperature_c`` (or ``temperature_k``).
    title : str
        Plot title.
    save_path : str, optional
        If given, saves the figure to this path instead of showing it.

    Returns
    -------
    (fig, ax)

    Example
    -------
    >>> from atmo_toolkit.data_loader import generate_sample_profile
    >>> fig, ax = plot_temperature_profile(generate_sample_profile())
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(7, 9))

    temp_col = "temperature_c" if "temperature_c" in df.columns else "temperature_k"
    unit = "°C" if temp_col == "temperature_c" else "K"

    ax.plot(df[temp_col], df["altitude_m"] / 1000.0,
            color=_C["temp"], marker="o", markersize=5, markeredgecolor="white",
            markeredgewidth=0.8, zorder=3, label="Temperature")

    ax.set_xlabel(f"Temperature ({unit})", fontsize=13, fontweight="bold")
    ax.set_ylabel("Altitude (km)", fontsize=13, fontweight="bold")
    ax.set_title(title, fontsize=15, fontweight="bold", pad=14)
    ax.legend(loc="upper right", framealpha=0.3)

    ax.yaxis.set_major_locator(mticker.MultipleLocator(2))
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(1))
    ax.tick_params(which="minor", length=3)

    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig, ax


# ---------------------------------------------------------------------------
# 2. Lapse-rate comparison
# ---------------------------------------------------------------------------

def plot_lapse_rate_comparison(
    df: pd.DataFrame,
    unstable_layers: list[dict],
    save_path: Optional[str] = None,
) -> tuple:
    """
    ELR vs altitude with DALR reference line and shaded unstable layers.

    This is the single most useful diagnostic plot for students.

    Parameters
    ----------
    df : DataFrame
        Must contain ``altitude_m`` and ``elr`` (K/km).
    unstable_layers : list of dict
        Output of :func:`~atmo_toolkit.thermodynamics.identify_unstable_layers`.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    (fig, ax)
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(8, 9))

    alt_km = df["altitude_m"].values / 1000.0
    elr = df["elr"].values

    # ELR curve
    ax.plot(elr, alt_km, color=_C["elr"], marker="s", markersize=4,
            label="ELR (observed)", zorder=3)

    # DALR reference
    ax.axvline(9.8, color=_C["dalr"], linestyle="--", linewidth=1.8,
               label="DALR (9.8 K/km)", zorder=2)

    # Shade unstable layers
    for layer in unstable_layers:
        y_bot = layer["altitude_bottom_m"] / 1000.0
        y_top = layer["altitude_top_m"] / 1000.0
        ax.axhspan(y_bot, y_top, color=_C["unstable"], alpha=0.18, zorder=1)
        mid = (y_bot + y_top) / 2.0
        ax.annotate("unstable", xy=(elr[~np.isnan(elr)].max() * 0.7, mid),
                     fontsize=9, color=_C["unstable"], fontweight="bold",
                     ha="center")

    ax.set_xlabel("Lapse Rate (K/km)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Altitude (km)", fontsize=13, fontweight="bold")
    ax.set_title("Environmental Lapse Rate vs. DALR", fontsize=15,
                 fontweight="bold", pad=14)
    ax.legend(loc="upper right", framealpha=0.3)

    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig, ax


# ---------------------------------------------------------------------------
# 3. Simplified Skew-T
# ---------------------------------------------------------------------------

def plot_skewt(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> tuple:
    """
    Simplified Skew-T log-P diagram.

    Plots temperature (and dewpoint if ``dewpoint_c`` column exists) on
    a skewed temperature axis with a logarithmic pressure axis.  Dry
    adiabats are drawn as light reference lines.

    Parameters
    ----------
    df : DataFrame
        Must contain ``pressure_hpa`` and ``temperature_c``.
        Optionally ``dewpoint_c``.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    (fig, ax)
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(9, 10))

    pressure = df["pressure_hpa"].values
    temp_c = df["temperature_c"].values

    # Skew angle: shift temperature by a factor proportional to log(p)
    skew_factor = 35.0  # degrees of skew
    log_p = np.log10(pressure)
    skewed_temp = temp_c + skew_factor * (log_p - log_p.max())

    ax.semilogy(skewed_temp, pressure, color=_C["temp"], linewidth=2.5,
                marker="o", markersize=4, markeredgecolor="white",
                markeredgewidth=0.5, label="Temperature", zorder=4)

    # Dewpoint if available
    if "dewpoint_c" in df.columns:
        td = df["dewpoint_c"].values
        skewed_td = td + skew_factor * (log_p - log_p.max())
        ax.semilogy(skewed_td, pressure, color=_C["dewpoint"], linewidth=2,
                     linestyle="--", label="Dewpoint", zorder=3)

    # Dry adiabats (reference lines from surface)
    for t_surf in range(-30, 50, 10):
        p_adiabat = np.linspace(1050, 100, 200)
        t_adiabat = (t_surf + 273.15) * (p_adiabat / 1000.0) ** 0.286 - 273.15
        log_p_ad = np.log10(p_adiabat)
        skewed_ad = t_adiabat + skew_factor * (log_p_ad - log_p.max())
        ax.semilogy(skewed_ad, p_adiabat, color=_C["adiabat"],
                     linewidth=0.6, alpha=0.5, zorder=1)

    ax.invert_yaxis()
    ax.set_ylim(1050, 100)
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_yticks([1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100])
    ax.get_yaxis().set_major_formatter(mticker.FormatStrFormatter("%g"))

    ax.set_xlabel("Temperature (°C, skewed)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Pressure (hPa)", fontsize=13, fontweight="bold")
    ax.set_title("Skew-T log-P Diagram", fontsize=15, fontweight="bold", pad=14)
    ax.legend(loc="upper right", framealpha=0.3)

    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig, ax


# ---------------------------------------------------------------------------
# 4. Tropopause marker
# ---------------------------------------------------------------------------

def plot_tropopause_marker(
    df: pd.DataFrame,
    tropopause_info: dict,
    save_path: Optional[str] = None,
) -> tuple:
    """
    Temperature profile with a horizontal line marking the tropopause.

    Parameters
    ----------
    df : DataFrame
        Must contain ``altitude_m`` and ``temperature_c`` (or ``temperature_k``).
    tropopause_info : dict
        Output of :func:`~atmo_toolkit.tropopause.find_tropopause_wmo`.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    (fig, ax)
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(7, 9))

    temp_col = "temperature_c" if "temperature_c" in df.columns else "temperature_k"
    unit = "°C" if temp_col == "temperature_c" else "K"

    ax.plot(df[temp_col], df["altitude_m"] / 1000.0,
            color=_C["temp"], marker="o", markersize=5,
            markeredgecolor="white", markeredgewidth=0.8,
            label="Temperature", zorder=3)

    tp_alt_km = tropopause_info["altitude_m"] / 1000.0
    ax.axhline(tp_alt_km, color=_C["tropopause"], linewidth=2,
               linestyle="--", zorder=2, label="Tropopause")

    # Annotate
    tp_temp = tropopause_info["temperature_k"] - 273.15 if unit == "°C" \
        else tropopause_info["temperature_k"]
    ax.annotate(
        f"Tropopause\n{tp_alt_km:.1f} km  /  {tp_temp:.1f} {unit}",
        xy=(tp_temp, tp_alt_km),
        xytext=(tp_temp + 12, tp_alt_km + 1.5),
        fontsize=10, fontweight="bold", color=_C["tropopause"],
        arrowprops=dict(arrowstyle="->", color=_C["tropopause"], lw=1.5),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#1e1e2e",
                  edgecolor=_C["tropopause"], alpha=0.85),
        zorder=5,
    )

    ax.set_xlabel(f"Temperature ({unit})", fontsize=13, fontweight="bold")
    ax.set_ylabel("Altitude (km)", fontsize=13, fontweight="bold")
    ax.set_title("Temperature Profile with Tropopause", fontsize=15,
                 fontweight="bold", pad=14)
    ax.legend(loc="upper right", framealpha=0.3)

    ax.yaxis.set_major_locator(mticker.MultipleLocator(2))
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(1))

    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig, ax


# ---------------------------------------------------------------------------
# 5. Potential temperature profile
# ---------------------------------------------------------------------------

def plot_potential_temperature(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> tuple:
    """
    Plot potential temperature (θ) vs altitude alongside the actual
    temperature profile for comparison.

    Parameters
    ----------
    df : DataFrame
        Must contain ``altitude_m``, ``temperature_k``, and ``theta_k``.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    (fig, ax)
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(7, 9))

    alt_km = df["altitude_m"] / 1000.0

    ax.plot(df["temperature_k"], alt_km, color=_C["temp"], marker="o",
            markersize=4, markeredgecolor="white", markeredgewidth=0.6,
            label="T (actual)", zorder=3)
    ax.plot(df["theta_k"], alt_km, color=_C["theta"], marker="D",
            markersize=4, markeredgecolor="white", markeredgewidth=0.6,
            label="θ (potential)", zorder=3)

    ax.set_xlabel("Temperature (K)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Altitude (km)", fontsize=13, fontweight="bold")
    ax.set_title("Actual vs. Potential Temperature", fontsize=15,
                 fontweight="bold", pad=14)
    ax.legend(loc="lower right", framealpha=0.3)

    ax.yaxis.set_major_locator(mticker.MultipleLocator(2))
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(1))

    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig, ax
