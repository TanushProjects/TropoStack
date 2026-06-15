"""
tropopause.py — Tropopause Detection
======================================

Implements the WMO lapse-rate tropopause definition and a helper
for interpolating sparse radiosonde profiles to a finer grid.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.interpolate import CubicSpline


# ---------------------------------------------------------------------------
# Profile interpolation
# ---------------------------------------------------------------------------

def interpolate_profile(
    altitude_m: np.ndarray,
    values: np.ndarray,
    resolution_m: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Resample a sparse profile to a finer vertical grid using cubic spline.

    Radiosonde data typically has ~20–80 levels; interpolating to 50-m
    spacing gives smooth plots and allows more precise tropopause detection.

    Parameters
    ----------
    altitude_m : array-like
        Original altitude levels in metres (must be monotonically increasing).
    values : array-like
        The quantity to interpolate (e.g. temperature_k) at each level.
    resolution_m : float, optional
        Target vertical spacing in metres (default 50).

    Returns
    -------
    (alt_fine, values_fine) : tuple of ndarray
        Interpolated altitude grid and corresponding values.

    Example
    -------
    >>> import numpy as np
    >>> alt = np.array([0, 1000, 5000, 10000])
    >>> temp = np.array([288, 282, 256, 223])
    >>> alt_f, temp_f = interpolate_profile(alt, temp, resolution_m=100)
    >>> len(alt_f) > len(alt)
    True
    """
    altitude_m = np.asarray(altitude_m, dtype=float)
    values = np.asarray(values, dtype=float)

    alt_fine = np.arange(altitude_m[0], altitude_m[-1], resolution_m)
    cs = CubicSpline(altitude_m, values)
    values_fine = cs(alt_fine)

    return alt_fine, values_fine


# ---------------------------------------------------------------------------
# WMO tropopause
# ---------------------------------------------------------------------------

def find_tropopause_wmo(
    temp_k: np.ndarray,
    altitude_m: np.ndarray,
    pressure_hpa: Optional[np.ndarray] = None,
    min_altitude_m: float = 5000.0,
) -> dict:
    """
    Locate the thermal tropopause using the WMO definition.

    **WMO definition (1957):**
    The tropopause is the lowest level (above a minimum altitude) at which
    the lapse rate decreases to ≤ 2 K/km **and** the average lapse rate
    between that level and every higher level within the next 2 km does
    not exceed 2 K/km.

    Parameters
    ----------
    temp_k : array-like
        Temperature in Kelvin on a fine vertical grid.
    altitude_m : array-like
        Altitude in metres, same length as *temp_k*.
    pressure_hpa : array-like, optional
        Pressure at each level (for reporting only).
    min_altitude_m : float, optional
        Ignore levels below this altitude (default 5 000 m) to avoid
        false triggers from low-level inversions.

    Returns
    -------
    dict
        ``{'altitude_m': float, 'temperature_k': float,
        'pressure_hpa': float or None}``

    Raises
    ------
    RuntimeError
        If no tropopause is found in the profile (e.g. tropics with
        extremely deep convection; very rare with realistic data).

    Example
    -------
    >>> from atmo_toolkit.data_loader import generate_sample_profile
    >>> from atmo_toolkit.tropopause import interpolate_profile, find_tropopause_wmo
    >>> df = generate_sample_profile()
    >>> alt_f, temp_f = interpolate_profile(df['altitude_m'].values,
    ...                                      df['temperature_k'].values)
    >>> tp = find_tropopause_wmo(temp_f, alt_f)
    >>> 10000 < tp['altitude_m'] < 14000
    True
    """
    temp_k = np.asarray(temp_k, dtype=float)
    altitude_m = np.asarray(altitude_m, dtype=float)

    # We compute local lapse rates between successive grid points
    dT = np.diff(temp_k)
    dz = np.diff(altitude_m) / 1000.0  # km
    dz[dz == 0] = np.nan
    lr = -dT / dz  # K/km — positive means temperature drops with height

    for i in range(len(lr)):
        z_i = altitude_m[i]
        if z_i < min_altitude_m:
            continue

        # Criterion 1: local lapse rate ≤ 2 K/km
        if lr[i] > 2.0:
            continue

        # Criterion 2: average lapse rate in the 2 km above ≤ 2 K/km
        z_top = z_i + 2000.0
        if z_top > altitude_m[-1]:
            break  # not enough data above

        mask = (altitude_m[:-1] >= z_i) & (altitude_m[:-1] <= z_top)
        if mask.sum() == 0:
            continue

        avg_lr = np.nanmean(lr[mask])
        if avg_lr <= 2.0:
            # Found it
            p_val = None
            if pressure_hpa is not None:
                pressure_hpa = np.asarray(pressure_hpa, dtype=float)
                if len(pressure_hpa) == len(altitude_m):
                    p_val = float(np.interp(z_i, altitude_m, pressure_hpa))

            return {
                "altitude_m": float(z_i),
                "temperature_k": float(temp_k[i]),
                "pressure_hpa": p_val,
            }

    raise RuntimeError(
        "No WMO tropopause found in the given profile. "
        "Check that the profile extends above ~12 km and contains a "
        "realistic stratospheric isothermal / warming layer."
    )
