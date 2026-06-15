"""
utils.py — Unit Conversions
============================

Handy converters that keep the rest of the codebase clean.
All functions accept scalars *and* NumPy arrays.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Temperature
# ---------------------------------------------------------------------------

def celsius_to_kelvin(temp_c: np.ndarray | float) -> np.ndarray | float:
    """
    Convert temperature from Celsius to Kelvin.

    Parameters
    ----------
    temp_c : float or array-like
        Temperature in degrees Celsius.

    Returns
    -------
    float or ndarray
        Temperature in Kelvin.

    Example
    -------
    >>> celsius_to_kelvin(0.0)
    273.15
    """
    return np.asarray(temp_c, dtype=float) + 273.15


def kelvin_to_celsius(temp_k: np.ndarray | float) -> np.ndarray | float:
    """
    Convert temperature from Kelvin to Celsius.

    Parameters
    ----------
    temp_k : float or array-like
        Temperature in Kelvin.

    Returns
    -------
    float or ndarray
        Temperature in degrees Celsius.

    Example
    -------
    >>> kelvin_to_celsius(273.15)
    0.0
    """
    return np.asarray(temp_k, dtype=float) - 273.15


# ---------------------------------------------------------------------------
# Pressure
# ---------------------------------------------------------------------------

def hpa_to_pa(pressure_hpa: np.ndarray | float) -> np.ndarray | float:
    """
    Convert pressure from hectopascals (hPa / mbar) to pascals (Pa).

    Parameters
    ----------
    pressure_hpa : float or array-like
        Pressure in hPa.

    Returns
    -------
    float or ndarray
        Pressure in Pa.

    Example
    -------
    >>> hpa_to_pa(1013.25)
    101325.0
    """
    return np.asarray(pressure_hpa, dtype=float) * 100.0


def pa_to_hpa(pressure_pa: np.ndarray | float) -> np.ndarray | float:
    """
    Convert pressure from pascals (Pa) to hectopascals (hPa).

    Parameters
    ----------
    pressure_pa : float or array-like
        Pressure in Pa.

    Returns
    -------
    float or ndarray
        Pressure in hPa.

    Example
    -------
    >>> pa_to_hpa(101325.0)
    1013.25
    """
    return np.asarray(pressure_pa, dtype=float) / 100.0


# ---------------------------------------------------------------------------
# Moisture
# ---------------------------------------------------------------------------

def calculate_mixing_ratio_from_rh(
    temp_k: np.ndarray | float,
    pressure_hpa: np.ndarray | float,
    relative_humidity_pct: np.ndarray | float,
) -> np.ndarray | float:
    """
    Estimate the water-vapour mixing ratio (kg/kg) from temperature,
    pressure, and relative humidity using the August–Roche–Magnus
    approximation for saturation vapour pressure.

    Why it matters
    --------------
    Mixing ratio quantifies how much moisture the air actually carries.
    It's needed for computing equivalent potential temperature (θe) and
    for moisture-related stability analysis.

    Parameters
    ----------
    temp_k : float or array-like
        Temperature in Kelvin.
    pressure_hpa : float or array-like
        Total air pressure in hPa.
    relative_humidity_pct : float or array-like
        Relative humidity in percent (0–100).

    Returns
    -------
    float or ndarray
        Mixing ratio in kg/kg.

    Example
    -------
    >>> # Roughly 0.011 kg/kg at 25 °C, 1013 hPa, 60 % RH
    >>> round(calculate_mixing_ratio_from_rh(298.15, 1013.25, 60.0), 4)
    0.0119
    """
    temp_k = np.asarray(temp_k, dtype=float)
    pressure_hpa = np.asarray(pressure_hpa, dtype=float)
    rh = np.asarray(relative_humidity_pct, dtype=float) / 100.0

    # Magnus formula for saturation vapour pressure (hPa)
    temp_c = temp_k - 273.15
    e_sat = 6.112 * np.exp((17.67 * temp_c) / (temp_c + 243.5))

    e = rh * e_sat  # actual vapour pressure
    # Mixing ratio from vapour pressure: w = 0.622 * e / (p - e)
    mixing_ratio = 0.622 * e / (pressure_hpa - e)
    return mixing_ratio
