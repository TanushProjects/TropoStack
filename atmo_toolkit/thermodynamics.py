"""
thermodynamics.py — Core Atmospheric Thermodynamics
=====================================================

Functions that answer the questions students ask most often:

  • How fast does temperature drop with height? (ELR)
  • What *should* a dry parcel cool at? (DALR)
  • Are there unstable layers that could trigger convection?
  • What is the "adjusted" temperature that accounts for pressure? (θ, θe)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import metpy.calc as mpcalc
from metpy.units import units


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

R_DRY = 287.05   # J/(kg·K)  — specific gas constant for dry air
CP_DRY = 1004.0  # J/(kg·K)  — specific heat at constant pressure
KAPPA = R_DRY / CP_DRY  # ≈ 0.286
LV = 2.501e6     # J/kg      — latent heat of vaporisation (at 0 °C)
DALR_VALUE = 9.8  # K/km     — dry adiabatic lapse rate (g/Cp)


# ---------------------------------------------------------------------------
# Potential temperature
# ---------------------------------------------------------------------------

def potential_temperature(
    temp_k: np.ndarray,
    pressure_hpa: np.ndarray,
    p0: float = 1000.0,
) -> np.ndarray:
    """
    Compute potential temperature θ.

    .. math::

        \\theta = T \\left(\\frac{P_0}{P}\\right)^{R/C_p}

    Why it matters
    --------------
    Potential temperature is the temperature an air parcel *would* have
    if brought adiabatically to a reference pressure (usually 1000 hPa).
    It strips out the effect of altitude so you can compare air masses
    on equal footing.  If θ increases with height the atmosphere is
    *stable*; if it decreases the layer is *unstable*.

    Parameters
    ----------
    temp_k : array-like
        Temperature in Kelvin at each level.
    pressure_hpa : array-like
        Pressure in hPa at each level.
    p0 : float, optional
        Reference pressure in hPa (default 1000).

    Returns
    -------
    ndarray
        Potential temperature in Kelvin.

    Example
    -------
    >>> import numpy as np
    >>> potential_temperature(np.array([288.15]), np.array([1000.0]))
    array([288.15])
    """
    temp_k = np.asarray(temp_k, dtype=float)
    pressure_hpa = np.asarray(pressure_hpa, dtype=float)
    return temp_k * (p0 / pressure_hpa) ** KAPPA


# ---------------------------------------------------------------------------
# Lapse rates
# ---------------------------------------------------------------------------

def environmental_lapse_rate(
    temp_k: np.ndarray,
    altitude_m: np.ndarray,
) -> np.ndarray:
    """
    Compute the Environmental Lapse Rate (ELR) between successive levels.

    .. math::

        \\text{ELR} = -\\frac{\\Delta T}{\\Delta z}  \\quad [\\text{K/km}]

    The result array has the same length as the inputs; the first value
    is set to NaN because there is no layer below the surface.

    Why it matters
    --------------
    The ELR tells you how fast the *actual* atmosphere cools with height.
    Comparing it to the DALR (≈ 9.8 K/km) is the most basic stability
    test: if ELR > DALR the layer is absolutely unstable and convection
    will start on its own.

    Parameters
    ----------
    temp_k : array-like
        Temperature in Kelvin, sorted surface → top.
    altitude_m : array-like
        Altitude in metres, sorted surface → top.

    Returns
    -------
    ndarray
        ELR in K/km for each layer. First element is NaN.

    Example
    -------
    >>> import numpy as np
    >>> T = np.array([288.15, 281.65])   # 6.5 K drop
    >>> z = np.array([0.0, 1000.0])       # over 1 km
    >>> environmental_lapse_rate(T, z)
    array([ nan, 6.5])
    """
    temp_k = np.asarray(temp_k, dtype=float)
    altitude_m = np.asarray(altitude_m, dtype=float)

    dT = np.diff(temp_k)                    # K
    dz = np.diff(altitude_m) / 1000.0       # convert m → km

    # Guard against zero-thickness layers
    dz[dz == 0] = np.nan

    elr = -dT / dz  # positive ELR = temperature drops with height

    # Prepend NaN so the array aligns with the input levels
    return np.concatenate([[np.nan], elr])


def dry_adiabatic_lapse_rate() -> float:
    """
    Return the Dry Adiabatic Lapse Rate (DALR) ≈ 9.8 K/km.

    Why it matters
    --------------
    This is the rate at which a *dry* (unsaturated) air parcel cools as
    it rises.  It's a constant determined by gravity and the heat
    capacity of air.  It serves as the reference line: if the real
    atmosphere cools *faster* than this, the layer is unstable.

    Returns
    -------
    float
        DALR in K/km.
    """
    return DALR_VALUE


# ---------------------------------------------------------------------------
# Stability analysis
# ---------------------------------------------------------------------------

def identify_unstable_layers(
    elr: np.ndarray,
    altitude_m: np.ndarray,
) -> list[dict]:
    """
    Find layers where ELR > DALR (absolutely unstable).

    Parameters
    ----------
    elr : array-like
        Environmental lapse rate in K/km (from :func:`environmental_lapse_rate`).
    altitude_m : array-like
        Altitude in metres (same length as *elr*).

    Returns
    -------
    list of dict
        Each dict describes one unstable layer::

            {
                'altitude_bottom_m': float,
                'altitude_top_m': float,
                'elr': float,       # K/km in that layer
            }

    Why it matters
    --------------
    This is **the** first-order check for convective potential.
    If ELR > DALR, a lifted parcel accelerates upward — the basis
    for thunderstorm initiation.  This function automates the
    manual comparison students do in homework.

    Example
    -------
    >>> import numpy as np
    >>> elr = np.array([np.nan, 6.5, 12.0, 5.0])
    >>> alt = np.array([0, 1000, 2000, 3000])
    >>> identify_unstable_layers(elr, alt)
    [{'altitude_bottom_m': 1000, 'altitude_top_m': 2000, 'elr': 12.0}]
    """
    elr = np.asarray(elr, dtype=float)
    altitude_m = np.asarray(altitude_m, dtype=float)

    layers: list[dict] = []
    for i in range(1, len(elr)):
        if np.isfinite(elr[i]) and elr[i] > DALR_VALUE:
            layers.append({
                "altitude_bottom_m": float(altitude_m[i - 1]),
                "altitude_top_m": float(altitude_m[i]),
                "elr": float(elr[i]),
            })
    return layers


# ---------------------------------------------------------------------------
# Equivalent potential temperature
# ---------------------------------------------------------------------------

def equivalent_potential_temperature(
    temp_k: np.ndarray,
    pressure_hpa: np.ndarray,
    mixing_ratio: np.ndarray,
) -> np.ndarray:
    """
    Compute equivalent potential temperature θe (Bolton 1980 approximation).

    .. math::

        \\theta_e \\approx \\theta \\cdot \\exp\\left(\\frac{L_v \\, r}{C_p \\, T}\\right)

    Why it matters
    --------------
    θe accounts for both temperature *and* moisture.  It is conserved
    for *moist* adiabatic processes, making it ideal for tracing air
    masses across fronts and for assessing conditional instability.
    A decrease of θe with height suggests potential for deep convection
    if parcels are lifted to their level of free convection.

    Parameters
    ----------
    temp_k : array-like
        Temperature in Kelvin.
    pressure_hpa : array-like
        Pressure in hPa.
    mixing_ratio : array-like
        Water-vapour mixing ratio in kg/kg.

    Returns
    -------
    ndarray
        Equivalent potential temperature in Kelvin.

    Example
    -------
    >>> import numpy as np
    >>> equivalent_potential_temperature(
    ...     np.array([300.0]), np.array([1000.0]), np.array([0.012]))
    array([337.4...])
    """
    temp_k = np.asarray(temp_k, dtype=float)
    pressure_hpa = np.asarray(pressure_hpa, dtype=float)
    r = np.asarray(mixing_ratio, dtype=float)

    theta = potential_temperature(temp_k, pressure_hpa)
    theta_e = theta * np.exp((LV * r) / (CP_DRY * temp_k))
    return theta_e

# ---------------------------------------------------------------------------
# Moisture and Advanced Variables
# ---------------------------------------------------------------------------

def wet_bulb_temperature(temp_k: np.ndarray, pressure_hpa: np.ndarray, mixing_ratio: np.ndarray) -> np.ndarray:
    """
    Compute wet-bulb temperature.
    
    Why it matters
    --------------
    Wet-bulb temp — used for precip type (rain/snow/sleet) determination.
    It is the lowest temperature that can be achieved by evaporating water into an air parcel.
    
    Parameters
    ----------
    temp_k : array-like
        Temperature in Kelvin.
    pressure_hpa : array-like
        Pressure in hPa.
    mixing_ratio : array-like
        Water vapor mixing ratio in kg/kg.
        
    Returns
    -------
    ndarray
        Wet-bulb temperature in Kelvin.
    """
    t_c = temp_k - 273.15
    # MetPy expects quantities
    t_unit = t_c * units.degC
    p_unit = pressure_hpa * units.hPa
    
    # Calculate dewpoint from mixing ratio
    e = mpcalc.vapor_pressure(pressure_hpa * units.hPa, mixing_ratio * units('kg/kg'))
    td_unit = mpcalc.dewpoint(e)
    
    wb_unit = mpcalc.wet_bulb_temperature(p_unit, t_unit, td_unit)
    
    # Convert back to K and ensure 1D
    return np.atleast_1d(np.asarray(wb_unit.to('kelvin').m, dtype=float))

def specific_humidity_to_relative_humidity(temp_k: np.ndarray, pressure_hpa: np.ndarray, specific_humidity: np.ndarray) -> np.ndarray:
    """
    Compute relative humidity from specific humidity.
    
    Why it matters
    --------------
    RH from specific humidity — common conversion when source data gives q instead of RH.
    
    Parameters
    ----------
    temp_k : array-like
        Temperature in Kelvin.
    pressure_hpa : array-like
        Pressure in hPa.
    specific_humidity : array-like
        Specific humidity in kg/kg.
        
    Returns
    -------
    ndarray
        Relative humidity in percent (0-100).
    """
    t_c = temp_k - 273.15
    t_unit = t_c * units.degC
    p_unit = pressure_hpa * units.hPa
    q_unit = specific_humidity * units('kg/kg')
    
    mixing_ratio = mpcalc.mixing_ratio_from_specific_humidity(q_unit)
    rh_unit = mpcalc.relative_humidity_from_mixing_ratio(p_unit, t_unit, mixing_ratio)
    return np.atleast_1d(np.asarray(rh_unit.to('percent').m, dtype=float))

def precipitable_water(df: pd.DataFrame) -> float:
    """
    Compute total column precipitable water.
    
    Why it matters
    --------------
    Total column water vapor (mm). Integral of mixing ratio weighted by pressure.
    Relevant to flood forecasting and climate moisture budget studies.
    
    Parameters
    ----------
    df : pd.DataFrame
        Sounding profile. Expected columns: pressure_hpa, temperature_k, and humidity_pct or mixing_ratio.
        
    Returns
    -------
    float
        Precipitable water in mm.
    """
    p = df['pressure_hpa'].values * units.hPa
    t = (df['temperature_k'].values - 273.15) * units.degC
    
    if 'mixing_ratio' in df.columns:
        mr = df['mixing_ratio'].values * units('kg/kg')
        td = mpcalc.dewpoint_from_specific_humidity(mpcalc.specific_humidity_from_mixing_ratio(mr), t, p)
    else:
        rh = df.get('humidity_pct', pd.Series(np.zeros(len(df)))).values / 100.0
        td = mpcalc.dewpoint_from_relative_humidity(t, rh)
    
    pw = mpcalc.precipitable_water(p, td)
    return float(pw.to('mm').m)
