"""
data_loader.py — Load & Generate Atmospheric Profiles
======================================================

Three entry points:
  • load_sounding_csv()       — any CSV with the right columns
  • load_era5_netcdf()        — single-point extraction from ERA5 grids
  • generate_sample_profile() — instant demo data, no files needed
"""

from __future__ import annotations

import pathlib
from typing import Optional
import requests

import numpy as np
import pandas as pd

from atmo_toolkit.utils import celsius_to_kelvin


# ---------------------------------------------------------------------------
# CSV loader
# ---------------------------------------------------------------------------

def load_sounding_csv(filepath: str) -> pd.DataFrame:
    """
    Load radiosonde data from a CSV file.

    Expected CSV columns (minimum):
        pressure_hpa, altitude_m, temperature_c

    Optional column:
        humidity_pct  (relative humidity, 0–100)

    The returned DataFrame is sorted surface → top-of-atmosphere and
    includes a derived ``temperature_k`` column.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Cleaned, sorted sounding data.

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist.
    ValueError
        If required columns are missing.

    Example
    -------
    >>> df = load_sounding_csv("sample_data/example_sounding.csv")
    >>> df.columns.tolist()
    ['pressure_hpa', 'altitude_m', 'temperature_c', 'humidity_pct', 'temperature_k']
    """
    path = pathlib.Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path.resolve()}\n"
            "Hint: pass an absolute path or check your working directory."
        )

    df = pd.read_csv(path)

    # Strip whitespace from column names (common CSV headache)
    df.columns = [c.strip() for c in df.columns]

    required = {"pressure_hpa", "altitude_m", "temperature_c"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required column(s): {missing}\n"
            f"Your CSV has: {list(df.columns)}\n"
            "Expected at minimum: pressure_hpa, altitude_m, temperature_c"
        )

    # Sort surface → top (ascending altitude)
    df = df.sort_values("altitude_m").reset_index(drop=True)

    # Derived column
    df["temperature_k"] = celsius_to_kelvin(df["temperature_c"].values)

    return df


# ---------------------------------------------------------------------------
# ERA5 / NetCDF loader
# ---------------------------------------------------------------------------

def load_era5_netcdf(
    filepath: str,
    lat: float,
    lon: float,
    time: str,
) -> pd.DataFrame:
    """
    Extract a single vertical temperature profile from an ERA5 NetCDF file.

    Finds the nearest grid point to *(lat, lon)* and the nearest time
    step to *time*, then returns a DataFrame in the same format as
    :func:`load_sounding_csv`.

    Requires **xarray** and **netCDF4** (both listed in requirements.txt).

    Parameters
    ----------
    filepath : str
        Path to a NetCDF (.nc) file containing ERA5 pressure-level data.
        Expected variables: ``t`` (temperature in K) on pressure levels.
    lat : float
        Target latitude (°N, negative for southern hemisphere).
    lon : float
        Target longitude (°E, negative for west).
    time : str
        ISO-8601 timestamp, e.g. ``"2024-01-15T12:00"``.

    Returns
    -------
    pd.DataFrame
        Columns: pressure_hpa, altitude_m, temperature_c, temperature_k.

    Raises
    ------
    ImportError
        If xarray or netCDF4 is not installed.

    Example
    -------
    >>> df = load_era5_netcdf("era5_sample.nc", lat=40.7, lon=-74.0,
    ...                       time="2024-01-15T12:00")
    """
    try:
        import xarray as xr
    except ImportError:
        raise ImportError(
            "xarray and netCDF4 are required for ERA5 loading.\n"
            "Install them with:  pip install xarray netCDF4"
        )

    ds = xr.open_dataset(filepath)

    # Select nearest grid point and time
    profile = ds.sel(
        latitude=lat,
        longitude=lon,
        time=time,
        method="nearest",
    )

    # ERA5 temperature variable is usually 't' (K)
    temp_var = "t" if "t" in profile else "temperature"
    if temp_var not in profile:
        available = list(profile.data_vars)
        raise KeyError(
            f"Could not find temperature variable ('t' or 'temperature') "
            f"in the dataset. Available variables: {available}"
        )

    temp_k = profile[temp_var].values
    # ERA5 pressure levels are stored on the 'level' coordinate (hPa)
    pressure_hpa = profile["level"].values.astype(float)

    # Approximate altitude using the hypsometric equation
    altitude_m = _pressure_to_altitude_approx(pressure_hpa)

    df = pd.DataFrame({
        "pressure_hpa": pressure_hpa,
        "altitude_m": altitude_m,
        "temperature_c": temp_k - 273.15,
        "temperature_k": temp_k,
    })
    df = df.sort_values("altitude_m").reset_index(drop=True)
    return df


def _pressure_to_altitude_approx(pressure_hpa: np.ndarray) -> np.ndarray:
    """
    Rough pressure → altitude conversion using the barometric formula
    with a constant scale height of 7400 m.  Good enough for quick
    inspection; not a substitute for GPS-altitude data.
    """
    p = np.asarray(pressure_hpa, dtype=float)
    return 7400.0 * np.log(1013.25 / p)


# ---------------------------------------------------------------------------
# Sample-data generator
# ---------------------------------------------------------------------------

def generate_sample_profile() -> pd.DataFrame:
    """
    Generate a realistic synthetic atmospheric profile.

    The profile is loosely based on the U.S. Standard Atmosphere with
    two deliberate features for teaching purposes:

    1. A **surface temperature inversion** near 300–500 m (common on
       clear, calm nights when the ground cools by radiation).
    2. A **tropopause** around 11–12 km where the lapse rate drops
       to near zero before temperatures become roughly isothermal.

    Returns
    -------
    pd.DataFrame
        Columns: pressure_hpa, altitude_m, temperature_c,
        humidity_pct, temperature_k.

    Example
    -------
    >>> df = generate_sample_profile()
    >>> df.shape
    (16, 5)
    """
    data = {
        "pressure_hpa": [1013, 1000, 975, 950, 925, 850, 700, 500,
                         400, 300, 250, 200, 150, 100, 70, 50],
        "altitude_m":   [0, 110, 330, 540, 760, 1460, 3010, 5570,
                         7180, 9160, 10360, 11780, 13600, 16180,
                         18440, 20600],
        "temperature_c": [15.0, 14.2, 16.5, 14.0, 9.5, 5.2, -4.5,
                          -21.0, -32.5, -44.5, -52.0, -56.5, -56.5,
                          -56.5, -54.0, -50.0],
        "humidity_pct":  [65, 63, 58, 52, 55, 48, 35, 20, 15, 10,
                          8, 5, 4, 3, 2, 2],
    }
    df = pd.DataFrame(data)
    df["temperature_k"] = celsius_to_kelvin(df["temperature_c"].values)
    return df


# ---------------------------------------------------------------------------
# Live API loader (Open-Meteo)
# ---------------------------------------------------------------------------

def load_live_openmeteo(lat: float, lon: float) -> pd.DataFrame:
    """
    Fetch live atmospheric pressure-level temperature data from Open-Meteo.
    
    Returns a DataFrame in the same format as other loaders.
    """
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}&"
        f"hourly=temperature_1000hPa,temperature_975hPa,temperature_950hPa,"
        f"temperature_925hPa,temperature_900hPa,temperature_850hPa,"
        f"temperature_800hPa,temperature_700hPa,temperature_600hPa,"
        f"temperature_500hPa,temperature_400hPa,temperature_300hPa,"
        f"temperature_250hPa,temperature_200hPa,temperature_150hPa,"
        f"temperature_100hPa,temperature_70hPa,temperature_50hPa&"
        f"forecast_days=1"
    )
    
    response = requests.get(url)
    response.raise_for_status()
    data = response.json()
    
    # We take the current hour (index 0) for the profile
    pressure_levels = [1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100, 70, 50]
    temps_c = []
    
    hourly = data.get("hourly", {})
    for p in pressure_levels:
        key = f"temperature_{p}hPa"
        temps_c.append(hourly.get(key, [np.nan])[0])
        
    df = pd.DataFrame({
        "pressure_hpa": pressure_levels,
        "temperature_c": temps_c
    })
    
    # Drop levels where we don't have data (e.g., surface is below 1000hPa)
    df = df.dropna(subset=["temperature_c"])
    
    # Approximate altitude
    df["altitude_m"] = _pressure_to_altitude_approx(df["pressure_hpa"].values)
    
    # Sort from surface to top
    df = df.sort_values("altitude_m").reset_index(drop=True)
    
    # Add Kelvin
    df["temperature_k"] = celsius_to_kelvin(df["temperature_c"].values)
    
    return df
