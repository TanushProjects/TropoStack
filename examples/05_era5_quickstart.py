"""
Example 5 — ERA5 NetCDF Quick Start
======================================
Run:  python examples/05_era5_quickstart.py

Demonstrates how to load a vertical profile from an ERA5 NetCDF file.

⚠ This script requires an actual ERA5 .nc file.  If you don't have one,
   it falls back to the built-in sample profile so you can see the
   workflow without any data download.

To download ERA5 data:
  1. Register at https://cds.climate.copernicus.eu
  2. Use the CDS API to download pressure-level temperature on a single
     date/time for a region of interest.
  3. Save as .nc and pass the path below.
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from atmo_toolkit.thermodynamics import potential_temperature
from atmo_toolkit.plotting import plot_temperature_profile

# --- Try ERA5, fall back to sample data ---
era5_path = "era5_sample.nc"
try:
    from atmo_toolkit.data_loader import load_era5_netcdf
    df = load_era5_netcdf(era5_path, lat=40.7, lon=-74.0,
                          time="2024-01-15T12:00")
    title = "ERA5 Profile — New York"
    print("[OK] Loaded ERA5 profile successfully.")
except (FileNotFoundError, OSError):
    print(f"[!] ERA5 file '{era5_path}' not found -- using built-in sample data.")
    from atmo_toolkit.data_loader import generate_sample_profile
    df = generate_sample_profile()
    title = "Sample Profile (ERA5 file not available)"

# Compute potential temperature
df["theta_k"] = potential_temperature(df["temperature_k"].values,
                                      df["pressure_hpa"].values)

print()
print(df[["pressure_hpa", "altitude_m", "temperature_k", "theta_k"]].to_string(index=False))
print()

plot_temperature_profile(df, title=title, save_path="output_05_era5.png")
