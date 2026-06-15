"""
Example 4 — Tropopause Detection (WMO Definition)
====================================================
Run:  python examples/04_tropopause_detection.py

Interpolates the sample sounding to 50-m resolution, applies the
WMO lapse-rate criterion, and marks the tropopause on the profile.
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from atmo_toolkit.data_loader import load_sounding_csv
from atmo_toolkit.tropopause import find_tropopause_wmo, interpolate_profile
from atmo_toolkit.plotting import plot_tropopause_marker

# Load
csv_path = pathlib.Path(__file__).resolve().parents[1] / "sample_data" / "example_sounding.csv"
df = load_sounding_csv(str(csv_path))

# Interpolate to fine grid for accurate detection
alt_fine, temp_fine = interpolate_profile(
    df["altitude_m"].values,
    df["temperature_k"].values,
    resolution_m=50,
)

# Detect
tropopause = find_tropopause_wmo(temp_fine, alt_fine)
print(f"Tropopause found at {tropopause['altitude_m']:.0f} m "
      f"({tropopause['altitude_m']/1000:.1f} km), "
      f"T = {tropopause['temperature_k']:.1f} K "
      f"({tropopause['temperature_k'] - 273.15:.1f} °C)")

# Plot
plot_tropopause_marker(df, tropopause, save_path="output_04_tropopause.png")
