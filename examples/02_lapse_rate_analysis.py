"""
Example 2 — Lapse Rate Analysis & Stability Check
===================================================
Run:  python examples/02_lapse_rate_analysis.py

Loads the sample CSV, computes the environmental lapse rate at each
layer, identifies unstable layers (ELR > DALR), and plots the result.
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from atmo_toolkit.data_loader import load_sounding_csv
from atmo_toolkit.thermodynamics import (
    environmental_lapse_rate,
    identify_unstable_layers,
    dry_adiabatic_lapse_rate,
)
from atmo_toolkit.plotting import plot_lapse_rate_comparison

# Load sample sounding
csv_path = pathlib.Path(__file__).resolve().parents[1] / "sample_data" / "example_sounding.csv"
df = load_sounding_csv(str(csv_path))

# Compute lapse rates
df["elr"] = environmental_lapse_rate(df["temperature_k"].values, df["altitude_m"].values)

# Identify unstable layers
unstable = identify_unstable_layers(df["elr"].values, df["altitude_m"].values)

print(f"DALR reference = {dry_adiabatic_lapse_rate()} K/km")
print(f"Found {len(unstable)} unstable layer(s):")
for layer in unstable:
    print(f"  {layer['altitude_bottom_m']:.0f} m – {layer['altitude_top_m']:.0f} m,  "
          f"ELR = {layer['elr']:.1f} K/km")

if not unstable:
    print("  (none — all layers are stable or conditionally unstable)")

print()
plot_lapse_rate_comparison(df, unstable, save_path="output_02_lapse_rate.png")
