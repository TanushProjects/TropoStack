"""
Example 3 — Potential Temperature
===================================
Run:  python examples/03_potential_temperature.py

Computes θ for every level and plots it next to the actual temperature
to show how potential temperature increases with height in a stable
atmosphere.
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from atmo_toolkit.data_loader import generate_sample_profile
from atmo_toolkit.thermodynamics import potential_temperature
from atmo_toolkit.plotting import plot_potential_temperature

df = generate_sample_profile()
df["theta_k"] = potential_temperature(df["temperature_k"].values,
                                      df["pressure_hpa"].values)

print("Level-by-level comparison:")
print(df[["pressure_hpa", "altitude_m", "temperature_k", "theta_k"]].to_string(index=False))
print()

plot_potential_temperature(df, save_path="output_03_theta.png")
