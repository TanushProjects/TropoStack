"""
Example 1 — Basic Temperature Profile Plot
============================================
Run:  python examples/01_basic_profile_plot.py

Uses the built-in sample profile (no data files needed).
Produces a clean temperature-vs-altitude plot.
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from atmo_toolkit.data_loader import generate_sample_profile
from atmo_toolkit.plotting import plot_temperature_profile

df = generate_sample_profile()
print(df.to_string(index=False))
print()

plot_temperature_profile(df, title="Sample Atmospheric Profile",
                         save_path="output_01_profile.png")
