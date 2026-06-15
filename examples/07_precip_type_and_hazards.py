"""
Example 7 — Precipitation Type and Hazards
==========================================
Run: python examples/07_precip_type_and_hazards.py
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from atmo_toolkit.data_loader import generate_sample_profile
from atmo_toolkit.levels import find_melting_layer
from atmo_toolkit.hazards import precip_type_estimate, fire_weather_index

df = generate_sample_profile()

# Add a fake wind profile and wet_bulb for demonstration
import numpy as np
df['u_wind'] = np.linspace(10, 50, len(df))
df['v_wind'] = np.linspace(5, -10, len(df))
df['wet_bulb_k'] = df['temperature_k'] - 2.0 # Fake wet-bulb

print("--- Analysis Results ---")

melting = find_melting_layer(df)
print(f"Melting Layer (0°C): {melting.get('melting_level_m', 'N/A'):.0f} m")

precip_type = precip_type_estimate(df)
print(f"Estimated Precipitation Type: {precip_type}")

fwi = fire_weather_index(df, surface_wind_kt=20.0)
print(f"Fire Weather Risk: {fwi['risk_category']} (Score: {fwi['score']})")
print("Factors: ", fwi['factors'])
