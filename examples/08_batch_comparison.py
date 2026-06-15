"""
Example 8 — Batch Comparison
============================
Run: python examples/08_batch_comparison.py
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from atmo_toolkit.data_loader import generate_sample_profile
from atmo_toolkit.comparison import batch_analyze, time_series_trend
from atmo_toolkit.plotting import plot_time_series

# Create 3 "different" profiles by tweaking temperatures
df1 = generate_sample_profile()
df2 = df1.copy()
df2['temperature_k'] += 2.0  # Warmer
df3 = df1.copy()
df3['temperature_k'] -= 3.0  # Colder

profiles = {
    "Day 1": df1,
    "Day 2": df2,
    "Day 3": df3
}

summary_df = batch_analyze(profiles)

print("--- Batch Summary ---")
print(summary_df.to_string(index=False))
print("\n--- Trends ---")
trend = time_series_trend(summary_df, 'surface_theta_k')
print(f"Surface Theta Mean: {trend.get('mean'):.2f} K")
print(f"Surface Theta Trend: {trend.get('slope_per_step'):.2f} K/day")

# Demonstrating the plot function
plot_time_series(summary_df, 'surface_theta_k', save_path='output_08_timeseries.png')
print("\nPlot saved to output_08_timeseries.png")
