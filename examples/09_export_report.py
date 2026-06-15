"""
Example 9 — Export Report
=========================
Run: python examples/09_export_report.py
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from atmo_toolkit.data_loader import generate_sample_profile
from atmo_toolkit.core import analyze_profile
from atmo_toolkit.export import export_summary_to_text_report

df = generate_sample_profile()
# Make sure humidity is present
df['humidity_pct'] = 50.0

results = analyze_profile(df)

report_path = "output_09_report.txt"
export_summary_to_text_report(results, report_path)

print(f"Report exported to {report_path}. Contents:\n")

with open(report_path, 'r') as f:
    print(f.read())
