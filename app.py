"""
app.py — Consolidated Atmo Toolkit Web Application
====================================================
Single entry point:  py app.py  -> http://localhost:5000
"""
from __future__ import annotations

import io, os, tempfile, json, traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, base64

from flask import Flask, render_template, request, jsonify, send_file

# ── Toolkit imports (never modify these files) ─────────────────────────────
from atmo_toolkit.data_loader import generate_sample_profile, load_sounding_csv, load_live_openmeteo
from atmo_toolkit.thermodynamics import (
    potential_temperature, environmental_lapse_rate, identify_unstable_layers, precipitable_water
)
from atmo_toolkit.levels import find_melting_layer, boundary_layer_height, find_dry_layers
from atmo_toolkit.hazards import fire_weather_index, downburst_potential, precip_type_estimate
from atmo_toolkit.comparison import batch_analyze, time_series_trend
from atmo_toolkit.export import export_summary_to_csv, export_summary_to_text_report
from atmo_toolkit.core import analyze_profile
from atmo_toolkit.utils import celsius_to_kelvin

app = Flask(__name__)

# ── Helpers ────────────────────────────────────────────────────────────────
SAMPLE_PROFILES = {
    "standard": "Standard (Sample)",
    "unstable": "Unstable",
    "stable":   "Stable / Inversion",
}

def _make_unstable_profile() -> pd.DataFrame:
    df = generate_sample_profile()
    df["temperature_c"] = df["temperature_c"] + np.linspace(5, -5, len(df))
    df["temperature_k"] = celsius_to_kelvin(df["temperature_c"].values)
    return df

def _make_stable_profile() -> pd.DataFrame:
    df = generate_sample_profile()
    df["temperature_c"] = df["temperature_c"] - np.linspace(4, 0, len(df))
    df["temperature_k"] = celsius_to_kelvin(df["temperature_c"].values)
    return df

def _get_sample_df(name: str) -> pd.DataFrame:
    if name == "unstable":
        return _make_unstable_profile()
    elif name == "stable":
        return _make_stable_profile()
    return generate_sample_profile()

def _df_to_records(df: pd.DataFrame) -> list:
    return [{k: (None if (isinstance(v, float) and np.isnan(v)) else v)
             for k, v in row.items()} for row in df.to_dict("records")]

def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def _skewt_plot(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7, 9))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#181b25")
    p  = df["pressure_hpa"].values
    tc = df["temperature_c"].values
    skew = 35.0
    lp   = np.log10(p)
    sk_t = tc + skew * (lp - lp.max())
    ax.semilogy(sk_t, p, color="#60a5fa", lw=2.2, marker="o", ms=4,
                markeredgecolor="white", mew=0.5, label="Temperature")
    if "humidity_pct" in df.columns:
        rh  = df["humidity_pct"].values / 100.0
        es  = 6.112 * np.exp(17.67 * tc / (tc + 243.5))
        e   = rh * es
        td  = 243.5 * np.log(e / 6.112) / (17.67 - np.log(e / 6.112))
        sk_td = td + skew * (lp - lp.max())
        ax.semilogy(sk_td, p, color="#22d3ee", lw=1.8, ls="--", label="Dewpoint")
    for t0 in range(-30, 51, 10):
        pa = np.linspace(1050, 100, 200)
        ta = (t0 + 273.15) * (pa / 1000.0) ** 0.286 - 273.15
        ax.semilogy(ta + skew * (np.log10(pa) - lp.max()), pa,
                    color="#374151", lw=0.6, alpha=0.6)
    ax.invert_yaxis(); ax.set_ylim(1050, 100)
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_yticks([1000, 925, 850, 700, 500, 400, 300, 200, 100])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.set_xlabel("Temperature °C (skewed)", color="#c8cdd8"); ax.set_ylabel("Pressure (hPa)", color="#c8cdd8")
    ax.tick_params(colors="#9099b0")
    for s in ax.spines: ax.spines[s].set_color("#3a3f55")
    ax.set_title("Skew-T log-P", color="#e0e4ee", fontweight="bold")
    ax.legend(framealpha=0.3, labelcolor="#e0e4ee")
    ax.grid(color="#2a2e3e", alpha=0.6)
    return _fig_to_b64(fig)

def _theta_plot(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(6, 8))
    fig.patch.set_facecolor("#0f1117"); ax.set_facecolor("#181b25")
    alt_km = df["altitude_m"].values / 1000.0
    theta  = potential_temperature(df["temperature_k"].values, df["pressure_hpa"].values)
    ax.plot(df["temperature_k"].values, alt_km, color="#60a5fa", lw=2, label="T (K)")
    ax.plot(theta, alt_km, color="#fbbf24", lw=2, ls="--", label="θ (K)")
    ax.set_xlabel("Temperature (K)", color="#c8cdd8"); ax.set_ylabel("Altitude (km)", color="#c8cdd8")
    ax.tick_params(colors="#9099b0")
    for s in ax.spines: ax.spines[s].set_color("#3a3f55")
    ax.set_title("T vs Potential Temperature", color="#e0e4ee", fontweight="bold")
    ax.legend(framealpha=0.3, labelcolor="#e0e4ee"); ax.grid(color="#2a2e3e", alpha=0.6)
    return _fig_to_b64(fig)

def _build_analysis(df: pd.DataFrame, wind_kt: float = 10.0) -> dict:
    out = analyze_profile(df)
    # Precipitable water
    try:
        out["precipitable_water_mm"] = round(precipitable_water(df), 2)
    except Exception:
        out["precipitable_water_mm"] = None
    # Hazards
    out["fire_weather"] = fire_weather_index(df, wind_kt)
    out["downburst"]    = downburst_potential(df)
    out["precip_type"]  = precip_type_estimate(df)
    # Dry layers
    if "dry_layers" not in out:
        out["dry_layers"] = find_dry_layers(df)
    # Plots
    out["skewt_img"] = _skewt_plot(df)
    out["theta_img"] = _theta_plot(df)
    return out


# ── Routes ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", sample_profiles=SAMPLE_PROFILES)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    try:
        source = request.form.get("source", "sample")
        wind_kt = float(request.form.get("wind_kt", 10.0))

        if source == "sample":
            name = request.form.get("sample_name", "standard")
            df = _get_sample_df(name)
        elif source == "live":
            lat = float(request.form.get("lat", 40.71))
            lon = float(request.form.get("lon", -74.01))
            df = load_live_openmeteo(lat, lon)
        elif source == "upload":
            f = request.files.get("csv_file")
            if f is None:
                return jsonify({"success": False, "error": "No file uploaded"}), 400
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
            f.save(tmp.name)
            df = load_sounding_csv(tmp.name)
            os.unlink(tmp.name)
        else:
            return jsonify({"success": False, "error": "Unknown source"}), 400

        # Ensure temperature_k exists
        if "temperature_k" not in df.columns and "temperature_c" in df.columns:
            df["temperature_k"] = celsius_to_kelvin(df["temperature_c"].values)

        result = _build_analysis(df, wind_kt)

        # Serialise — remove image data from JSON to keep it manageable
        skewt = result.pop("skewt_img")
        theta = result.pop("theta_img")

        # Make JSON-safe
        def _safe(v):
            if isinstance(v, float) and np.isnan(v): return None
            if isinstance(v, (np.integer,)): return int(v)
            if isinstance(v, (np.floating,)): return float(v)
            return v

        def _deep(obj):
            if isinstance(obj, dict): return {k: _deep(v) for k, v in obj.items()}
            if isinstance(obj, list): return [_deep(i) for i in obj]
            return _safe(obj)

        return jsonify({
            "success": True,
            "analysis": _deep(result),
            "profile":  _df_to_records(df),
            "skewt_img": skewt,
            "theta_img": theta,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/api/batch", methods=["POST"])
def api_batch():
    try:
        names = request.form.getlist("profiles")
        profiles = {n: _get_sample_df(n) for n in names if n in SAMPLE_PROFILES}
        if not profiles:
            return jsonify({"success": False, "error": "Select at least one profile"}), 400

        summary = batch_analyze(profiles)

        # Trend for surface_theta_k
        trend = time_series_trend(summary, "surface_theta_k")

        # Bar chart of surface_theta per profile
        fig, ax = plt.subplots(figsize=(7, 4))
        fig.patch.set_facecolor("#0f1117"); ax.set_facecolor("#181b25")
        cols = ["#38bdf8", "#f43f5e", "#fbbf24"]
        ids  = summary["identifier"].tolist()
        vals = summary["surface_theta_k"].tolist()
        bars = ax.bar(ids, vals, color=cols[:len(ids)], width=0.5)
        ax.set_ylabel("Surface θ (K)", color="#c8cdd8")
        ax.set_title("Batch: Surface Potential Temperature", color="#e0e4ee", fontweight="bold")
        ax.tick_params(colors="#9099b0")
        for s in ax.spines: ax.spines[s].set_color("#3a3f55")
        ax.grid(axis="y", color="#2a2e3e", alpha=0.6)
        chart_img = _fig_to_b64(fig)

        def _safe(v):
            if isinstance(v, float) and np.isnan(v): return None
            if isinstance(v, bool): return v
            if isinstance(v, (np.integer,)): return int(v)
            if isinstance(v, (np.floating,)): return float(v)
            return v
        rows = [{k: _safe(v) for k, v in r.items()} for r in summary.to_dict("records")]

        return jsonify({"success": True, "rows": rows, "trend": trend, "chart_img": chart_img})
    except Exception as e:
        return jsonify({"success": False, "error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/api/export/<fmt>", methods=["POST"])
def api_export(fmt: str):
    try:
        source = request.form.get("source", "standard")
        df = _get_sample_df(source)
        if "temperature_k" not in df.columns:
            df["temperature_k"] = celsius_to_kelvin(df["temperature_c"].values)

        results = analyze_profile(df)

        tmp = tempfile.NamedTemporaryFile(delete=False,
              suffix=".csv" if fmt == "csv" else ".txt")
        tmp.close()

        if fmt == "csv":
            export_summary_to_csv(results, tmp.name)
            mime = "text/csv"; dl = "atmo_report.csv"
        else:
            export_summary_to_text_report(results, tmp.name)
            mime = "text/plain"; dl = "atmo_report.txt"

        return send_file(tmp.name, mimetype=mime,
                         as_attachment=True, download_name=dl)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
