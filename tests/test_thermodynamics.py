"""
test_thermodynamics.py — Unit Tests for Physics Functions
==========================================================

Every test compares against known textbook values or first-principles
expectations so that a wrong formula shows up immediately.

Run:  python -m pytest tests/test_thermodynamics.py -v
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from atmo_toolkit.thermodynamics import (
    potential_temperature,
    environmental_lapse_rate,
    dry_adiabatic_lapse_rate,
    identify_unstable_layers,
    equivalent_potential_temperature,
)
from atmo_toolkit.utils import (
    celsius_to_kelvin,
    kelvin_to_celsius,
    hpa_to_pa,
    pa_to_hpa,
    calculate_mixing_ratio_from_rh,
)
from atmo_toolkit.tropopause import interpolate_profile, find_tropopause_wmo
from atmo_toolkit.data_loader import generate_sample_profile


# ===================================================================
# Unit conversions
# ===================================================================

class TestUnitConversions:
    def test_celsius_to_kelvin(self):
        assert celsius_to_kelvin(0.0) == pytest.approx(273.15)
        assert celsius_to_kelvin(-40.0) == pytest.approx(233.15)

    def test_kelvin_to_celsius(self):
        assert kelvin_to_celsius(273.15) == pytest.approx(0.0)

    def test_hpa_to_pa(self):
        assert hpa_to_pa(1013.25) == pytest.approx(101325.0)

    def test_pa_to_hpa(self):
        assert pa_to_hpa(101325.0) == pytest.approx(1013.25)

    def test_roundtrip(self):
        """Convert C → K → C and check for identity."""
        original = np.array([-20.0, 0.0, 25.0, 100.0])
        result = kelvin_to_celsius(celsius_to_kelvin(original))
        np.testing.assert_allclose(result, original)


# ===================================================================
# Potential temperature
# ===================================================================

class TestPotentialTemperature:
    def test_theta_at_reference_pressure(self):
        """At P = P0, θ should equal T exactly."""
        T = np.array([288.15, 300.0, 250.0])
        theta = potential_temperature(T, np.array([1000.0, 1000.0, 1000.0]))
        np.testing.assert_allclose(theta, T)

    def test_theta_increases_above_surface(self):
        """θ at 500 hPa should be higher than T at 500 hPa
        (because (1000/500)^0.286 > 1)."""
        T = np.array([250.0])
        P = np.array([500.0])
        theta = potential_temperature(T, P)
        assert theta[0] > T[0]

    def test_textbook_value(self):
        """Standard check: T = 250 K at 500 hPa → θ ≈ 304.8 K."""
        theta = potential_temperature(np.array([250.0]), np.array([500.0]))
        assert theta[0] == pytest.approx(304.8, abs=0.5)


# ===================================================================
# Lapse rates
# ===================================================================

class TestLapseRates:
    def test_dalr_constant(self):
        assert dry_adiabatic_lapse_rate() == pytest.approx(9.8, abs=0.1)

    def test_elr_simple(self):
        """6.5 K drop over 1 km → ELR = 6.5 K/km."""
        T = np.array([288.15, 281.65])
        z = np.array([0.0, 1000.0])
        elr = environmental_lapse_rate(T, z)
        assert np.isnan(elr[0])
        assert elr[1] == pytest.approx(6.5, abs=0.01)

    def test_elr_inversion(self):
        """Temperature increasing with height → negative ELR (inversion)."""
        T = np.array([280.0, 285.0])
        z = np.array([0.0, 500.0])
        elr = environmental_lapse_rate(T, z)
        assert elr[1] < 0  # inversion → negative lapse rate

    def test_elr_length(self):
        """Output should be same length as input."""
        T = np.array([300, 295, 290, 280])
        z = np.array([0, 1000, 2000, 3000])
        assert len(environmental_lapse_rate(T, z)) == 4


# ===================================================================
# Stability analysis
# ===================================================================

class TestStability:
    def test_no_unstable_with_low_elr(self):
        """ELR of 5 K/km everywhere → no unstable layers."""
        elr = np.array([np.nan, 5.0, 5.0, 5.0])
        alt = np.array([0, 1000, 2000, 3000])
        assert identify_unstable_layers(elr, alt) == []

    def test_finds_single_unstable_layer(self):
        """One layer at 12 K/km (> DALR) should be detected."""
        elr = np.array([np.nan, 5.0, 12.0, 5.0])
        alt = np.array([0, 1000, 2000, 3000])
        result = identify_unstable_layers(elr, alt)
        assert len(result) == 1
        assert result[0]["altitude_bottom_m"] == 1000
        assert result[0]["altitude_top_m"] == 2000
        assert result[0]["elr"] == pytest.approx(12.0)


# ===================================================================
# Equivalent potential temperature
# ===================================================================

class TestEquivalentPotentialTemp:
    def test_theta_e_exceeds_theta(self):
        """With non-zero mixing ratio, θe should always exceed θ."""
        T = np.array([300.0])
        P = np.array([1000.0])
        r = np.array([0.015])
        theta = potential_temperature(T, P)
        theta_e = equivalent_potential_temperature(T, P, r)
        assert theta_e[0] > theta[0]

    def test_theta_e_dry(self):
        """With zero mixing ratio, θe should equal θ."""
        T = np.array([288.15])
        P = np.array([1000.0])
        r = np.array([0.0])
        theta = potential_temperature(T, P)
        theta_e = equivalent_potential_temperature(T, P, r)
        np.testing.assert_allclose(theta_e, theta, atol=0.01)


# ===================================================================
# Interpolation
# ===================================================================

class TestInterpolation:
    def test_finer_grid(self):
        """Output should have more points than input."""
        alt = np.array([0, 5000, 10000, 15000, 20000])
        val = np.array([288, 255, 223, 216, 216])
        alt_f, val_f = interpolate_profile(alt, val, resolution_m=100)
        assert len(alt_f) > len(alt)

    def test_endpoints(self):
        """Interpolated values at original endpoints should be close."""
        alt = np.array([0.0, 10000.0])
        val = np.array([288.0, 223.0])
        alt_f, val_f = interpolate_profile(alt, val, resolution_m=500)
        assert val_f[0] == pytest.approx(288.0, abs=0.1)


# ===================================================================
# Tropopause detection
# ===================================================================

class TestTropopause:
    def test_sample_profile_tropopause(self):
        """The built-in sample profile should yield a tropopause
        between 10 and 14 km (standard mid-latitude range)."""
        df = generate_sample_profile()
        alt_f, temp_f = interpolate_profile(
            df["altitude_m"].values, df["temperature_k"].values
        )
        tp = find_tropopause_wmo(temp_f, alt_f)
        assert 10000 < tp["altitude_m"] < 14000


# ===================================================================
# Data loader
# ===================================================================

class TestDataLoader:
    def test_generate_sample_profile_columns(self):
        df = generate_sample_profile()
        for col in ["pressure_hpa", "altitude_m", "temperature_c",
                     "humidity_pct", "temperature_k"]:
            assert col in df.columns, f"Missing column: {col}"

    def test_sample_sorted_ascending(self):
        df = generate_sample_profile()
        assert (df["altitude_m"].diff().dropna() >= 0).all()


# ===================================================================
# Mixing ratio
# ===================================================================

class TestMixingRatio:
    def test_positive(self):
        """Mixing ratio should always be positive."""
        w = calculate_mixing_ratio_from_rh(298.15, 1013.25, 60.0)
        assert w > 0

    def test_zero_rh(self):
        """Zero humidity → zero mixing ratio."""
        w = calculate_mixing_ratio_from_rh(288.15, 1013.25, 0.0)
        assert w == pytest.approx(0.0, abs=1e-10)
