"""
Tests for physical functions
"""

import pytest
import numpy as np
import pandas as pd
from atmo_toolkit.thermodynamics import wet_bulb_temperature, precipitable_water
from atmo_toolkit.levels import boundary_layer_height

def test_wet_bulb_temperature():
    # Known psychrometric point: T=20C (293.15K), RH=50%, P=1013hPa => Twb approx 13.7C (286.85K)
    # Mixing ratio for 20C, 50% RH, 1013 hPa is ~0.0073 kg/kg
    tk = np.array([293.15])
    p = np.array([1013.25])
    mr = np.array([0.0073])
    
    twb = wet_bulb_temperature(tk, p, mr)
    
    # Check it returns a value and is cooler than dry bulb
    assert twb[0] < tk[0]
    # Allow small tolerance
    assert 286.0 < twb[0] < 288.0

def test_precipitable_water():
    df = pd.DataFrame({
        'pressure_hpa': [1000, 850, 700, 500],
        'temperature_k': [293.15, 283.15, 273.15, 253.15],
        'humidity_pct': [80, 70, 50, 20]
    })
    
    pw = precipitable_water(df)
    # Should be positive and within reasonable bounds (10-50mm for this profile)
    assert pw > 0
    assert pw < 60

def test_boundary_layer_height():
    df = pd.DataFrame({
        'pressure_hpa': [1000, 950, 900, 850],
        'altitude_m': [0, 500, 1000, 1500],
        'temperature_k': [290, 285, 288, 283] # Inversion between 500-1000m
    })
    
    res = boundary_layer_height(df, method='parcel')
    
    pbl_h = res.get('pbl_height_m')
    assert pbl_h is not None
    assert pbl_h >= 0
    assert pbl_h <= 3000
