"""
The GEMM mesh baseband against the default baseband

The matrix-multiply baseband (``sim_radar(..., gemm_baseband=True)``) is an
approximation of the default one. At the ``"frame"`` fidelity level each ray
path keeps one range rate over the frame, which the GEMM reproduces exactly,
so a target crossing close to the radar matches as well as one coming
straight at it.

Skipped unless the GEMM baseband actually runs (GPU build, CUDA device,
cuBLAS).

---

- Copyright (C) 2018 - PRESENT  radarsimx.com
- E-mail: info@radarsimx.com
- Website: https://radarsimx.com

"""

import numpy as np
import pytest

from radarsimpy import Radar, Receiver, Transmitter
from radarsimpy.simulator import (  # pylint: disable=no-name-in-module
    gpu_available,
    sim_radar,
)


def _range_doppler(baseband):
    return np.fft.fft(np.fft.fft(baseband, axis=2), axis=1)


@pytest.mark.skipif(not gpu_available(), reason="needs a CUDA device")
@pytest.mark.parametrize(
    "location, speed",
    [((10, 0, 0), (-10, 0, 0)), ((10, -2, 0), (0, 30, 0))],
    ids=["approaching", "crossing"],
)
def test_gemm_matches_default_baseband(location, speed):
    """A plate 10 m away, approaching or crossing at 30 m/s: within -60 dBc"""
    tx = Transmitter(
        f=[77e9 - 50e6, 77e9 + 50e6],
        t=80e-6,
        tx_power=10,
        prp=100e-6,
        pulses=128,
        channels=[{"location": (0, 0, 0)}],
    )
    rx = Receiver(
        fs=2e6,
        noise_figure=12,
        rf_gain=20,
        load_resistor=500,
        baseband_gain=30,
        channels=[{"location": (0, 0, 0)}],
    )
    radar = Radar(transmitter=tx, receiver=rx)
    targets = [
        {
            "model": "./models/plate5x5.stl",
            "location": np.array(location),
            "speed": np.array(speed),
        }
    ]
    ref = sim_radar(radar, targets, density=0.4, device="gpu")
    test = sim_radar(radar, targets, density=0.4, device="gpu", gemm_baseband=True)
    if not test["gemm_baseband_used"]:
        pytest.skip("GEMM baseband unavailable (not built, or no cuBLAS)")
    rd_ref = _range_doppler(ref["baseband"])
    rd_test = _range_doppler(test["baseband"])
    err_db = 20 * np.log10(
        np.max(np.abs(rd_test - rd_ref)) / np.max(np.abs(rd_ref))
    )
    assert err_db < -60, f"range-Doppler error {err_db:.1f} dBc"
