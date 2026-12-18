"""
The GEMM mesh baseband's model-error warning

The matrix-multiply baseband (``sim_radar(..., gemm_baseband=True)``) takes the
delay within a pulse with the range rate of a reference pulse. A target that
passes close to the radar fast changes its range rate over the frame, which
the method does not correct: ``sim_radar`` reports a bound on that error in
``gemm_baseband_model_error`` and warns when it may reach -60 dBc.

Skipped unless the GEMM baseband actually runs (GPU build, CUDA device,
cuBLAS).

---

- Copyright (C) 2018 - PRESENT  radarsimx.com
- E-mail: info@radarsimx.com
- Website: https://radarsimx.com

"""

import warnings

import numpy as np
import pytest

from radarsimpy import Radar, Receiver, Transmitter
from radarsimpy.simulator import (  # pylint: disable=no-name-in-module
    gpu_available,
    sim_radar,
)


def _run(speed):
    """A 24 GHz FMCW radar and a plate 10 m away moving at ``speed``"""
    tx = Transmitter(
        f=[24.075e9, 24.175e9],
        t=80e-6,
        tx_power=10,
        prp=100e-6,
        pulses=64,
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
            "location": np.array([10, 0, 0]),
            "speed": np.array(speed),
        }
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = sim_radar(
            radar, targets, density=0.4, device="gpu", gemm_baseband=True
        )
    gemm_warnings = [
        w
        for w in caught
        if issubclass(w.category, RuntimeWarning)
        and "gemm_baseband" in str(w.message)
    ]
    return result, gemm_warnings


@pytest.mark.skipif(not gpu_available(), reason="needs a CUDA device")
def test_gemm_model_error_warning():
    """No warning for a slow target, a warning for a fast one passing close"""
    result, caught = _run([-10, 0, 0])
    if not result["gemm_baseband_used"]:
        pytest.skip("GEMM baseband unavailable (not built, or no cuBLAS)")
    assert 0.0 <= result["gemm_baseband_model_error"] < 5e-3
    assert not caught

    # 3 km/s across the line of sight at 10 m: the range rate changes by
    # v^2 / R = 9e5 m/s^2.
    result, caught = _run([0, 3000, 0])
    assert result["gemm_baseband_used"]
    assert result["gemm_baseband_model_error"] > 5e-3
    assert len(caught) == 1
    assert "gemm_baseband=False" in str(caught[0].message)
