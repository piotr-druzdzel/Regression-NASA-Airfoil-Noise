from __future__ import annotations

import numpy as np
import pytest

from airfoil_noise import bpm

# Table D2 of NASA RP-1218: the report's own prediction code for the 30.48 cm airfoil with an
# untripped boundary layer at 71.3 m/s and an effective angle of 1.5 degrees (its figure 45a).
# Columns: frequency (Hz), pressure side, suction side, separation (dB).
TABLE_D2 = np.array(
    [
        [200, 31.437, 37.937, -49.243],
        [315, 37.023, 42.736, -9.030],
        [500, 41.761, 46.859, 17.532],
        [800, 45.839, 50.503, 33.718],
        [1000, 47.581, 52.106, 38.756],
        [1600, 50.987, 55.368, 46.294],
        [2500, 54.074, 57.750, 51.298],
        [3150, 55.570, 57.500, 50.766],
        [4000, 56.044, 56.082, 47.711],
        [6300, 53.840, 52.942, 40.974],
        [10000, 50.638, 49.614, 30.419],
        [16000, 47.202, 45.851, 11.842],
        [25000, 43.549, 41.710, -16.833],
        [40000, 39.065, 36.522, -62.593],
    ]
)


def test_the_model_reproduces_the_reference_output_of_the_report() -> None:
    chord, velocity, angle = 0.3048, 71.3, 1.5
    # Untripped boundary layer: the report's equations 6, 9 and 15.
    log_re = np.log10(bpm.reynolds_number(chord, velocity))
    zero_angle = chord * 10 ** (3.0187 - 1.5397 * log_re + 0.1059 * log_re**2)
    suction = zero_angle * 10 ** (0.0679 * angle)
    pressure = zero_angle * 10 ** (-0.0432 * angle + 0.00113 * angle**2)

    levels = bpm.components(TABLE_D2[:, 0], angle, chord, velocity, suction, pressure)

    np.testing.assert_allclose(levels["pressure side"], TABLE_D2[:, 1], atol=0.06)
    np.testing.assert_allclose(levels["suction side"], TABLE_D2[:, 2], atol=0.06)
    np.testing.assert_allclose(levels["separation"], TABLE_D2[:, 3], atol=0.4)


@pytest.mark.parametrize(
    ("velocity", "ratio"),
    [(71.3, 0.0087), (55.5, 0.0093), (39.6, 0.0102), (31.7, 0.0109)],
)
def test_thickness_matches_table_1_of_the_report(velocity: float, ratio: float) -> None:
    """Calculated delta*_s / c of the 30.48 cm airfoil at zero angle, tripped boundary layer."""
    thickness = bpm.suction_side_thickness(0.3048, velocity, 0.0)

    assert float(thickness) / 0.3048 == pytest.approx(ratio, abs=5e-5)


def test_suction_side_thickens_and_pressure_side_thins_with_angle() -> None:
    angles = np.array([0.0, 4.0, 8.0, 12.0, 16.0, 20.0])

    suction = bpm.suction_side_thickness(0.1016, 39.6, angles)
    pressure = bpm.pressure_side_thickness(0.1016, 39.6, angles)

    assert np.all(np.diff(suction) > 0)
    assert np.all(np.diff(pressure[:4]) < 0)
    assert suction[0] == pytest.approx(pressure[0])


def test_scaled_level_does_not_depend_on_span_or_distance() -> None:
    """The scaling removes the span and the observer distance; only the shape is left."""
    frequency = np.array([500.0, 1000.0, 2000.0, 4000.0])
    suction = bpm.suction_side_thickness(0.2286, 55.5, 4.0)
    pressure = bpm.pressure_side_thickness(0.2286, 55.5, 4.0)

    near = bpm.components(frequency, 4.0, 0.2286, 55.5, suction, pressure, 1.0, 1.0)["total"]
    far = bpm.components(frequency, 4.0, 0.2286, 55.5, suction, pressure, 1.0, 10.0)["total"]

    np.testing.assert_allclose(near - far, 20.0)
    assert np.all(np.isfinite(bpm.scaled_level(frequency, 4.0, 0.2286, 55.5)))


def test_stalled_flow_leaves_only_separation_noise() -> None:
    frequency = np.array([400.0, 800.0, 1600.0])
    suction = bpm.suction_side_thickness(0.0254, 39.6, 22.2)
    pressure = bpm.pressure_side_thickness(0.0254, 39.6, 22.2)

    levels = bpm.components(frequency, 22.2, 0.0254, 39.6, suction, pressure)

    assert np.all(np.isneginf(levels["pressure side"]))
    assert np.all(np.isneginf(levels["suction side"]))
    np.testing.assert_allclose(levels["total"], levels["separation"])


def test_peak_strouhal_number_falls_with_mach_number() -> None:
    slow, fast = bpm.peak_strouhal_number([31.7, 71.3])

    assert slow > fast
    assert fast == pytest.approx(0.02 * (71.3 / 340.46) ** -0.6)
