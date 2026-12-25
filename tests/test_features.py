from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from airfoil_noise import (
    boosting_features,
    bpm,
    linear_features,
    raw_features,
    spectral_position,
    strouhal_number,
)


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "frequency": [1000.0, 2000.0, 4000.0],
            "angle": [0.0, 4.0, 15.0],
            "chord": [0.3048, 0.1016, 0.0254],
            "velocity": [71.3, 39.6, 31.7],
            "thickness": [0.002663, 0.002451, 0.017663],
            "spl": [125.2, 130.0, 120.0],
        },
        index=[10, 11, 12],
    )


def test_strouhal_number_is_frequency_times_thickness_over_velocity(frame: pd.DataFrame) -> None:
    expected = [1000 * 0.002663 / 71.3, 2000 * 0.002451 / 39.6, 4000 * 0.017663 / 31.7]

    assert strouhal_number(frame).tolist() == pytest.approx(expected)


def test_spectral_position_is_zero_at_the_expected_peak(frame: pd.DataFrame) -> None:
    peak = float(bpm.peak_strouhal_number(71.3))
    at_peak = frame.iloc[[0]].assign(frequency=peak * 71.3 / 0.002663)

    assert spectral_position(at_peak).iloc[0] == pytest.approx(0.0, abs=1e-12)
    a_decade_up = at_peak.assign(frequency=at_peak["frequency"] * 10)
    assert spectral_position(a_decade_up).iloc[0] == pytest.approx(1.0)


def test_feature_sets_keep_the_index_and_leave_out_the_target(frame: pd.DataFrame) -> None:
    for features in (raw_features(frame), boosting_features(frame), linear_features(frame)):
        assert list(features.index) == [10, 11, 12]
        assert "spl" not in features.columns
        assert np.isfinite(features.to_numpy()).all()

    assert list(boosting_features(frame).columns) == [
        *raw_features(frame).columns,
        "spectral_position",
    ]
    assert linear_features(frame).shape == (3, 9)


def test_linear_features_are_powers_and_products_of_position_and_angle(frame: pd.DataFrame) -> None:
    features = linear_features(frame)
    position, angle = features["position"], features["angle"]

    assert features["position^3"].tolist() == pytest.approx((position**3).tolist())
    assert features["angle x position^2"].tolist() == pytest.approx((angle * position**2).tolist())
