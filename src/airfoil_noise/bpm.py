"""The NASA semi-empirical model of airfoil self-noise, for tripped boundary layers.

Brooks, Pope and Marcolini (1989), *Airfoil Self-Noise and Prediction*, NASA Reference
Publication 1218, often called the BPM model. Only the parts that apply to the data of this
project are implemented: the turbulent-boundary-layer trailing-edge noise of the pressure
and suction sides and the separation (stall) noise, for a sharp trailing edge, an observer
at 90 degrees, and boundary layers tripped at the leading edge. Equation numbers refer to
the report.

The data give a *scaled* level: the measured 1/3-octave level minus
``10 log10(M^5 delta*_s L / r_e^2)`` (equation 19). :func:`scaled_level` predicts that
quantity, so it can be compared with the data directly.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]

KINEMATIC_VISCOSITY = 1.4529e-5  # m^2/s, the value in the report's prediction code
SPEED_OF_SOUND = 340.46  # m/s, idem


def _array(values: ArrayLike) -> Array:
    return np.asarray(values, dtype=np.float64)


def reynolds_number(chord: ArrayLike, velocity: ArrayLike) -> Array:
    """Chord Reynolds number ``U c / nu``."""
    return _array(velocity) * _array(chord) / KINEMATIC_VISCOSITY


def mach_number(velocity: ArrayLike) -> Array:
    """Free-stream Mach number ``U / c0``."""
    return _array(velocity) / SPEED_OF_SOUND


def zero_angle_thickness(chord: ArrayLike, velocity: ArrayLike) -> Array:
    """Trailing-edge displacement thickness at zero angle, tripped boundary layer (eq. 3), in m."""
    chord_ = _array(chord)
    reynolds = reynolds_number(chord_, velocity)
    log_re = np.log10(reynolds)
    ratio = np.where(
        reynolds <= 0.3e6,
        0.0601 * reynolds**-0.114,
        10 ** (3.411 - 1.5397 * log_re + 0.1059 * log_re**2),
    )
    return chord_ * ratio


def suction_side_thickness(chord: ArrayLike, velocity: ArrayLike, angle: ArrayLike) -> Array:
    """Suction-side displacement thickness, tripped boundary layer (eqs. 3 and 12), in m.

    ``angle`` is the effective angle of attack in degrees. Above 12.5 degrees the boundary
    layer is taken as separated far upstream, and the thickness grows slowly again.
    """
    angle_ = _array(angle)
    factor = np.where(
        angle_ <= 5,
        10 ** (0.0679 * angle_),
        np.where(angle_ <= 12.5, 0.381 * 10 ** (0.1516 * angle_), 14.296 * 10 ** (0.0258 * angle_)),
    )
    return zero_angle_thickness(chord, velocity) * factor


def pressure_side_thickness(chord: ArrayLike, velocity: ArrayLike, angle: ArrayLike) -> Array:
    """Pressure-side displacement thickness (eqs. 3 and 9), in m."""
    angle_ = _array(angle)
    return zero_angle_thickness(chord, velocity) * 10 ** (-0.0432 * angle_ + 0.00113 * angle_**2)


def peak_strouhal_number(velocity: ArrayLike) -> Array:
    """Peak Strouhal number of trailing-edge noise at zero angle, ``0.02 M^-0.6`` (eq. 32)."""
    return 0.02 * mach_number(velocity) ** -0.6


# Spectral shapes. Each is an interpolation between a curve for low and one for high
# Reynolds number, as a function of the distance from the peak in decades of Strouhal number.


def _a_min(a: Array) -> Array:  # eq. 35
    return np.where(
        a < 0.204,
        np.sqrt(np.clip(67.552 - 886.788 * a**2, 0, None)) - 8.219,
        np.where(
            a <= 0.244, -32.665 * a + 3.981, -142.795 * a**3 + 103.656 * a**2 - 57.757 * a + 6.006
        ),
    )


def _a_max(a: Array) -> Array:  # eq. 36
    return np.where(
        a < 0.13,
        np.sqrt(np.clip(67.552 - 886.788 * a**2, 0, None)) - 8.219,
        np.where(
            a <= 0.321, -15.901 * a + 1.098, -4.669 * a**3 + 3.491 * a**2 - 16.699 * a + 1.149
        ),
    )


def _b_min(b: Array) -> Array:  # eq. 41
    return np.where(
        b < 0.13,
        np.sqrt(np.clip(16.888 - 886.788 * b**2, 0, None)) - 4.109,
        np.where(
            b <= 0.145, -83.607 * b + 8.138, -817.810 * b**3 + 355.210 * b**2 - 135.024 * b + 10.619
        ),
    )


def _b_max(b: Array) -> Array:  # eq. 42
    return np.where(
        b < 0.10,
        np.sqrt(np.clip(16.888 - 886.788 * b**2, 0, None)) - 4.109,
        np.where(
            b <= 0.187, -31.330 * b + 1.854, -80.541 * b**3 + 44.174 * b**2 - 39.381 * b + 2.344
        ),
    )


def _shape_a(strouhal: Array, peak: Array, reynolds: Array) -> Array:  # eqs. 37-40
    a = np.abs(np.log10(strouhal / peak))
    a0 = np.where(
        reynolds < 9.52e4,
        0.57,
        np.where(reynolds <= 8.57e5, -9.57e-13 * (reynolds - 8.57e5) ** 2 + 1.13, 1.13),
    )
    weight = (-20 - _a_min(a0)) / (_a_max(a0) - _a_min(a0))
    return _a_min(a) + weight * (_a_max(a) - _a_min(a))


def _shape_b(strouhal: Array, peak: Array, reynolds: Array) -> Array:  # eqs. 43-46
    b = np.abs(np.log10(strouhal / peak))
    b0 = np.where(
        reynolds < 9.52e4,
        0.30,
        np.where(reynolds <= 8.57e5, -4.48e-13 * (reynolds - 8.57e5) ** 2 + 0.56, 0.56),
    )
    weight = (-20 - _b_min(b0)) / (_b_max(b0) - _b_min(b0))
    return _b_min(b) + weight * (_b_max(b) - _b_min(b))


def _k1(reynolds: Array) -> Array:  # eq. 47
    log_re = np.log10(reynolds)
    return np.where(
        reynolds < 2.47e5,
        -4.31 * log_re + 156.3,
        np.where(reynolds <= 8.0e5, -9.0 * log_re + 181.6, 128.5),
    )


def components(
    frequency: ArrayLike,
    angle: ArrayLike,
    chord: ArrayLike,
    velocity: ArrayLike,
    suction_thickness: ArrayLike,
    pressure_thickness: ArrayLike,
    span: float = 0.4572,
    distance: float = 1.22,
) -> dict[str, Array]:
    """The three 1/3-octave noise components and their total, in dB (eqs. 24-34, 47-50).

    The thicknesses are inputs, so the same code serves tripped and untripped boundary
    layers. The defaults for the span and the observer distance are those of the experiment.
    Returns the pressure side, the suction side, the separation noise and the total.
    """
    frequency_, angle_, velocity_ = _array(frequency), _array(angle), _array(velocity)
    suction, pressure = _array(suction_thickness), _array(pressure_thickness)
    mach = mach_number(velocity_)
    reynolds = reynolds_number(chord, velocity_)

    st1 = peak_strouhal_number(velocity_)
    st2 = st1 * np.where(
        angle_ < 1.33,
        1.0,
        np.where(angle_ <= 12.5, 10 ** (0.0054 * (angle_ - 1.33) ** 2), 4.72),
    )
    st1_mean = (st1 + st2) / 2
    strouhal_s = frequency_ * suction / velocity_
    strouhal_p = frequency_ * pressure / velocity_

    k1 = _k1(reynolds)
    reynolds_p = velocity_ * pressure / KINEMATIC_VISCOSITY
    with np.errstate(divide="ignore", invalid="ignore"):
        delta_k1 = np.where(reynolds_p <= 5000, angle_ * (1.43 * np.log10(reynolds_p) - 5.29), 0.0)
    gamma, gamma0 = 27.094 * mach + 3.31, 23.43 * mach + 4.651
    beta, beta0 = 72.65 * mach + 10.74, -34.19 * mach - 13.82
    hump = np.sqrt(np.clip(beta**2 - (beta / gamma) ** 2 * (angle_ - gamma0) ** 2, 0, None)) + beta0
    k2 = k1 + np.where(
        angle_ < gamma0 - gamma, -1000.0, np.where(angle_ <= gamma0 + gamma, hump, -12.0)
    )

    def level(thickness: Array) -> Array:
        return 10 * np.log10(thickness * mach**5 * span / distance**2)

    # Above the angle where K2 peaks, or above 12.5 degrees, the flow is taken as stalled:
    # the trailing-edge sources vanish and separation noise takes a broader shape (eqs. 28-30).
    stalled = angle_ > np.minimum(gamma0, 12.5)
    pressure_side = np.where(
        stalled, -np.inf, level(pressure) + _shape_a(strouhal_p, st1, reynolds) + k1 - 3 + delta_k1
    )
    suction_side = np.where(
        stalled, -np.inf, level(suction) + _shape_a(strouhal_s, st1_mean, reynolds) + k1 - 3
    )
    separation = (
        level(suction)
        + k2
        + np.where(
            stalled, _shape_a(strouhal_s, st2, 3 * reynolds), _shape_b(strouhal_s, st2, reynolds)
        )
    )
    with np.errstate(divide="ignore"):
        total = 10 * np.log10(
            10 ** (pressure_side / 10) + 10 ** (suction_side / 10) + 10 ** (separation / 10)
        )
    return {
        "pressure side": pressure_side,
        "suction side": suction_side,
        "separation": separation,
        "total": total,
    }


def scaled_level(
    frequency: ArrayLike, angle: ArrayLike, chord: ArrayLike, velocity: ArrayLike
) -> Array:
    """The model's scaled sound pressure level for a tripped boundary layer, in dB.

    This is the quantity in the data: the total level minus ``10 log10(M^5 delta*_s L / r_e^2)``
    (eq. 19). It needs no fitting: every constant comes from the report.
    """
    suction = suction_side_thickness(chord, velocity, angle)
    pressure = pressure_side_thickness(chord, velocity, angle)
    span, distance = 0.4572, 1.22
    parts = components(frequency, angle, chord, velocity, suction, pressure, span, distance)
    scaling: Array = 10 * np.log10(suction * mach_number(velocity) ** 5 * span / distance**2)
    return parts["total"] - scaling
