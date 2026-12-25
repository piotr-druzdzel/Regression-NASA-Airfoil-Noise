"""Model inputs: the raw columns, and features built from the physics of trailing-edge noise.

Trailing-edge noise is broadband, and its spectrum has one shape that moves with the flow:
plotted against the Strouhal number ``St = f delta* / U`` instead of the frequency, spectra
of very different airfoils and speeds line up. The features below express each frequency
band by its distance from the expected spectral peak, in decades of Strouhal number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from airfoil_noise.bpm import mach_number, peak_strouhal_number, reynolds_number

RAW = ["frequency", "angle", "chord", "velocity", "thickness"]


def strouhal_number(frame: pd.DataFrame) -> pd.Series:
    """``f delta* / U``: frequency made dimensionless with the boundary-layer thickness."""
    strouhal: pd.Series = frame["frequency"] * frame["thickness"] / frame["velocity"]
    return strouhal.rename("strouhal")


def spectral_position(frame: pd.DataFrame) -> pd.Series:
    """``log10(St / St_peak)``: how many decades a band lies above (+) or below (-) the peak.

    ``St_peak = 0.02 M^-0.6`` is the peak Strouhal number of the NASA model at zero angle.
    """
    peak = peak_strouhal_number(frame["velocity"].to_numpy())
    position = np.log10(strouhal_number(frame).to_numpy() / peak)
    return pd.Series(position, index=frame.index, name="spectral_position")


def raw_features(frame: pd.DataFrame) -> pd.DataFrame:
    """The five measured columns, as they come."""
    return frame[RAW].copy()


def boosting_features(frame: pd.DataFrame) -> pd.DataFrame:
    """The raw columns plus the spectral position.

    A tree splits one column at a time, so it cannot form a ratio such as ``f delta* / U``
    by itself. Given the ratio, it no longer has to approximate it with many small splits.
    """
    return raw_features(frame).assign(spectral_position=spectral_position(frame))


def linear_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Inputs for a linear model of the scaled level.

    A cubic in the spectral position draws the rise, peak and fall of the spectrum. The
    angle terms let the level and the width of the spectrum change as the flow begins to
    separate. The Reynolds and Mach numbers carry what is left of the level's dependence on
    size and speed once the data are scaled.
    """
    x = spectral_position(frame)
    angle = frame["angle"]
    return pd.DataFrame(
        {
            "position": x,
            "position^2": x**2,
            "position^3": x**3,
            "angle": angle,
            "angle^2": angle**2,
            "angle x position": angle * x,
            "angle x position^2": angle * x**2,
            "log10 Reynolds": np.log10(reynolds_number(frame["chord"], frame["velocity"])),
            "log10 Mach": np.log10(mach_number(frame["velocity"])),
        },
        index=frame.index,
    )
