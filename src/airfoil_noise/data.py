"""Download, verify and load the NASA airfoil self-noise data.

The data are not part of the repository. They are downloaded once from the UCI Machine
Learning Repository, checked against a SHA-256 checksum, and cached under ``data/``.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip"
MEMBER = "airfoil_self_noise.dat"
SHA256 = "74c75fd71783f1e6b71f8a622b993dc592897a97cd689c5090a07147a1b097b3"

# Frequency in Hz, effective angle of attack in degrees, chord in m, free-stream velocity in
# m/s, suction-side displacement thickness in m, scaled sound pressure level in dB.
COLUMNS = ["frequency", "angle", "chord", "velocity", "thickness", "spl"]
CONFIGURATION = ["chord", "velocity", "angle"]


def sha256(data: bytes) -> str:
    """Hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def fetch(directory: Path = Path("data"), url: str = URL, checksum: str = SHA256) -> Path:
    """Return the path of the verified data file, downloading it on the first call.

    Raises ``ValueError`` if the cached or the downloaded file does not match ``checksum``:
    the analysis never runs on data other than the published file.
    """
    path = directory / MEMBER
    if path.exists():
        if sha256(path.read_bytes()) != checksum:
            raise ValueError(f"{path} does not match the expected checksum; delete it")
        return path
    with urllib.request.urlopen(url, timeout=60) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        content = zipped.read(MEMBER)
    if sha256(content) != checksum:
        raise ValueError(f"the file downloaded from {url} does not match the expected checksum")
    directory.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def load(path: Path) -> pd.DataFrame:
    """Read the tab-separated data file into a frame with the columns of :data:`COLUMNS`."""
    frame = pd.read_csv(path, sep="\t", header=None, names=COLUMNS)
    if frame.shape[1] != len(COLUMNS) or frame.isna().any().any():
        raise ValueError(f"{path} is not the airfoil self-noise table")
    return frame


def configurations(frame: pd.DataFrame) -> pd.Series:
    """A number for each wind-tunnel configuration: one chord, velocity and angle.

    Every configuration is one measured spectrum, i.e. a set of rows that differ only in
    frequency. The displacement thickness follows from the three, so it adds no new split.
    """
    ids: pd.Series = frame.groupby(CONFIGURATION, sort=True).ngroup().rename("configuration")
    return ids
