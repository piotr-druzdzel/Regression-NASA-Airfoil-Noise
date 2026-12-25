"""The README quotes numbers written by the notebook to results/metrics.json; check each one."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
METRICS: dict[str, Any] = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))

RANDOM, UNSEEN, SIZE = "Random rows", "Unseen configurations", "Unseen airfoil size"
ATTACHED, STALLED = "attached, ≤ 5°", "stalled, > 12.5°"
NASA = "NASA model (1989)"
LINEAR = "Linear regression, physics features"
BOOSTING = "Gradient boosting, + spectral position"


def score(model: str, scheme: str, metric: str = "rmse_mean") -> float:
    value: float = METRICS["scores"][model][scheme][metric]
    return value


def raw(scheme: str, metric: str = "rmse_mean") -> float:
    return score("Gradient boosting, raw columns", scheme, metric)


def chord(model: str, size: str) -> str:
    return f"{METRICS['rmse_by_chord_unseen_configurations'][model][size]:.1f}"


def regime(model: str, name: str) -> str:
    return f"{METRICS['rmse_by_regime_unseen_configurations'][model][name]:.1f}"


DATA = METRICS["data"]
COLLAPSE = METRICS["strouhal_collapse"]
QUOTED = {
    "rows and spectra": f"{DATA['rows']:,} one-third-octave band levels from "
    f"{DATA['configurations']} measured spectra",
    "random rows": f"{raw(RANDOM):.1f} dB (R² {raw(RANDOM, 'r2_mean'):.2f})",
    "unseen spectra": f"{raw(UNSEEN):.1f} dB (R² {raw(UNSEEN, 'r2_mean'):.2f})",
    "unseen size": f"{raw(SIZE):.1f} dB (R² {raw(SIZE, 'r2_mean'):.2f})",
    "collapse in Strouhal number": f"{COLLAPSE['variance_explained_by_position']:.0%} of their",
    "collapse in frequency": f"against {COLLAPSE['variance_explained_by_frequency']:.0%}",
    "physics column, unseen spectra": f"from {raw(UNSEEN):.1f} to {score(BOOSTING, UNSEEN):.1f} dB",
    "physics column, unseen size": f"from {raw(SIZE):.1f} to {score(BOOSTING, SIZE):.1f} dB",
    "linear model": f"from {score('Linear regression, raw columns', UNSEEN):.1f} "
    f"to {score(LINEAR, UNSEEN):.1f} dB",
    "linear model, unseen size": f"({score(LINEAR, SIZE):.1f} dB)",
    "spread, unseen size": f"±{score(BOOSTING, SIZE, 'rmse_std'):.1f} dB",
    "best model R²": f"{score(BOOSTING, RANDOM, 'r2_mean'):.2f}, "
    f"{score(BOOSTING, UNSEEN, 'r2_mean'):.2f} and {score(BOOSTING, SIZE, 'r2_mean'):.2f}",
    "NASA, largest chord": f"within {chord(NASA, '30.5 cm')} dB",
    "NASA, smallest chord": f"{chord(NASA, '2.5 cm')} dB on the 2.5 cm",
    "boosting, both chords": f"{chord(BOOSTING, '30.5 cm')} and {chord(BOOSTING, '2.5 cm')} dB",
    "attached flow": f"attached flow to {regime(BOOSTING, ATTACHED)} dB",
    "stalled flow": f"(beyond 12.5°) to {regime(BOOSTING, STALLED)} dB",
    "linear, by regime": f"({regime(LINEAR, ATTACHED)} to {regime(LINEAR, STALLED)} dB)",
    "NASA, by regime": f"({regime(NASA, ATTACHED)} to {regime(NASA, STALLED)} dB)",
    "stalled spectra": f"{METRICS['spectra_by_regime'][STALLED]} of the "
    f"{DATA['configurations']} spectra",
    "thickness check": f"relative difference {DATA['thickness_max_relative_difference']:.0e}",
}


@pytest.mark.parametrize("name", list(QUOTED))
def test_the_readme_quotes_the_results_file(name: str) -> None:
    assert QUOTED[name] in README, f"{name}: expected {QUOTED[name]!r} in README.md"


def test_the_score_table_matches_the_results_file() -> None:
    for model, schemes in METRICS["scores"].items():
        row = re.search(rf"^\| (?:\*\*)?{re.escape(model)}.*$", README, flags=re.MULTILINE)
        assert row is not None, f"no table row for {model}"
        expected = [f"{scores['rmse_mean']:.1f}" for scores in schemes.values()]
        assert re.findall(r"(\d+\.\d) dB", row.group(0)) == expected


def test_the_hero_chart_numbers_match() -> None:
    errors = [f"{spectrum['rmse']:.1f}" for spectrum in METRICS["hero_spectra"].values()]
    assert f"within {errors[0]} to {errors[2]} dB" in README
