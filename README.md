# Airfoil self-noise: physics meets gradient boosting

[![CI](https://github.com/piotr-druzdzel/Regression-NASA-Airfoil-Noise/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Regression-NASA-Airfoil-Noise/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

**Predicting the noise spectrum of an airfoil from NASA wind-tunnel data, and checking the prediction on spectra and airfoil sizes the model has never seen.**

![Four measured noise spectra with the predictions of gradient boosting, trained without that spectrum, and of the 1989 NASA semi-empirical model. Gradient boosting follows the typical spectra within 1.2 to 2.4 dB; the worst case is a stalled 2.5 cm airfoil at 22.2 degrees.](images/spectra.png)

An airfoil in a smooth flow still makes noise: turbulence in its boundary layer is scattered at the trailing edge, and at high angles of attack the separated flow adds more. The [notebook](airfoil_noise.ipynb) predicts that noise for NACA 0012 sections from the classic NASA tests of Brooks, Pope and Marcolini (1989): 1,503 one-third-octave band levels from 106 measured spectra, six chord lengths from 2.5 to 30.5 cm, four flow speeds and effective angles of attack up to 22°.

## In short

1. **A random split flatters the model.** Each spectrum is 8 to 19 neighbouring bands, so a random split puts the neighbours of every test band in the training data. Gradient boosting on the raw columns scores 1.9 dB (R² 0.93) that way, 2.5 dB (R² 0.86) on spectra it has never seen, and 3.9 dB (R² 0.62) on an airfoil size it has never seen.
2. **The Strouhal number does the heavy lifting.** Plotted against $`f\,\delta^*/U`$ instead of frequency, the zero-angle spectra share one shape: a single cubic explains 73% of their variance, against 25% in frequency. As one extra column it cuts the error of gradient boosting on unseen spectra from 2.5 to 2.1 dB, and with a few other physics terms it takes a linear model from 4.9 to 3.3 dB.
3. **The 1989 NASA model holds for large airfoils only.** Reimplemented from the report, with no fitting, it is within 1.6 dB on the 30.5 cm airfoil and off by 9.0 dB on the 2.5 cm one. Gradient boosting on unseen spectra: 1.2 and 2.9 dB.
4. **Separated flow is the hard part.** Gradient boosting predicts unseen spectra in attached flow to 1.5 dB and in deep stall (beyond 12.5°) to 3.2 dB.

## 1. How you split decides what the score means

![Dot plot of RMSE for six models under three validation schemes. Gradient boosting on raw columns: 1.9 dB on random rows, 2.5 dB on unseen configurations, 3.9 dB on unseen airfoil sizes. The linear models barely change between schemes.](images/validation.png)

Every model is scored three ways: on random rows (25 folds), on whole spectra held out (25 folds), and on a whole airfoil size held out (6 folds, one per chord). With random rows, 100% of the test rows have other bands of their own spectrum in the training data, and gradient boosting interpolates along a curve it has already seen. On spectra it has never seen, its error grows by about a third; on an airfoil size it has never seen, it doubles. The linear models have too few parameters to memorise a spectrum, so their scores barely move.

The bars are the spread across folds. For the unseen airfoil size it is large (±1.0 dB for the best model), because each fold is a different chord, and the smallest and largest chords are extrapolation. Differences smaller than that spread are noise.

## 2. One dimensionless number lines the spectra up

![Two panels with the 24 zero-angle spectra. Against frequency they peak anywhere between 800 Hz and 8 kHz; against the Strouhal number relative to the expected peak they fall on one curve, and a single cubic explains 73% of their variance instead of 25%.](images/strouhal.png)

At zero angle the spectra peak anywhere between 800 Hz and 8 kHz: broadly, the smaller and the faster the airfoil, the higher. The Strouhal number $`St = f\,\delta^*/U`$ measures frequency in units of the time an eddy the size of the boundary layer takes to pass the trailing edge, and divided by the NASA model's peak Strouhal number, $`St_{peak} = 0.02\,M^{-0.6}`$, it says how far a band is from the expected peak. In that coordinate the spectra share one shape.

A tree splits one column at a time and cannot form the ratio $`f\,\delta^*/U`$ by itself. Given it as one extra column, gradient boosting improves on every split: from 2.5 to 2.1 dB on unseen spectra and from 3.9 to 3.2 dB on unseen airfoil sizes. A linear model with a cubic in the same coordinate, a few angle terms and the Reynolds and Mach numbers (ten fitted numbers in all) goes from 4.9 to 3.3 dB, and on an unseen airfoil size (3.4 dB) it beats gradient boosting on the raw columns.

| Model | Random rows | Unseen spectra | Unseen airfoil size |
|:--|--:|--:|--:|
| Mean of the training data | 6.9 dB | 6.9 dB | 7.0 dB |
| Linear regression, raw columns | 4.8 dB | 4.9 dB | 4.9 dB |
| Linear regression, physics features | 3.2 dB | 3.3 dB | 3.4 dB |
| Gradient boosting, raw columns | 1.9 dB | 2.5 dB | 3.9 dB |
| **Gradient boosting, + spectral position** | **1.6 dB** | **2.1 dB** | **3.2 dB** |
| NASA model (1989), no fitting | 5.1 dB | 5.1 dB | 4.3 dB |

*RMSE, mean over the folds. R² for the best model: 0.94, 0.90 and 0.74.*

## 3. The NASA model: excellent on large airfoils, far off on small ones

![Bar chart of RMSE by chord for the NASA model, the linear model with physics features and gradient boosting. The NASA model goes from 9.0 dB on the 2.5 cm airfoil to 1.6 dB on the 30.5 cm airfoil; gradient boosting from 2.9 to 1.2 dB.](images/nasa-model.png)

Brooks, Pope and Marcolini built a semi-empirical model from these very tests (the BPM model): the trailing-edge noise of each side of the airfoil plus the noise of separated flow, each a spectral shape in the Strouhal number with a level that depends on the Reynolds number and the angle. [`bpm.py`](src/airfoil_noise/bpm.py) implements it from the report's equations, and a test checks it against the report's own reference output: within 0.06 dB for the trailing-edge noise and 0.4 dB for the separation noise.

With no fitting at all it is within 1.6 dB on the 30.5 cm airfoil, better than the linear model there. As the chord shrinks it drifts away, mostly by predicting too little noise, up to 9.0 dB on the 2.5 cm airfoil. The report itself says its predictions follow the data "especially for the larger airfoils and the lower angles of attack where the scaling accuracy was most emphasized". It is not an out-of-sample competitor: its constants were fitted by hand to these same spectra. It is a physics reference with a few dozen constants for the whole problem.

## 4. Where every model struggles: separated flow

![Scatter of the error of gradient boosting per unseen spectrum against the angle of attack: 1.5 dB overall in attached flow, 2.2 dB between 5 and 12.5 degrees, 3.2 dB beyond 12.5 degrees.](images/angle.png)

The report's boundary-layer fits change regime at 5° and 12.5°. In attached flow, gradient boosting predicts a spectrum it has never seen to 1.5 dB; beyond 12.5° the error is 3.2 dB. There the noise comes from flow separating from the suction side, the spectrum moves to lower frequencies, and the data are thin: 18 of the 106 spectra, all on the four smallest airfoils. The linear model (2.5 to 4.6 dB) and the NASA model (3.9 to 8.7 dB) are at their worst there too.

## Method

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "minNodeWidth": 50, "rankSpacing": 30, "nodeSpacing": 30, "diagramPadding": 10}}}%%
flowchart LR
    A["UCI download<br/>SHA-256 check"] --> B["1,503 bands<br/>106 spectra"]
    B --> C["Features<br/>raw columns,<br/>St / St_peak, Re, M"]
    C --> D["Models<br/>mean, linear,<br/>gradient boosting"]
    B --> E["NASA model<br/>no fitting"]
    D --> F{{"Validation"}}
    E --> F
    F --> G["random rows"]
    F --> H["unseen spectra"]
    F --> I["unseen airfoil<br/>size"]
    G & H & I ~~~ pad["...................."]:::pad
    classDef pad fill:none,stroke:none,color:transparent
```

| | |
|:---|:---|
| Data | 1,503 one-third-octave bands of 106 spectra: 6 chords, 4 speeds (31.7 to 71.3 m/s), effective angles from 0° to 22.2°, frequencies from 200 Hz to 20 kHz |
| Target | Scaled sound pressure level (dB): the measured level minus $`10\log_{10}(M^5\,\delta^*\,L/r_e^2)`$, the trailing-edge noise law, as defined in the report |
| Models | Mean of the training data; linear regression on the raw columns and on physics features; XGBoost (500 trees of depth 4, learning rate 0.05, fixed in advance, not tuned on the folds) on the raw columns and with the spectral position added; the NASA model |
| Validation | 5-fold cross-validation over rows and over whole spectra, each repeated with 5 shuffles, and leave-one-chord-out; every model sees the same folds |
| Checks | The thickness column equals the report's curve fit for a tripped boundary layer (largest relative difference 4e-06); the NASA model matches the report's reference output |
| Reproducibility | One seed for every split and model, a lockfile for every dependency; the notebook writes every chart and [`results/metrics.json`](results/metrics.json), and a test checks that this README quotes it correctly |

## Limits

- **One airfoil shape, one wind tunnel.** NACA 0012 sections with tripped boundary layers at Mach 0.09 to 0.21. Nothing here says how the models do on another profile, a blunt trailing edge or a rotating blade.
- **106 spectra are few.** The spread across folds is a large part of every difference above, and only 18 spectra are in stalled flow.
- **The features and settings were chosen with the whole data set in view,** guided by the NASA report rather than by the folds, but no data were held back for a final check.
- **The NASA model was fitted to these spectra,** so its error is not an out-of-sample score.

## Data

The **Airfoil Self-Noise** dataset of the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode). It is not part of this repository: the notebook downloads it on the first run, checks its SHA-256 checksum and keeps it in `data/` (ignored by git).

> Brooks, T., Pope, D., & Marcolini, M. (1989). Airfoil Self-Noise [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VW2C

The measurements and the NASA model come from T. F. Brooks, D. S. Pope and M. A. Marcolini, [*Airfoil Self-Noise and Prediction*](https://ntrs.nasa.gov/citations/19890016302), NASA Reference Publication 1218, 1989. The data are the tripped-boundary-layer cases of its figures 11 to 43.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
make setup        # install the locked dependencies
make notebook     # run the analysis (under a minute) and rewrite the charts and results
make ci           # lint (the notebook included), types and tests
```

## Project structure

```
airfoil_noise.ipynb             the analysis
src/airfoil_noise/data.py       download with checksum, loading, configuration ids
src/airfoil_noise/features.py   Strouhal number, spectral position, feature sets
src/airfoil_noise/bpm.py        the NASA (BPM) model for tripped boundary layers
src/airfoil_noise/validation.py random, grouped and leave-one-group-out folds, scoring
tests/                          tests of the helpers, the NASA model against the report, the README's numbers
results/metrics.json            every number quoted above, written by the notebook
images/                         the charts above, written by the notebook
```

## License

The code is available under the MIT licence, see [`LICENSE`](LICENSE). The licence does not cover the data: they are downloaded from the UCI repository and keep their own licence (CC BY 4.0, see [Data](#data)).
