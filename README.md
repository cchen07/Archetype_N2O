# Archetypal microbiome profiles and N₂O emissions

Code and data for the manuscript "Archetypal Microbiome Profiles of Activated Sludge Aligned with 
Nitrous Oxide Emission States". The repository reproduces all figures of the manuscript and its 
supplement as PDF files from the paired genus-level microbiome profiles and reactor data of two 
water resource recovery facilities.

## Reproduce the figures

Use Python 3.11.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/make_figures.py
```

`make_figures.py` runs the three analysis scripts below, writes ten PDF files to `figures/`.

| Manuscript item | File in `figures/` | Script |
| --- | --- | --- |
| Fig. 1 (reconstruction error) | `rescaled_RSS.pdf` | `archetypal_analysis.py` |
| Fig. 2a (simplex) | `simplex_W_continuous_log_4A.pdf` | `archetypal_analysis.py` |
| Fig. 2b (simplex) | `simplex_U_continuous_log_3A.pdf` | `archetypal_analysis.py` |
| Fig. 3a (time series) | `ts_W_4A.pdf` | `archetypal_analysis.py` |
| Fig. 3b (time series) | `ts_U_3A.pdf` | `archetypal_analysis.py` |
| Fig. 4a (archetype compositions) | `heatmap_W_4A.pdf` | `archetypal_analysis.py` |
| Fig. 4b (archetype compositions) | `heatmap_U_3A.pdf` | `archetypal_analysis.py` |
| Fig. 5 (quantile regression) | `quantile_regression.pdf` | `quantile_regression.py` |
| Supplementary Fig. 1 (genera) | `Bar_raw_W.pdf` | `genus_composition.py` |
| Supplementary Fig. 2 (genera) | `Bar_raw_U2.pdf` | `genus_composition.py` |

Fig. 5 is drawn from the saved held-out predictions of the regression models
(`data/quantile_regression/loo_predictions.csv`). Refitting the models needs a second environment
and the TabPFN checkpoint (see [Quantile regression](#quantile-regression)).

## Contents

| Path | Content |
| --- | --- |
| `data/<plant>/genus_relative_abundance.csv` | Genus-level relative abundances, one row per sample |
| `data/<plant>/reactor_data.csv` | N₂O emission factor, the two loads behind it and seven operational variables paired with each sample |
| `data/archetype_weights/<plant>/` | Archetype weights for two to seven archetypes and five random states, the predictors of the quantile regression |
| `data/quantile_regression/loo_predictions.csv` | Held-out predictions of all regression models of the reported analysis |
| `scripts/` | Analysis scripts (below) |
| `figures/` | The ten PDF figures |
| `requirements.txt` | Packages for the archetypal analysis and all figures |
| `requirements-quantile-regression.txt` | Packages for refitting the quantile regression models |

| Script | Purpose |
| --- | --- |
| `make_figures.py` | Runs the next three scripts and lists the ten figure files |
| `archetypal_analysis.py` | Archetypal analysis of both plants: Figs. 1 to 4 |
| `genus_composition.py` | Supplementary Figs. 1 and 2 |
| `quantile_regression.py` | Leave-one-out quantile regression: Fig. 5 |
| `archetype_weights.py` | Refits the 60 archetype weight sets in `data/archetype_weights` |
| `prepare_werdhoelzli.py`, `prepare_uster.py` | Preparation of the tables in `data/` from the raw files |
| `common.py`, `plot_helpers.py`, `figure_output.py` | Shared settings, plotting functions and PDF output |

## Emission factor

The N₂O emission factor (EF) of a sample is its N₂O–N load as a percentage of the influent total
nitrogen load:

```
N2O_EF (%) = 100 × N2O_load (gN/h) / (influent_NH4_load (gN/h) × r)
```

The three columns are in `data/<plant>/reactor_data.csv`. Both loads are centered seven-day means
around the sampling date. At Werdhölzli, the influent NH₄–N load is the load signal of the process
control system of the plant (the same values as `NH4_load (kg/min)`); at Uster, it is the inflow to
the reactor times the NH₄–N concentration of the primary effluent measured by the online sensor.
`r` is the mean TN/NH₄–N ratio of the laboratory samples of the primary effluent taken during the
sampling period of the plant: 1.402 at Werdhölzli (98 samples) and 1.554 at Uster (36 samples). One
negative N₂O–N load at Werdhölzli gives an EF of zero.

## Archetypal analysis

```sh
python scripts/archetypal_analysis.py
python scripts/genus_composition.py
python scripts/archetype_weights.py
```

`archetypal_analysis.py` fits archetypal analysis to the genus profiles of each plant without any
emission or operational data. Every fit uses five furthest-sum initializations, with a tolerance of
`1e-4` on the change in the residual sum of squares and at most 1,000 iterations.
`archetype_weights.py` refits the 60 weight sets in `data/archetype_weights` and reports their
largest difference from the stored sets; with `--output` it writes them.

| Manuscript item | File |
| --- | --- |
| Archetype-weighted mean emission factors | `weighted_mean_emission_factors.csv` |
| Supplementary Tables 2 and 3 (sample weights) | `Werdhoelzli_sample_weights.csv`, `Uster_sample_weights.csv` |
| Supplementary Tables 4 and 5 (archetype compositions) | `Werdhoelzli_archetype_profiles.csv`, `Uster_archetype_profiles.csv` |

## Quantile regression

The analysis compares three predictor sets in leave-one-out validation within each plant: the seven
operational variables, the operational variables with all genus relative abundances, and the
operational variables with the archetype weights. It uses TabPFN-3.5 and a quantile regression
forest, both with random state 42, and averages the pinball loss over the 0.1, 0.5 and 0.9 quantiles
and the held-out samples; the loss is in percentage points of the EF. Values for the archetype
models are the mean and standard deviation over the five weight sets of each archetype count. The
archetype weights are fitted on all samples of a plant before the splits; they do not use the
emission factors.

```sh
python scripts/quantile_regression.py
```

Without options, the script recalculates the pinball losses from the saved held-out predictions,
prints the mean losses and their reductions and writes Fig. 5. With `--output <folder>` it also 
writes the loss tables as CSV files and two additional figures (absolute losses and loss reductions 
on their own).

To refit all models, use a separate Python 3.11 environment with the packages in
`requirements-quantile-regression.txt`, obtain the TabPFN-3.5 checkpoint
`tabpfn-v3.5-20260909.safetensors` from Prior Labs and run:

```sh
python -m pip install -r requirements-quantile-regression.txt
python scripts/quantile_regression.py --refit --checkpoint /path/to/tabpfn-v3.5-20260909.safetensors
```