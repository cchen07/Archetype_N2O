from pathlib import Path

from archetypes import AA
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PLANTS = ("Werdhoelzli", "Uster")
PLANT_LABELS = {"Werdhoelzli": "Werdhölzli", "Uster": "Uster"}
N_SAMPLES = {"Werdhoelzli": 37, "Uster": 46}
N_GENERA = {"Werdhoelzli": 2035, "Uster": 556}

# Fit settings used for every archetypal analysis in the manuscript.
AA_SETTINGS = dict(tol=1e-4, max_iter=1000, n_init=5, init="furthest_sum")
# Archetype count, random state and label prefix of the two descriptive fits, and the colors of
# their archetypes in the time-series figures. Orange marks the archetype associated with the
# highest N2O emission factors of each plant (W4 and U3).
BLUE, GREEN, ORANGE, PINK = "#0072B2", "#009E73", "#D55E00", "#CC79A7"
DESCRIPTIVE = {"Werdhoelzli": dict(count=4, seed=0, prefix="W", colors=(BLUE, GREEN, PINK, ORANGE)),
               "Uster": dict(count=3, seed=42, prefix="U", colors=(BLUE, GREEN, ORANGE))}
# Archetype counts and random states of the weight sets used as predictors.
WEIGHT_COUNTS = tuple(range(2, 8))
WEIGHT_SEEDS = tuple(range(5))

# N2O emission factor: N2O-N load as a percentage of the influent total nitrogen load, which is the
# influent NH4-N load times the mean TN/NH4-N ratio of the plant's primary effluent.
EMISSION_FACTOR = "Emission Factor (%)"
SOURCE_EMISSION_FACTOR = "N2O_EF (%)"
N2O_LOAD = "N2O_load (gN/h)"
INFLUENT_NH4_LOAD = "influent_NH4_load (gN/h)"
TN_PER_NH4 = {"Werdhoelzli": 1.402, "Uster": 1.554}


def read_plant(plant, data_dir=DATA):
    """Return genus relative abundances and the paired reactor data of one plant.

    Rows follow the genus table. Werdhölzli rows are indexed by sampling date
    and Uster rows by ``<reactor>_<date>``. The reactor table gains the
    N2O emission factor in percent under ``EMISSION_FACTOR``.
    """
    folder = Path(data_dir) / plant
    genus = pd.read_csv(folder / "genus_relative_abundance.csv", index_col=0, float_precision="round_trip")
    reactor = pd.read_csv(folder / "reactor_data.csv", index_col=0, float_precision="round_trip")
    if set(genus.index) != set(reactor.index) or not genus.index.is_unique:
        raise ValueError(f"Sample identifiers differ between the {plant} tables.")
    if genus.shape != (N_SAMPLES[plant], N_GENERA[plant]):
        raise ValueError(f"Unexpected genus table shape for {plant}: {genus.shape}")
    if not np.allclose(genus.sum(axis=1), 1, atol=1e-9) or (genus.to_numpy() < 0).any():
        raise ValueError(f"The {plant} genus profiles are not relative abundances.")
    reactor = reactor.loc[genus.index].copy()
    factor = 100 * reactor[N2O_LOAD].clip(lower=0) / (reactor[INFLUENT_NH4_LOAD] * TN_PER_NH4[plant])
    if not np.allclose(reactor[SOURCE_EMISSION_FACTOR], factor, rtol=1e-3, atol=1e-9):
        raise ValueError(f"The {plant} emission factors do not follow from the loads in the reactor table.")
    reactor[EMISSION_FACTOR] = reactor[SOURCE_EMISSION_FACTOR]
    if plant == "Werdhoelzli":
        genus.index = reactor.index = pd.to_datetime(genus.index)
    return genus, reactor


def fit_archetypes(genus, count, seed):
    """Fit one archetypal analysis with the manuscript settings."""
    return AA(n_archetypes=count, random_state=seed, **AA_SETTINGS).fit(genus.to_numpy())


def sample_ids(genus):
    """Sample identifiers as written to the weight files."""
    if isinstance(genus.index, pd.DatetimeIndex):
        return genus.index.strftime("%Y-%m-%d")
    return genus.index


def require_files(*paths):
    """Stop with a clear message if a raw input file is missing."""
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise SystemExit("Raw input not found:\n  " + "\n  ".join(missing)
                         + "\nThe raw files are not part of the repository; see README.md and pass their paths.")
