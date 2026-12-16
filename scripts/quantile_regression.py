#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from importlib.metadata import PackageNotFoundError, version
from itertools import product
import json
import multiprocessing
import os
from pathlib import Path
from shlex import join as shell_join
import sys
from tempfile import gettempdir

RUNTIME = Path(gettempdir()) / "archetype_quantile_regression"
os.environ.setdefault("MPLCONFIGDIR", str(RUNTIME / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd
import scienceplots

from figure_output import save_pdf


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "scripts" else SCRIPT_DIR
SAVED_PREDICTIONS = ROOT / "data" / "quantile_regression" / "loo_predictions.csv"
REFIT_OUTPUT = ROOT / "results" / "quantile_regression"
PLANTS = {"Werdhoelzli": 37, "Uster": 46}
GENUS_FEATURES = {"Werdhoelzli": 2035, "Uster": 556}
PLANT_LABELS = {"Werdhoelzli": "Werdhölzli", "Uster": "Uster"}
MODELS = {"tabpfn": "TabPFN", "random_forest": "QRF"}
COLORS = {"tabpfn": "#0072B2", "random_forest": "#D55E00"}
MODEL_STYLES = {"tabpfn": {"marker": "o", "linestyle": "-"},
                "random_forest": {"marker": "s", "linestyle": "--"}}
LOSS_LABEL = r"Mean pinball loss (g N h$^{-1}$)"
REDUCTION_LABEL = "Mean pinball loss reduction"
COUNTS = tuple(range(2, 8))
WEIGHT_SEEDS = tuple(range(5))
MODEL_SEED = 42
QUANTILES = (0.1, 0.5, 0.9)
TARGETS = {"Werdhoelzli": "N2O_load (gN/h)", "Uster": "N2O_load (kgN/day)"}
TO_KG_N_PER_DAY = {"Werdhoelzli": 0.024, "Uster": 1.0}
NH4_LOAD = {"Werdhoelzli": "NH4_load (kg/min)", "Uster": "NH4_load (reported mg/L)"}
OPERATING = ["O2 (mg/L)", "NH4+ (mg/L)", "NO3- (mg/L)", "TS (g/L)", "Temp (°C)", "Q (L/s)"]
REFERENCES = [("environment_only", "Operational only", "--"),
              ("environment_and_genus", "Operational + genus", "-.")]
REFERENCE_STYLES = {driver_set: style for driver_set, _, style in REFERENCES}
REFERENCE_COLOR = "#575757"
CHECKPOINT_NAME = "tabpfn-v3.5-20260909.safetensors"
WIDTH_INCHES = 170 / 25.4
REPRODUCIBLE_VERSIONS = {
    "numpy": "2.3.2", "pandas": "2.3.3", "matplotlib": "3.10.8", "torch": "2.10.0",
    "tabpfn": "9.2.0", "quantile-forest": "1.4.2", "scikit-learn": "1.6.1", "scipy": "1.16.1",
}

# Keep the saved fit format compatible with runs started before the unit change.
FIT_UNIT = "kgN/d"
REPORT_UNIT = "gN/h"
TO_REPORT_UNIT = {FIT_UNIT: 1000 / 24, "gN/d": 1 / 24, REPORT_UNIT: 1}
OBSERVED_LOAD = "observed_load"
QUANTILE_LOADS = ["predicted_q10", "predicted_q50", "predicted_q90"]
OBSERVED = f"{OBSERVED_LOAD} ({REPORT_UNIT})"
PREDICTIONS = [f"{name} ({REPORT_UNIT})" for name in QUANTILE_LOADS]
LOSS = f"mean_pinball_loss ({REPORT_UNIT})"
SAMPLE_LOSS = f"sample_mean_pinball_loss ({REPORT_UNIT})"
LOSS_SD = f"archetype_seed_SD_mean_pinball_loss ({REPORT_UNIT})"
REDUCTION = "mean_pinball_loss_reduction (%)"
REDUCTION_SD = "archetype_seed_SD_pinball_loss_reduction (percentage points)"
GROUP_KEYS = ["plant", "model_key", "plot_group", "archetype_seed"]
SAVED_KEYS = ["plant", "model_key", "n_archetypes", "archetype_seed", "sample_id"]
SCORE_KEYS = ["plant", "model_key", "plot_group", "driver_set", "n_archetypes", "n_drivers", "model_seed"]
TABPFN_SETTINGS = dict(device="cpu", n_estimators=8, random_state=MODEL_SEED, n_preprocessing_jobs=1,
                       fit_mode="fit_preprocessors", auto_scale_n_estimators=True)
QRF_SETTINGS = dict(n_estimators=500, criterion="squared_error", max_features=1.0, min_samples_leaf=1,
                    max_samples_leaf=None, random_state=MODEL_SEED, n_jobs=1)
QRF_PREDICT = dict(quantiles=list(QUANTILES), interpolation="linear", weighted_quantile=True,
                   weighted_leaves=True, aggregate_leaves_first=True)

_inputs = None
_checkpoint = None


def settings():
    """The two fixed references per plant/model and five runs per archetype count."""
    groups = [(driver, None) for driver, _, _ in reversed(REFERENCES)]
    groups += [(f"archetypes_{count}", seed) for seed, count in product(WEIGHT_SEEDS, COUNTS)]
    return [(plant, model, group, weight_seed) for group, weight_seed in groups
            for plant, model in product(PLANTS, MODELS)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_weights(path, plant, count, sample_ids):
    weights = pd.read_csv(path, float_precision="round_trip")
    columns = [f"A{i}" for i in range(1, count + 1)]
    require(list(weights.columns) == ["sample_id", *columns], f"Expected sample_id and {columns} in {path}")
    ids = weights["sample_id"]
    require(ids.is_unique and set(ids) == set(sample_ids), f"Sample identifiers do not match in {path}")
    weights = weights[columns].set_axis(ids).reindex(sample_ids)
    values = weights.to_numpy(dtype=float)
    require(np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all()
            and np.allclose(values.sum(axis=1), 1, atol=1e-12, rtol=1e-12), f"Invalid archetype weights in {path}")
    return weights


def prepare_inputs(data_dir):
    inputs, files = {}, []
    for plant, n_samples in PLANTS.items():
        folder = data_dir / plant
        measurements_path = folder / "reactor_data.csv"
        genus_path = folder / "genus_relative_abundance.csv"
        is_uster = plant == "Uster"
        # The parsing options and row order below are those of the reported run.
        if is_uster:
            measured = pd.read_csv(measurements_path, index_col="sample_id", parse_dates=["date"],
                                   float_precision="round_trip").sort_values(["date", "tank"], kind="stable")
            genus = pd.read_csv(genus_path, index_col=0)
        else:
            measured = pd.read_csv(measurements_path, index_col="date", parse_dates=True).sort_index()
            measured.index = measured.index.strftime("%Y-%m-%d")
            genus = pd.read_csv(genus_path, index_col=0, parse_dates=True)
            genus.index = genus.index.strftime("%Y-%m-%d")
        require(len(measured) == n_samples and measured.index.is_unique, f"Unexpected sample IDs in {measurements_path}")
        require(genus.index.is_unique and set(genus.index) == set(measured.index), f"Sample IDs differ in {genus_path}")
        require(genus.shape[1] == GENUS_FEATURES[plant] and np.isfinite(genus).all().all(),
                f"Invalid abundance predictors in {genus_path}")
        operational = measured[[NH4_LOAD[plant], *OPERATING]]
        target = measured[TARGETS[plant]]
        require(np.isfinite(operational).all().all() and np.isfinite(target).all(), f"Invalid values in {measurements_path}")
        files.extend((measurements_path, genus_path))
        inputs[plant, "environment_only", None] = (operational, target, "environment_only", None)
        inputs[plant, "environment_and_genus", None] = (
            operational.join(genus, validate="one_to_one"), target, "environment_and_genus", None,
        )
        for count, weight_seed in product(COUNTS, WEIGHT_SEEDS):
            path = data_dir / "archetype_weights" / plant / f"{count}A_seed{weight_seed}.csv"
            weights = read_weights(path, plant, count, measured.index)
            inputs[plant, f"archetypes_{count}", weight_seed] = (
                weights.join(operational, validate="one_to_one"), target, "all_drivers", count,
            )
            files.append(path)
    return inputs, files


def initialize_worker(inputs, checkpoint):
    os.environ.setdefault("SKB_DATA_DIRECTORY", str(RUNTIME / "skrub_data"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
    os.environ["TABPFN_NO_BROWSER"] = "1"
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    global _inputs, _checkpoint
    _inputs, _checkpoint = inputs, checkpoint


def fit_setting(job, matrix, target, driver_set, count, checkpoint, held_out_indices=None):
    import torch

    plant, algorithm, group, weight_seed = job
    np.random.seed(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)
    if algorithm == "tabpfn":
        from tabpfn import TabPFNRegressor

        model = TabPFNRegressor(model_path=str(checkpoint), **TABPFN_SETTINGS)
    else:
        from quantile_forest import RandomForestQuantileRegressor

        model = RandomForestQuantileRegressor(**QRF_SETTINGS)

    factor = TO_KG_N_PER_DAY[plant]
    indices = np.arange(len(matrix))
    rows = []
    for index in indices if held_out_indices is None else held_out_indices:
        training = indices[indices != index]
        model.fit(matrix.iloc[training], target.iloc[training])
        held_out = matrix.iloc[[index]]
        if algorithm == "tabpfn":
            prediction = np.column_stack(model.predict(held_out, output_type="quantiles", quantiles=list(QUANTILES)))[0]
        else:
            prediction = model.predict(held_out, **QRF_PREDICT)[0]
        # Convert Werdhoelzli to kg N/d after fitting in its original g N/h units.
        prediction = prediction.astype(float) * factor
        require(np.isfinite(prediction).all() and (np.diff(prediction) >= 0).all(), f"Invalid quantiles in {job}")
        rows.append({"plant": plant, "model_key": f"{algorithm}_{driver_set}", "plot_group": group,
                     "driver_set": driver_set, "n_archetypes": count, "n_drivers": matrix.shape[1],
                     "model_seed": MODEL_SEED, "archetype_seed": weight_seed, "fold": index + 1,
                     "sample_id": matrix.index[index], "n_train": len(training), "validation": "leave_one_out",
                     "target_unit": FIT_UNIT, f"{OBSERVED_LOAD} ({FIT_UNIT})": float(target.iloc[index]) * factor,
                     **{f"{name} ({FIT_UNIT})": value for name, value in zip(QUANTILE_LOADS, prediction)}})
    return pd.DataFrame(rows)


def run_file(output, job):
    plant, model, group, seed = job
    filename = f"{group}_seed{seed}.csv" if seed is not None else f"{group}.csv"
    return output / "runs" / plant / model / filename


def fit_and_save(output, job):
    plant, _, group, seed = job
    predictions = fit_setting(job, *_inputs[plant, group, seed], _checkpoint)
    path = run_file(output, job)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    predictions.to_csv(temporary, index=False)
    temporary.replace(path)
    return job


def training_package_versions():
    versions, missing = {}, []
    for name in REPRODUCIBLE_VERSIONS:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            missing.append(name)
    if missing:
        install = [f"{name}=={REPRODUCIBLE_VERSIONS[name]}" for name in missing]
        if "tabpfn" in versions and versions["tabpfn"] != REPRODUCIBLE_VERSIONS["tabpfn"]:
            install.append(f"tabpfn=={REPRODUCIBLE_VERSIONS['tabpfn']}")
        command = shell_join([sys.executable, "-m", "pip", "install", *install])
        raise SystemExit(f"Missing training packages ({', '.join(missing)}) in {sys.executable}.\n"
                         f"Use the analysis environment or install the tested packages with:\n{command}")
    return versions


def fit_all(data_dir, checkpoint, output, workers):
    packages = training_package_versions()
    require(checkpoint.is_file(), f"TabPFN weights not found at {checkpoint}. Set --checkpoint to the local weights file.")
    inputs, input_files = prepare_inputs(data_dir)
    manifest = {"model_seed": MODEL_SEED, "archetype_seeds": WEIGHT_SEEDS, "archetype_counts": COUNTS,
                "validation": "leave_one_out", "quantiles": QUANTILES, "tabpfn": TABPFN_SETTINGS,
                "qrf": QRF_SETTINGS, "qrf_prediction": QRF_PREDICT, "checkpoint_sha256": sha256(checkpoint),
                "packages": packages,
                "inputs_sha256": {p.relative_to(data_dir).as_posix(): sha256(p) for p in input_files}}
    manifest_path = output / "run_settings.json"
    if manifest_path.exists():
        require(json.loads(manifest_path.read_text()) == json.loads(json.dumps(manifest)),
                f"Run inputs or model settings differ from {manifest_path}. Use a new --output directory.")
    else:
        require(not (output / "runs").exists(), f"Missing run settings for {output / 'runs'}. Use a new --output directory.")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    jobs = settings()
    pending = [job for job in jobs if not run_file(output, job).is_file()]
    cached = len(jobs) - len(pending)
    print(f"{cached}/{len(jobs)} completed settings found in {output}", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize_worker, initargs=(inputs, checkpoint)) as pool:
            futures = [pool.submit(fit_and_save, output, job) for job in pending]
            for index, future in enumerate(as_completed(futures), cached + 1):
                job = future.result()
                print(f"{index}/{len(jobs)} completed {job}", flush=True)
    return pd.concat([pd.read_csv(run_file(output, job), float_precision="round_trip") for job in jobs], ignore_index=True)


def saved_columns(unit=REPORT_UNIT):
    """Columns of loo_predictions.csv; the other columns of a fit follow from them."""
    return [*SAVED_KEYS, *(f"{name} ({unit})" for name in (OBSERVED_LOAD, *QUANTILE_LOADS))]


def restore_columns(predictions):
    """Add the columns that loo_predictions.csv leaves out to the saved predictions."""
    if "target_unit" in predictions:  # The complete table of a refit.
        return predictions
    prefix = f"{OBSERVED_LOAD} ("
    units = [name.removeprefix(prefix).removesuffix(")") for name in predictions if name.startswith(prefix)]
    require(len(units) == 1 and list(predictions.columns) == saved_columns(units[0]),
            f"Expected the columns {saved_columns()} in the saved predictions")
    predictions = predictions.copy()
    count = predictions.n_archetypes.astype("Int64")
    driver_set = predictions.model_key.str.replace(r"^(tabpfn|random_forest)_", "", regex=True)
    genus = predictions.plant.map(GENUS_FEATURES).where(driver_set.eq("environment_and_genus"), 0)
    predictions["driver_set"] = driver_set
    predictions["plot_group"] = driver_set.where(count.isna(), "archetypes_" + count.astype(str))
    predictions["n_drivers"] = (7 + count.fillna(0) + genus).astype(int)
    predictions["model_seed"] = MODEL_SEED
    predictions["fold"] = predictions.groupby(GROUP_KEYS, dropna=False).cumcount() + 1
    predictions["n_train"] = predictions.plant.map(PLANTS) - 1
    predictions["validation"] = "leave_one_out"
    predictions["target_unit"] = units[0]
    return predictions


def summarize(predictions):
    """Audit the fixed folds and calculate one pinball-loss score per weight run."""
    predictions = restore_columns(predictions).copy()
    units = set(predictions.target_unit)
    require(len(units) == 1 and units.issubset(TO_REPORT_UNIT), "All predictions must use one unit, kgN/d, gN/d, or gN/h")
    source_unit, = units
    if source_unit != REPORT_UNIT:
        suffix = f" ({source_unit})"
        columns = {name: name.removesuffix(suffix) + f" ({REPORT_UNIT})"
                   for name in predictions if name.endswith(suffix)}
        require(set(columns.values()).isdisjoint(predictions.columns), "Found conflicting load columns")
        predictions = predictions.rename(columns=columns)
        predictions[list(columns.values())] *= TO_REPORT_UNIT[source_unit]
        predictions["target_unit"] = REPORT_UNIT
    predictions[["archetype_seed", "n_archetypes"]] = predictions[["archetype_seed", "n_archetypes"]].astype("Int64")
    require(predictions.model_seed.eq(MODEL_SEED).all() and predictions.validation.eq("leave_one_out").all(),
            "Predictions must use model seed 42 and leave-one-out validation")
    is_augmented = predictions.driver_set.eq("all_drivers")
    require(predictions.loc[is_augmented, "archetype_seed"].isin(WEIGHT_SEEDS).all()
            and predictions.loc[~is_augmented, "archetype_seed"].isna().all(),
            "Weight seeds are required for archetype-augmented predictions only")
    runs = predictions.assign(archetype_seed=predictions.archetype_seed.fillna(-1)).groupby(GROUP_KEYS)
    expected_by_plant = {
        plant: runs.get_group((plant, "tabpfn_environment_only", "environment_only", -1)).sort_values("fold")
        for plant in PLANTS
    }
    require(runs.ngroups == len(settings()), "Unexpected number of plant, model, and seed combinations")
    for plant, model, group, seed in settings():
        augmented = seed is not None
        driver_set = "all_drivers" if augmented else group
        run = runs.get_group((plant, f"{model}_{driver_set}", group, seed if augmented else -1)).sort_values("fold")
        require(len(run) == PLANTS[plant] and run.sample_id.is_unique and run.driver_set.eq(driver_set).all(),
                f"Invalid held-out observations in {plant}, {model}, {group}, seed {seed}")
        require(run.fold.tolist() == list(range(1, PLANTS[plant] + 1)) and run.n_train.eq(PLANTS[plant] - 1).all(),
                f"Invalid leave-one-out fold indices for {plant}")
        if augmented:
            count = int(group.split("_")[-1])
            require(run.n_archetypes.eq(count).all() and run.n_drivers.eq(count + 7).all(), f"Invalid driver count in {group}")
        else:
            n_drivers = 7 if group == "environment_only" else 7 + GENUS_FEATURES[plant]
            require(run.n_archetypes.isna().all() and run.n_drivers.eq(n_drivers).all(), f"Invalid reference for {plant}")
        reference = expected_by_plant[plant]
        require(run.sample_id.tolist() == reference.sample_id.tolist()
                and np.allclose(run[OBSERVED], reference[OBSERVED], rtol=1e-12, atol=1e-12),
                f"Held-out samples or observed loads differ for {plant}")

    fitted = predictions[PREDICTIONS].to_numpy()
    residuals = predictions[OBSERVED].to_numpy()[:, None] - fitted
    require(np.isfinite(residuals).all() and (np.diff(fitted, axis=1) >= 0).all(), "Found missing or crossed quantiles")
    q = np.array(QUANTILES)
    predictions[SAMPLE_LOSS] = np.maximum(q * residuals, (q - 1) * residuals).mean(axis=1)
    scores = predictions.groupby([*SCORE_KEYS, "archetype_seed"], dropna=False)[SAMPLE_LOSS].agg(
        n_samples="size", **{LOSS: "mean"},
    ).reset_index()
    means = scores.groupby([*SCORE_KEYS, "n_samples"], dropna=False).agg(
        **{LOSS: (LOSS, "mean"), LOSS_SD: (LOSS, "std"), "n_archetype_seeds": ("archetype_seed", "count")},
    ).reset_index()
    return predictions, scores, means


def reductions(scores):
    scores = scores.assign(algorithm=scores.model_key.str.extract(r"^(tabpfn|random_forest)_", expand=False))
    baseline_keys = ["plant", "algorithm", "model_seed"]
    baseline_label = f"operational_only_loss ({REPORT_UNIT})"
    baseline = scores.loc[scores.driver_set.eq("environment_only"), [*baseline_keys, LOSS]].rename(columns={LOSS: baseline_label})
    keys = [*baseline_keys, "n_archetypes", "n_samples"]
    augmented = scores.loc[scores.driver_set.eq("all_drivers"), [*keys, "archetype_seed", LOSS]]
    paired = augmented.merge(baseline, on=baseline_keys, validate="many_to_one")
    require(len(paired) == len(augmented) and paired[baseline_label].gt(0).all(), "Missing or nonpositive operational baseline")
    paired[REDUCTION] = 100 * (paired[baseline_label] - paired[LOSS]) / paired[baseline_label]
    summary = paired.groupby(keys)[REDUCTION].agg(
        **{REDUCTION: "mean", REDUCTION_SD: "std", "n_archetype_seeds": "size"},
    ).reset_index()
    return paired, summary


def style_axis(ax):
    ax.set_xticks(COUNTS)
    ax.set_xlim(1.75, 7.25)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis="y", color="#dedede", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.7, width=0.6, pad=2.5)


def save_figure(fig, output, name):
    save_pdf(fig, output, name, dpi=300, facecolor="white")


def absolute_loss_limits(scores):
    sd = scores[LOSS_SD].fillna(0)
    low, high = (scores[LOSS] - sd).min(), (scores[LOSS] + sd).max()
    pad = (high - low) * 0.09
    return low - pad, high + pad


def draw_absolute_loss(ax, plant_scores, algorithm, limits):
    study = plant_scores.loc[plant_scores.model_key.str.startswith(f"{algorithm}_")]
    series = study.loc[study.driver_set.eq("all_drivers")].set_index("n_archetypes").loc[list(COUNTS)]
    ax.errorbar(COUNTS, series[LOSS], yerr=series[LOSS_SD], color=COLORS[algorithm], **MODEL_STYLES[algorithm],
                markersize=4.1, markeredgecolor="white", markeredgewidth=0.35,
                linewidth=1.45, elinewidth=0.75, capsize=2, capthick=0.75, zorder=4)
    for driver_set, _, line in REFERENCES:
        estimate = study.loc[study.driver_set.eq(driver_set), LOSS].item()
        ax.axhline(estimate, linestyle=line, color=REFERENCE_COLOR, linewidth=1, zorder=2)
    style_axis(ax)
    ax.set_ylim(*limits)


def add_comparison_legend(fig, model_y=0.055, reference_y=0.012):
    models = [Line2D([], [], linestyle="none", label="Operational + archetype")]
    models.extend(Line2D([], [], color=COLORS[key], label=model, **MODEL_STYLES[key]) for key, model in MODELS.items())
    fig.legend(handles=models, ncol=3, loc="lower center", bbox_to_anchor=(0.48, model_y),
               handletextpad=0.55, handlelength=2.3, columnspacing=1.5, fontsize=7.5)
    handles = [Line2D([], [], color=REFERENCE_COLOR, linestyle=line, linewidth=1, label=label)
               for _, label, line in REFERENCES]
    fig.legend(handles=handles, ncol=2, loc="lower center", bbox_to_anchor=(0.5, reference_y),
               handletextpad=0.55, handlelength=2.3, columnspacing=1.5, fontsize=7.5)


def plot_absolute_loss(scores, output):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_INCHES, 4.5), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.105, right=0.984, top=0.93, bottom=0.18, hspace=0.32, wspace=0.23)
    for row, (plant, n) in enumerate(PLANTS.items()):
        plant_scores = scores.loc[scores.plant.eq(plant)]
        limits = absolute_loss_limits(plant_scores)
        for col, (algorithm, model) in enumerate(MODELS.items()):
            ax = axes[row, col]
            panel = chr(97 + 2 * row + col)
            ax.set_title(f"({panel})  {PLANT_LABELS[plant]} · {model} ($n = {n}$)",
                         loc="left", fontweight="bold", pad=6)
            draw_absolute_loss(ax, plant_scores, algorithm, limits)
            if row == 1:
                ax.set_xlabel("Number of archetypes")
            if col == 0:
                ax.set_ylabel(LOSS_LABEL)

    add_comparison_legend(fig)
    save_figure(fig, output, "absolute_pinball_loss")


def genus_reductions(scores):
    references = scores.loc[scores.driver_set.isin(REFERENCE_STYLES)].copy()
    references["algorithm"] = references.model_key.str.extract(r"^(tabpfn|random_forest)_", expand=False)
    losses = references.pivot(index=["plant", "algorithm"], columns="driver_set", values=LOSS)
    require(losses.environment_only.gt(0).all(), "Missing or nonpositive operational baseline")
    return 100 * (losses.environment_only - losses.environment_and_genus) / losses.environment_only


def reduction_limits(scores, genus):
    low = min((scores[REDUCTION] - scores[REDUCTION_SD]).min(), genus.min())
    high = max((scores[REDUCTION] + scores[REDUCTION_SD]).max(), genus.max(), 0)
    return min(-5.8, low - 2), high + 3


def draw_reduction(ax, plant_scores, genus, limits, tick_step=5):
    for algorithm in MODELS:
        series = plant_scores.loc[plant_scores.algorithm.eq(algorithm)]
        series = series.set_index("n_archetypes").loc[list(COUNTS)]
        ax.errorbar(COUNTS, series[REDUCTION], yerr=series[REDUCTION_SD], color=COLORS[algorithm],
                    **MODEL_STYLES[algorithm], linewidth=1.45, markersize=4.2, markeredgecolor="white",
                    markeredgewidth=0.35, elinewidth=0.75, capsize=2, capthick=0.75, zorder=4)
        ax.axhline(genus.loc[algorithm], color=COLORS[algorithm], linestyle=REFERENCE_STYLES["environment_and_genus"],
                   linewidth=1, alpha=0.75, zorder=2)
    ax.axhline(0, color=REFERENCE_COLOR, linestyle=REFERENCE_STYLES["environment_only"], linewidth=0.9, zorder=3)
    style_axis(ax)
    ax.set_ylim(*limits)
    ax.yaxis.set_major_locator(MultipleLocator(tick_step))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))


def plot_reductions(scores, genus, output):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_INCHES, 2.95), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.115, right=0.982, top=0.875, bottom=0.27, wspace=0.16)
    limits = reduction_limits(scores, genus)
    for index, (ax, (plant, n)) in enumerate(zip(axes, PLANTS.items())):
        ax.set_title(f"({chr(97 + index)})  {PLANT_LABELS[plant]} ($n = {n}$)",
                     loc="left", fontweight="bold", pad=6)
        draw_reduction(ax, scores.loc[scores.plant.eq(plant)], genus.loc[plant], limits)
        ax.set_xlabel("Number of archetypes")
    axes[0].set_ylabel(REDUCTION_LABEL)
    add_comparison_legend(fig, model_y=0.073, reference_y=0.014)
    save_figure(fig, output, "pinball_loss_reduction")


def plot_combined(absolute, gains, genus, figures):
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH_INCHES, 4.5), sharex=True, width_ratios=[1, 1, 1.1])
    fig.subplots_adjust(left=0.177, right=0.893, top=0.875, bottom=0.20, hspace=0.34, wspace=0.18)
    for ax, title in zip(axes[0], (*MODELS.values(), "Percentage reduction")):
        bounds = ax.get_position()
        fig.text((bounds.x0 + bounds.x1) / 2, 0.945, title, ha="center", fontweight="bold", fontsize=9)

    y_center = (fig.subplotpars.top + fig.subplotpars.bottom) / 2
    fig.supylabel(LOSS_LABEL, x=0.115, y=y_center, fontsize=8)
    fig.text(0.959, y_center, "Reduction vs. operational only", rotation=270, ha="center", va="center", fontsize=8)

    percent_limits = reduction_limits(gains, genus)
    for row, (plant, n) in enumerate(PLANTS.items()):
        left, middle, right = axes[row]
        bounds = left.get_position()
        row_center = (bounds.y0 + bounds.y1) / 2
        fig.text(0.056, row_center + 0.012, PLANT_LABELS[plant], ha="center", va="center",
                 fontweight="bold", fontsize=8.5)
        fig.text(0.056, row_center - 0.018, f"($n = {n}$)", ha="center", va="center", fontsize=8)

        middle.sharey(left)
        plant_scores = absolute.loc[absolute.plant.eq(plant)]
        limits = absolute_loss_limits(plant_scores)
        for ax, algorithm in zip((left, middle), MODELS):
            draw_absolute_loss(ax, plant_scores, algorithm, limits)
        middle.tick_params(labelleft=False)

        draw_reduction(right, gains.loc[gains.plant.eq(plant)], genus.loc[plant], percent_limits, tick_step=10)
        right.tick_params(axis="y", labelleft=False, labelright=True, right=True)

        for col, ax in enumerate(axes[row]):
            letter = chr(97 + 3 * row + col)
            ax.set_title(f"({letter})", loc="left", fontweight="bold", pad=5)

    fig.supxlabel("Number of archetypes", y=0.125, fontsize=8)
    add_comparison_legend(fig)
    save_figure(fig, figures, "quantile_regression")


def write_report(predictions, figures, output=None):
    """Write Fig. 5 to ``figures`` and, if ``output`` is given, the tables and additional figures."""
    predictions, scores, means = summarize(predictions)
    paired, gains = reductions(scores)
    genus = genus_reductions(means)
    if output is not None:
        predictions[saved_columns()].to_csv(output / "loo_predictions.csv", index=False)
        scores.to_csv(output / "pinball_loss_by_archetype_seed.csv", index=False)
        means.to_csv(output / "pinball_loss_mean_sd.csv", index=False)
        paired.to_csv(output / "pinball_loss_reduction_by_archetype_seed.csv", index=False)
        gains.to_csv(output / "pinball_loss_reduction_mean_sd.csv", index=False)

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
                         "axes.linewidth": 0.65, "pdf.fonttype": 42, "legend.frameon": False,
                         "axes.spines.top": True, "axes.spines.right": True}):
        plt.style.use(["science", "no-latex"])
        plt.rcParams["savefig.bbox"] = None  # Keep the manuscript's 170 mm canvas.
        if output is not None:
            plot_absolute_loss(means, output)
            plot_reductions(gains, genus, output)
        plot_combined(means, gains, genus, figures)
    return means, gains


def print_losses(means, gains):
    """Print the mean pinball losses and their reductions (Supplementary Table 6)."""
    losses = means[["plant", "model_key", "n_archetypes", LOSS, LOSS_SD]].astype(object)
    for column, digits in (("n_archetypes", 0), (LOSS, 2), (LOSS_SD, 2)):
        # The two reference settings have no archetype count and no SD over weight sets.
        losses[column] = losses[column].map(lambda value: "" if pd.isna(value) else f"{value:.{digits}f}")
    print(losses.to_string(index=False), "\n")
    print(gains[["plant", "algorithm", "n_archetypes", REDUCTION, REDUCTION_SD]].round(1).to_string(index=False), "\n")


def main():
    parser = argparse.ArgumentParser(description="Plot or refit the quantile regression comparison (Fig. 5).")
    parser.add_argument("--predictions", type=Path,
                        help=f"Saved held-out predictions to plot (default data/{SAVED_PREDICTIONS.relative_to(ROOT / 'data')}).")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures",
                        help="Output directory for the manuscript figure quantile_regression.pdf.")
    parser.add_argument("--output", type=Path,
                        help="Also write the predictions, the pinball-loss tables and two additional PDF figures "
                             "to this directory.")
    parser.add_argument("--refit", action="store_true",
                        help="Fit all models again instead of reading saved predictions. The fits are stored in "
                             "--output (default results/quantile_regression).")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / ".model_cache" / "tabpfn" / CHECKPOINT_NAME,
                        help="Local TabPFN-3.5 checkpoint for --refit.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="Input directory with both plants and weight folders for --refit.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU workers for --refit (default 4).")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.refit and args.predictions:
        parser.error("Use either --refit or --predictions")
    output = args.output or (REFIT_OUTPUT if args.refit else None)
    figures = args.figures.resolve()
    figures.mkdir(parents=True, exist_ok=True)
    if output is not None:
        output = output.resolve()
        output.mkdir(parents=True, exist_ok=True)
    if args.refit:
        predictions = fit_all(args.data_dir.resolve(), args.checkpoint.resolve(), output, args.workers)
    else:
        path = (args.predictions or SAVED_PREDICTIONS).resolve()
        if not path.is_file():
            parser.error(f"Saved predictions not found at {path}")
        predictions = pd.read_csv(path, float_precision="round_trip")
    print_losses(*write_report(predictions, figures, output))
    print(f"Wrote {figures / 'quantile_regression.pdf'}")
    if output is not None:
        print(f"Wrote predictions, pinball-loss tables and additional figures to {output}")


if __name__ == "__main__":
    main()
