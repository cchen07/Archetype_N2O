#!/usr/bin/env python3
import argparse
from itertools import permutations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots

import plot_helpers as plots
from common import (DATA, DESCRIPTIVE, EMISSION_FACTOR, PLANT_LABELS, PLANTS, ROOT, SOURCE_EMISSION_FACTOR,
                    WEIGHT_SEEDS, fit_archetypes, read_plant, sample_ids)
from figure_output import PDF_FONT_SETTINGS, save_pdf

RSS_COUNTS = tuple(range(1, 8))
# Color scales of the simplex figures: linear up to ``linthresh`` and logarithmic above it. The
# emission factors at Uster are several times those at Werdhölzli, so each plant has its own range.
COLOR_SETTINGS = {"Werdhoelzli": dict(cmap="coolwarm", log_color=True, linthresh=2, vmin=0, vmax=8,
                                      cbar_ticks=(0, 1, 2, 4, 8)),
                  "Uster": dict(cmap="coolwarm", log_color=True, linthresh=10, vmin=0, vmax=40,
                                cbar_ticks=(0, 5, 10, 20, 40))}


def labels(plant):
    settings = DESCRIPTIVE[plant]
    return [f"{settings['prefix']}{number}" for number in range(1, settings["count"] + 1)]


def save_figure(figure, folder, name, bbox_inches="tight"):
    save_pdf(figure, folder, name, dpi=600, bbox_inches=bbox_inches)


def write_table(table, folder, name, **options):
    """Write ``table`` as ``<folder>/<name>.csv`` if a folder for the tables was given."""
    if folder is not None:
        table.to_csv(folder / f"{name}.csv", **options)


def reconstruction_error(inputs, tables, figures):
    """Residual sum of squares for one to seven archetypes (Fig. 1)."""
    counts = pd.Index(RSS_COUNTS, name="n_archetypes")
    rss = pd.DataFrame({plant: [fit_archetypes(inputs[plant][0], count, DESCRIPTIVE[plant]["seed"]).rss_
                                for count in counts] for plant in PLANTS}, index=counts)
    table = rss.add_prefix("RSS_").join((rss / rss.iloc[0]).add_prefix("rescaled_RSS_"))
    write_table(table, tables, "reconstruction_error")

    fig, ax = plt.subplots(figsize=(4, 3))
    for plant, color in zip(PLANTS, ("#0072B2", "#D55E00")):
        ax.plot(counts, rss[plant] / rss[plant].iloc[0], ".-", markersize=5, color=color, label=PLANT_LABELS[plant])
    ax.set_xlabel(r"Number of archetypes $\mathit{p}$", fontsize=12)
    ax.set_ylabel("Rescaled reconstruction error RSS", fontsize=12)
    ax.legend(fontsize=12)
    save_figure(fig, figures, "rescaled_RSS")
    return table


def descriptive_fit(plant, genus, reactor, tables, figures):
    """Fit the descriptive model of one plant and write its figures and, if requested, its tables."""
    settings = DESCRIPTIVE[plant]
    prefix, names = settings["prefix"], labels(plant)
    model = fit_archetypes(genus, settings["count"], settings["seed"])
    factor = reactor[[EMISSION_FACTOR]]

    if plant == "Werdhoelzli":
        simplex = plots.plot_simplex4_continuous(model, factor, sample_index=genus.index, col=EMISSION_FACTOR,
                                                 archetype_prefix=prefix, slice_levels=(),
                                                 **COLOR_SETTINGS[plant])
        series = plots.plot_stack_bar_emission(model, factor, archetype_prefix=prefix, colors=settings["colors"])
        heatmap = plots.plot_archetype_profiles_heatmap(genus, model, archetype_prefix=prefix)
    else:
        simplex = plots.plot_simplex_continuous_by_reactors(model, factor, sample_index=genus.index,
                                                            col=EMISSION_FACTOR, archetype_prefix=prefix, levels=4,
                                                            **COLOR_SETTINGS[plant])
        series = plots.plot_stack_bar_by_reactors(model, factor, sample_index=genus.index,
                                                  emission_col=EMISSION_FACTOR, ncols=3, fontsize=16,
                                                  archetype_prefix=prefix, colors=settings["colors"])
        heatmap = plots.plot_archetype_profiles_heatmap(genus, model, figsize=(5, 6.2), archetype_prefix=prefix)
    suffix = f"{settings['count']}A"
    # The simplex figures keep their full canvas, which has the same size at both plants.
    save_figure(simplex, figures, f"simplex_{prefix}_continuous_log_{suffix}", bbox_inches=simplex.bbox_inches)
    save_figure(series, figures, f"ts_{prefix}_{suffix}")
    save_figure(heatmap, figures, f"heatmap_{prefix}_{suffix}")

    weights = pd.DataFrame(model.coefficients_, index=pd.Index(sample_ids(genus), name="sample_id"), columns=names)
    if plant == "Uster":
        weights.insert(0, "date", reactor["date"].to_numpy())
        weights.insert(0, "reactor", reactor["tank"].to_numpy())
    weights[SOURCE_EMISSION_FACTOR] = reactor[EMISSION_FACTOR].to_numpy()
    write_table(weights, tables, f"{plant}_sample_weights")

    profiles = pd.DataFrame(model.archetypes_.T, index=genus.columns.str.removeprefix("g__"), columns=names)
    profiles.index.name = "genus"
    write_table(profiles, tables, f"{plant}_archetype_profiles")
    return weights


def weighted_mean_emission_factors(all_weights):
    """Archetype-weighted mean of the emission factors, sum(w * E) / sum(w)."""
    rows = []
    for plant, weights in all_weights.items():
        dominant = weights[labels(plant)].idxmax(axis=1)
        for name in labels(plant):
            rows.append({"plant": plant, "archetype": name,
                         "weighted_mean_EF (%)": np.average(weights[SOURCE_EMISSION_FACTOR], weights=weights[name]),
                         "sum_of_weights": weights[name].sum(),
                         "n_samples_dominant": int((dominant == name).sum()),
                         "median_EF_dominant (%)": weights.loc[dominant == name, SOURCE_EMISSION_FACTOR].median(),
                         "min_EF_dominant (%)": weights.loc[dominant == name, SOURCE_EMISSION_FACTOR].min(),
                         "max_EF_dominant (%)": weights.loc[dominant == name, SOURCE_EMISSION_FACTOR].max()})
    return pd.DataFrame(rows)


def best_match(reference, other):
    """Column order of ``other`` that is closest to ``reference``."""
    return min((np.abs(other[:, order] - reference).mean(), order)
               for order in map(list, permutations(range(reference.shape[1]))))[1]


def weight_sensitivity(all_weights, data_dir):
    """Difference between the descriptive weights and the archived sets from random states 0 to 4."""
    rows = []
    for plant, weights in all_weights.items():
        reference = weights[labels(plant)].to_numpy()
        for seed in WEIGHT_SEEDS:
            path = data_dir / "archetype_weights" / plant / f"{reference.shape[1]}A_seed{seed}.csv"
            other = pd.read_csv(path, index_col="sample_id", float_precision="round_trip").loc[weights.index].to_numpy()
            difference = np.abs(other[:, best_match(reference, other)] - reference)
            rows.append({"plant": plant, "n_archetypes": reference.shape[1],
                         "descriptive_random_state": DESCRIPTIVE[plant]["seed"], "random_state": seed,
                         "max_abs_weight_difference": difference.max(),
                         "mean_abs_weight_difference": difference.mean()})
    return pd.DataFrame(rows)


def three_versus_four(genus, weights):
    """Werdhölzli weights with three archetypes next to the four-archetype weights."""
    three = fit_archetypes(genus, 3, DESCRIPTIVE["Werdhoelzli"]["seed"])
    names = ["A1 (p=3)", "A2 (p=3)", "A3 (p=3)"]
    table = pd.DataFrame(three.coefficients_, index=weights.index, columns=names).join(weights)
    correlations = table.corr().loc[names, labels("Werdhoelzli")]
    return table, correlations.rename_axis("three_archetype_weight")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA, help="Directory with the plant tables.")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures", help="Output directory for figures.")
    parser.add_argument("--tables", type=Path, help="Also write the tables as CSV files to this directory.")
    args = parser.parse_args()
    for folder in filter(None, (args.figures, args.tables)):
        folder.mkdir(parents=True, exist_ok=True)

    plt.style.use(["science", "no-latex"])
    plt.rcParams.update({"figure.dpi": 600, "mathtext.default": "regular", **PDF_FONT_SETTINGS})

    inputs = {plant: read_plant(plant, args.data_dir) for plant in PLANTS}
    rss = reconstruction_error(inputs, args.tables, args.figures)
    print(rss.filter(like="rescaled").round(3).to_string(), "\n")

    all_weights = {plant: descriptive_fit(plant, *inputs[plant], args.tables, args.figures) for plant in PLANTS}

    means = weighted_mean_emission_factors(all_weights)
    write_table(means, args.tables, "weighted_mean_emission_factors", index=False)
    print(means.round(2).to_string(index=False), "\n")

    sensitivity = weight_sensitivity(all_weights, args.data_dir)
    write_table(sensitivity, args.tables, "weight_sensitivity", index=False)
    print(sensitivity.round(4).to_string(index=False), "\n")

    comparison, correlations = three_versus_four(inputs["Werdhoelzli"][0], all_weights["Werdhoelzli"])
    write_table(comparison, args.tables, "Werdhoelzli_three_vs_four_archetypes")
    write_table(correlations, args.tables, "Werdhoelzli_three_vs_four_correlations")
    print(correlations.round(2).to_string(), "\n")
    print(f"Wrote PDF figures to {args.figures}")
    if args.tables is not None:
        print(f"Wrote tables to {args.tables}")


if __name__ == "__main__":
    main()
