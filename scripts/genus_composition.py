#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401  Registers the styles used for the figures.

from common import DATA, ROOT, read_plant
from figure_output import PDF_FONT_SETTINGS, save_pdf

N_GENERA = 20
COLORS = list(plt.cm.tab20.colors[:N_GENERA]) + ["lightgrey"]


def top_genera(genus):
    """The most abundant genera, followed by the sum of all other genera."""
    top = genus.sum().sort_values(ascending=False).head(N_GENERA).index
    table = genus[top].copy()
    table["Others"] = genus.drop(columns=top).sum(axis=1)
    return table


def plot_werdhoelzli(genus):
    table = top_genera(genus)
    table.index = table.index.date
    ax = table.plot(kind="bar", stacked=True, figsize=(12, 6), color=COLORS, width=0.8, edgecolor="none")
    ax.set_ylabel("Relative abundance")
    ax.legend(loc="upper right", bbox_to_anchor=(1.20, 1))
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    return ax.figure


def plot_uster(genus, reactor):
    table = top_genera(genus)
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(12, 6), sharey=True)
    for ax, (tank, samples) in zip(axes.flatten(), reactor.sort_values("date").groupby("tank")):
        table.loc[samples.index].set_axis(samples["date"], axis=0).plot(
            kind="bar", stacked=True, ax=ax, color=COLORS, width=0.8, edgecolor="none", legend=False)
        ax.set_title(tank)
        ax.set_xlabel("")
        ax.set_ylabel("Relative abundance")
        ax.set_xticklabels(samples["date"], rotation=45, ha="right")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(1.18, 0.95), ncol=1)
    plt.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA, help="Directory with the plant tables.")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures", help="Output directory for figures.")
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)

    plt.style.use(["science", "no-latex"])
    plt.rcParams.update({"figure.dpi": 600, **PDF_FONT_SETTINGS})
    genus, _ = read_plant("Werdhoelzli", args.data_dir)
    figures = {"Bar_raw_W": plot_werdhoelzli(genus)}
    figures["Bar_raw_U2"] = plot_uster(*read_plant("Uster", args.data_dir))
    for name, figure in figures.items():
        save_pdf(figure, args.figures, name, dpi=600, bbox_inches="tight")
    print(f"Wrote {', '.join(f'{name}.pdf' for name in figures)} to {args.figures}")


if __name__ == "__main__":
    main()
