import logging

import matplotlib.pyplot as plt

# Embed the fonts as TrueType (font type 42) instead of Type 3 outlines.
PDF_FONT_SETTINGS = {"pdf.fonttype": 42}

# Embedding a font makes fontTools warn about the dates stored in Matplotlib's own font files.
logging.getLogger("fontTools").setLevel(logging.ERROR)


# File name (without ".pdf") of every figure and its place in the manuscript.
MANUSCRIPT_FIGURES = {
    "rescaled_RSS": "Fig. 1",
    "simplex_W_continuous_log_4A": "Fig. 2a",
    "simplex_U_continuous_log_3A": "Fig. 2b",
    "ts_W_4A": "Fig. 3a",
    "ts_U_3A": "Fig. 3b",
    "heatmap_W_4A": "Fig. 4a",
    "heatmap_U_3A": "Fig. 4b",
    "quantile_regression": "Fig. 5",
    "Bar_raw_W": "Supplementary Fig. 1",
    "Bar_raw_U2": "Supplementary Fig. 2",
}


def save_pdf(figure, folder, name, **options):
    """Save ``figure`` as ``<folder>/<name>.pdf`` and close it.

    The file carries no creation date, so the same environment writes the same file on every run.
    Lines, markers and text are stored as vector graphics; ``dpi`` in ``options`` sets the
    resolution of embedded images such as the heatmap cells.
    """
    path = folder / f"{name}.pdf"
    figure.savefig(path, format="pdf", metadata={"CreationDate": None}, **options)
    plt.close(figure)
    return path
