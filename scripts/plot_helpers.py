import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, SymLogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def _archetype_prefix(archetype_prefix: str = 'A') -> str:
    prefix = 'A' if archetype_prefix is None else str(archetype_prefix).strip()
    return prefix or 'A'


def _archetype_labels(n_archetypes: int, archetype_prefix: str = 'A') -> list[str]:
    prefix = _archetype_prefix(archetype_prefix)
    return [f'{prefix}{i+1}' for i in range(n_archetypes)]


def _archetype_labels_long_default(n_archetypes: int, archetype_prefix: str = 'A') -> list[str]:
    prefix = _archetype_prefix(archetype_prefix)
    if prefix == 'A':
        return [f'Archetype {i+1}' for i in range(n_archetypes)]
    return _archetype_labels(n_archetypes, prefix)


def _archetype_colors(n_archetypes: int, colors=None) -> list[str]:
    """Bar colors of the archetypes: ``colors`` if given, else blue, green, orange and pink."""
    if colors is None:
        colors = ['#0072B2', '#009E73', '#D55E00', '#CC79A7'][:n_archetypes]
    if len(colors) != n_archetypes:
        raise ValueError(f"Expected {n_archetypes} archetype colors, got {len(colors)}.")
    return list(colors)


def _set_colorbar_ticks(cbar, ticks) -> None:
    """Label the colorbar at ``ticks`` with plain numbers instead of the default powers of ten."""
    if ticks is not None:
        cbar.set_ticks(list(ticks), labels=[f'{tick:g}' for tick in ticks])
        cbar.minorticks_off()


# The two simplex figures (Fig. 2a and 2b) share one canvas and one colorbar position, so that the
# colorbars, fonts and markers have the same size when both panels are placed at the same width.
# All values are in inches; the positions are left, bottom, width, height on the canvas.
SIMPLEX_FIGSIZE = (5.3, 3.8)
SIMPLEX_COLORBAR_AXES = (4.64, 0.40, 0.14, 3.00)
SIMPLEX_COLORBAR_LABEL = 0.26  # distance of the axis label from the colorbar
SIMPLEX4_AXES = (0.435, -0.538, 4.30, 4.30)
SIMPLEX3_AXES = (0.30, 0.095, 4.00, 3.54)
SIMPLEX_FONT_SIZE = 12


def _simplex_axes(fig, position, **options):
    """Add axes at ``position`` (inches) to the canvas of a simplex figure."""
    width, height = fig.get_size_inches()
    left, bottom, axes_width, axes_height = position
    return fig.add_axes((left / width, bottom / height, axes_width / width, axes_height / height), **options)


def _simplex_colorbar(fig, norm, cmap, label, ticks, alpha=0.8):
    """Add the colorbar of a simplex figure at ``SIMPLEX_COLORBAR_AXES``."""
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    cbar = fig.colorbar(mappable, cax=_simplex_axes(fig, SIMPLEX_COLORBAR_AXES), alpha=alpha)
    _set_colorbar_ticks(cbar, ticks)
    cbar.ax.tick_params(labelsize=SIMPLEX_FONT_SIZE)
    cbar.set_label(label, size=SIMPLEX_FONT_SIZE)
    # The same distance at both plants, whatever the width of the tick labels.
    cbar.ax.yaxis.set_label_coords(1 + SIMPLEX_COLORBAR_LABEL / SIMPLEX_COLORBAR_AXES[2], 0.5)
    return cbar


def plot_simplex4_continuous(aa, meta: pd.DataFrame | None = None,
                             sample_index=None,
                             s: int = 50,
                             alpha: float | None = None,
                             col: str = 'EF',
                             cmap: str = 'viridis',
                             vmin: float | None = None,
                             vcenter: float | None = None,
                             vmax: float | None = None,
                             archetype_prefix: str = 'A',
                             log_color: bool = False,
                             linthresh: float | None = None,
                             *,
                             cbar_ticks=None,
                             slice_levels=(0.25, 0.50, 0.75),
                             show: bool = False):
    """Draw the four-archetype simplex with an orthographic projection."""
    coefficients = np.asarray(aa.coefficients_)
    if coefficients.ndim != 2 or coefficients.shape[1] != 4:
        raise ValueError(
            "plot_simplex4_continuous requires aa with 4 archetypes "
            "(coefficients_ with 4 columns)."
        )
    n = coefficients.shape[0]
    if sample_index is not None and len(sample_index) != n:
        raise ValueError(
            "sample_index must contain one entry per row of aa.coefficients_."
        )
    vertex_labels = [f'{archetype_prefix}{k + 1}' for k in range(4)]
    if alpha is None:
        alpha = 0.8

    # Regular tetrahedron; barycentric -> Cartesian coordinates.
    V = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, np.sqrt(3) / 2, 0.0],
        [0.5, np.sqrt(3) / 6, np.sqrt(6) / 3],
    ])
    coords = coefficients @ V
    edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]

    # Align continuous values to coefficient rows.
    if isinstance(meta, pd.DataFrame) and col in meta.columns:
        if sample_index is not None:
            cont = pd.to_numeric(meta[col], errors='coerce').reindex(sample_index)
        elif len(meta) == n:
            cont = pd.to_numeric(meta[col], errors='coerce').reset_index(drop=True)
        else:
            cont = pd.Series(np.full(n, np.nan))
    else:
        cont = pd.Series(np.full(n, np.nan))

    cont_vals = cont.to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(cont_vals)
    if finite.any():
        vmin = float(np.min(cont_vals[finite])) if vmin is None else vmin
        vmax = float(np.max(cont_vals[finite])) if vmax is None else vmax
    else:
        vmin = 0.0 if vmin is None else vmin
        vmax = 1.0 if vmax is None else vmax

    if not (np.isfinite(vmin) and np.isfinite(vmax) and vmin <= vmax):
        raise ValueError("Color limits must be finite and satisfy vmin <= vmax.")

    # Same normalization choices and automatic threshold as the 2-D function.
    if log_color:
        if vcenter is not None:
            raise ValueError("log_color=True cannot be combined with vcenter.")
        if not finite.any():
            raise ValueError(
                f"Logarithmic color normalization requires finite values in {col!r}."
            )
        use_symlog = (
            linthresh is not None
            or vmin <= 0
            or np.any(cont_vals[finite] <= 0)
        )
        if use_symlog:
            if linthresh is None:
                scale = max(abs(vmin), abs(vmax))
                linthresh = 0.01 * scale if scale > 0 else 1.0
            if not (np.isfinite(linthresh) and linthresh > 0):
                raise ValueError("linthresh must be finite and strictly positive.")
            # Allow a colorbar for an all-zero dataset, matching the 2-D plot.
            if vmin == vmax == 0:
                vmax = linthresh
            norm = SymLogNorm(
                linthresh=linthresh, vmin=vmin, vmax=vmax, base=10
            )
        else:
            norm = LogNorm(vmin=vmin, vmax=vmax)
    elif vcenter is not None:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)

    cm = plt.get_cmap(cmap)
    cbar_label = (
        '$N_2O$ Emission Factor (-)' if col.strip().lower() == 'ef' else col
    )

    levels = np.asarray(slice_levels, dtype=float)
    if levels.ndim != 1 or not np.all((levels > 0) & (levels < 1)):
        raise ValueError("slice_levels must be a sequence of fractions between 0 and 1.")

    fig = plt.figure(figsize=SIMPLEX_FIGSIZE)
    ax = _simplex_axes(fig, SIMPLEX4_AXES, projection='3d', proj_type='ortho')
    ax.view_init(elev=26, azim=-50)
    center = V.mean(axis=0)
    radius = np.linalg.norm(V - center, axis=1).max()
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1), zoom=1.37)

    # A fixed coefficient leaves a triangle parallel to its opposite face.
    levels = np.unique(levels)
    for apex_index, apex in enumerate(V):
        face = V[np.arange(len(V)) != apex_index]
        closed_face = face[[0, 1, 2, 0]]
        for fraction in levels:
            triangle = (1 - fraction) * closed_face + fraction * apex
            ax.plot(
                *triangle.T, color='0.76', linewidth=0.55, linestyle='--', zorder=1,
            )

    for i, j in edges:
        ax.plot(
            V[[i, j], 0], V[[i, j], 1], V[[i, j], 2],
            color='black', linewidth=1.2, zorder=2,
        )

    if finite.any():
        ax.scatter(
            coords[finite, 0], coords[finite, 1], coords[finite, 2],
            s=s, alpha=alpha, c=cont_vals[finite], cmap=cm,
            norm=norm, depthshade=False, edgecolors='none', label='Samples',
        )
        _simplex_colorbar(fig, norm, cm, cbar_label, cbar_ticks, alpha=alpha)

    if (~finite).any():
        ax.scatter(
            coords[~finite, 0], coords[~finite, 1], coords[~finite, 2],
            s=s, alpha=alpha, depthshade=False, color='lightgrey',
            label=f'{col} missing',
        )

    label_positions = V + 0.13 * (V - center)
    label_alignments = [('right', 'center'), ('center', 'top'),
                        ('left', 'center'), ('center', 'bottom')]
    for position, label, (ha, va) in zip(label_positions, vertex_labels, label_alignments):
        ax.text(
            *position, label, ha=ha, va=va, fontsize=15, fontweight='bold', zorder=5,
        )

    ax.axis('off')
    if show:
        plt.show()


    return fig


def plot_simplex_continuous_by_reactors(aa, meta,
                                        sample_index=None,
                                        levels: int = 5,
                                        tick_size: int = 12,
                                        col: str = 'EF',
                                        cmap: str = 'viridis',
                                        vmin: float | None = None,
                                        vcenter: float | None = None,
                                        vmax: float | None = None,
                                        archetype_prefix: str = 'A',
                                        log_color: bool = False,
                                        linthresh: float | None = None,
                                        cbar_ticks=None):
    """
    Plot samples in a 2-D simplex (equilateral triangle) for *three* archetypes,
    colored by a continuous variable, with different markers for reactors.
    Reactor labels are the sample-index prefixes before the first underscore.
    Markers follow the same sorted group order and cycle as
    ``plot_simplex_by_reactors``.

    Parameters
    ----------
    aa : fitted AA object
        Must have attribute ``coefficients_`` with shape (n_samples, 3).
    meta : pandas.DataFrame
        Contains the continuous variable and sample IDs in its index.
        Rows must match the coefficient order unless sample_index is given.
        Missing or non-finite continuous values are plotted in light grey.
    sample_index : array-like, optional
        Sample IDs in coefficient-row order, with one ID per coefficient row.
        Used to align metadata and derive reactor markers; does not subset
        coefficients. If None, use meta.index when its length matches,
        otherwise a positional index, as in plot_simplex_by_reactors.
    levels : int, default=5
        Number of levels for the interior grid.
    tick_size : int, default=12
        Font size for tick labels.
    col : str, default='EF'
        Column name in `meta` DataFrame for the continuous variable.
    cmap : str, default='viridis'
        Colormap for the continuous variable.
    vmin : float | None, default=None
        Minimum value for the colormap.
    vcenter : float | None, default=None
        Center value for the colormap.
    vmax : float | None, default=None
        Maximum value for the colormap.
    archetype_prefix : str, default='A'
        Prefix used for archetype labels on the plot (e.g. 'W' or 'U').
    log_color : bool, default=False
        Use LogNorm for positive values and limits, or SymLogNorm if any
        finite value or the lower color limit is zero or negative.
        Specifying linthresh also selects SymLogNorm.
        Missing values remain grey. Cannot be combined with vcenter.
        Colorbar values retain their original units; no values are shifted,
        clipped to zero, or removed to accommodate logarithmic scaling.
    linthresh : float | None, default=None
        Positive threshold, in the units of col, for the linear region
        [-linthresh, linthresh] of SymLogNorm. Outside this region colors
        are logarithmically scaled. If needed but not specified, use 1%
        of the largest absolute color limit (1.0 for all-zero limits).
        This automatic choice is a display setting, not a detection limit.
        Set the same linthresh, vmin and vmax for comparable color scales
        across plants. Used only when log_color=True.
    """

    coefficients = aa.coefficients_
    n = coefficients.shape[0]
    if sample_index is not None:
        sample_index = pd.Index(sample_index)
        if len(sample_index) != n:
            raise ValueError("sample_index must have one entry per coefficient row.")

    # vertices of an equilateral triangle (simplex)
    v0 = np.array([0.0, 0.0])
    v1 = np.array([1.0, 0.0])
    v2 = np.array([0.5, np.sqrt(3) / 2])

    # helper: barycentric → Cartesian
    def bary(a1, a2, a3):
        return a1 * v0 + a2 * v1 + a3 * v2

    coords = coefficients @ np.vstack([v0, v1, v2])
    x, y = coords[:, 0], coords[:, 1]

    # continuous values aligned to samples
    if isinstance(meta, pd.DataFrame) and (col in meta.columns):
        if sample_index is not None:
            cont = pd.to_numeric(meta[col], errors='coerce').reindex(sample_index)
        elif len(meta) == n:
            cont = pd.to_numeric(meta[col], errors='coerce').reset_index(drop=True)
        else:
            cont = pd.Series([np.nan] * n)
    else:
        cont = pd.Series([np.nan] * n)

    cont_vals = cont.to_numpy(dtype=float)
    finite = np.isfinite(cont_vals)
    if finite.any():
        if vmin is None:
            vmin = float(np.min(cont_vals[finite]))
        if vmax is None:
            vmax = float(np.max(cont_vals[finite]))
    else:
        vmin = 0.0 if vmin is None else vmin
        vmax = 1.0 if vmax is None else vmax

    if log_color:
        if vcenter is not None:
            raise ValueError("log_color=True cannot be combined with vcenter.")
        if not finite.any():
            raise ValueError(
                f"Logarithmic color normalization requires finite values in {col!r}."
            )
        if not (np.isfinite(vmin) and np.isfinite(vmax) and vmin <= vmax):
            raise ValueError(
                "Color limits must be finite and satisfy vmin <= vmax."
            )
        use_symlog = (
            linthresh is not None
            or vmin <= 0
            or np.any(cont_vals[finite] <= 0)
        )
        if use_symlog:
            if linthresh is None:
                scale = max(abs(vmin), abs(vmax))
                linthresh = 0.01 * scale if scale > 0 else 1.0
            if not (np.isfinite(linthresh) and linthresh > 0):
                raise ValueError("linthresh must be finite and strictly positive.")
            # A nonzero range lets the colorbar display an all-zero dataset.
            if vmin == vmax == 0:
                vmax = linthresh
            norm = SymLogNorm(
                linthresh=linthresh, vmin=vmin, vmax=vmax, base=10
            )
        else:
            norm = LogNorm(vmin=vmin, vmax=vmax)
    elif vcenter is not None:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)
    cm = plt.get_cmap(cmap)

    # Marker groups use the same sample order as the continuous values.
    if sample_index is not None:
        idx_for_groups = sample_index
    elif isinstance(meta, pd.DataFrame) and len(meta) == n:
        idx_for_groups = meta.index
    else:
        idx_for_groups = pd.RangeIndex(n)

    groups_series = pd.Index(idx_for_groups).astype(str).to_series(index=np.arange(n))
    groups_series = groups_series.str.split('_', n=1, expand=False).str[0]
    groups_arr = groups_series.fillna('Unknown').astype(str).to_numpy()
    group_names = np.unique(groups_arr)
    marker_cycle = [
        'o', 's', '^', 'D', 'P', 'X', 'v', '<', '>', 'h', 'H', 'd', 'p'
    ]
    group_to_marker = {
        name: marker_cycle[i % len(marker_cycle)] for i, name in enumerate(group_names)
    }

    # plot
    fig = plt.figure(figsize=SIMPLEX_FIGSIZE)
    ax = _simplex_axes(fig, SIMPLEX3_AXES)

    # Share the color normalization across all reactor-specific scatters.
    for g in group_names:
        mask = (groups_arr == g) & finite
        if np.any(mask):
            ax.scatter(
                x[mask], y[mask], c=cont_vals[mask],
                cmap=cm, norm=norm,
                marker=group_to_marker[g],
                s=50, alpha=0.8, edgecolor='none',
            )

        # Missing continuous values retain their reactor marker.
        missing_mask = (groups_arr == g) & ~finite
        if np.any(missing_mask):
            ax.scatter(
                x[missing_mask], y[missing_mask],
                marker=group_to_marker[g],
                s=50, alpha=0.6, color='lightgrey',
            )

    # simplex outline
    for p, q in [(v0, v1), (v1, v2), (v2, v0)]:
        ax.plot([p[0], q[0]], [p[1], q[1]], lw=1.2, color="black")

    # interior grid
    for i in range(1, levels):
        f = i / levels
        ax.plot(*zip(*[bary(f, 1 - f, 0), bary(f, 0, 1 - f)]), lw=0.5, color="gray", alpha=0.4)
        ax.plot(*zip(*[bary(0, f, 1 - f), bary(1 - f, f, 0)]), lw=0.5, color="gray", alpha=0.4)
        ax.plot(*zip(*[bary(1 - f, 0, f), bary(0, 1 - f, f)]), lw=0.5, color="gray", alpha=0.4)

    fmt = lambda k: f"{int(100 * k / levels)}%"

    # edge tick labels
    for i in range(levels + 1):
        p = bary(i / levels, 1 - i / levels, 0)
        ax.text(p[0], p[1] - 0.035, fmt(i), ha="center", va="top", fontsize=tick_size)
    for i in range(levels + 1):
        p = bary(0, 1 - i / levels, i / levels)
        ax.text(p[0] + 0.035, p[1], fmt(levels - i), ha="left", va="center", fontsize=tick_size)
    for i in range(levels + 1):
        p = bary(1 - i / levels, 0, i / levels)
        ax.text(p[0] - 0.035, p[1], fmt(i), ha="right", va="center", fontsize=tick_size)

    # vertex labels
    labels = _archetype_labels(3, archetype_prefix)
    ax.text(v0[0] - 0.15, v0[1] - 0.08, labels[0], fontsize=15, fontweight='bold')
    ax.text(v1[0] + 0.05, v1[1] - 0.08, labels[1], fontsize=15, fontweight='bold')
    ax.text(v2[0], v2[1] + 0.05, labels[2], ha="center", fontsize=15, fontweight='bold')

    # formatting + colorbar
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.08, v2[1] + 0.08)
    ax.axis("off")

    # An independent mappable also supports an entirely missing column.
    cbar_label = '$N_2O$ Emission Factor (-)' if col.strip().lower() == 'ef' else col
    _simplex_colorbar(fig, norm, cm, cbar_label, cbar_ticks)

    group_handles = [
        Line2D(
            [0], [0], marker=group_to_marker[g],
            color='grey', markerfacecolor='grey', markeredgecolor='k',
            linestyle='None', markersize=7, label=str(g),
        )
        for g in group_names
    ]
    if (~finite).any():
        group_handles.append(Patch(facecolor='lightgrey', label=f'{col} missing'))
    if group_handles:
        ax.legend(
            handles=group_handles,
            loc='upper right', bbox_to_anchor=(1.0, 1.05),
            frameon=False, fontsize=10,
        )

    return fig


def plot_stack_bar_emission(aa, meta, archetype_prefix: str = 'A', colors=None):
    """
    Plot stacked bar chart of archetype compositions over time.

    Parameters
    ----------
    aa : fitted AA object
        Must have attribute ``coefficients_`` with shape (n_samples, n_archetypes).
    meta : pandas.DataFrame
        Metadata table. Must contain the column ``'Emission Factor (%)'``.
    archetype_prefix : str, default='A'
        Prefix used for archetype labels on the plot (e.g. 'W' or 'U').
    colors : sequence of colors, optional
        One bar color per archetype, in the order of the archetypes.
    """

    # Build dataframe
    a_cols = [f'A{k+1}' for k in range(aa.n_archetypes)]
    a_labels = _archetype_labels(aa.n_archetypes, archetype_prefix)
    archetype_label_map = dict(zip(a_cols, a_labels))
    alpha_df = pd.DataFrame(aa.coefficients_, columns=a_cols)
    alpha_df['Emission Factor (%)'] = pd.to_numeric(meta['Emission Factor (%)'], errors='coerce').values
    alpha_df['Date'] = meta.index.strftime('%Y-%m-%d')

    # Bars
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = _archetype_colors(len(a_cols), colors)
    alpha_df.set_index('Date')[a_cols].rename(columns=archetype_label_map).plot(
        kind='bar', stacked=True, ax=ax, color=colors)
    ax.set_ylabel('Archetype Composition')

    # Line on secondary y
    ax2 = ax.twinx()
    x = np.arange(len(alpha_df))  # bar centers
    ax2.plot(x, alpha_df['Emission Factor (%)'], marker='o', color='k', markersize=3, linewidth=1,
            label='Emission Factor (%)', zorder=5)
    ax2.set_ylabel('$N_2O$ Emission Factor (%)')
    ax2.set_xlim(ax.get_xlim())

    # Legend outside (top-right), combining bars + line
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2,
                    loc='upper left', bbox_to_anchor=(1.08, 1.0),
                    frameon=False)

    # X-ticks at 45°
    ax.set_xlabel('')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)

    fig.tight_layout()
    return fig


def plot_stack_bar_by_reactors(aa, meta: pd.DataFrame,
                               sample_index: pd.Index | None = None,
                               emission_col: str = 'Emission Factor (%)',
                               meta_key: str | None = None,
                               ncols: int = 2,
                               date_fmt: str = '%Y-%m-%d',
                               fontsize: int = 15,
                               archetype_prefix: str = 'A',
                               colors=None):
    """Plot archetype weights and emission factors separately for each reactor.

    ``colors`` gives one bar color per archetype, in the order of the archetypes.
    """
    # Archetype weights
    k = int(getattr(aa, 'n_archetypes', getattr(aa, 'n_components', None) or aa.coefficients_.shape[1]))
    a_cols = [f'A{i+1}' for i in range(k)]
    a_labels = _archetype_labels(k, archetype_prefix)
    archetype_label_map = dict(zip(a_cols, a_labels))
    alpha_df = pd.DataFrame(aa.coefficients_, columns=a_cols)
    n = len(alpha_df)

    # Robust alignment of `meta`
    if not isinstance(meta, pd.DataFrame):
        m = pd.DataFrame(index=range(n))
        meta_index_for_groups = pd.Index(range(n))
    else:
        meta_local = meta.copy()
        if meta_key is not None and meta_key in meta_local.columns:
            meta_local = meta_local.set_index(meta_key)
        if not meta_local.index.is_unique:
            meta_local = meta_local[~meta_local.index.duplicated(keep='first')]

        if sample_index is not None:
            idx = pd.Index(sample_index)
            m = meta_local.reindex(idx)
            if (m.shape[0] == len(idx)) and (m.isna().all().all()):
                m = (meta_local.rename_axis('key').reset_index()
                               .assign(key=lambda d: d['key'].astype(str))
                               .set_index('key')
                               .reindex(idx.astype(str)))
                m.index = idx
            meta_index_for_groups = idx
        elif len(meta_local) == n:
            m = meta_local.reset_index(drop=True)
            meta_index_for_groups = meta_local.index
        else:
            m = pd.DataFrame(index=range(n))
            meta_index_for_groups = pd.Index(range(n))

    # Derive prefix (group) and suffix (time token) from index
    def _split_index(idx):
        s = pd.Index(idx).astype(str).to_series(index=idx)
        parts = s.str.split('_', n=1, expand=True)
        if isinstance(parts, pd.DataFrame) and parts.shape[1] == 2:
            prefix = parts.iloc[:, 0]
            suffix = parts.iloc[:, 1]
        else:
            prefix = s
            suffix = pd.Series([None]*len(s), index=s.index)
        return prefix, suffix

    prefix_ser, suffix_ser = _split_index(meta_index_for_groups)
    # Align to n rows
    if len(prefix_ser) != n:
        prefix_ser = pd.Series(['Unknown'] * n)
        suffix_ser = pd.Series([None] * n)
    groups = prefix_ser.reset_index(drop=True).fillna('Unknown').astype(str)

    # Build dates/labels and sort keys
    # Try parsing suffix as datetime first
    dt_from_suffix = pd.to_datetime(suffix_ser.reset_index(drop=True), errors='coerce')
    if dt_from_suffix.notna().any():
        order_key = dt_from_suffix
        date_labels = dt_from_suffix.dt.strftime(date_fmt).fillna(suffix_ser.astype(str)).to_list()
    else:
        # Fall back to parsing the whole label or positional order
        if sample_index is not None:
            idx_try = pd.Index(sample_index)
        elif isinstance(meta, pd.DataFrame) and len(meta) == n:
            idx_try = pd.Index(meta.index)
        else:
            idx_try = pd.Index(range(n))
        dt = pd.to_datetime(idx_try, errors='coerce')
        if dt.notna().any():
            order_key = dt
            date_labels = dt.strftime(date_fmt).to_list()
        else:
            order_key = pd.RangeIndex(start=0, stop=n)
            date_labels = idx_try.astype(str).to_list()

    # Combine working frame
    df = alpha_df.copy()
    df['Emission'] = pd.to_numeric(m.get(emission_col, pd.Series([np.nan]*n, index=df.index)), errors='coerce').values
    df['Date'] = date_labels
    df['__order__'] = order_key.values
    df['Group'] = groups.values

    # Global y-limits
    # Primary axis (stacked composition)
    primary_ylim = (0.0, 1.0)

    # Secondary axis (emission)
    ef_all = pd.to_numeric(df['Emission'], errors='coerce').to_numpy(dtype=float)
    finite_ef = np.isfinite(ef_all)
    if finite_ef.any():
        ef_min = float(np.min(ef_all[finite_ef]))
        ef_max = float(np.max(ef_all[finite_ef]))
        pad = (ef_max - ef_min) * 0.05 if ef_max > ef_min else (0.05 * (abs(ef_max) if ef_max != 0 else 1.0))
        ef_ylim = (ef_min - pad, ef_max + pad)
    else:
        ef_ylim = (0.0, 1.0)

    # Prepare subplots
    group_names = sorted(pd.unique(df['Group'].astype(str)))
    G = len(group_names)
    if G == 0:
        raise ValueError("No groups could be derived from `meta` index prefixes.")
    ncols_eff = max(1, min(int(ncols), G))
    nrows = int(np.ceil(G / ncols_eff))
    # dynamic fig size
    width_per_col = 6.0
    height_per_row = 4.0
    fig, axes = plt.subplots(nrows, ncols_eff, figsize=(width_per_col*ncols_eff, height_per_row*nrows), squeeze=False, sharey=True)

    # one left and one right y-axis per row
    axes2_grid = [[None for _ in range(ncols_eff)] for _ in range(nrows)]
    axes_used_grid = [[False for _ in range(ncols_eff)] for _ in range(nrows)]

    colors = _archetype_colors(k, colors)

    first_handles = None
    first_labels = None

    for gi, gname in enumerate(group_names):
        r, c = divmod(gi, ncols_eff)
        ax = axes[r, c]
        sub = (df.loc[df['Group'] == gname]
                 .sort_values('__order__', kind='mergesort')
                 .reset_index(drop=True))
        if sub.empty:
            ax.set_axis_off()
            continue

        # Bars
        sub_plot = sub.set_index('Date')[a_cols].rename(columns=archetype_label_map)
        sub_plot.plot(kind='bar', stacked=True, ax=ax,
                      color=colors,
                      width=0.6, legend=False)
        ax.set_title(str(gname), fontsize=fontsize)
        ax.set_ylabel('Archetype Composition', fontsize=fontsize)

        # Secondary emission line
        ax2 = ax.twinx()
        x = np.arange(len(sub))
        emission_vals = sub['Emission'].to_numpy(dtype=float)
        if np.isfinite(emission_vals).any():
            ax2.plot(x, emission_vals, marker='o', color='k', markersize=5, linewidth=1.5, label=emission_col, zorder=5)
        # Defer right y-axis label to a single panel per row
        ax2.set_ylabel('')
        ax2.set_xlim(ax.get_xlim())
        ax.tick_params(axis='both', labelsize=fontsize)
        ax2.tick_params(axis='y', labelsize=fontsize)
        # Enforce shared/identical y-axes
        ax.set_ylim(*primary_ylim)
        ax2.set_ylim(*ef_ylim)
        # Record that this (row, col) is used and store its secondary axis
        axes2_grid[r][c] = ax2
        axes_used_grid[r][c] = True

        # x tick labels
        ax.set_xlabel('')
        for tick in ax.get_xticklabels():
            tick.set_rotation(45)
            tick.set_horizontalalignment('right')
            tick.set_fontsize(fontsize)

        # Capture handles/labels once for global legend
        if first_handles is None:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            first_handles, first_labels = (h1 + h2, l1 + l2)

    for r in range(nrows):
        used_cols = [c for c in range(ncols_eff) if axes_used_grid[r][c]]
        if not used_cols:
            continue
        first_c = min(used_cols)
        last_c  = max(used_cols)
        for c in used_cols:
            ax = axes[r, c]
            # Left y-axis labels only on the first used column in this row
            ax.set_ylabel('Archetype Composition' if c == first_c else '', fontsize=fontsize)
            ax.tick_params(labelleft=(c == first_c), labelsize=fontsize)

            # Right y-axis labels only on the last used column in this row
            ax2 = axes2_grid[r][c]
            if ax2 is not None:
                if c == last_c:
                    ax2.set_ylabel('$N_2O$ Emission Factor (%)', fontsize=fontsize)
                    ax2.tick_params(labelright=True, labelsize=fontsize)
                    ax2.spines['right'].set_visible(True)
                else:
                    ax2.set_ylabel('')
                    ax2.tick_params(labelright=False, labelsize=fontsize)
                    ax2.spines['right'].set_visible(False)

    # Hide any unused axes
    for gi in range(G, nrows*ncols_eff):
        r, c = divmod(gi, ncols_eff)
        axes[r, c].set_axis_off()

    # Global legend outside top-right
    if first_handles:
        fig.legend(first_handles, first_labels,
                   loc='upper left', bbox_to_anchor=(1.0, 1.0),
                   frameon=False, fontsize=fontsize)

    fig.tight_layout()
    return fig


def plot_archetype_profiles_heatmap(X, aa, figsize=None, archetype_prefix="A"):
    """Plot the 20 most abundant genera across the fitted archetypes on a log10 scale."""
    n_archetypes = aa.n_archetypes
    fontsize = 15
    top_n = min(20, X.shape[1])

    A = aa.archetypes_  # shape (k, p)

    # Choose top-N genera by mean abundance across archetypes
    mean_abund = A.mean(axis=0)
    idx = np.argsort(mean_abund)[::-1][:top_n]

    # Clean labels (strip g__ prefix)
    labels = X.columns.to_numpy()[idx]
    labels = np.array([s[3:] if isinstance(s, str) and s.startswith('g__') else s for s in labels])

    # Heatmap matrix: rows = genera, cols = archetypes
    Hvals = A[:, idx].T  # (top_n, k)

    Hvals = np.log10(np.clip(Hvals, 1e-12, None))

    # DataFrame for downstream use
    colnames = _archetype_labels_long_default(n_archetypes, archetype_prefix)
    H = pd.DataFrame(Hvals, index=labels, columns=colnames)

    # Figure size heuristic
    if figsize is None:
        width = max(4.0, 1.0 + 1.0 * n_archetypes)
        height = max(3.0, 1.6 + 0.23 * top_n)
        figsize = (width, height)

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(H.values, aspect='auto', interpolation='nearest', cmap="viridis")

    # Ticks/labels
    ax.set_xticks(np.arange(n_archetypes))
    ax.set_xticklabels(colnames, fontsize=fontsize)

    ax.set_yticks(np.arange(top_n))
    ax.set_yticklabels(H.index.tolist(), fontsize=fontsize, fontstyle='italic')

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cbar.set_label('log(Abundance)', fontsize=fontsize)
    cbar.ax.tick_params(labelsize=max(6, fontsize - 1))

    plt.tight_layout()
    return fig
