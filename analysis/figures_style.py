"""House style and cartographic furniture for Paper 01.

Adheres to Nature Cities / Elsevier Q1 cartographic and visual standards:
- Strictly unified 4-5 color palette:
  * Soft Gri / Slate Neutral (#CBD5E1, #94A3B8)
  * Yavruagzi / Warm Terracotta Peach (#FAD2C7, #EE937C, #E06D53)
  * Kirmizi / Soft Brick Crimson (#C84B5B)
  * Deep Charcoal Slate / Ink (#2C3E50)
  * Harmonious Petrol Teal Accent (#2A9D8F)
- Cartographic furniture matching PhD dissertation standard:
  * Two-segment alternating scale bar with bold tick annotations.
  * Sleek 4-point kite North arrow with bold 'N'.
  * Protective white backing card preventing geometry clashing.
- Discrete choropleth classification discipline (no uncalibrated continuous ramps).
- Standardized rounded panel tags: (a), (b), (c)...
"""
from __future__ import annotations

import math
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Polygon, Rectangle
import numpy as np

# =============================================================================
# COLOR DISCIPLINE & MASTER PALETTE (4-5 HARMONIOUS COLORS)
# =============================================================================

INK = "#2C3E50"              # Deep Charcoal Slate
INK_SOFT = "#475569"         # Muted Slate Grey
INK_FAINT = "#94A3B8"        # Soft Slate Grey
SURFACE = "#FFFFFF"          # Pure White
LAND = "#FFFFFF"             # Crisp Pure White Canvas (No tinted backgrounds)
EDGE = "#CBD5E1"             # Subdued Slate Border
SEA = "#E2E8F0"              # Coastal Water Tone
GRID = "#E2E8F0"             # Background Grid Lines

# Primary Semantics
COLOR_SLATE = "#94A3B8"      # Soft Gri / Neutral
COLOR_SLATE_LIGHT = "#CBD5E1"
COLOR_PEACH_PALE = "#FAD2C7" # Pale Soft Yavruagzi
COLOR_PEACH = "#EE937C"      # True Pastel Yavruagzi
COLOR_TERRACOTTA = "#E06D53" # Warm Terracotta Yavruagzi
COLOR_CRIMSON = "#C84B5B"    # Soft Brick Crimson
COLOR_TEAL = "#2A9D8F"       # Petrol Teal (Ground Truth / Field Audit)

# Discrete Vulnerability Classification (5 Classes)
# Class 0: Very Low (< 0.40)      -> Soft Slate Grey
# Class 1: Low (0.40 - 0.46)       -> Pale Soft Yavruagzi
# Class 2: Moderate (0.46 - 0.52)  -> Pastel Yavruagzi
# Class 3: High (0.52 - 0.58)      -> Warm Terracotta
# Class 4: Very High (>= 0.58)     -> Soft Brick Crimson
VULN_BINS = [0.40, 0.46, 0.52, 0.58]
VULN_COLORS = [
    COLOR_SLATE_LIGHT,  # #CBD5E1
    COLOR_PEACH_PALE,   # #FAD2C7
    COLOR_PEACH,        # #EE937C
    COLOR_TERRACOTTA,   # #E06D53
    COLOR_CRIMSON,      # #C84B5B
]
VULN_LABELS = [
    "< 0.40 (Very Low)",
    "0.40 – 0.46 (Low)",
    "0.46 – 0.52 (Moderate)",
    "0.52 – 0.58 (High)",
    "≥ 0.58 (Very High)",
]
CMAP_VULN_DISCRETE = ListedColormap(VULN_COLORS, name="vuln_discrete_5")

# Categorical Decision Classes (Strictly mapped to Master Palette)
DECISION_COLORS = {
    "robust priority": COLOR_CRIMSON,             # #C84B5B - Soft Brick Crimson
    "method-dependent priority": COLOR_PEACH,      # #EE937C - Pastel Yavruagzi
    "hidden weakness": COLOR_TERRACOTTA,          # #E06D53 - Warm Terracotta
    "insufficient evidence": COLOR_SLATE,         # #94A3B8 - Medium Slate
    "not priority": COLOR_SLATE_LIGHT,            # #CBD5E1 - Light Slate
}

DECISION_LABELS = {
    "robust priority": "Robust Priority (Agreement >= 3)",
    "method-dependent priority": "Method-Dependent (1-2 methods)",
    "hidden weakness": "Concealed Weakness (Additive mask)",
    "insufficient evidence": "High Uncertainty (Ensemble spread)",
    "not priority": "Baseline Non-Priority",
}

# Urban Fabric Classes
FABRIC_COLORS = {
    "Compact low-rise": COLOR_TEAL,        # Petrol Teal
    "Compact high-rise": INK,              # Deep Slate
    "Irregular low-rise": COLOR_PEACH,     # Yavruagzi
    "Irregular high-rise": COLOR_CRIMSON,  # Crimson
}

# Continuous ramps (where continuous display is analytically essential)
RAMP_VULNERABILITY = LinearSegmentedColormap.from_list(
    "vuln_ramp", [COLOR_SLATE_LIGHT, COLOR_PEACH_PALE, COLOR_PEACH, COLOR_TERRACOTTA, COLOR_CRIMSON]
)
RAMP_COMPENSATION = LinearSegmentedColormap.from_list(
    "comp_ramp", [COLOR_SLATE_LIGHT, "#B8DEC8", COLOR_TEAL, "#1B6B62"]
)
RAMP_WEAKLINK = LinearSegmentedColormap.from_list(
    "weak_ramp", [COLOR_SLATE_LIGHT, COLOR_PEACH_PALE, COLOR_CRIMSON, "#781D28"]
)
RAMP_PROBABILITY = LinearSegmentedColormap.from_list(
    "prob_ramp", [COLOR_SLATE_LIGHT, "#80B9C8", COLOR_TEAL, INK]
)

# Unified Bivariate 3x3 Palette
BIVARIATE = {
    ("Low", "Low"):   "#E2E8F0", ("Low", "Mid"):   COLOR_SLATE,      ("Low", "High"):   INK,
    ("Mid", "Low"):   COLOR_PEACH_PALE, ("Mid", "Mid"): COLOR_PEACH, ("Mid", "High"):   COLOR_TERRACOTTA,
    ("High", "Low"):  COLOR_TERRACOTTA, ("High", "Mid"): COLOR_CRIMSON, ("High", "High"): "#6B1D28",
}


def apply_style() -> None:
    """Apply print-ready publication styling (Q1 standard)."""
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelsize": 7.5,
        "axes.labelcolor": INK_SOFT,
        "axes.edgecolor": EDGE,
        "axes.linewidth": 0.6,
        "axes.facecolor": SURFACE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# =============================================================================
# CARTOGRAPHIC FURNITURE (MATCHING PhD DISSERTATION QUALITY)
# =============================================================================

PANEL_TAG_BBOX = None


def panel_tag(
    ax: plt.Axes,
    letter: str,
    title: str = "",
    *,
    loc: str = "left",
    x: float = 0.015,
    y: float = 0.98,
    inside: bool = True,
    fontsize: float = 8.5,
) -> None:
    """Standardized publication panel badge (e.g. (a), (b)).
    
    Renders clean, unboxed bold text conforming to publication standard:
    Zero frames/boxes around panel tags, perfect alignment.
    """
    tag_str = f"({letter.lower()})"
    if title:
        tag_str = f"{tag_str}  {title}"

    if inside:
        ax.text(
            x,
            y,
            tag_str,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=fontsize,
            fontweight="bold",
            color=INK,
            zorder=60,
        )
    else:
        ax.set_title(
            tag_str,
            loc=loc,
            pad=4,
            fontsize=fontsize,
            fontweight="bold",
            color=INK,
        )


def add_north_arrow(
    ax: plt.Axes,
    cx: float,
    y_base: float,
    size_m: float = 110.0,
    *,
    two_tone: bool = True,
    color: str = INK,
    zorder: int = 50,
) -> None:
    """Authentic 30°-30°-120° publication-grade cartographic North arrow:
    - Apex half-angle is exactly 30° (total apex angle = 60°, slope = sqrt(3) = tan(60°)).
    - Half-width W = H * tan(30°) = H / sqrt(3) ≈ 0.577 * H (proportional, zero lateral compression).
    - Inner notch at y_base + H / 3 forms an exact 120° notch angle (each notch edge slopes at 30° from horizontal).
    - Corner angle between outer edge and notch edge is exactly 30°.
    - Two-tone styling: left half filled in dark ink, right half white with crisp dark outline.
    - Bold 'N' placed above apex.
    """
    H = size_m
    W = H * np.tan(np.radians(30.0))  # H / sqrt(3) ≈ 0.57735 * H
    apex_y = y_base + H
    notch_y = y_base + H / 3.0  # exactly 30° notch edge slope, 120° notch angle

    if two_tone:
        poly_l = Polygon(
            [[cx, apex_y], [cx - W, y_base], [cx, notch_y]],
            closed=True, facecolor=color, edgecolor=color, linewidth=1.0, zorder=zorder
        )
        poly_r = Polygon(
            [[cx, apex_y], [cx + W, y_base], [cx, notch_y]],
            closed=True, facecolor="white", edgecolor=color, linewidth=1.0, zorder=zorder
        )
        ax.add_patch(poly_l)
        ax.add_patch(poly_r)
    else:
        poly = Polygon(
            [[cx, apex_y], [cx - W, y_base], [cx, notch_y], [cx + W, y_base]],
            closed=True, facecolor=color, edgecolor=color, linewidth=1.0, zorder=zorder
        )
        ax.add_patch(poly)

    # Bold 'N' annotation above apex
    ax.text(
        cx, apex_y + H * 0.16, "N",
        ha="center", va="bottom",
        fontsize=8.0, fontweight="bold", color=color,
        zorder=zorder + 1
    )


def add_north_arrow_45(
    ax: plt.Axes,
    cx: float,
    y_base: float,
    size_m: float = 110.0,
    *,
    two_tone: bool = True,
    color: str = INK,
    zorder: int = 50,
) -> None:
    """Alias pointing to standardized publication North arrow."""
    add_north_arrow(ax, cx, y_base, size_m=size_m, two_tone=two_tone, color=color, zorder=zorder)


def add_stepped_scale_bar(
    ax: plt.Axes,
    x_zero: float,
    y_base: float,
    *,
    segment_len_m: float = 250.0,
    left_segments: int = 2,
    right_segments: int = 3,
    step_height_m: float = 25.0,
    unit: str = "m",
    color: str = INK,
    lw: float = 1.2,
    fontsize: float = 5.2,
    sparse_labels: bool = False,
    mid_label: bool = False,
    unit_divisor: float = 1.0,
    zorder: int = 50,
) -> None:
    """Authentic QGIS-style Stepped Line Scale Bar:
    - Alternating elevated and baseline segments connected by vertical step lines.
    - Configurable subdivisions to the left of 0 (e.g. 2 units) and right of 0 (e.g. 3 units).
    - Unframed: no bounding box or card surrounding the bar.
    - Precise tick labels above each division.

    Paper 03 additions (default off, so the previous calls are unchanged):
    - ``mid_label`` adds one label at the middle of the *whole* bar, whether or
      not a division falls there, so a bar can read 0 / half / total;
    - ``unit_divisor`` divides the printed tick values (e.g. 1000 to print
      metres as kilometres) without changing the drawn length.
    """
    ticks = [x_zero + i * segment_len_m for i in range(-left_segments, right_segments + 1)]
    
    # Construct continuous stepped polyline
    pts = [(ticks[0], y_base)]
    for i in range(len(ticks) - 1):
        x_s = ticks[i]
        x_e = ticks[i + 1]
        # Even segments elevated, odd segments at baseline
        y_lvl = y_base + step_height_m if i % 2 == 0 else y_base
        pts.append((x_s, y_lvl))
        pts.append((x_e, y_lvl))
    pts.append((ticks[-1], y_base))

    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="butt", zorder=zorder)

    # Tick labels above the top step
    label_y = y_base + step_height_m + step_height_m * 0.38
    labeled_indices = {-left_segments, 0, right_segments} if (sparse_labels or segment_len_m < 220.0) else set(range(-left_segments, right_segments + 1))

    for i, t_x in zip(range(-left_segments, right_segments + 1), ticks):
        if i not in labeled_indices:
            continue
        if i < 0:
            val_str = f"{abs(i) * segment_len_m / unit_divisor:g}"
        elif i == 0:
            val_str = "0"
        elif i == right_segments:
            val_str = f"{i * segment_len_m / unit_divisor:g} {unit}"
        else:
            val_str = f"{i * segment_len_m / unit_divisor:g}"

        ax.text(
            t_x, label_y, val_str,
            ha="center", va="bottom",
            fontsize=fontsize, fontweight="bold", color=color,
            zorder=zorder + 1
        )

    if mid_label:
        # Midpoint of the whole bar, independent of where the divisions fall.
        x_mid = 0.5 * (ticks[0] + ticks[-1])
        if all(abs(x_mid - t) > 1e-9 for t in ticks):
            ax.text(
                x_mid, label_y, f"{0.5 * (ticks[-1] - ticks[0]) / unit_divisor:g}",
                ha="center", va="bottom",
                fontsize=fontsize, fontweight="bold", color=color,
                zorder=zorder + 1
            )

def add_scale_north(
    ax: plt.Axes,
    length_m: float = 1000.0,
    *,
    loc: tuple[float, float] = (0.04, 0.05),
    show_north: bool = True,
    scale_label: str | None = None,
    bg_card: bool = False,
    zorder: int = 40,
    fontsize: float = 7.0,
    sparse_labels: bool = False,
    left_segments: int = 2,
    right_segments: int = 3,
    mid_label: bool = False,
    unit: str = "m",
    unit_divisor: float = 1.0,
) -> None:
    """Convenience alias using stepped scale bar and 45-45-90 north arrow.

    Paper 03 changes (this copy only):
    - the scale-bar tick labels are exposed as a ``fontsize`` argument with a
      7 pt default, because the Elsevier rule for this paper requires every text
      element to be at least 7 pt at final size;
    - ``sparse_labels`` is passed through to :func:`add_stepped_scale_bar` so that
      a bar with long segments labels only the two ends and the zero tick instead
      of every segment, which would collide at 7 pt;
    - ``left_segments`` / ``right_segments`` set how the ``length_m`` is divided
      (their sum gives the number of segments, so the *drawn* length in data
      units always stays equal to ``length_m``); ``mid_label``, ``unit`` and
      ``unit_divisor`` are passed through as well, which allows a plain
      0 / half / total bar such as ``0  1  2 km``.
    The original Paper 01 module is untouched.
    """
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    dx = xlim[1] - xlim[0]
    dy = ylim[1] - ylim[0]

    x0 = xlim[0] + loc[0] * dx
    base_y = ylim[0] + loc[1] * dy

    # Add stepped scale bar; the segments always add up to ``length_m``
    n_seg = int(left_segments) + int(right_segments)
    if n_seg <= 0:
        raise ValueError("left_segments + right_segments must be positive")
    seg_w = length_m / float(n_seg)
    x_zero = x0 + left_segments * seg_w
    step_h = dy * 0.007
    add_stepped_scale_bar(
        ax,
        x_zero=x_zero,
        y_base=base_y,
        segment_len_m=seg_w,
        left_segments=left_segments,
        right_segments=right_segments,
        step_height_m=step_h,
        unit=unit,
        zorder=zorder,
        fontsize=fontsize,
        sparse_labels=sparse_labels,
        mid_label=mid_label,
        unit_divisor=unit_divisor,
    )
    if show_north:
        na_h = dy * 0.026
        add_north_arrow(
            ax,
            cx=x_zero,
            y_base=base_y + step_h * 4.0,
            size_m=na_h,
            zorder=zorder,
        )


def add_stacked_furniture(
    ax: plt.Axes,
    length_m: float = 1000.0,
    *,
    loc: tuple[float, float] = (0.04, 0.05),
    show_north: bool = True,
    scale_label: str | None = None,
    bg_card: bool = True,
) -> None:
    """Convenience alias matching previous call signature."""
    add_scale_north(
        ax,
        length_m=length_m,
        loc=loc,
        show_north=show_north,
        scale_label=scale_label,
        bg_card=bg_card,
    )


def set_clean_map_bounds(
    ax: plt.Axes,
    bounds: tuple[float, float, float, float],
    pad: float = 0.02,
) -> None:
    """Set equal-aspect map bounds without spines or ticks."""
    minx, miny, maxx, maxy = bounds
    dx, dy = (maxx - minx) * pad, (maxy - miny) * pad
    ax.set_xlim(minx - dx, maxx + dx)
    ax.set_ylim(miny - dy, maxy + dy)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

