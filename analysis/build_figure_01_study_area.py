"""Figure 01 -- study area of Paper 03: core, belt, excluded unit and street slope.

What the figure shows (single panel, 190 mm wide, 400 dpi PNG):
- the 113 Konak neighbourhood polygons as thin slate outlines;
- the 13 *core* neighbourhoods filled with a light teal tint and labelled by name;
- the excluded neighbourhood (Adalet, recorded under Bayrakli in the municipal
  system) drawn with grey diagonal hatching and labelled directly;
- the belt neighbourhoods left white;
- the 11,772 analysed street segments drawn over the polygons and coloured by
  the DEM-derived longitudinal slope class ``egim_pct`` (steeper classes drawn
  last, and with a heavier stroke, so the distinction does not rest on colour
  alone).

No basemap, inset or regional locator is drawn: no licensed basemap is available
to this paper (see ``docs/fig_log.md``).  The scale bar is 2 km -- the closest
round length to one fifth of the map width -- labelled 0 / 1 / 2 km, drawn with
``figures_style.add_scale_north``; :func:`check_scale_bar` asserts that the drawn
bar in EPSG:5253 metres is exactly as long as its label.

Inputs (read only):
- ``04_processed_data/konak/konak_v4.gpkg`` -- neighbourhood polygons, loaded
  through ``scripts/p03_common.py`` so that the core definition and the Adalet
  exclusion are the ones the pipeline uses;
- ``outputs/ph1_layers.gpkg`` layer ``streets`` -- ``nbhd, core, level, egim_pct``.

Run:  python scripts/build_figure_01_study_area.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(HERE))

import figures_style as S  # noqa: E402
import p03_common as C  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

MM = 1.0 / 25.4
DPI = 400
FIG_W_MM = 190.0
FIG_W_IN = FIG_W_MM * MM
MAP_W_MM = 184.0                     # 3 mm margin left and right
MIN_PX = int(FIG_W_MM / 25.4 * DPI)  # 2992 px at 400 dpi

LAYERS = PAPER / "outputs" / "ph1_layers.gpkg"
FIG_DIR = PAPER / "figures" / "main"
OUT_PNG = FIG_DIR / "figure_01_study_area.png"

CORE_TINT = "#CFE8E3"                # light teal tint for the core

# Scale bar.  The map is 184 mm wide for 10.75 km of EPSG:5253 easting (including
# the 1 % padding), so one fifth of the map width is 2.15 km; the closest round
# length is 2 km, which is longer than 1.5 km and is therefore labelled in km
# (0 / 1 / 2 km).  The bar is one five-segment stepped bar whose segments add up
# to exactly BAR_M metres.
BAR_M = 2000.0
BAR_UNIT = "km"
BAR_UNIT_DIVISOR = 1000.0
SCALE_ZORDER = 40                    # zorder of the bar passed to add_scale_north

# Slope classes: (label, lower bound, upper bound (None = open), colour, linewidth).
# The four classes step up in both colour and stroke weight so that the
# distinction survives a greyscale reproduction.
SLOPE_CLASSES = [
    ("< 3 %", 0.0, 3.0, S.COLOR_SLATE_LIGHT, 0.20),
    ("3\u20136 %", 3.0, 6.0, S.COLOR_PEACH, 0.28),
    ("6\u201310 %", 6.0, 10.0, S.COLOR_TERRACOTTA, 0.36),
    ("\u2265 10 %", 10.0, None, S.COLOR_CRIMSON, 0.46),
]

# Label placement, in millimetres on the 184 mm-wide map canvas (origin at the
# south-west corner of the district bounding box).  ``anchor`` is the point the
# diagonal leader line points at (always inside the own polygon); it is used only
# when ``leader`` is True.  Positions were tuned on the saved 400 dpi PNG.
LABELS: dict[str, dict] = {
    # inside the polygon, no leader
    "kultur":       {"xy": (106.0, 76.5)},
    "mimar sinan":  {"xy": (118.0, 72.0)},
    "ege":          {"xy": (129.7, 76.3)},
    "umurbey":      {"xy": (131.5, 89.5)},
    "alsancak":     {"xy": (112.0, 90.5)},
    "halkapinar":   {"xy": (147.5, 81.5)},
    "mersinli":     {"xy": (161.0, 76.5)},
    "cinarli":      {"xy": (161.5, 99.0)},
    "hilal":        {"xy": (134.0, 65.5)},
    # outside the polygon, with a leader line, because the polygon is narrower
    # than the 7 pt label at final size
    "akdeniz":      {"xy": (87.0, 66.0), "anchor": (101.0, 66.0), "leader": True},
    "ismet kaptan": {"xy": (104.0, 56.0), "anchor": (107.5, 62.5), "leader": True},
    "kahramanlar":  {"xy": (125.0, 57.5), "anchor": (126.0, 64.5), "leader": True},
    "yenisehir":    {"xy": (142.5, 53.0), "anchor": (142.5, 66.0), "leader": True},
}

_TR_LOWER = {"I": "\u0131", "\u0130": "i"}   # Turkish dotless / dotted capital I


def tr_title(name: str) -> str:
    """Title-case a Turkish neighbourhood name without breaking dotted letters."""
    words = []
    for word in str(name).split():
        head, rest = word[0], word[1:]
        rest = "".join(_TR_LOWER.get(ch, ch.lower()) for ch in rest)
        words.append(head + rest)
    return " ".join(words)


def load_areas() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, dict[str, int]]:
    """Return ``(mahalle, adalet, counts)`` from the shared district loader.

    ``mahalle`` is the 113-neighbourhood frame with ``nbhd``/``core``/``level``
    already applied by :func:`p03_common.load_district`; ``adalet`` is the
    excluded polygon, which the loader drops and which is read back from the same
    source layer.
    """
    _bina, _yol, mahalle, counts = C.load_district()
    raw = gpd.read_file(C.KONAK_GPKG, layer="mahalle")
    raw["nbhd"] = raw["mahalle"].map(C.fold_name)
    adalet = raw[raw["nbhd"] == "adalet"].copy()
    if len(adalet) != 1:
        raise RuntimeError(f"expected exactly one Adalet polygon, found {len(adalet)}")
    return mahalle, adalet, counts


def slope_label(series) -> np.ndarray:
    """Assign each street to one of the four slope classes (NaN -> no class)."""
    v = np.asarray(series, dtype=float)
    out = np.full(v.shape, "", dtype=object)
    for label, lo, hi, _c, _lw in SLOPE_CLASSES:
        m = (v >= lo) & ((v < hi) if hi is not None else np.isfinite(v))
        out[m] = label
    return out


def build() -> Path:
    S.apply_style()
    # Full-figure canvas: the 190 mm width must not be re-cropped by bbox="tight".
    plt.rcParams["savefig.bbox"] = "standard"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    mahalle, adalet, counts = load_areas()
    streets = gpd.read_file(LAYERS, layer="streets")
    streets = streets[streets.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()
    streets["slope_class"] = slope_label(streets["egim_pct"])
    n_no_slope = int((streets["slope_class"] == "").sum())
    print(f"neighbourhoods: core {counts['n_nbhd_core']}, belt {counts['n_nbhd_belt']}, "
          f"Adalet 1 (excluded)")
    print(f"streets drawn: {len(streets) - n_no_slope} of {len(streets)} "
          f"({n_no_slope} without a slope value are not classified)")

    # --- canvas geometry ------------------------------------------------------
    bounds = np.array(mahalle.total_bounds, dtype=float)
    ad_bounds = np.array(adalet.total_bounds, dtype=float)
    bounds[:2] = np.minimum(bounds[:2], ad_bounds[:2])
    bounds[2:] = np.maximum(bounds[2:], ad_bounds[2:])
    minx, miny, maxx, maxy = bounds
    dx, dy = maxx - minx, maxy - miny
    scale = MAP_W_MM / dx                        # mm per metre
    MAP_H_MM = dy * scale

    map_w_in, map_h_in = MAP_W_MM * MM, MAP_H_MM * MM
    fig_w_in = FIG_W_IN
    fig_h_in = map_h_in + 0.06                   # 1.5 mm breathing room
    fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=DPI, facecolor=S.SURFACE)
    ax = fig.add_axes([
        (fig_w_in - map_w_in) / 2.0 / fig_w_in,
        0.03 / fig_h_in,
        map_w_in / fig_w_in,
        map_h_in / fig_h_in,
    ])

    def mm2data(x_mm: float, y_mm: float) -> tuple[float, float]:
        return minx + x_mm / scale, miny + y_mm / scale

    # --- neighbourhood polygons ----------------------------------------------
    mahalle[mahalle["level"] == "belt"].plot(
        ax=ax, facecolor=S.SURFACE, edgecolor=S.COLOR_SLATE, linewidth=0.30, zorder=1)
    mahalle[mahalle["level"] == "core"].plot(
        ax=ax, facecolor=CORE_TINT, edgecolor=S.COLOR_SLATE, linewidth=0.30, zorder=2)
    adalet.plot(
        ax=ax, facecolor=S.SURFACE, edgecolor=S.COLOR_SLATE, linewidth=0.40,
        hatch="////", zorder=3)
    # outer district boundary, slightly heavier so that the coastal edge reads
    mahalle.dissolve().boundary.plot(ax=ax, color=S.INK_SOFT, linewidth=0.45, zorder=4)

    # --- streets by slope class (steepest last) -------------------------------
    for i, (label, _lo, _hi, colour, lw) in enumerate(SLOPE_CLASSES):
        sub = streets[streets["slope_class"] == label]
        if len(sub):
            sub.plot(ax=ax, color=colour, linewidth=lw, zorder=10 + i)

    # --- extent + labels -------------------------------------------------------
    S.set_clean_map_bounds(ax, tuple(bounds), pad=0.01)
    # geopandas labels the axes "Easting/Northing [metre]"; the map needs neither
    ax.set_xlabel("")
    ax.set_ylabel("")
    halo = [pe.withStroke(linewidth=1.7, foreground="white")]
    for _, row in mahalle[mahalle["level"] == "core"].iterrows():
        spec = LABELS.get(row["nbhd"])
        if spec is None:
            raise RuntimeError(f"no label position for core neighbourhood {row['nbhd']!r}")
        tx, ty = mm2data(*spec["xy"])
        if spec.get("leader"):
            ax_x, ax_y = mm2data(*spec["anchor"])
            ax.annotate(
                tr_title(row["mahalle"]), xy=(ax_x, ax_y), xytext=(tx, ty),
                textcoords="data", ha="center", va="center", fontsize=7.0,
                color=S.INK, zorder=22, path_effects=halo,
                arrowprops=dict(arrowstyle="-", color=S.INK_SOFT, linewidth=0.45,
                                shrinkA=1.5, shrinkB=1.0),
            )
            ax.plot([ax_x], [ax_y], marker="o", markersize=1.9, color=S.INK_SOFT,
                    markeredgewidth=0, zorder=23)
        else:
            ax.text(tx, ty, tr_title(row["mahalle"]), ha="center", va="center",
                    fontsize=7.0, color=S.INK, zorder=22, path_effects=halo)
    ad_pt = adalet.geometry.iloc[0].representative_point()
    ax.text(ad_pt.x, ad_pt.y, "Adalet\n(excluded)", ha="center", va="center",
            fontsize=7.0, color=S.INK_SOFT, zorder=22, linespacing=1.15,
            path_effects=halo)

    # --- cartographic furniture (all in the empty north-west corner) ----------
    # The style helper draws the north arrow four step-heights above the bar,
    # which collides with 7 pt tick labels; the bar is drawn by add_scale_north
    # and the arrow is lifted above it with add_north_arrow.
    # Bar length: the closest round length to one fifth of the map width
    # (one fifth of the 10.7 km padded map width is 2.15 km, so 2 km), labelled
    # 0 / 1 / 2 km on a plain five-segment bar.  The bar is drawn as five
    # segments of 400 m, so its drawn length in map units is exactly 2000 m.
    furn_loc = (0.035, 0.665)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    dy_ax = ylim[1] - ylim[0]
    bar_x0 = xlim[0] + furn_loc[0] * (xlim[1] - xlim[0])
    bar_base_y = ylim[0] + furn_loc[1] * dy_ax
    S.add_scale_north(ax, length_m=BAR_M, loc=furn_loc, show_north=False, fontsize=7.0,
                      sparse_labels=True, left_segments=0, right_segments=5,
                      mid_label=True, unit=BAR_UNIT, unit_divisor=BAR_UNIT_DIVISOR,
                      zorder=SCALE_ZORDER)
    S.add_north_arrow(ax, cx=bar_x0 + BAR_M / 2.0,
                      y_base=bar_base_y + dy_ax * 0.007 * 5.5,
                      size_m=dy_ax * 0.032)

    # --- legends ---------------------------------------------------------------
    leg_area = ax.legend(
        handles=[
            Patch(facecolor=CORE_TINT, edgecolor=S.COLOR_SLATE, linewidth=0.5,
                  label=f"Core neighbourhood (n = {counts['n_nbhd_core']})"),
            Patch(facecolor=S.SURFACE, edgecolor=S.COLOR_SLATE, linewidth=0.5,
                  label=f"Belt neighbourhood (n = {counts['n_nbhd_belt']})"),
            Patch(facecolor=S.SURFACE, edgecolor=S.COLOR_SLATE, linewidth=0.5, hatch="////",
                  label="Excluded: Adalet (n = 1)"),
        ],
        loc="upper left", bbox_to_anchor=(0.004, 0.972), frameon=False,
        fontsize=7.0, labelspacing=0.42, handlelength=1.5, borderaxespad=0.0,
        handletextpad=0.6, title="Neighbourhood role",
    )
    leg_area.get_title().set_fontweight("bold")
    leg_area.get_title().set_color(S.INK)
    leg_area.get_title().set_fontsize(7.0)
    leg_area.set_zorder(50)
    ax.add_artist(leg_area)          # keep it when the second legend is created

    leg_slope = ax.legend(
        handles=[Line2D([0], [0], color=c, linewidth=max(lw, 0.9), label=lab)
                 for lab, _lo, _hi, c, lw in SLOPE_CLASSES]
        + [Line2D([0], [0], color=S.INK_SOFT, linewidth=0.6, label="Analysed street segment")],
        loc="upper left", bbox_to_anchor=(0.315, 0.972), frameon=False,
        fontsize=7.0, labelspacing=0.42, handlelength=1.5, borderaxespad=0.0,
        handletextpad=0.6, title="Street slope class",
    )
    leg_slope.get_title().set_fontweight("bold")
    leg_slope.get_title().set_color(S.INK)
    leg_slope.get_title().set_fontsize(7.0)
    leg_slope.set_zorder(50)

    S.panel_tag(ax, "a", fontsize=9.0, x=0.005, y=0.999, inside=True)

    # --- save and verify -------------------------------------------------------
    check_scale_bar(ax, fig)
    fig.savefig(OUT_PNG, dpi=DPI, facecolor=S.SURFACE, bbox_inches=None)
    plt.close(fig)
    report(OUT_PNG)
    return OUT_PNG


def check_scale_bar(ax: plt.Axes, fig: plt.Figure) -> None:
    """Assert that the drawn scale bar is exactly as long as it is labelled.

    Two independent measurements of the same bar:

    1. the data coordinates of the polyline drawn by
       ``figures_style.add_stepped_scale_bar`` -- the axes are EPSG:5253
       metres, so one data unit is one metre;
    2. the rendered pixel length of that polyline, converted to millimetres at
       the figure dpi and back to metres through the axes scale.

    The labels are read back from the text artists of the bar itself, so a
    missing, moved or misspelt tick fails the check instead of passing silently.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    bars = [ln for ln in ax.lines if abs(ln.get_zorder() - SCALE_ZORDER) < 1e-9]
    assert len(bars) == 1, f"expected one scale-bar polyline, found {len(bars)}"
    xs = np.asarray(bars[0].get_xdata(), dtype=float)
    ys = np.asarray(bars[0].get_ydata(), dtype=float)
    drawn_m = float(xs.max() - xs.min())
    assert abs(drawn_m - BAR_M) < 1e-6, f"bar drawn {drawn_m} m, labelled {BAR_M} m"
    dy_ax = ax.get_ylim()[1] - ax.get_ylim()[0]
    assert np.ptp(ys) <= 0.007 * dy_ax + 1e-6, "stepped bar wanders vertically"

    labels = sorted((t for t in ax.texts
                     if abs(t.get_zorder() - (SCALE_ZORDER + 1)) < 1e-9),
                    key=lambda t: t.get_position()[0])
    texts = [t.get_text() for t in labels]
    expected = ["0", f"{BAR_M / 2.0 / BAR_UNIT_DIVISOR:g}",
                f"{BAR_M / BAR_UNIT_DIVISOR:g} {BAR_UNIT}"]
    assert texts == expected, f"bar labels {texts} != {expected}"
    assert len(labels) == 3, f"expected three bar labels, got {len(labels)}"
    ax_bb = ax.get_window_extent(renderer)
    for t in labels:
        bb = t.get_window_extent(renderer)
        assert bb.x0 >= ax_bb.x0 and bb.x1 <= ax_bb.x1, f"bar label {t.get_text()!r} leaves the map"

    # rendered length, back-converted to metres
    x0, x1 = float(xs.min()), float(xs.max())
    y_bar = float(np.median(ys))
    p0 = ax.transData.transform((x0, y_bar))
    p1 = ax.transData.transform((x1, y_bar))
    mm = float(np.hypot(*(p1 - p0))) / fig.dpi * 25.4
    m_per_mm = (ax.get_xlim()[1] - ax.get_xlim()[0]) / (ax.get_position().width * FIG_W_MM)
    drawn_from_pixels = mm * m_per_mm
    assert abs(drawn_from_pixels - BAR_M) < 0.005 * BAR_M, (
        f"rendered bar is {drawn_from_pixels:.1f} m, labelled {BAR_M} m")

    # isotropic axes: a bar labelled in metres is only one if x and y agree
    px_x = (ax.transData.transform((x0 + 1000.0, y_bar))[0] - p0[0]) / 1000.0
    px_y = (ax.transData.transform((x0, y_bar + 1000.0))[1] - p0[1]) / 1000.0
    assert abs(px_x - px_y) < 1e-6 * px_x, f"axes not isotropic: {px_x} vs {px_y} px/m"

    print(f"scale bar: {' / '.join(texts)}; drawn {drawn_m:.3f} m of map "
          f"(EPSG:5253), {mm:.2f} mm on the page = {drawn_from_pixels:.1f} m at "
          f"{m_per_mm:.3f} m/mm")


def report(path: Path) -> None:
    """Print and assert the pixel size of a saved figure."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        dpi = im.info.get("dpi", ("?", "?"))
    print(f"{path.name}: {w} x {h} px, dpi={dpi}")
    assert w >= MIN_PX, f"PNG width {w} px is below the required {MIN_PX} px (190 mm at 400 dpi)"


if __name__ == "__main__":
    build()
