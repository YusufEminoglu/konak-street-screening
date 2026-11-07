"""Figure 03 -- KE_ni quintile maps of the district for building and street units.

Three panels stacked vertically (190 mm wide, 400 dpi PNG):

(a) 63,335 building footprints, district-wide, 78 mm high;
(b) 11,772 street segments, district-wide, 78 mm high, 0.6 pt lines;
(c) the same streets zoomed to the 13 core neighbourhoods (+3 % of the core
    bounding box; belt streets inside the window are drawn too, the legend
    counts the core segments only), 65 mm high -- the part of the district where the screening is
    applied first.

Classification: each layer is split into quintiles of *its own* district
distribution of KE_ni, with the class boundaries at the 20th, 40th, 60th and
80th percentiles.  Q1 is the most vulnerable fifth (lowest KE_ni), Q5 the least
vulnerable fifth; the direction contract of the paper (higher KE_ni = a less
vulnerable unit) is printed inside every legend.  Absolute class boundaries are
no longer used: the KE_ni of the district lies almost entirely between 1.9 and
4.4, so the legacy 1.8/2.6/3.4/4.2 cuts put 89 % of the buildings into one
colour and the map showed no pattern.

Layout: the district bounding box is 10.5 x 8.1 km (aspect 0.77), so a
full-district panel at the full 190 mm width would need 146 mm of height and
three such panels could not fit into the 230 mm height budget.  The panels
therefore span the full 190 mm width while the map itself keeps its true aspect
inside the panel; the free left column carries the legend and the free right
column the scale bar and the north arrow, so no panel is padded with blank
space.

Inputs (read only):
- ``outputs/ph1_layers.gpkg`` layers ``buildings`` and ``streets`` (``nbhd,
  core, KE_ni``);
- ``04_processed_data/konak/konak_v4.gpkg`` neighbourhood polygons through
  ``scripts/p03_common.py`` (core outline, Adalet polygon).

Run:  python scripts/build_figure_03_ke_maps.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from shapely.geometry import box as shapely_box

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
MIN_PX = int(FIG_W_MM / 25.4 * DPI)          # 2992 px at 400 dpi

LAYERS = PAPER / "outputs" / "ph1_layers.gpkg"
RES_JSON = PAPER / "outputs" / "ph1_results.json"
FIG_DIR = PAPER / "figures" / "main"
OUT_PNG = FIG_DIR / "figure_03_ke_maps.png"

KE = r"KE$_{\mathrm{ni}}$"

# --- layout (millimetres) -----------------------------------------------------
MARGIN = 1.5            # top / bottom page margin
PANEL_GAP = 3.0         # between stacked panels
H_A, H_B, H_C = 78.0, 78.0, 65.0
FIG_H_MM = 2 * MARGIN + H_A + H_B + H_C + 2 * PANEL_GAP      # 230.0 mm
LEG_COL = 52.0          # width of the left legend column
LEG_PAD = 3.0           # padding inside that column
SCALE_BAR_H = 1.2       # block height of the scale bar

# --- classes ------------------------------------------------------------------
# VULN_COLORS runs slate-light -> crimson (low -> high vulnerability); the
# quintile map runs the other way round, Q1 = most vulnerable = crimson.
Q_COLORS = [S.COLOR_CRIMSON, S.COLOR_TERRACOTTA, S.COLOR_PEACH,
            S.COLOR_PEACH_PALE, S.COLOR_SLATE_LIGHT]
Q_NAMES = ["Q1 (most vulnerable)", "Q2", "Q3", "Q4", "Q5 (least vulnerable)"]
DRAW_ORDER = [4, 3, 2, 1, 0]            # least vulnerable drawn first

MAP_BACKDROP = "#F8FAFC"
NOTE = "quintiles of the district distribution;"
NOTE2 = "higher " + KE + " = less vulnerable"

QUANTILES = (0.2, 0.4, 0.6, 0.8)


def load_areas() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Return the 113-neighbourhood frame and the excluded Adalet polygon."""
    _bina, _yol, mahalle, _counts = C.load_district()
    raw = gpd.read_file(C.KONAK_GPKG, layer="mahalle")
    raw["nbhd"] = raw["mahalle"].map(C.fold_name)
    adalet = raw[raw["nbhd"] == "adalet"].copy()
    if len(adalet) != 1:
        raise RuntimeError(f"expected exactly one Adalet polygon, found {len(adalet)}")
    return mahalle, adalet


def assign_quintiles(frame: gpd.GeoDataFrame, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(bounds, q_index)``; boundaries are the 20/40/60/80 percentiles."""
    v = frame["KE_ni"].to_numpy(dtype=float)
    if np.isnan(v).any():
        raise RuntimeError(f"{label}: {int(np.isnan(v).sum())} units without KE_ni")
    bounds = np.quantile(v, QUANTILES)
    if not np.all(np.diff(bounds) > 0):
        raise RuntimeError(f"{label}: degenerate quintile boundaries {bounds}")
    q = np.searchsorted(bounds, v, side="right")       # 0..4
    assert q.min() == 0 and q.max() == 4, f"{label}: quintile index out of range"
    counts = np.bincount(q, minlength=5)
    shares = counts / counts.sum()
    print(f"{label}: n={len(v):,}; boundaries "
          + " / ".join(f"{b:.4f}" for b in bounds)
          + "; shares " + ", ".join(f"Q{i + 1}={s:.1%}" for i, s in enumerate(shares)))
    assert np.all(shares > 0.15) and np.all(shares < 0.25), f"{label}: quintiles not ~20 %"
    return bounds, q


def class_rows(bounds: np.ndarray) -> list[str]:
    """Numeric class ranges, e.g. ``['< 2.77', '2.77 - 2.90', ...]``."""
    b = [f"{x:.2f}" for x in bounds]
    return [f"< {b[0]}", f"{b[0]} \u2013 {b[1]}", f"{b[1]} \u2013 {b[2]}",
            f"{b[2]} \u2013 {b[3]}", f"\u2265 {b[3]}"]


def draw_legend(canvas, x0: float, y_bottom: float, *, title: str, unit_line: str,
                ranges: list[str]) -> list:
    """Compact unframed legend in millimetres; returns the text artists."""
    rows: list[tuple[str, object, float]] = [
        ("title", title, 3.4),
        ("unit", unit_line, 3.4),
        ("gap", None, 0.8),
    ]
    for i, rng in enumerate(ranges):
        rows.append(("entry", (i, rng), 3.4))
    rows.append(("gap", None, 1.2))
    rows.append(("note", NOTE, 3.1))
    rows.append(("note", NOTE2, 3.1))
    total = sum(r[2] for r in rows)

    artists = []
    y = y_bottom + total
    for kind, payload, step in rows:
        y -= step
        if kind == "title":
            artists.append(canvas.text(x0, y, payload, fontsize=7.5, fontweight="bold",
                                       color=S.INK, va="bottom", ha="left"))
        elif kind == "unit":
            artists.append(canvas.text(x0, y, payload, fontsize=7.0, color=S.INK_SOFT,
                                       va="bottom", ha="left"))
        elif kind == "note":
            artists.append(canvas.text(x0, y, payload, fontsize=7.0, style="italic",
                                       color=S.INK_SOFT, va="bottom", ha="left"))
        elif kind == "entry":
            i, rng = payload
            canvas.add_patch(Rectangle((x0, y - 0.1), 3.8, 2.2, facecolor=Q_COLORS[i],
                                       edgecolor="none", zorder=61))
            artists.append(canvas.text(x0 + 5.0, y, f"{Q_NAMES[i]}  {rng}", fontsize=7.0,
                                       color=S.INK, va="bottom", ha="left"))
    return artists


def draw_scale_bar(canvas, x0: float, y0: float, total_mm: float, total_m: float,
                   *, segments: int = 4) -> None:
    """Alternating block scale bar with the ticks inside its own footprint."""
    seg_w = total_mm / segments
    for i in range(segments):
        canvas.add_patch(Rectangle(
            (x0 + i * seg_w, y0), seg_w, SCALE_BAR_H,
            facecolor=S.INK if i % 2 == 0 else S.SURFACE,
            edgecolor=S.INK, linewidth=0.6, zorder=60,
        ))
    canvas.text(x0, y0 + SCALE_BAR_H + 0.9, "0", fontsize=7.0, fontweight="bold",
                color=S.INK, ha="left", va="bottom", zorder=61)
    canvas.text(x0 + total_mm, y0 + SCALE_BAR_H + 0.9, f"{total_m / 1000:g} km",
                fontsize=7.0, fontweight="bold", color=S.INK, ha="right",
                va="bottom", zorder=61)
    if total_mm >= 30.0:                      # only when the labels cannot collide
        canvas.text(x0 + total_mm / 2.0, y0 + SCALE_BAR_H + 0.9,
                    f"{total_m / 2000:g}", fontsize=7.0, fontweight="bold",
                    color=S.INK, ha="center", va="bottom", zorder=61)


def draw_panel(fig, canvas, *, y0: float, h: float, bounds, frame, q, q_bounds, lw: float,
               tag: str, mahalle, adalet, core_gdf, legend: str, scale_m: float | None,
               north: bool, excluded_label: bool, aspect: float):
    """One map panel plus its marginal legend and cartographic furniture."""
    map_w = h * aspect
    x0 = LEG_COL
    ax = fig.add_axes([x0 / FIG_W_MM, y0 / FIG_H_MM, map_w / FIG_W_MM, h / FIG_H_MM])

    mahalle.plot(ax=ax, facecolor=MAP_BACKDROP, edgecolor=S.EDGE, linewidth=0.18, zorder=1)
    adalet.plot(ax=ax, facecolor=S.SURFACE, edgecolor=S.COLOR_SLATE, linewidth=0.3,
                hatch="////", zorder=2)

    sub = frame[["geometry"]].copy()
    sub["__q"] = q
    for k in DRAW_ORDER:
        s = sub[sub["__q"] == k]
        if len(s):
            s.plot(ax=ax, color=Q_COLORS[k], linewidth=lw, rasterized=True,
                   zorder=3 + DRAW_ORDER.index(k))

    core_gdf.boundary.plot(ax=ax, color=S.INK, linewidth=0.5, zorder=20)

    if excluded_label:
        pt = adalet.geometry.representative_point().iloc[0]
        ax.text(pt.x, pt.y, "excluded", fontsize=7.0, style="italic", color=S.INK,
                ha="center", va="center", zorder=25,
                bbox=dict(facecolor=S.SURFACE, edgecolor="none", pad=0.8, alpha=0.9))

    S.set_clean_map_bounds(ax, tuple(bounds), pad=0.0)
    # geopandas labels the axes "Easting/Northing [metre]"; the map needs neither
    ax.set_xlabel("")
    ax.set_ylabel("")
    pos = ax.get_position()
    assert abs(pos.width * FIG_W_MM - map_w) < 0.3, (
        f"panel {tag}: map axes {pos.width * FIG_W_MM:.1f} mm, expected {map_w:.1f} mm")
    canvas.text(2.5, y0 + h - 2.0, f"({tag})", fontsize=9.0, fontweight="bold",
                color=S.INK, ha="left", va="top", zorder=62)

    right_x = x0 + map_w
    legend_artists = []
    if legend:
        legend_artists = draw_legend(canvas, LEG_PAD, y0 + 3.0,
                                     title=f"{KE} quintile class",
                                     unit_line=legend, ranges=class_rows(q_bounds))
    if scale_m is not None:
        extent_m = bounds[2] - bounds[0]
        m_per_mm = extent_m / map_w
        bar_mm = scale_m / m_per_mm
        assert bar_mm < (FIG_W_MM - right_x - 2.0), (
            f"panel {tag}: {scale_m:g} m scale bar is {bar_mm:.1f} mm, "
            f"column is {FIG_W_MM - right_x:.1f} mm")
        draw_scale_bar(canvas, right_x + 1.5, y0 + 4.0, bar_mm, scale_m)
    if north:
        S.add_north_arrow(canvas, cx=right_x + 7.0, y_base=y0 + h - 16.0,
                          size_m=7.0, zorder=60)
    return ax, legend_artists


def check_text(canvas_axes, artists, *, x_max: float, label: str) -> None:
    """Assert that no legend text runs into the map or out of its column."""
    fig = canvas_axes.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    bad = []
    widest = 0.0
    for a in artists:
        bb = a.get_window_extent(renderer)
        (fx0, _fy0), (fx1, _fy1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        x1_mm = fx1 * FIG_W_MM
        widest = max(widest, x1_mm)
        if x1_mm > x_max:
            bad.append(f"{a.get_text()!r} ends at {x1_mm:.1f} mm > {x_max:.1f} mm")
    print(f"{label}: widest legend text ends at {widest:.1f} mm "
          f"(map starts at {x_max:.1f} mm)")
    assert not bad, "; ".join(bad)


def build() -> Path:
    S.apply_style()
    plt.rcParams["savefig.bbox"] = "standard"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    assert FIG_H_MM <= 230.0 + 1e-6, f"figure height {FIG_H_MM:.1f} mm exceeds 230 mm"

    mahalle, adalet = load_areas()
    bld = gpd.read_file(LAYERS, layer="buildings")
    st = gpd.read_file(LAYERS, layer="streets")
    core_gdf = mahalle[mahalle["core"]].copy()
    assert len(core_gdf) == 13, f"expected 13 core neighbourhoods, got {len(core_gdf)}"

    b_bounds, b_q = assign_quintiles(bld, "buildings")
    s_bounds, s_q = assign_quintiles(st, "streets")

    # district extent = all neighbourhoods plus the excluded Adalet polygon
    bounds = np.array(mahalle.total_bounds, dtype=float)
    ad_bounds = np.array(adalet.total_bounds, dtype=float)
    bounds[:2] = np.minimum(bounds[:2], ad_bounds[:2])
    bounds[2:] = np.maximum(bounds[2:], ad_bounds[2:])
    aspect = (bounds[2] - bounds[0]) / (bounds[3] - bounds[1])

    # core extent = bounding box of the 13 core neighbourhoods plus 3 % a side
    cb = np.array(core_gdf.total_bounds, dtype=float)
    padx, pady = (cb[2] - cb[0]) * 0.03, (cb[3] - cb[1]) * 0.03
    core_bounds = np.array([cb[0] - padx, cb[1] - pady, cb[2] + padx, cb[3] + pady])
    core_aspect = (core_bounds[2] - core_bounds[0]) / (core_bounds[3] - core_bounds[1])

    from shapely.geometry import box as shapely_box
    n_in_window = int(st.intersects(shapely_box(*core_bounds)).sum())
    res = json.loads(RES_JSON.read_text(encoding="utf-8"))
    n_str_core = int(st["core"].astype(bool).sum())
    assert n_str_core == res["n_str_core"], (n_str_core, res["n_str_core"])
    assert len(st) == res["n_str_district"] and len(bld) == res["n_bld_district"]
    print(f"panel (c): {n_str_core:,} core street segments; {n_in_window:,} of "
          f"{len(st):,} segments (core and belt) intersect the core window")

    print(f"district extent {bounds[2] - bounds[0]:.0f} x {bounds[3] - bounds[1]:.0f} m, "
          f"aspect {aspect:.3f} -> 78 mm tall panels are "
          f"{H_A * aspect:.1f} mm wide")
    print(f"core extent {core_bounds[2] - core_bounds[0]:.0f} x "
          f"{core_bounds[3] - core_bounds[1]:.0f} m, aspect {core_aspect:.3f} -> "
          f"{H_C * core_aspect:.1f} mm wide panel")

    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_MM * MM), dpi=DPI, facecolor=S.SURFACE)
    canvas = fig.add_axes([0.0, 0.0, 1.0, 1.0])       # already spans the figure
    canvas.set_xlim(0.0, FIG_W_MM)
    canvas.set_ylim(0.0, FIG_H_MM)
    canvas.axis("off")
    canvas.patch.set_alpha(0.0)

    y = FIG_H_MM - MARGIN
    y_a = y - H_A
    y_b = y_a - PANEL_GAP - H_B
    y_c = y_b - PANEL_GAP - H_C

    _ax_a, leg_a = draw_panel(fig, canvas, y0=y_a, h=H_A, bounds=bounds, frame=bld,
                              q=b_q, q_bounds=b_bounds, lw=0.0, tag="a", mahalle=mahalle,
                              adalet=adalet, core_gdf=core_gdf,
                              legend=f"{len(bld):,} buildings", scale_m=None, north=True,
                              excluded_label=True, aspect=aspect)
    _ax_b, leg_b = draw_panel(fig, canvas, y0=y_b, h=H_B, bounds=bounds, frame=st,
                              q=s_q, q_bounds=s_bounds, lw=0.6, tag="b", mahalle=mahalle,
                              adalet=adalet, core_gdf=core_gdf,
                              legend=f"{len(st):,} street segments", scale_m=2000.0,
                              north=False, excluded_label=True, aspect=aspect)
    _ax_c, leg_c = draw_panel(fig, canvas, y0=y_c, h=H_C, bounds=core_bounds, frame=st,
                              q=s_q, q_bounds=s_bounds, lw=0.6, tag="c", mahalle=mahalle,
                              adalet=adalet, core_gdf=core_gdf,
                              legend=f"{n_str_core:,} core street segments",
                              scale_m=1000.0, north=False, excluded_label=False,
                              aspect=core_aspect)

    # the three legends must stay inside the left column and never reach the map
    check_text(canvas, [t for leg in (leg_a, leg_b, leg_c) for t in leg],
               x_max=LEG_COL - 1.0, label="legend column")

    fig.savefig(OUT_PNG, dpi=DPI, facecolor=S.SURFACE, bbox_inches=None)
    plt.close(fig)
    report(OUT_PNG)
    print(f"class boundaries written to console; figure {FIG_W_MM:.0f} x "
          f"{FIG_H_MM:.1f} mm")
    return OUT_PNG


def report(path: Path) -> None:
    """Print and assert the pixel size of a saved figure."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        dpi = im.info.get("dpi", ("?", "?"))
    print(f"{path.name}: {w} x {h} px, dpi={dpi} ({FIG_W_MM:.1f} x "
          f"{h / DPI * 25.4:.1f} mm)")
    assert w >= MIN_PX, f"PNG width {w} px is below the required {MIN_PX} px (190 mm at 400 dpi)"


if __name__ == "__main__":
    build()
