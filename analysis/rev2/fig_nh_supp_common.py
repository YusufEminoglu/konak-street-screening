"""HOUSE RULES -- Shared style, palette, mm-layout, and study-area map helpers
for all Natural Hazards manuscript and Online Resource figures (Paper 03).

HOUSE RULES (binding for every figure script)
---------------------------------------------
1. Canvas & export:
   - Double-column width = 174 mm (`FULL_W_MM`), height <= 234 mm (`MAX_H_MM`).
   - Save 600 dpi PNG + vector PDF (`pdf.fonttype = 42`, `ps.fonttype = 42`,
     dense street layers `rasterized=True`, PDF < 10 MB) via `save_nh_figure()`.
   - English only. Never write "revision", "rev2", "reviewer", "rejected",
     "W1".."W9", "MAKS", "DASK", or "Adalet" in any figure text.

2. Nothing outside the study area:
   - Study area = 113 analysed Konak neighbourhoods (`load_konak_base()["dist_geom"]`),
     core = 13 dissolved neighbourhoods (`"core_geom"`, sliver-free exterior only).
   - Map axes background = pure white. Draw NOTHING outside `dist_geom`: no
     neighbouring districts, no sea fill, no grey basemap, no roads outside,
     no "Izmir Bay" label.
   - Study area fill = flat `AREA_FILL` ("#F3F5F8") with a thin `DIST_EDGE`
     0.5 pt outline (`setup_study_map` + `finish_study_map`).
   - Clip every raster/grid/polygon layer to `dist_geom` via `clip_to_study_area()`.
   - Core outline = ONE clean solid `INK` exterior line (dissolved with
     `buffer(1.0) -> unary_union -> buffer(-1.0)`). Internal neighbourhood
     boundaries ONLY on neighbourhood choropleths (0.2 pt hairlines).
   - Map extent = `dist_geom.bounds` + 2% margin (`pad_frac=0.02`). Identical
     extent and aspect (`map_aspect`) for every Konak map in a figure.
   - Place legends, callouts, and `draw_scalebar_north()` in the empty white
     areas (NW bay or SE corner); never cover any street or the SW tail.

3. Alignment & margins (mm-based):
   - Outer margin `MARGIN_MM = 3.0` mm (left/right/top; bottom 3.0 mm plus room
     for x-axis labels when needed).
   - Horizontal gutter `GUTTER_X_MM = 7.0` mm (+ y-label room when needed);
     vertical gutter `GUTTER_Y_MM = 9.0` mm (+ x-label room when needed).
   - Panel frames in the same row share top/bottom; in the same column share
     left/right (`mm_gridspec` or `add_axes_mm`).
   - Panel titles via `panel_title()`: bold 8 pt `"(a)  Title"` + optional grey
     6.8 pt subtitle directly below; fixed `x_mm` (left column = `3.0` mm,
     right column = left edge of right column's frame/axes) and shared row
     baseline `top_mm`.
   - Typography: ticks 6.5 pt, axis labels 7.0 pt, annotations >= 6.2 pt.
   - Legends via `style_legend()`: white frame, alpha 0.92, `#D5DCE5` 0.4 pt
     edge, 6.5 pt text, handlelength 1.6.

4. Harmonious palette (use only constants defined here):
   - Categorical: `BRICK` (L1 two-axis, H=3), `OCHRE` (L2 composite, H=2),
     `NAVY` (L3 NACH800), `TEAL` (L4 vulnerability), `INK` (L8 three-axis, core),
     `PLUM` (NAIN400), `PINE` (NACH800+ground), `SLATE` (H=1),
     `DENSITY_BLUE` (metric/density), `RAND_FILL`/`RAND_LINE` (random baseline).
   - Continuous sequential: `SEQ` (warm: more = worse/higher) and `SEQ_COOL`
     (cool: neutral magnitudes). Signed values only: `DIVERGING`.
   - Background streets: `ROAD_FAINT` ("#D5DCE5"), 0.25 pt. Highlighted: 0.6-0.9 pt.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterable

import geopandas as gpd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402
from shapely.geometry import LineString, MultiLineString, MultiPolygon  # noqa: E402
from shapely.geometry import Polygon as ShapelyPolygon  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

# ---------------------------------------------------------------------------
# Paths and imports (house style read-only)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
P_SCRIPTS = SCRIPT_DIR.parent
PAPER = P_SCRIPTS.parent
MANUSCRIPTS = PAPER.parent
FIGKIT_DIR = MANUSCRIPTS / "_figkit"
P02_SCRIPTS = MANUSCRIPTS / "02_road_network_disruption_accessibility" / "scripts"

for _p in (str(P_SCRIPTS), str(SCRIPT_DIR), str(FIGKIT_DIR), str(P02_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import figkit as FK  # noqa: E402
import p02style as P  # noqa: E402
import p03_common as common  # noqa: E402

OUT = PAPER / "outputs"
OUT_REV2 = OUT / "rev2"
FIG_MAIN = PAPER / "figures" / "nh"
FIG_SUPP = FIG_MAIN / "supp"
SEED = common.SEED  # 20261024

# ---------------------------------------------------------------------------
# Layout & typography constants (mm-based, Springer Natural Hazards)
# ---------------------------------------------------------------------------
IN = P.IN  # 1 / 25.4 inches per mm
FULL_W_MM = 174.0
MAX_H_MM = 234.0
MARGIN_MM = 3.0
GUTTER_X_MM = 7.0
GUTTER_Y_MM = 9.0
TITLE_BLOCK_MM = 7.5
SUB_OFFSET_MM = 1.15
TITLE_OFFSET_WITH_SUB_MM = 4.25
TITLE_OFFSET_NO_SUB_MM = 1.45

FS_TITLE = 8.0
FS_SUB = 6.8
FS_LABEL = 7.0
FS_TICK = 6.5
FS_LEGEND = 6.5
FS_ANNOT = 6.3

# ---------------------------------------------------------------------------
# Binding semantic colour palette (consistent across all figures)
# ---------------------------------------------------------------------------
NAVY = P.NAVY            # #2C4A6F -- L3 NACH800, angular family
TEAL = P.TEAL            # #2A7F75 -- L4 vulnerability
PINE = P.PINE            # #2E523C -- NACH800 + ground
OCHRE = P.OCHRE          # #B87333 -- L2 composite, H=2
BRICK = P.BRICK          # #9E4740 -- L1 two-axis, H=3
PLUM = P.PLUM            # #6E4C7E -- NAIN400 (angular-local)
INK = P.INK              # #1E293B -- L8 three-axis, core outline, primary text
SOFT = P.SOFT            # #64748B -- secondary text / subtitles / muted ticks
GRID = P.GRID            # #E2E8F0 -- chart gridlines
SLATE = "#8FA9C4"        # H=1, soft blue-slate
DENSITY_BLUE = "#6E8EAD" # metric / density-type centrality measures
DENSITY_LIGHT = "#9CB4CB"

RAND_FILL = "#D9DEE5"    # random baseline band fill
RAND_LINE = "#8A94A3"    # random baseline dotted line

AREA_FILL = "#F3F5F8"    # flat study-area fill under streets
DIST_EDGE = "#8FA0B5"    # thin study-area outline (SLATE-ish, 0.5 pt)
FRAME_EDGE = "#CBD5E1"   # map frame border (0.5 pt)
LEGEND_EDGE = "#D5DCE5"  # legend & callout box border (0.4 pt)
ROAD_FAINT = "#D5DCE5"   # context background streets (0.25 pt)
ROAD_MID = "#CBD5E1"

# Backwards-compatible aliases
LAND_BG = AREA_FILL
SEA_BG = "#FFFFFF"

HALO = [pe.withStroke(linewidth=1.8, foreground="white")]
HALO_THIN = [pe.withStroke(linewidth=1.2, foreground="white")]

# Ground-condition score H semantic colours
H_COLORS = {
    1: SLATE,   # #8FA9C4 (low)
    2: OCHRE,   # #B87333 (moderate)
    3: BRICK,   # #9E4740 (high)
}

# 5-class vulnerability palette (1 = most vulnerable -> 5 = least vulnerable)
CLASS5_COLORS = {
    1: BRICK,      # #9E4740 (most vulnerable)
    2: OCHRE,      # #B87333 (high vulnerability)
    3: "#E3DAC9",  # warm neutral sand (moderate)
    4: SLATE,      # #8FA9C4 (low vulnerability)
    5: NAVY,       # #2C4A6F (least vulnerable)
}

# Unified sequential & diverging colormaps
SEQ = LinearSegmentedColormap.from_list(
    "nh_seq_warm",
    ["#F6F1EA", OCHRE, BRICK, "#5E1F1A"],
    N=256,
)
SEQ_COOL = LinearSegmentedColormap.from_list(
    "nh_seq_cool",
    ["#EEF3F8", SLATE, NAVY],
    N=256,
)
DIVERGING = LinearSegmentedColormap.from_list(
    "nh_diverging",
    [BRICK, "#FFFFFF", NAVY],
    N=256,
)

# Backwards-compatible colormap aliases (all mapped to the unified ramps)
FAIL_CMAP = SEQ
DIST_CMAP = SEQ
HEAT_WARM = SEQ
HEAT_BLUE = SEQ_COOL


# ---------------------------------------------------------------------------
# Style, figure lifecycle, and mm-based layout helpers
# ---------------------------------------------------------------------------
def configure_style() -> None:
    """Apply house style (Lato, clean spines, fonttype 42, binding font sizes)."""
    P.configure()
    mpl.rcParams.update({
        "font.size": 7.0,
        "axes.titlesize": FS_TITLE,
        "axes.labelsize": FS_LABEL,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LEGEND,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": LEGEND_EDGE,
        "legend.framealpha": 0.92,
        "legend.handlelength": 1.6,
        "axes.edgecolor": SOFT,
        "axes.linewidth": 0.55,
        "grid.color": GRID,
        "grid.linewidth": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def new_figure(h_mm: float, w_mm: float = FULL_W_MM) -> plt.Figure:
    """Create a figure in millimetres (default 174 mm wide, height <= 234 mm)."""
    assert h_mm <= MAX_H_MM, f"Height {h_mm:.1f} mm exceeds {MAX_H_MM:.0f} mm limit"
    return plt.figure(figsize=(w_mm * IN, h_mm * IN), facecolor="white")


def fig_size_mm(fig: plt.Figure) -> tuple[float, float]:
    """Return (width_mm, height_mm) of a matplotlib Figure."""
    return (fig.get_figwidth() / IN, fig.get_figheight() / IN)


def mm_to_fx(fig: plt.Figure, x_mm: float) -> float:
    """Convert horizontal millimetres to figure x-fraction [0, 1]."""
    return x_mm / (fig.get_figwidth() / IN)


def mm_to_fy(fig: plt.Figure, y_mm: float) -> float:
    """Convert vertical millimetres to figure y-fraction [0, 1]."""
    return y_mm / (fig.get_figheight() / IN)


def add_axes_mm(
    fig: plt.Figure,
    x_mm: float,
    y_mm: float,
    w_mm: float,
    h_mm: float,
    **kwargs,
) -> plt.Axes:
    """Add an axes placed by exact millimetre coordinates (bottom-left origin)."""
    fw, fh = fig_size_mm(fig)
    return fig.add_axes([x_mm / fw, y_mm / fh, w_mm / fw, h_mm / fh], **kwargs)


def axes_box_mm(fig: plt.Figure, ax: plt.Axes) -> tuple[float, float, float, float]:
    """Return (x0_mm, y0_mm, x1_mm, y1_mm) of an axes in figure millimetres."""
    fw, fh = fig_size_mm(fig)
    pos = ax.get_position()
    return (pos.x0 * fw, pos.y0 * fh, pos.x1 * fw, pos.y1 * fh)


def mm_gridspec(
    fig: plt.Figure,
    nrows: int,
    ncols: int,
    left_mm: float = MARGIN_MM,
    right_mm: float = MARGIN_MM,
    top_mm: float = MARGIN_MM + TITLE_BLOCK_MM,
    bottom_mm: float = MARGIN_MM,
    col_gap_mm: float = GUTTER_X_MM,
    row_gap_mm: float = GUTTER_Y_MM,
    width_ratios: list[float] | None = None,
    height_ratios: list[float] | None = None,
) -> gridspec.GridSpec:
    """Build a matplotlib GridSpec with exact millimetre margins and gutters.

    Panel frames in the same row share identical top and bottom edges; panels
    in the same column share identical left and right edges.
    """
    fw, fh = fig_size_mm(fig)
    avail_w = fw - left_mm - right_mm
    avail_h = fh - top_mm - bottom_mm
    assert avail_w > 0 and avail_h > 0, "Margins exceed figure dimensions"

    if ncols > 1:
        avg_w = (avail_w - (ncols - 1) * col_gap_mm) / ncols
        assert avg_w > 0, "Horizontal gutters exceed available width"
        wspace = col_gap_mm / avg_w
    else:
        wspace = 0.0

    if nrows > 1:
        avg_h = (avail_h - (nrows - 1) * row_gap_mm) / nrows
        assert avg_h > 0, "Vertical gutters exceed available height"
        hspace = row_gap_mm / avg_h
    else:
        hspace = 0.0

    return gridspec.GridSpec(
        nrows,
        ncols,
        figure=fig,
        left=left_mm / fw,
        right=1.0 - right_mm / fw,
        bottom=bottom_mm / fh,
        top=1.0 - top_mm / fh,
        wspace=wspace,
        hspace=hspace,
        width_ratios=width_ratios,
        height_ratios=height_ratios,
    )


def panel_title(
    fig: plt.Figure,
    ax: plt.Axes,
    tag: str,
    title: str,
    sub: str | None = None,
    x_mm: float | None = None,
    top_mm: float | None = None,
    reserve_sub: bool = True,
) -> tuple[mpl.text.Text, mpl.text.Text | None]:
    """Place a standardized panel title `(tag)  Title` and optional grey subtitle.

    Uses `fig.text` at exact millimetre coordinates so tags/titles across a row
    share the identical baseline `top_mm`, left-column tags sit at `x_mm=3.0`,
    and right-column tags sit at the right column's frame/axes left edge.
    """
    fw, fh = fig_size_mm(fig)
    ax_x0, _, _, ax_y1 = axes_box_mm(fig, ax)
    x = ax_x0 if x_mm is None else x_mm
    y_top = ax_y1 if top_mm is None else top_mm

    sub_txt = None
    if sub:
        sub_txt = fig.text(
            x / fw,
            (y_top + SUB_OFFSET_MM) / fh,
            sub,
            fontsize=FS_SUB,
            color=SOFT,
            ha="left",
            va="bottom",
        )
    y_title = y_top + (TITLE_OFFSET_WITH_SUB_MM if (sub or reserve_sub) else TITLE_OFFSET_NO_SUB_MM)
    title_txt = fig.text(
        x / fw,
        y_title / fh,
        f"({tag})  {title}",
        fontsize=FS_TITLE,
        fontweight="bold",
        color=INK,
        ha="left",
        va="bottom",
    )
    return title_txt, sub_txt


def style_legend(
    ax: plt.Axes,
    handles: list | None = None,
    loc: str = "upper left",
    bbox_to_anchor: tuple[float, float] | None = None,
    fontsize: float = FS_LEGEND,
    handlelength: float = 1.6,
    framealpha: float = 0.92,
    edgecolor: str = LEGEND_EDGE,
    zorder: float = 25.0,
    title: str | None = None,
    title_fontsize: float | None = None,
    **kwargs,
) -> mpl.legend.Legend:
    """Create a harmonized legend matching the common rules everywhere."""
    leg_kw: dict[str, Any] = dict(
        loc=loc,
        fontsize=fontsize,
        handlelength=handlelength,
        handletextpad=kwargs.pop("handletextpad", 0.45),
        labelspacing=kwargs.pop("labelspacing", 0.30),
        borderpad=kwargs.pop("borderpad", 0.38),
        frameon=True,
        facecolor="white",
        edgecolor=edgecolor,
        framealpha=framealpha,
    )
    if bbox_to_anchor is not None:
        leg_kw["bbox_to_anchor"] = bbox_to_anchor
    if title is not None:
        leg_kw["title"] = title
        leg_kw["title_fontsize"] = title_fontsize or fontsize
    leg_kw.update(kwargs)

    leg = ax.legend(handles=handles, **leg_kw) if handles is not None else ax.legend(**leg_kw)
    leg.get_frame().set_linewidth(0.4)
    if title is not None:
        leg.get_title().set_fontweight("bold")
        leg.get_title().set_color(INK)
    leg.set_zorder(zorder)
    return leg


def callout_box(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    ha: str = "left",
    va: str = "top",
    fontsize: float = FS_ANNOT,
    zorder: float = 22.0,
    linespacing: float = 1.22,
    **kwargs,
) -> mpl.text.Text:
    """Place a clean white-framed annotation box matching the legend style."""
    return ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=kwargs.pop("color", INK),
        linespacing=linespacing,
        zorder=zorder,
        bbox=dict(
            boxstyle="round,pad=0.28,rounding_size=0.14",
            facecolor="white",
            edgecolor=LEGEND_EDGE,
            linewidth=0.4,
            alpha=0.92,
        ),
        **kwargs,
    )


def save_nh_figure(fig: plt.Figure, out_stem: Path | str, dpi: int = 600) -> dict[str, Any]:
    """Save 600-dpi PNG and vector PDF (fonttype 42, < 10 MB) to `out_stem`."""
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, facecolor="white")
    fig.savefig(pdf_path, dpi=dpi, facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    png_mb = png_path.stat().st_size / (1024 * 1024)
    pdf_mb = pdf_path.stat().st_size / (1024 * 1024)
    print(f"Saved {png_path.name} ({png_mb:.2f} MB) and {pdf_path.name} ({pdf_mb:.2f} MB)")
    if pdf_mb >= 10.0:
        print(f"  WARNING: {pdf_path.name} is {pdf_mb:.2f} MB (>= 10 MB limit)")
    return {"png": str(png_path), "pdf": str(pdf_path), "png_mb": round(png_mb, 3), "pdf_mb": round(pdf_mb, 3)}


def save_figure(fig: plt.Figure, stem: str, dpi: int = 600) -> dict[str, Any]:
    """Save 600-dpi PNG and vector PDF into P/figures/nh/supp/ (backwards-compatible)."""
    return save_nh_figure(fig, FIG_SUPP / stem, dpi=dpi)


# ---------------------------------------------------------------------------
# Geometry loaders, clipping, and fast LineCollection builders
# ---------------------------------------------------------------------------
def dissolve_clean(geoms: Iterable, buf_m: float = 1.0):
    """Dissolve polygons with a +buf/-buf cycle to eliminate internal slivers."""
    return unary_union([g.buffer(buf_m) for g in geoms if g is not None and not g.is_empty]).buffer(-buf_m)


def clip_to_study_area(gdf: gpd.GeoDataFrame | gpd.GeoSeries, dist_geom):
    """Clip a GeoDataFrame or GeoSeries strictly to `dist_geom`."""
    return gpd.clip(gdf, dist_geom)


def _geom_to_segments(geom) -> list[np.ndarray]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        coords = np.asarray(geom.coords, dtype=float)
        return [coords[:, :2]] if len(coords) >= 2 else []
    if isinstance(geom, MultiLineString):
        out = []
        for g in geom.geoms:
            coords = np.asarray(g.coords, dtype=float)
            if len(coords) >= 2:
                out.append(coords[:, :2])
        return out
    return []


def extract_street_segments(gdf: gpd.GeoDataFrame) -> tuple[list[np.ndarray], np.ndarray]:
    """Convert street GeoDataFrame geometries into flat segment list + parent row index."""
    segs: list[np.ndarray] = []
    parents: list[int] = []
    for i, geom in enumerate(gdf.geometry.values):
        parts = _geom_to_segments(geom)
        for p in parts:
            segs.append(p)
            parents.append(i)
    return segs, np.asarray(parents, dtype=np.int32)


def load_konak_base() -> dict[str, Any]:
    """Load Konak streets (sorted by OBJECTID, matching ph1_streets.csv) and clean outlines.

    Returns street GeoDataFrame, 113-neighbourhood GeoDataFrame, sliver-free
    dissolved core and district polygons, pre-extracted LineCollection segments,
    district bounds (`dist_geom.bounds`), and map aspect ratio (`w / h`).
    """
    gdf_str = gpd.read_file(OUT / "ph1_layers.gpkg", layer="streets")
    gdf_str = gdf_str.sort_values("OBJECTID").reset_index(drop=True)

    mah = gpd.read_file(common.KONAK_GPKG, layer="mahalle")
    mah["nbhd"] = mah["mahalle"].map(common.fold_name)
    mah = mah[mah["nbhd"] != "adalet"].copy()
    cnames = set(common.core_names())
    mah["core"] = mah["nbhd"].isin(cnames)
    mah["level"] = np.where(mah["core"], "core", "belt")
    if mah.crs != gdf_str.crs:
        mah = mah.to_crs(gdf_str.crs)

    core_geom = dissolve_clean(mah[mah["core"]].geometry, buf_m=1.0)
    dist_geom = dissolve_clean(mah.geometry, buf_m=1.0)

    segs, parents = extract_street_segments(gdf_str)
    bounds = tuple(float(v) for v in dist_geom.bounds)  # (x0, y0, x1, y1)
    map_aspect = (bounds[2] - bounds[0]) / (bounds[3] - bounds[1])

    return {
        "streets": gdf_str,
        "mahalle": mah,
        "core_geom": core_geom,
        "dist_geom": dist_geom,
        "segs": segs,
        "parents": parents,
        "bounds": bounds,
        "map_aspect": map_aspect,
    }


def setup_map_ax(
    ax: plt.Axes,
    bounds: tuple[float, float, float, float],
    pad_frac: float = 0.02,
    border_color: str = FRAME_EDGE,
    border_lw: float = 0.5,
    facecolor: str = "white",
) -> tuple[float, float, float, float]:
    """Configure a clean white map axis cropped to bounds + pad_frac (default 2%)."""
    x0, y0, x1, y1 = bounds
    dx = (x1 - x0) * pad_frac
    dy = (y1 - y0) * pad_frac
    ax.set_xlim(x0 - dx, x1 + dx)
    ax.set_ylim(y0 - dy, y1 + dy)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)
    ax.set_facecolor(facecolor)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(border_color)
        sp.set_linewidth(border_lw)
    return (x0 - dx, y0 - dy, x1 + dx, y1 + dy)


def _iter_polygons(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, ShapelyPolygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, ShapelyPolygon)]


def draw_polygon_fill(
    ax: plt.Axes,
    geom,
    fc: str = AREA_FILL,
    ec: str = "none",
    lw: float = 0.4,
    zorder: float = 1.0,
    alpha: float = 1.0,
) -> None:
    """Fill polygon exteriors cleanly."""
    for poly in _iter_polygons(geom):
        xs, ys = poly.exterior.xy
        ax.add_patch(Polygon(
            np.column_stack([xs, ys]), closed=True,
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder, alpha=alpha,
        ))


def draw_polygon_outline(
    ax: plt.Axes,
    geom,
    color: str = INK,
    lw: float = 0.9,
    ls: str = "-",
    zorder: float = 8.0,
    halo: bool = True,
    alpha: float = 1.0,
) -> None:
    """Draw polygon exterior boundary ONLY (no internal slivers), with optional subtle white halo."""
    pe_list = [pe.withStroke(linewidth=lw + 1.1, foreground="white", alpha=0.88), pe.Normal()] if halo else None
    for poly in _iter_polygons(geom):
        xs, ys = poly.exterior.xy
        ln, = ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=zorder, alpha=alpha, solid_joinstyle="round")
        if pe_list:
            ln.set_path_effects(pe_list)


def setup_study_map(
    ax: plt.Axes,
    base: dict[str, Any],
    pad_frac: float = 0.02,
    draw_fill: bool = True,
    draw_dist_edge: bool = False,
    border_color: str = FRAME_EDGE,
    border_lw: float = 0.5,
) -> tuple[float, float, float, float]:
    """Initialize a Konak study-area map: white background, +2% extent, flat AREA_FILL."""
    mb = setup_map_ax(
        ax, base["bounds"], pad_frac=pad_frac,
        border_color=border_color, border_lw=border_lw, facecolor="white",
    )
    if draw_fill:
        draw_polygon_fill(ax, base["dist_geom"], fc=AREA_FILL, ec="none", zorder=1.0)
    if draw_dist_edge:
        draw_polygon_outline(ax, base["dist_geom"], color=DIST_EDGE, lw=0.5, zorder=2.5, halo=False)
    return mb


def finish_study_map(
    ax: plt.Axes,
    base: dict[str, Any],
    pad_frac: float = 0.02,
    draw_core: bool = True,
    draw_dist_edge: bool = True,
    core_lw: float = 0.9,
    dist_lw: float = 0.5,
    border_color: str = FRAME_EDGE,
    border_lw: float = 0.5,
) -> tuple[float, float, float, float]:
    """Finalize a Konak study-area map with crisp district + core exterior outlines."""
    if draw_dist_edge:
        draw_polygon_outline(ax, base["dist_geom"], color=DIST_EDGE, lw=dist_lw, zorder=6.5, halo=False)
    if draw_core:
        draw_polygon_outline(ax, base["core_geom"], color=INK, lw=core_lw, zorder=8.0, halo=True)
    return setup_map_ax(
        ax, base["bounds"], pad_frac=pad_frac,
        border_color=border_color, border_lw=border_lw, facecolor="white",
    )


def plot_streets(
    ax: plt.Axes,
    segs: list[np.ndarray],
    parents: np.ndarray,
    mask: np.ndarray | None = None,
    colors: Any = ROAD_FAINT,
    lw: float | np.ndarray = 0.25,
    alpha: float = 1.0,
    zorder: float = 3.0,
    rasterized: bool = True,
) -> LineCollection:
    """Fast rasterized LineCollection street renderer."""
    if mask is not None:
        keep = mask[parents]
        sub_segs = [s for s, k in zip(segs, keep) if k]
        if isinstance(colors, (list, np.ndarray)) and not isinstance(colors, str):
            colors_arr = np.asarray(colors)
            if len(colors_arr) == len(mask):
                sub_cols = colors_arr[parents[keep]]
            else:
                sub_cols = colors_arr[keep]
        else:
            sub_cols = colors
        if isinstance(lw, np.ndarray):
            sub_lw = lw[parents[keep]] if len(lw) == len(mask) else lw[keep]
        else:
            sub_lw = lw
    else:
        sub_segs = segs
        if isinstance(colors, (list, np.ndarray)) and not isinstance(colors, str):
            colors_arr = np.asarray(colors)
            sub_cols = colors_arr[parents] if len(colors_arr) != len(segs) else colors_arr
        else:
            sub_cols = colors
        if isinstance(lw, np.ndarray):
            sub_lw = lw[parents] if len(lw) != len(segs) else lw
        else:
            sub_lw = lw

    lc = LineCollection(
        sub_segs, colors=sub_cols, linewidths=sub_lw, alpha=alpha,
        capstyle="round", joinstyle="round", zorder=zorder, rasterized=rasterized,
    )
    ax.add_collection(lc)
    return lc


def draw_scalebar_north(
    ax: plt.Axes,
    length_m: float = 2000.0,
    loc: tuple[float, float] = (0.71, 0.055),
    north_offset_x: float | None = None,
    fontsize: float = FS_TICK,
    bar_h_frac: float | None = None,
    show_north: bool = True,
    north_loc: tuple[float, float] | None = None,
) -> None:
    """Draw one consistent compact scale-bar + split north-arrow block.

    Physical proportions (bar thickness 0.9 mm, north arrow height 4.4 mm,
    gap 3.2 mm) are computed from the axes' physical mm size so the block has
    the same crisp appearance across maps of different sizes.
    """
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    w, h = x1 - x0, y1 - y0

    fw, fh = fig_size_mm(ax.figure)
    pos = ax.get_position()
    ax_w_mm = max(pos.width * fw, 10.0)
    ax_h_mm = max(pos.height * fh, 10.0)
    m_per_mm_x = w / ax_w_mm
    m_per_mm_y = h / ax_h_mm

    sx = x0 + loc[0] * w
    sy = y0 + loc[1] * h
    bh = (bar_h_frac * h) if bar_h_frac is not None else (0.95 * m_per_mm_y)
    half = length_m / 2.0

    # Two alternating segments (dark INK, white with INK edge)
    ax.add_patch(Rectangle((sx, sy), half, bh, facecolor=INK, edgecolor=INK, lw=0.5, zorder=12))
    ax.add_patch(Rectangle((sx + half, sy), half, bh, facecolor="white", edgecolor=INK, lw=0.5, zorder=12))

    label_km = (
        f"{int(length_m / 1000)} km"
        if length_m >= 1000 and length_m % 1000 == 0
        else (f"{length_m / 1000:.1f} km" if length_m >= 1000 else f"{int(length_m)} m")
    )
    txt_y = sy + bh + 0.75 * m_per_mm_y
    ax.text(sx, txt_y, "0", fontsize=fontsize, color=INK, ha="left", va="bottom",
            zorder=13, path_effects=HALO_THIN)
    ax.text(sx + length_m, txt_y, label_km, fontsize=fontsize, color=INK, ha="right", va="bottom",
            zorder=13, path_effects=HALO_THIN)

    if show_north:
        if north_loc is not None:
            nx = x0 + north_loc[0] * w
            ny = y0 + north_loc[1] * h
        elif north_offset_x is not None:
            nx = sx + length_m + north_offset_x * w
            ny = sy - 0.15 * m_per_mm_y
        else:
            nx = sx + length_m + 3.6 * m_per_mm_x
            ny = sy - 0.15 * m_per_mm_y

        arr_h = 4.2 * m_per_mm_y
        arr_w = 1.25 * m_per_mm_x
        left_tri = [(nx, ny + arr_h), (nx - arr_w, ny), (nx, ny + arr_h * 0.24)]
        right_tri = [(nx, ny + arr_h), (nx + arr_w, ny), (nx, ny + arr_h * 0.24)]
        ax.add_patch(Polygon(left_tri, closed=True, facecolor=INK, edgecolor=INK, lw=0.45, zorder=12))
        ax.add_patch(Polygon(right_tri, closed=True, facecolor="white", edgecolor=INK, lw=0.45, zorder=12))
        ax.text(
            nx, ny + arr_h + 0.6 * m_per_mm_y, "N",
            fontsize=fontsize, fontweight="bold", color=INK,
            ha="center", va="bottom", zorder=13, path_effects=HALO_THIN,
        )


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
