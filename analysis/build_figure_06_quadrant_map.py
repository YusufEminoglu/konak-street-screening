"""Figure 06 -- baseline quadrant map of the street network.

(a) the whole district, (b) the core zoom (13 core neighbourhoods, bounding box
plus 3 % a side).  Streets are joined to ``quad_baseline`` of
``ph2_streets_quadrants.csv`` on ``OBJECTID`` and drawn in the four quadrant
colours, Secondary first and Critical Axis last so that the vulnerable classes
stay on top.

Direction contract: vulnerable = KE_ni below the district median, central =
NACH 800 m at or above the district median; a higher KE_ni is therefore a *less*
vulnerable street.  The rule is printed inside the legend.

Run:  python scripts/build_figure_06_quadrant_map.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib.patheffects as pe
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
FIG_H_MM = 190.0
FIG_W_PX = int(np.ceil(FIG_W_MM / 25.4 * DPI))
FIG_H_PX = int(np.ceil(FIG_H_MM / 25.4 * DPI))
FIG_SIZE_IN = (FIG_W_PX / DPI, FIG_H_PX / DPI)

LAYERS = PAPER / "outputs" / "ph1_layers.gpkg"
QUAD_CSV = PAPER / "outputs" / "ph2_streets_quadrants.csv"
RES_JSON = PAPER / "outputs" / "ph2_results.json"
QUAD_KEYS = {"Critical Axis": "ca", "Resilient Backbone": "rb",
             "Locally Vulnerable": "lv", "Secondary": "sec"}
FIG_DIR = PAPER / "figures" / "main"
OUT_PNG = FIG_DIR / "figure_06_quadrant_map.png"

KE = r"KE$_{\mathrm{ni}}$"

CLASSES = [
    ("Secondary", S.COLOR_SLATE_LIGHT),
    ("Locally Vulnerable", S.COLOR_PEACH),
    ("Resilient Backbone", S.COLOR_TEAL),
    ("Critical Axis", S.COLOR_CRIMSON),
]                                     # draw order: least vulnerable first
MAP_BACKDROP = "#F8FAFC"

# --- layout (millimetres, origin bottom left) --------------------------------
MARGIN = 2.0
GAP = 3.0
H_A, H_B = 95.0, 85.0
Y_A = MARGIN + H_B + GAP              # bottom of panel (a)
Y_B = MARGIN
MAP_RIGHT = FIG_W_MM - MARGIN         # both maps share their right edge
LEG_COL = 59.0                        # left column: legend, north arrow, scale bar

# --- core-neighbourhood labels in panel (b) ---------------------------------
# dx, dy in millimetres from the representative point of the polygon; a leader
# line is drawn when the label has to sit outside its polygon.
LABELS_B = {
    "alsancak":     dict(dx=0.0, dy=0.0),
    "akdeniz":      dict(dx=0.0, dy=-2.0),
    "ismet kaptan": dict(dx=0.0, dy=2.6),
    "kahramanlar":  dict(dx=0.0, dy=3.0),
    "hilal":        dict(dx=0.0, dy=-2.2),
    "ege":          dict(dx=0.0, dy=0.0),
    "kultur":       dict(dx=0.0, dy=0.0),
    "mimar sinan":  dict(dx=2.5, dy=0.0),
    "umurbey":      dict(dx=0.0, dy=0.0),
    "yenisehir":    dict(dx=0.0, dy=0.0),
    "mersinli":     dict(dx=0.0, dy=0.0),
    "halkapinar":   dict(dx=0.0, dy=0.0),
    "cinarli":      dict(dx=0.0, dy=0.0),
}


def load_data():
    """Return (streets with quad_baseline, mahalle, adalet, counts)."""
    _bina, _yol, mahalle, _counts = C.load_district()
    raw = gpd.read_file(C.KONAK_GPKG, layer="mahalle")
    raw["nbhd"] = raw["mahalle"].map(C.fold_name)
    adalet = raw[raw["nbhd"] == "adalet"].copy()
    if len(adalet) != 1:
        raise RuntimeError(f"expected one Adalet polygon, found {len(adalet)}")

    streets = gpd.read_file(LAYERS, layer="streets")[["OBJECTID", "geometry"]].copy()
    quad = __import__("pandas").read_csv(QUAD_CSV)[["OBJECTID", "level", "quad_baseline",
                                                    "KE_ni", "nach_800"]]
    if not quad["OBJECTID"].is_unique:
        raise RuntimeError("ph2_streets_quadrants.csv is not unique on OBJECTID")
    merged = streets.merge(quad, on="OBJECTID", how="left", validate="one_to_one")
    if merged["quad_baseline"].isna().any():
        raise RuntimeError(f"{int(merged['quad_baseline'].isna().sum())} streets without a quadrant")
    if len(merged) != len(streets):
        raise RuntimeError("merge changed the number of streets")
    counts = merged["quad_baseline"].value_counts().to_dict()
    assert sum(counts.values()) == len(merged)
    core_counts = merged.loc[merged["level"] == "core", "quad_baseline"].value_counts().to_dict()
    # the map counts must reproduce the ph2 results (Table 6, district thresholds)
    res = json.loads(RES_JSON.read_text(encoding="utf-8"))
    for name, key in QUAD_KEYS.items():
        assert counts.get(name, 0) == res[f"quad_district_{key}_n"], (name, counts.get(name))
        assert core_counts.get(name, 0) == res[f"quad_core_{key}_n"], (name, core_counts.get(name))
    return merged, mahalle, adalet, (counts, core_counts)


def district_bounds(mahalle: gpd.GeoDataFrame, adalet: gpd.GeoDataFrame) -> np.ndarray:
    b = np.array(mahalle.total_bounds, float)
    ab = np.array(adalet.total_bounds, float)
    b[:2] = np.minimum(b[:2], ab[:2])
    b[2:] = np.maximum(b[2:], ab[2:])
    return b


def core_bounds(mahalle: gpd.GeoDataFrame, pad: float = 0.03) -> np.ndarray:
    core = mahalle[mahalle["core"]]
    if len(core) != 13:
        raise RuntimeError(f"expected 13 core neighbourhoods, found {len(core)}")
    b = np.array(core.total_bounds, float)
    dx, dy = (b[2] - b[0]) * pad, (b[3] - b[1]) * pad
    return np.array([b[0] - dx, b[1] - dy, b[2] + dx, b[3] + dy])


def add_map(fig, y0: float, height: float, bounds: np.ndarray, streets,
            mahalle, adalet, lw: float, excluded_label: bool, outline: bool = False):
    """Draw one map panel and return its axes."""
    aspect = (bounds[2] - bounds[0]) / (bounds[3] - bounds[1])
    width = height * aspect
    x0 = MAP_RIGHT - width
    ax = fig.add_axes([x0 / FIG_W_MM, y0 / FIG_H_MM, width / FIG_W_MM, height / FIG_H_MM])

    mahalle.plot(ax=ax, facecolor=MAP_BACKDROP, edgecolor="none", zorder=1)
    mahalle.dissolve().boundary.plot(ax=ax, color=S.INK_SOFT, linewidth=0.35, zorder=2)
    adalet.plot(ax=ax, facecolor=S.SURFACE, edgecolor=S.COLOR_SLATE, linewidth=0.3,
                hatch="////", zorder=2)
    if outline:
        mahalle[mahalle["core"]].plot(ax=ax, facecolor=S.SURFACE, edgecolor="none",
                                      zorder=2.5)
    for name, colour in CLASSES:
        sub = streets[streets["quad_baseline"] == name]
        if len(sub):
            sub.plot(ax=ax, color=colour, linewidth=lw, zorder=3, rasterized=True)
    if outline:
        core = mahalle[mahalle["core"]]
        core.boundary.plot(ax=ax, color=S.SURFACE, linewidth=2.4, zorder=19)
        core.boundary.plot(ax=ax, color=S.INK, linewidth=0.6, zorder=20)
    # the bounds and the (empty) axis labels must be set last: every geopandas
    # plot call re-applies its own autoscaling and "Easting/Northing [metre]" labels
    S.set_clean_map_bounds(ax, tuple(bounds), pad=0.0)
    ax.set_xlabel("")
    ax.set_ylabel("")

    clip = adalet.geometry.intersection(shapely_box(*bounds)).iloc[0]
    if excluded_label and not clip.is_empty and clip.area > 0:
        pt = clip.representative_point()
        ax.text(pt.x, pt.y, "excluded", fontsize=7.0, style="italic", color=S.INK,
                ha="center", va="center", zorder=25,
                bbox=dict(facecolor=S.SURFACE, edgecolor="none", pad=0.9, alpha=0.92))
    pos = ax.get_position()
    assert abs(pos.width * FIG_W_MM - width) < 0.3, (pos.width * FIG_W_MM, width)
    assert np.allclose(ax.get_xlim(), (bounds[0], bounds[2]), rtol=1e-6, atol=0.5)
    assert np.allclose(ax.get_ylim(), (bounds[1], bounds[3]), rtol=1e-6, atol=0.5)
    return ax, x0, width


def label_core(ax, mahalle, bounds, x_mm_to_data, selected_mm):
    """Place the 13 core names, with a leader line where the name leaves its polygon."""
    core = mahalle[mahalle["core"]]
    halo = [pe.withStroke(linewidth=1.8, foreground="white")]
    texts = []
    for _, row in core.iterrows():
        spec = LABELS_B[row["nbhd"]]
        pt = row.geometry.representative_point()
        tx = pt.x + spec["dx"] / selected_mm
        ty = pt.y + spec["dy"] / selected_mm
        txt = title_case(row["mahalle"])
        if spec.get("leader"):
            texts.append(ax.annotate(
                txt, xy=(pt.x, pt.y), xytext=(tx, ty), textcoords="data",
                ha="center", va="center", fontsize=7.0, color=S.INK,
                zorder=22, path_effects=halo,
                arrowprops=dict(arrowstyle="-", color=S.INK, linewidth=0.45,
                                shrinkA=1.2, shrinkB=0.8)))
        else:
            texts.append(ax.text(tx, ty, txt, ha="center", va="center", fontsize=7.0,
                                 color=S.INK, zorder=22, path_effects=halo))
    return texts


def check_labels(ax, texts) -> None:
    """Assert that no two core-name labels overlap."""
    fig = ax.figure
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    boxes = [(t.get_text(), t.get_window_extent(ren)) for t in texts]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if a.overlaps(b):
                raise AssertionError(f"labels overlap: {boxes[i][0]!r} / {boxes[j][0]!r}")
    print(f"core labels: {len(boxes)} placed, none overlapping")


_TR_LOWER = {"I": "\u0131", "\u0130": "i"}


def title_case(name: str) -> str:
    words = []
    for word in str(name).split():
        head, rest = word[0], word[1:]
        rest = "".join(_TR_LOWER.get(ch, ch.lower()) for ch in rest)
        words.append(head + rest)
    return " ".join(words)


def draw_legend(canvas, x0: float, y_bottom: float, counts: tuple) -> list:
    """Unframed quadrant legend in millimetres; returns the text artists."""
    counts, core_counts = counts
    rows: list[tuple[str, object, float]] = [("title", "Baseline quadrant", 4.0),
                                              ("note", "n: district / core (b)", 3.6)]
    for name, _colour in reversed(CLASSES):
        rows.append(("entry", name, 3.7))
    rows.append(("gap", None, 1.6))
    rows.append(("note", "vulnerable: " + KE + " below district median;", 3.4))
    rows.append(("note", "central: NACH 800 m at or above", 3.4))
    rows.append(("note", "district median", 3.4))
    total = sum(r[2] for r in rows)

    artists = []
    y = y_bottom + total
    colours = dict(CLASSES)
    for kind, payload, step in rows:
        y -= step
        if kind == "title":
            artists.append(canvas.text(x0, y, payload, fontsize=7.5, fontweight="bold",
                                       color=S.INK, va="bottom", ha="left"))
        elif kind == "note":
            artists.append(canvas.text(x0, y, payload, fontsize=7.0, style="italic",
                                       color=S.INK_SOFT, va="bottom", ha="left"))
        elif kind == "entry":
            name = payload
            canvas.add_patch(Rectangle((x0, y - 0.2), 4.6, 0.9, facecolor=colours[name],
                                       edgecolor="none", zorder=61))
            artists.append(canvas.text(
                x0 + 6.0, y, f"{name} ({counts[name]:,} / {core_counts[name]:,})",
                fontsize=7.0,
                color=S.INK, va="bottom", ha="left"))
    return artists


def draw_scale_bar(canvas, x0: float, y0: float, total_mm: float, total_m: float) -> None:
    """Alternating block scale bar with its labels below the blocks."""
    seg_w = total_mm / 4.0
    for i in range(4):
        canvas.add_patch(Rectangle((x0 + i * seg_w, y0), seg_w, 1.3,
                                   facecolor=S.INK if i % 2 == 0 else S.SURFACE,
                                   edgecolor=S.INK, linewidth=0.6, zorder=60))
    canvas.text(x0, y0 - 0.8, "0", fontsize=7.0, color=S.INK, ha="center",
                va="top", zorder=61)
    canvas.text(x0 + total_mm / 2, y0 - 0.8, f"{total_m / 2000:g}", fontsize=7.0,
                color=S.INK, ha="center", va="top", zorder=61)
    canvas.text(x0 + total_mm, y0 - 0.8, f"{total_m / 1000:g} km", fontsize=7.0,
                color=S.INK, ha="center", va="top", zorder=61)


def build() -> Path:
    S.apply_style()
    plt.rcParams["savefig.bbox"] = "standard"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    streets, mahalle, adalet, counts = load_data()
    print("streets joined: " + ", ".join(f"{k} {v:,}" for k, v in sorted(counts[0].items())))
    print("core: " + ", ".join(f"{k} {v:,}" for k, v in sorted(counts[1].items())))

    bounds_a = district_bounds(mahalle, adalet)
    bounds_b = core_bounds(mahalle)
    asp_a = (bounds_a[2] - bounds_a[0]) / (bounds_a[3] - bounds_a[1])
    asp_b = (bounds_b[2] - bounds_b[0]) / (bounds_b[3] - bounds_b[1])
    print(f"district {bounds_a[2] - bounds_a[0]:.0f} x {bounds_a[3] - bounds_a[1]:.0f} m "
          f"(aspect {asp_a:.3f}) -> {H_A * asp_a:.1f} mm wide at {H_A:.0f} mm high")
    print(f"core     {bounds_b[2] - bounds_b[0]:.0f} x {bounds_b[3] - bounds_b[1]:.0f} m "
          f"(aspect {asp_b:.3f}) -> {H_B * asp_b:.1f} mm wide at {H_B:.0f} mm high")

    fig = plt.figure(figsize=FIG_SIZE_IN, dpi=DPI, facecolor=S.SURFACE)
    canvas = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    canvas.set_xlim(0.0, FIG_W_MM)
    canvas.set_ylim(0.0, FIG_H_MM)
    canvas.axis("off")
    canvas.patch.set_alpha(0.0)
    canvas.set_zorder(10)               # furniture sits above the map axes

    ax_a, x0_a, w_a = add_map(fig, Y_A, H_A, bounds_a, streets, mahalle, adalet, lw=0.5,
                              excluded_label=True)
    ax_b, x0_b, w_b = add_map(fig, Y_B, H_B, bounds_b, streets, mahalle, adalet, lw=0.9,
                              excluded_label=True, outline=True)

    selected_mm = (H_B * asp_b) / (bounds_b[2] - bounds_b[0])
    core_texts = label_core(ax_b, mahalle, bounds_b, None, selected_mm)
    check_labels(ax_b, core_texts)

    # panel tags
    canvas.text(MARGIN, Y_A + H_A - 1.0, "(a)", fontsize=9.0, fontweight="bold",
                color=S.INK, ha="left", va="top", zorder=62)
    canvas.text(MARGIN, Y_B + H_B - 1.0, "(b)", fontsize=9.0, fontweight="bold",
                color=S.INK, ha="left", va="top", zorder=62)

    # legend, north arrow, scale bar
    leg = draw_legend(canvas, MARGIN + 1.0, Y_A + 2.0, counts)
    S.add_north_arrow(canvas, cx=x0_a + 8.0, y_base=Y_A + H_A - 20.0, size_m=8.0, zorder=60)
    bar_mm = 1000.0 * selected_mm
    draw_scale_bar(canvas, x0_b - 1.5 - bar_mm, Y_B + 7.0, bar_mm, 1000.0)

    # dashed frame of the zoom window in panel (a)
    core_box = mahalle[mahalle["core"]].total_bounds
    ax_a.add_patch(Rectangle((core_box[0], core_box[1]), core_box[2] - core_box[0],
                             core_box[3] - core_box[1], fill=False, edgecolor=S.INK,
                             linewidth=0.5, linestyle=(0, (4, 2.5)), zorder=21))

    # legend must stay inside the left column and never reach the map
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    widest = 0.0
    for a in leg:
        bb = a.get_window_extent(ren)
        (fx0, _fy0), (fx1, _fy1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        widest = max(widest, fx1 * FIG_W_MM)
    print(f"legend: widest text ends at {widest:.1f} mm "
          f"(map starts at {MAP_RIGHT - H_A * asp_a:.1f} mm)")
    assert widest < MAP_RIGHT - H_A * asp_a - 1.0, "legend runs into the map"

    fig.savefig(OUT_PNG, dpi=DPI, facecolor=S.SURFACE, bbox_inches=None)
    plt.close(fig)
    report(OUT_PNG)
    return OUT_PNG


def report(path: Path) -> None:
    """Print and assert the pixel size of the saved figure."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        dpi = im.info.get("dpi", ("?", "?"))
    print(f"{path.name}: {w} x {h} px, dpi={dpi} ({w / DPI * 25.4:.1f} x "
          f"{h / DPI * 25.4:.1f} mm)")
    assert w >= FIG_W_MM / 25.4 * DPI, f"PNG width {w} px is below {FIG_W_MM / 25.4 * DPI:.0f}"


if __name__ == "__main__":
    build()

