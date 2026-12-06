"""Rev2 W5 Part C -- Build publication figures fig_r2_uncertainty and fig_r2_ground.

Outputs (300 dpi PNG + vector PDF in figures/rev2/):
  1. fig_r2_uncertainty.(png|pdf) -- 174 mm wide horizontal range & dot plot of
     baseline Critical Axis retention by uncertainty source, ordered by median.
  2. fig_r2_ground.(png|pdf) -- 174 mm wide two-panel Konak street map:
     (a) ground-condition score H (1, 2, 3) with core neighbourhood boundary;
     (b) baseline Critical Axis streets highlighted with dark casing by H.

Uses figures_style.py house style and colour-blind safe palette.
Never prints or plots individual building data.

Run:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts\\rev2\\w5_figures.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MultipleLocator
from shapely.geometry import box as shapely_box

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
PAPER_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import figures_style as S  # noqa: E402
import p03_common as C  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

MM = 1.0 / 25.4
DPI = 300
OUT_REV2 = PAPER_DIR / "outputs" / "rev2"
OUT_PH = PAPER_DIR / "outputs"
FIG_DIR = PAPER_DIR / "figures" / "rev2"


def _save_fig(fig: plt.Figure, stem: str, w_mm: float, h_mm: float) -> tuple[Path, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=DPI, facecolor=S.SURFACE, bbox_inches=None)
    fig.savefig(
        pdf_path,
        facecolor=S.SURFACE,
        bbox_inches=None,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)

    from PIL import Image

    with Image.open(png_path) as im:
        w_px, h_px = im.size
    print(
        f"Saved {png_path.name} ({w_px}x{h_px} px, {w_px / DPI * 25.4:.1f}x{h_px / DPI * 25.4:.1f} mm @ {DPI} dpi) "
        f"+ {pdf_path.name}"
    )
    assert abs(w_px / DPI * 25.4 - w_mm) < 0.6, (w_px / DPI * 25.4, w_mm)
    return png_path, pdf_path


# =============================================================================
# FIGURE 1: fig_r2_uncertainty
# =============================================================================
def build_fig_uncertainty() -> tuple[Path, Path]:
    S.apply_style()
    plt.rcParams["savefig.bbox"] = "standard"

    df = pd.read_csv(OUT_REV2 / "w5_decomposition.csv")
    w5 = json.loads((OUT_REV2 / "w5_results.json").read_text(encoding="utf-8"))
    source_order = w5["source_order_by_retained_median_desc"]
    summary = w5["summary_by_source"]
    mc_det = w5["monte_carlo_weight_details"]
    wt_fixed_med = w5["sub_summaries"]["expert_weights_fixed_only_6"]["retained_median"]

    fig_w_mm = 174.0
    fig_h_mm = 100.0
    fig = plt.figure(figsize=(fig_w_mm * MM, fig_h_mm * MM), dpi=DPI, facecolor=S.SURFACE)

    # Explicit axes box in mm: left labels [2..43], plot [44..134], right stats [137..172]
    ax_x0, ax_y0, ax_w, ax_h = 44.0, 18.0, 88.0, 68.0
    ax = fig.add_axes([ax_x0 / fig_w_mm, ax_y0 / fig_h_mm, ax_w / fig_w_mm, ax_h / fig_h_mm])

    canvas = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    canvas.set_xlim(0.0, fig_w_mm)
    canvas.set_ylim(0.0, fig_h_mm)
    canvas.axis("off")
    canvas.patch.set_alpha(0.0)

    # Colour-blind safe palette anchored in figures_style.py
    src_colors = {
        "indicator provenance": S.COLOR_TEAL,       # #2A9D8F
        "expert weights": "#2B5B84",                # Deep steel blue
        "imputation bounds": "#64748B",             # Cool slate
        "centrality measure": S.COLOR_TERRACOTTA,   # #E06D53
        "threshold scheme": S.COLOR_CRIMSON,        # #C84B5B
    }
    src_labels = {
        "indicator provenance": "Indicator provenance\n(V1–V5, n = 5)",
        "expert weights": "Expert weights\n(6 fixed + 2 MC, n = 8)",
        "imputation bounds": "A7 imputation bounds\n(V6–V7, n = 2)",
        "centrality measure": "Centrality measure\n(11 alternatives, n = 11)",
        "threshold scheme": "Threshold scheme*\n(P60, tercile, P75, n = 3)",
    }

    n_src = len(source_order)
    y_positions = np.arange(n_src - 1, -1, -1, dtype=float)

    # Light background tint separating KE-axis vs screening-design sources
    ax.axhspan(1.5, 4.55, facecolor="#F8FAFC", edgecolor="none", zorder=0)
    ax.axhline(1.5, color=S.INK_FAINT, linestyle=(0, (3, 2.5)), linewidth=0.7, zorder=1)
    ax.text(
        1.8, 4.44, "KE vulnerability-axis perturbations",
        fontsize=6.6, style="italic", color=S.INK_SOFT, ha="left", va="top", zorder=2,
    )
    ax.text(
        1.8, 1.40, "Screening-design choices",
        fontsize=6.6, style="italic", color=S.INK_SOFT, ha="left", va="top", zorder=2,
    )

    # Helper for deterministic vertical dodge when dots are horizontally close
    def _dodge_y(vals_pct: list[float], base_y: float, thresh: float = 2.6, step: float = 0.14) -> list[float]:
        n = len(vals_pct)
        order = np.argsort(vals_pct)
        offsets = np.zeros(n, dtype=float)
        # Greedy alternating placement for crowded neighbours
        placed: list[tuple[float, float]] = []
        cand_offsets = [0.0, step, -step, 2 * step, -2 * step]
        for idx in order:
            xv = vals_pct[idx]
            chosen = 0.0
            for off in cand_offsets:
                if all(abs(xv - px) >= thresh or abs(off - py) >= step * 0.85 for px, py in placed):
                    chosen = off
                    break
            offsets[idx] = chosen
            placed.append((xv, chosen))
        return [base_y + float(o) for o in offsets]

    for y, src in zip(y_positions, source_order):
        col = src_colors[src]
        s = summary[src]
        lo = s["retained_min"] * 100.0
        hi = s["retained_max"] * 100.0
        med = s["retained_median"] * 100.0

        # Min-max horizontal range bar + end caps
        ax.plot([lo, hi], [y, y], color=col, linewidth=3.0, alpha=0.35, solid_capstyle="butt", zorder=3)
        ax.plot([lo, lo], [y - 0.15, y + 0.15], color=col, linewidth=1.1, zorder=4)
        ax.plot([hi, hi], [y - 0.15, y + 0.15], color=col, linewidth=1.1, zorder=4)

        sub = df[df["source"] == src].copy()
        fixed_sub = sub[sub["perturbation_type"] == "fixed"]
        mc_sub = sub[sub["perturbation_type"] == "mc_summary"]

        # Plot fixed perturbation dots
        if len(fixed_sub):
            fx = (fixed_sub["retained"].to_numpy(float) * 100.0).tolist()
            fy = _dodge_y(fx, y, thresh=2.4, step=0.14)
            ax.scatter(
                fx, fy,
                s=22, facecolor=col, edgecolor=S.SURFACE, linewidth=0.55,
                zorder=6,
            )

        # Plot MC median summaries (square markers with subtle p05-p95 whiskers)
        if len(mc_sub):
            for r_mc in mc_sub.itertuples(index=False):
                mc_key = r_mc.perturbation.replace("_median", "")
                p05 = mc_det[mc_key]["retained_p05"] * 100.0
                p95 = mc_det[mc_key]["retained_p95"] * 100.0
                x_mc = r_mc.retained * 100.0
                # Place both MC whiskers cleanly below the range bar so median label above is centered & clear
                y_mc = y - 0.23 if mc_key == "mc100" else y - 0.38
                ax.plot([p05, p95], [y_mc, y_mc], color=col, linewidth=0.85, linestyle="-", alpha=0.85, zorder=5)
                ax.scatter(
                    [x_mc], [y_mc],
                    s=22, marker="s", facecolor=S.SURFACE, edgecolor=col, linewidth=1.05,
                    zorder=7,
                )

        # Source median diamond + bold label centered cleanly above it
        ax.scatter(
            [med], [y],
            s=36, marker="D", facecolor=S.INK, edgecolor=S.SURFACE, linewidth=0.7,
            zorder=9,
        )
        y_txt = y + 0.27 if src == "centrality measure" else y + 0.24
        ax.text(
            med, y_txt, f"{med:.1f}%",
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=S.INK,
            zorder=10,
            bbox=dict(facecolor=S.SURFACE, edgecolor="none", pad=0.3, alpha=0.78),
        )

        # Subtle callouts for notable endpoints on threshold & centrality
        if src == "threshold scheme":
            for r_t in fixed_sub.itertuples(index=False):
                short = {"p60": "P60", "tercile": "Tercile", "p75": "P75"}[r_t.perturbation]
                ax.text(
                    r_t.retained * 100.0, y - 0.24, short,
                    ha="center", va="top", fontsize=6.5, color=S.INK_SOFT, zorder=8,
                )
        elif src == "centrality measure":
            ax.text(
                90.0, y - 0.23, "NACH 400",
                ha="center", va="top", fontsize=6.3, color=S.INK_SOFT, zorder=8,
            )
            ax.text(
                51.1, y - 0.23, "NAIN global",
                ha="center", va="top", fontsize=6.3, color=S.INK_SOFT, zorder=8,
            )

        # Right-hand summary table entry in canvas mm coordinates
        y_mm = ax_y0 + (y - (-0.65)) / (4.60 - (-0.65)) * ax_h
        canvas.text(
            136.0, y_mm,
            f"{med:4.1f}%  [{lo:4.1f}–{hi:4.1f}%]",
            ha="left", va="center", fontsize=7.0, color=S.INK,
        )

    # Right summary column header
    canvas.text(
        136.0, ax_y0 + ax_h + 2.0,
        "Median [Min–Max]",
        ha="left", va="bottom", fontsize=7.2, fontweight="bold", color=S.INK,
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([src_labels[s] for s in source_order], fontsize=7.2, color=S.INK, linespacing=1.18)
    ax.tick_params(axis="y", length=0, pad=3.5)
    ax.set_ylim(-0.65, 4.60)
    ax.set_xlim(0.0, 102.0)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.xaxis.set_minor_locator(MultipleLocator(10))
    ax.tick_params(axis="x", labelsize=7.2)
    ax.set_xlabel("Baseline Critical Axis retained (%)", fontsize=7.8, fontweight="bold", color=S.INK, labelpad=3.5)
    ax.grid(axis="x", color=S.GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.axvline(100.0, color=S.EDGE, linewidth=0.7, linestyle=":", zorder=1)

    # Top horizontal legend above plot area
    handles = [
        Line2D([0], [0], marker="D", markersize=5.2, linestyle="none",
               markerfacecolor=S.INK, markeredgecolor=S.SURFACE, markeredgewidth=0.6,
               label="Source median"),
        Line2D([0], [0], color=S.COLOR_SLATE, linewidth=3.0, alpha=0.55,
               label="Min–max range"),
        Line2D([0], [0], marker="o", markersize=4.6, linestyle="none",
               markerfacecolor=S.COLOR_TEAL, markeredgecolor=S.SURFACE, markeredgewidth=0.5,
               label="Fixed perturbation"),
        Line2D([0], [0], marker="s", markersize=4.6, linestyle="-", linewidth=0.85,
               color="#2B5B84", markerfacecolor=S.SURFACE, markeredgecolor="#2B5B84",
               markeredgewidth=1.0, label="Dirichlet MC median (p05–p95)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(42.0 / fig_w_mm, 0.985),
        ncol=2,
        fontsize=6.9,
        columnspacing=1.2,
        handletextpad=0.5,
        labelspacing=0.35,
        frameon=False,
    )

    # Footnote
    canvas.text(
        2.5, 2.0,
        f"Baseline Critical Axis: KE$_{{\\mathrm{{ni}}}}$ < district median & NACH 800 m $\\geq$ median (n = 2,499 of 11,772 streets). "
        f"Fixed-only weights median = {wt_fixed_med * 100:.1f}%.\n"
        "*Threshold schemes reduce CA size by construction (n = 441–1,460); centrality and KE perturbations keep n near baseline (2,333–3,645).",
        ha="left", va="bottom", fontsize=6.4, style="italic", color=S.INK_SOFT, linespacing=1.28,
    )

    return _save_fig(fig, "fig_r2_uncertainty", fig_w_mm, fig_h_mm)


# =============================================================================
# FIGURE 2: fig_r2_ground
# =============================================================================
def _draw_scale_bar(canvas: plt.Axes, x0: float, y0: float, total_mm: float, total_m: float) -> None:
    """Alternating 4-segment scale bar in canvas mm coordinates."""
    seg_w = total_mm / 4.0
    for i in range(4):
        canvas.add_patch(
            Rectangle(
                (x0 + i * seg_w, y0), seg_w, 1.35,
                facecolor=S.INK if i % 2 == 0 else S.SURFACE,
                edgecolor=S.INK, linewidth=0.6, zorder=60,
            )
        )
    canvas.text(x0, y0 - 0.9, "0", fontsize=7.0, color=S.INK, ha="center", va="top", zorder=61)
    canvas.text(x0 + total_mm / 2.0, y0 - 0.9, f"{total_m / 2000:g}", fontsize=7.0, color=S.INK, ha="center", va="top", zorder=61)
    canvas.text(x0 + total_mm, y0 - 0.9, f"{total_m / 1000:g} km", fontsize=7.0, color=S.INK, ha="center", va="top", zorder=61)


def build_fig_ground() -> tuple[Path, Path]:
    S.apply_style()
    plt.rcParams["savefig.bbox"] = "standard"

    # Load street geometries & join ground-condition table on OBJECTID (no building data)
    streets = gpd.read_file(OUT_PH / "ph1_layers.gpkg", layer="streets")[["OBJECTID", "geometry"]].copy()
    haz = pd.read_csv(OUT_REV2 / "w2_streets_hazard.csv")[
        ["OBJECTID", "level", "H", "ca_baseline", "uzunluk_m"]
    ].copy()
    w2 = json.loads((OUT_REV2 / "w2_results.json").read_text(encoding="utf-8"))

    assert haz["OBJECTID"].is_unique
    gdf = streets.merge(haz, on="OBJECTID", how="left", validate="one_to_one")
    assert len(gdf) == 11772 and not gdf["H"].isna().any()

    # Verify counts against w2_results.json
    h_counts = gdf["H"].value_counts().to_dict()
    assert h_counts[1] == w2["h_distribution"]["district"]["by_H"]["1"]["n"]
    assert h_counts[2] == w2["h_distribution"]["district"]["by_H"]["2"]["n"]
    assert h_counts[3] == w2["h_distribution"]["district"]["by_H"]["3"]["n"]
    ca_gdf = gdf[gdf["ca_baseline"] == 1].copy()
    non_ca_gdf = gdf[gdf["ca_baseline"] == 0].copy()
    assert len(ca_gdf) == 2499
    ca_h_counts = ca_gdf["H"].value_counts().to_dict()
    assert ca_h_counts[3] == w2["ca_vs_hazard_or"]["H_eq_3_high"]["district"]["n_ca_and_haz"] == 232

    # District & core boundaries (matching Figure 06 conventions)
    _b, _y, mahalle, _cnt = C.load_district()
    raw_m = gpd.read_file(C.KONAK_GPKG, layer="mahalle")
    raw_m["nbhd"] = raw_m["mahalle"].map(C.fold_name)
    adalet = raw_m[raw_m["nbhd"] == "adalet"].copy()
    core_union = mahalle[mahalle["core"]].dissolve()
    district_union = mahalle.dissolve()

    # District bounds including Adalet (slight 1.5% pad)
    b = np.array(mahalle.total_bounds, float)
    ab = np.array(adalet.total_bounds, float)
    raw_b = np.array([min(b[0], ab[0]), min(b[1], ab[1]), max(b[2], ab[2]), max(b[3], ab[3])])
    dx_b, dy_b = (raw_b[2] - raw_b[0]) * 0.015, (raw_b[3] - raw_b[1]) * 0.015
    bounds = np.array([raw_b[0] - dx_b, raw_b[1] - dy_b, raw_b[2] + dx_b, raw_b[3] + dy_b])
    aspect = (bounds[2] - bounds[0]) / (bounds[3] - bounds[1])

    # Colour-blind safe 3-level ground-hazard palette (strong hue + luminance contrast)
    H_COLORS = {
        1: "#5C85A6",   # Low (ZB/ZC, low liq.) -- cool steel slate blue
        2: "#E69F00",   # Moderate (TBDY ZD) -- warm amber
        3: "#B5263B",   # High (ZE / high liq.) -- deep crimson
    }
    MAP_BACKDROP = "#F8FAFC"
    NON_CA_COLOR = "#DCE3EC"

    # Layout in mm (174 mm wide, two stacked district maps aligned on the right)
    fig_w_mm = 174.0
    margin = 2.5
    gap = 4.0
    map_h = 84.0
    map_w = map_h * aspect          # ~109.1 mm
    fig_h_mm = margin + map_h + gap + map_h + margin  # 177.0 mm
    map_x0 = fig_w_mm - margin - map_w
    y_b = margin
    y_a = margin + map_h + gap

    fig = plt.figure(figsize=(fig_w_mm * MM, fig_h_mm * MM), dpi=DPI, facecolor=S.SURFACE)
    canvas = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    canvas.set_xlim(0.0, fig_w_mm)
    canvas.set_ylim(0.0, fig_h_mm)
    canvas.axis("off")
    canvas.patch.set_alpha(0.0)
    canvas.set_zorder(20)

    def _base_map(y0: float) -> plt.Axes:
        ax = fig.add_axes([map_x0 / fig_w_mm, y0 / fig_h_mm, map_w / fig_w_mm, map_h / fig_h_mm])
        mahalle.plot(ax=ax, facecolor=MAP_BACKDROP, edgecolor="none", zorder=1)
        district_union.boundary.plot(ax=ax, color=S.INK_SOFT, linewidth=0.4, zorder=2)
        adalet.plot(
            ax=ax, facecolor=S.SURFACE, edgecolor=S.COLOR_SLATE, linewidth=0.35,
            hatch="////", zorder=2,
        )
        return ax

    def _finish_map(ax: plt.Axes) -> None:
        # Core boundary outline (crisp white halo + deep charcoal line)
        core_union.boundary.plot(ax=ax, color=S.SURFACE, linewidth=2.2, zorder=15)
        core_union.boundary.plot(ax=ax, color=S.INK, linewidth=0.95, zorder=16)

        S.set_clean_map_bounds(ax, tuple(bounds), pad=0.0)
        ax.set_xlabel("")
        ax.set_ylabel("")

        clip = adalet.geometry.intersection(shapely_box(*bounds)).iloc[0]
        if not clip.is_empty and clip.area > 0:
            pt = clip.representative_point()
            ax.text(
                pt.x, pt.y, "Adalet\n(excluded)",
                fontsize=6.4, style="italic", color=S.INK_SOFT,
                ha="center", va="center", zorder=18,
                bbox=dict(facecolor=S.SURFACE, edgecolor="none", pad=0.6, alpha=0.88),
            )

    # --- Panel (a): All Konak streets coloured by H + core outline -----------
    ax_a = _base_map(y_a)
    for h_val in (1, 2, 3):
        sub = gdf[gdf["H"] == h_val]
        sub.plot(
            ax=ax_a,
            color=H_COLORS[h_val],
            linewidth=0.52 if h_val < 3 else 0.65,
            zorder=4 + h_val,
            rasterized=True,
        )
    _finish_map(ax_a)

    # --- Panel (b): Baseline CA streets highlighted (dark casing) by H -------
    ax_b = _base_map(y_b)
    non_ca_gdf.plot(ax=ax_b, color=NON_CA_COLOR, linewidth=0.25, zorder=3, rasterized=True)
    for h_val in (1, 2, 3):
        sub = ca_gdf[ca_gdf["H"] == h_val]
        if len(sub):
            casing_lw = 1.05 if h_val < 3 else 1.55
            inner_lw = 0.72 if h_val < 3 else 1.05
            # Dark outline casing then H-coloured fill so CA streets stand out cleanly
            sub.plot(ax=ax_b, color=S.INK, linewidth=casing_lw, zorder=5 + h_val * 2, rasterized=True)
            sub.plot(ax=ax_b, color=H_COLORS[h_val], linewidth=inner_lw, zorder=6 + h_val * 2, rasterized=True)
    _finish_map(ax_b)

    # Subtle separator line between panel (a) and panel (b)
    canvas.plot([margin, fig_w_mm - margin], [y_b + map_h + gap / 2.0] * 2, color=S.EDGE, linewidth=0.5, zorder=25)

    # --- Panel tags & left-column legends ------------------------------------
    col_x = margin + 0.5
    canvas.text(col_x, y_a + map_h - 0.5, "(a) Ground-condition score (H)", fontsize=8.3, fontweight="bold",
                color=S.INK, ha="left", va="top", zorder=30)
    canvas.text(col_x, y_a + map_h - 5.2, "All Konak streets (n = 11,772; 650.4 km)", fontsize=6.9,
                style="italic", color=S.INK_SOFT, ha="left", va="top", zorder=30)

    # Panel (a) legend
    hd_d = w2["h_distribution"]["district"]["by_H"]
    y_cur = y_a + map_h - 12.5
    canvas.text(col_x, y_cur, "Ground-condition class", fontsize=7.4, fontweight="bold", color=S.INK, ha="left", va="top")
    y_cur -= 5.2
    a_entries = [
        (3, f"H = 3  High (ZE / high liq.)", f"{hd_d['3']['n']:,} seg  ({hd_d['3']['share_len_pct']:.1f}% len)"),
        (2, f"H = 2  Moderate (TBDY ZD)", f"{hd_d['2']['n']:,} seg  ({hd_d['2']['share_len_pct']:.1f}% len)"),
        (1, f"H = 1  Low (ZB/ZC, low liq.)", f"{hd_d['1']['n']:,} seg  ({hd_d['1']['share_len_pct']:.1f}% len)"),
    ]
    for h_val, title_txt, sub_txt in a_entries:
        canvas.plot([col_x, col_x + 5.5], [y_cur - 1.3, y_cur - 1.3], color=H_COLORS[h_val], linewidth=2.2, solid_capstyle="butt")
        canvas.text(col_x + 7.2, y_cur, title_txt, fontsize=7.0, fontweight="bold", color=S.INK, ha="left", va="top")
        canvas.text(col_x + 7.2, y_cur - 3.6, sub_txt, fontsize=6.6, color=S.INK_SOFT, ha="left", va="top")
        y_cur -= 8.4

    # Core boundary & Adalet legend items
    y_cur -= 1.0
    canvas.plot([col_x, col_x + 5.5], [y_cur - 1.3, y_cur - 1.3], color=S.INK, linewidth=1.1)
    canvas.text(col_x + 7.2, y_cur, "Core boundary (13 nbhd)", fontsize=7.0, color=S.INK, ha="left", va="top")
    y_cur -= 5.0
    canvas.add_patch(
        Rectangle((col_x, y_cur - 2.6), 5.5, 2.4, facecolor=S.SURFACE, edgecolor=S.COLOR_SLATE,
                  linewidth=0.5, hatch="////", zorder=30)
    )
    canvas.text(col_x + 7.2, y_cur, "Adalet (excluded)", fontsize=7.0, color=S.INK_SOFT, ha="left", va="top")

    # Geomorphic contrast note in Panel (a) left column
    y_cur -= 7.5
    canvas.text(
        col_x, y_cur,
        f"Core: {w2['h_distribution']['core']['by_H']['3']['share_n_pct']:.1f}% H = 3 (alluvial plain)\n"
        f"Belt: {w2['h_distribution']['belt']['by_H']['1']['share_n_pct']:.1f}% H = 1 (rocky slopes)\n"
        f"District $\\rho$(H, KE$_{{\\mathrm{{ni}}}}$) = +{w2['associations']['district']['H_vs_KE_ni']['rho']:.2f}\n"
        "Within core/belt: $\\rho \\approx 0$ (null)",
        fontsize=6.6, color=S.INK_SOFT, ha="left", va="top", linespacing=1.35,
    )

    # North arrow placed cleanly in open Izmir Bay water (upper-left of Panel (a) map)
    S.add_north_arrow(canvas, cx=map_x0 + 9.0, y_base=y_a + map_h - 17.5, size_m=7.5, zorder=60)

    # --- Panel (b) tags & legend ---------------------------------------------
    canvas.text(col_x, y_b + map_h - 0.5, "(b) Baseline Critical Axis by H", fontsize=8.3, fontweight="bold",
                color=S.INK, ha="left", va="top", zorder=30)
    canvas.text(col_x, y_b + map_h - 5.2, "Highlighted CA streets (n = 2,499; 111.9 km)", fontsize=6.9,
                style="italic", color=S.INK_SOFT, ha="left", va="top", zorder=30)

    q_ca = w2["quadrant_x_h"]["district"]["Critical Axis"]
    y_cur = y_b + map_h - 12.5
    canvas.text(col_x, y_cur, "Critical Axis (outlined) by H", fontsize=7.4, fontweight="bold", color=S.INK, ha="left", va="top")
    y_cur -= 5.2
    b_entries = [
        (3, "CA & H = 3 (Priority tier)", f"{q_ca['by_H_n']['3']:,} seg (9.3%; {q_ca['by_H_len_km']['3']:.1f} km; 100% core)"),
        (2, "CA & H = 2 (Moderate)", f"{q_ca['by_H_n']['2']:,} seg (7.9%; {q_ca['by_H_len_km']['2']:.1f} km)"),
        (1, "CA & H = 1 (Low ground)", f"{q_ca['by_H_n']['1']:,} seg (82.8%; {q_ca['by_H_len_km']['1']:.1f} km)"),
    ]
    for h_val, title_txt, sub_txt in b_entries:
        # Cased line swatch matching map symbology
        canvas.plot([col_x, col_x + 5.5], [y_cur - 1.3, y_cur - 1.3], color=S.INK, linewidth=3.2, solid_capstyle="butt")
        canvas.plot([col_x, col_x + 5.5], [y_cur - 1.3, y_cur - 1.3], color=H_COLORS[h_val], linewidth=1.8, solid_capstyle="butt")
        canvas.text(col_x + 7.2, y_cur, title_txt, fontsize=7.0, fontweight="bold", color=S.INK, ha="left", va="top")
        canvas.text(col_x + 7.2, y_cur - 3.6, sub_txt, fontsize=6.5, color=S.INK_SOFT, ha="left", va="top")
        y_cur -= 8.4

    y_cur -= 0.8
    canvas.plot([col_x, col_x + 5.5], [y_cur - 1.3, y_cur - 1.3], color=NON_CA_COLOR, linewidth=1.4, solid_capstyle="butt")
    canvas.text(col_x + 7.2, y_cur, "Non-CA streets (n = 9,273)", fontsize=6.9, color=S.INK_SOFT, ha="left", va="top")

    # Key OR summary note
    or_d = w2["ca_vs_hazard_or"]["H_eq_3_high"]["district"]["or_count"]
    or_c = w2["ca_vs_hazard_or"]["H_eq_3_high"]["core"]["or_count"]
    y_cur -= 6.8
    canvas.text(
        col_x, y_cur,
        f"CA enrichment on H = 3:\n"
        f"  District OR = {or_d:.2f} (under-screened)\n"
        f"  Core OR = {or_c:.2f} (232 / 282 core CA)\n"
        f"  Belt CA on H = 3: 0 of 2,217",
        fontsize=6.6, color=S.INK_SOFT, ha="left", va="top", linespacing=1.35,
    )

    # Exact scale bar (2 km) in bottom-left of Panel (b) left column
    mm_per_m = map_w / (bounds[2] - bounds[0])
    bar_m = 2000.0
    bar_mm = bar_m * mm_per_m
    _draw_scale_bar(canvas, col_x + 1.0, y_b + 5.5, bar_mm, bar_m)

    # Assert left-column text does not reach the map edge
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    max_x_mm = 0.0
    for txt in canvas.texts:
        bb = txt.get_window_extent(ren)
        (fx0, _), (fx1, _) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        if fx0 * fig_w_mm < map_x0 - 1.0:
            max_x_mm = max(max_x_mm, fx1 * fig_w_mm)
    print(f"fig_r2_ground left column widest text ends at {max_x_mm:.1f} mm (map starts at {map_x0:.1f} mm)")
    if max_x_mm > map_x0 - 0.8:
        print(f"WARNING: left column text ({max_x_mm:.1f} mm) approaches/overlaps map ({map_x0:.1f} mm)!")

    return _save_fig(fig, "fig_r2_ground", fig_w_mm, fig_h_mm)


def main() -> None:
    build_fig_uncertainty()
    build_fig_ground()


if __name__ == "__main__":
    main()
