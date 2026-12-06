"""Fig. 3 (Natural Hazards) -- Association between KE_ni and network centrality.

(a) Forest plot of Spearman rho(KE_ni, centrality) across 12 centrality measures
    grouped into angular and metric/density families, showing district, core, and
    belt estimates with 95% neighbourhood-block bootstrap intervals.
(b) Logarithmic hexagonal-bin density of district streets in the (KE_ni, NACH 800 m)
    screening plane with district medians, quadrant counts/shares, and district rho.

Outputs (600 dpi PNG + vector PDF, 174 mm wide, house style):
    P/figures/nh/fig03_association.png
    P/figures/nh/fig03_association.pdf

Run:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts/rev2/fig_nh_03_association.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fig_nh_supp_common as C  # noqa: E402

ASSOC_CSV = C.OUT / "tables" / "ph2_association.csv"
QUAD_CSV = C.OUT / "ph2_streets_quadrants.csv"
RESULTS_JSON = C.OUT / "ph2_results.json"

KE = r"$\mathrm{KE}_{\mathrm{ni}}$"

FAMILIES = [
    ("Angular family", ["nach_800", "nach_400", "nach_n", "nain_400", "nain_800", "nain_n"]),
    ("Metric / density family", [
        "betweenness_400", "betweenness_800", "harmonic_400",
        "harmonic_800", "gravity_bina_800", "reach_bina_800",
    ]),
]

NICE = {
    "nach_800": "NACH 800 m",
    "nach_400": "NACH 400 m",
    "nach_n": "NACH, network",
    "nain_400": "NAIN 400 m",
    "nain_800": "NAIN 800 m",
    "nain_n": "NAIN, network",
    "betweenness_400": "Betweenness 400 m",
    "betweenness_800": "Betweenness 800 m",
    "harmonic_400": "Harmonic 400 m",
    "harmonic_800": "Harmonic 800 m",
    "gravity_bina_800": "Gravity (bld.) 800 m",
    "reach_bina_800": "Reach (bld.) 800 m",
}
PRIMARY = "nach_800"

GROUPS = {
    "district": dict(marker="o", color=C.INK, filled=True, dy=0.22, label="District"),
    "core": dict(marker="^", color=C.TEAL, filled=False, dy=0.0, label="Core"),
    "belt": dict(marker="s", color=C.BRICK, filled=False, dy=-0.22, label="Belt"),
}


def build() -> dict:
    C.configure_style()

    assoc = pd.read_csv(ASSOC_CSV)
    q = pd.read_csv(QUAD_CSV)
    res = C.load_json(RESULTS_JSON)

    assert set(assoc["group"]) == {"district", "core", "belt"}
    assert len(assoc) == 36
    assert q["OBJECTID"].is_unique
    n_total = len(q)
    counts = q["quad_baseline"].value_counts().to_dict()

    # -----------------------------------------------------------------------
    # Exact mm-based layout (174 mm wide, 3 mm outer margins, 7 mm col gutter)
    # -----------------------------------------------------------------------
    y0_mm = 20.0
    h_mm = 73.0
    top_row = y0_mm + h_mm
    fig_h = top_row + C.TITLE_BLOCK_MM + C.MARGIN_MM  # 103.5 mm

    fig = C.new_figure(h_mm=fig_h, w_mm=C.FULL_W_MM)

    col1_x_title = C.MARGIN_MM         # 3.0 mm
    ax_a_x0 = 30.0                     # y-tick labels sit cleanly in [3.0, 29.0]
    ax_a_w = 56.5                      # right edge = 86.5 mm

    col2_x_title = ax_a_x0 + ax_a_w + C.GUTTER_X_MM  # 93.5 mm (7.0 mm gutter)
    ax_b_x0 = 103.5                    # room for NACH 800 m label + ticks
    ax_b_w = 54.5                      # right edge = 158.0 mm
    cax_x0 = 159.8
    cax_w = 2.6                        # ticks + colorbar label inside 171.0 mm

    ax_a = C.add_axes_mm(fig, ax_a_x0, y0_mm, ax_a_w, h_mm)
    ax_b = C.add_axes_mm(fig, ax_b_x0, y0_mm, ax_b_w, h_mm)
    cax = C.add_axes_mm(fig, cax_x0, y0_mm + 5.0, cax_w, h_mm - 10.0)

    # -----------------------------------------------------------------------
    # Panel (a): Forest plot
    # -----------------------------------------------------------------------
    rows: list[tuple[str, str, float]] = []
    fam_headers: list[tuple[str, float]] = []
    y_cur = 13.0
    for fam_name, measures in FAMILIES:
        fam_headers.append((fam_name, y_cur + 0.72))
        for m in measures:
            rows.append((fam_name, m, y_cur))
            y_cur -= 1.0
        y_cur -= 0.95

    y_sep = rows[len(FAMILIES[0][1]) - 1][2] - 0.50
    y_top = rows[0][2] + 1.12
    y_bot = rows[-1][2] - 0.65

    # Highlight primary row (NACH 800 m) with subtle AREA_FILL tint
    for _, m, y in rows:
        if m == PRIMARY:
            ax_a.add_patch(
                Rectangle((-0.56, y - 0.46), 1.02, 0.92, facecolor=C.AREA_FILL, edgecolor="none", zorder=0)
            )

    ax_a.axvline(0.0, color=C.SOFT, linestyle=(0, (3, 2)), linewidth=0.80, zorder=1)
    ax_a.axhline(y_sep, color=C.FRAME_EDGE, linewidth=0.60, zorder=1)

    for fam_name, hy in fam_headers:
        ax_a.text(
            0.985, hy, fam_name,
            transform=ax_a.get_yaxis_transform(),
            ha="right", va="center", fontsize=6.5, fontweight="bold",
            style="italic", color=C.SOFT, zorder=5,
        )

    for _, m, y in rows:
        for gname, g in GROUPS.items():
            row = assoc[(assoc["measure"] == m) & (assoc["group"] == gname)].iloc[0]
            yy = y + g["dy"]
            ax_a.plot(
                [row.ci_low, row.ci_high], [yy, yy],
                color=g["color"], linewidth=0.85, solid_capstyle="butt", zorder=3,
            )
            ax_a.plot(
                [row.ci_low, row.ci_low], [yy - 0.08, yy + 0.08],
                color=g["color"], linewidth=0.75, zorder=3,
            )
            ax_a.plot(
                [row.ci_high, row.ci_high], [yy - 0.08, yy + 0.08],
                color=g["color"], linewidth=0.75, zorder=3,
            )
            ax_a.plot(
                [row.rho], [yy], linestyle="none", marker=g["marker"],
                markersize=3.6, markeredgewidth=0.85, zorder=4,
                markeredgecolor=g["color"],
                markerfacecolor=g["color"] if g["filled"] else "white",
            )

    ax_a.set_yticks([y for _, _, y in rows])
    ax_a.set_yticklabels([NICE[m] for _, m, _ in rows], fontsize=C.FS_TICK, color=C.INK)
    for tick, (_, m, _) in zip(ax_a.get_yticklabels(), rows):
        if m == PRIMARY:
            tick.set_fontweight("bold")
            tick.set_color(C.NAVY)
    ax_a.set_ylim(y_bot, y_top)
    ax_a.set_xlim(-0.56, 0.44)
    ax_a.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax_a.tick_params(axis="x", labelsize=C.FS_TICK, colors=C.INK)
    ax_a.tick_params(axis="y", length=0, pad=3.0)
    ax_a.spines["left"].set_visible(False)
    ax_a.grid(True, axis="x", color=C.GRID, linewidth=0.45, zorder=0)
    ax_a.grid(False, axis="y")
    ax_a.set_xlabel(f"Spearman $\\rho$ ({KE} vs. centrality)", fontsize=C.FS_LABEL, labelpad=2.5, color=C.INK)

    C.panel_title(
        fig, ax_a, "a", "Association by centrality family",
        sub="95% neighbourhood-block bootstrap CI",
        x_mm=col1_x_title, top_mm=top_row,
    )

    # Harmonized bottom legend (matches C.style_legend rules)
    n_by_g = assoc.groupby("group")["n"].first().to_dict()
    handles = [
        Line2D(
            [0], [0], linestyle="none", marker=g["marker"], markersize=4.0,
            markeredgewidth=0.85, markeredgecolor=g["color"],
            markerfacecolor=g["color"] if g["filled"] else "white",
            label=f"{g['label']} (n = {int(n_by_g[gname]):,})",
        )
        for gname, g in GROUPS.items()
    ]
    handles.append(Line2D([0], [0], color=C.INK, linewidth=0.9, label="95% block CI"))
    leg = fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(C.mm_to_fx(fig, C.MARGIN_MM), C.mm_to_fy(fig, C.MARGIN_MM)),
        ncol=4,
        fontsize=C.FS_LEGEND,
        handlelength=1.6,
        handletextpad=0.45,
        columnspacing=1.25,
        borderpad=0.38,
        borderaxespad=0.0,
        frameon=True,
        facecolor="white",
        edgecolor=C.LEGEND_EDGE,
        framealpha=0.92,
    )
    leg.get_frame().set_linewidth(0.4)

    # -----------------------------------------------------------------------
    # Panel (b): Hexbin screening plane (unified C.SEQ_COOL ramp)
    # -----------------------------------------------------------------------
    x = q["KE_ni"].to_numpy(float)
    y = q["nach_800"].to_numpy(float)
    med_x = float(res["median_ke_str_district"])
    med_y = float(res["median_nach800_district"])
    assert abs(np.median(x) - med_x) < 1e-5
    assert abs(np.median(y) - med_y) < 1e-5

    ax_b.set_xlim(1.50, 4.45)
    ax_b.set_ylim(-0.04, 1.78)
    hb = ax_b.hexbin(
        x, y, gridsize=42, cmap=C.SEQ_COOL, bins="log", mincnt=1,
        linewidths=0.0, zorder=2, rasterized=True,
    )
    ax_b.axvline(med_x, color=C.INK, linestyle=(0, (4, 2.5)), linewidth=0.85, zorder=5)
    ax_b.axhline(med_y, color=C.INK, linestyle=(0, (4, 2.5)), linewidth=0.85, zorder=5)

    # Subtle median value annotations on dashed lines
    ax_b.text(
        med_x + 0.04, 1.74, f"med {med_x:.2f}",
        fontsize=C.FS_ANNOT, color=C.SOFT, ha="left", va="top", zorder=6,
        path_effects=C.HALO,
    )
    ax_b.text(
        4.41, med_y + 0.03, f"med {med_y:.2f}",
        fontsize=C.FS_ANNOT, color=C.SOFT, ha="right", va="bottom", zorder=6,
        path_effects=C.HALO,
    )

    rho = float(res["assoc_district_nach_800_rho"])
    ci_lo = float(res["assoc_district_nach_800_ci_low"])
    ci_hi = float(res["assoc_district_nach_800_ci_high"])

    quad_specs = [
        ("Critical Axis", 0.025, 0.975, "left", "top", C.BRICK,
         f"Critical Axis\nn = {counts['Critical Axis']:,} ({100 * counts['Critical Axis'] / n_total:.1f}%)"),
        ("Resilient Backbone", 0.975, 0.975, "right", "top", C.NAVY,
         f"Resilient Backbone\nn = {counts['Resilient Backbone']:,} ({100 * counts['Resilient Backbone'] / n_total:.1f}%)"),
        ("Locally Vulnerable", 0.025, 0.045, "left", "bottom", C.INK,
         f"Locally Vulnerable\nn = {counts['Locally Vulnerable']:,} ({100 * counts['Locally Vulnerable'] / n_total:.1f}%)"),
        ("Secondary", 0.975, 0.045, "right", "bottom", C.SOFT,
         f"Secondary\nn = {counts['Secondary']:,} ({100 * counts['Secondary'] / n_total:.1f}%)"),
    ]
    for qname, fx, fy, ha, va, col, txt_s in quad_specs:
        ax_b.text(
            fx, fy, txt_s,
            transform=ax_b.transAxes, ha=ha, va=va,
            fontsize=C.FS_ANNOT, color=col, fontweight="bold" if qname == "Critical Axis" else "normal",
            linespacing=1.22, zorder=8,
            bbox=dict(
                facecolor="white",
                edgecolor=C.BRICK if qname == "Critical Axis" else C.LEGEND_EDGE,
                linewidth=0.6 if qname == "Critical Axis" else 0.4,
                alpha=0.92,
                boxstyle="round,pad=0.26,rounding_size=0.14",
            ),
        )

    ax_b.grid(True, color=C.GRID, linewidth=0.45, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.set_xlabel(f"Vulnerability index {KE} (higher = less vulnerable)", fontsize=C.FS_LABEL, labelpad=2.5, color=C.INK)
    ax_b.set_ylabel("NACH 800 m", fontsize=C.FS_LABEL, labelpad=2.2, color=C.INK)
    ax_b.tick_params(labelsize=C.FS_TICK, colors=C.INK)

    C.panel_title(
        fig, ax_b, "b", "Two-axis screening plane",
        sub=rf"District streets (n = {n_total:,}) · $\rho$ = {rho:+.3f} [{ci_lo:.3f}, {ci_hi:.3f}]",
        x_mm=col2_x_title, top_mm=top_row,
    )

    cb = fig.colorbar(hb, cax=cax)
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=C.FS_TICK, length=2.0, width=0.5, pad=1.5, colors=C.INK)
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor(C.FRAME_EDGE)
    cb.set_label("Streets per hexagon (log)", fontsize=C.FS_LABEL, labelpad=2.2, color=C.INK)

    return C.save_nh_figure(fig, C.FIG_MAIN / "fig03_association")


if __name__ == "__main__":
    build()
