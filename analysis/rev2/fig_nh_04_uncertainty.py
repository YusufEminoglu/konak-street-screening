"""Fig. 4 (Natural Hazards) -- Uncertainty decomposition of the Critical Axis.

(a) Horizontal range-and-dot plot of baseline Critical Axis retention (%) across
    five sources of methodological change, ordered by source median, separating
    vulnerability-axis perturbations from screening-design choices.
(b) Nested-subset geometry of the threshold schemes in the Critical Axis corner
    of percentile space (p_v, p_i in [0.50, 1.00]), showing that stricter splits
    select exact nested subsets (zero reshuffling) rather than alternative streets.

Outputs (600 dpi PNG + vector PDF, 174 mm wide, house style):
    P/figures/nh/fig04_uncertainty.png
    P/figures/nh/fig04_uncertainty.pdf

Run:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts/rev2/fig_nh_04_uncertainty.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fig_nh_supp_common as C  # noqa: E402

W5_CSV = C.OUT_REV2 / "w5_decomposition.csv"
W5_JSON = C.OUT_REV2 / "w5_results.json"
QUAD_CSV = C.OUT / "ph2_streets_quadrants.csv"


def _dodge_y(vals_pct: list[float], base_y: float, thresh: float = 2.8, step: float = 0.14) -> list[float]:
    n = len(vals_pct)
    order = np.argsort(vals_pct)
    offsets = np.zeros(n, dtype=float)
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


def _blend_white(hex_col: str, alpha: float) -> tuple[float, float, float, float]:
    r, g, b, _ = to_rgba(hex_col)
    return (1.0 - alpha + alpha * r, 1.0 - alpha + alpha * g, 1.0 - alpha + alpha * b, 1.0)


def build() -> dict:
    C.configure_style()

    df = pd.read_csv(W5_CSV)
    w5 = C.load_json(W5_JSON)
    q = pd.read_csv(QUAD_CSV)

    source_order = w5["source_order_by_retained_median_desc"]
    summary = w5["summary_by_source"]
    mc_det = w5["monte_carlo_weight_details"]
    base_n = int(w5["baseline"]["baseline_ca_n"])
    n_tot = int(len(q))

    # -----------------------------------------------------------------------
    # Exact mm-based layout (174 mm wide, identical top & bottom for (a) & (b))
    # -----------------------------------------------------------------------
    y0_mm = 23.5
    row_h_mm = 54.0                    # exact square height for (b) and height for (a)
    top_row = y0_mm + row_h_mm         # 77.5 mm
    fig_h = top_row + C.TITLE_BLOCK_MM + C.MARGIN_MM  # 88.0 mm

    fig = C.new_figure(h_mm=fig_h, w_mm=C.FULL_W_MM)

    col1_x_title = C.MARGIN_MM         # 3.0 mm
    ax_a_x0 = 33.5                     # y-tick labels sit cleanly in [3.0, 32.5]
    ax_a_w = 70.0                      # right edge = 103.5 mm

    ax_b_w = row_h_mm                  # 54.0 mm square
    ax_b_x0 = C.FULL_W_MM - C.MARGIN_MM - ax_b_w  # 117.0 mm (right edge = 171.0 mm)
    col2_x_title = ax_b_x0             # aligned to left edge of right panel frame

    ax_a = C.add_axes_mm(fig, ax_a_x0, y0_mm, ax_a_w, row_h_mm)
    ax_b = C.add_axes_mm(fig, ax_b_x0, y0_mm, ax_b_w, row_h_mm)

    # -----------------------------------------------------------------------
    # Panel (a): Critical Axis retention by source of change
    # -----------------------------------------------------------------------
    src_colors = {
        "indicator provenance": C.TEAL,
        "expert weights": C.NAVY,
        "imputation bounds": C.SLATE,
        "centrality measure": C.BRICK,
        "threshold scheme": C.PLUM,
    }
    src_labels = {
        "indicator provenance": "Indicator provenance\n(V1–V5, n = 5)",
        "expert weights": "Expert weights\n(6 fixed + 2 MC)",
        "imputation bounds": "A7 imputation bounds\n(V6–V7, n = 2)",
        "centrality measure": "Centrality measure\n(11 alternatives)",
        "threshold scheme": "Threshold scheme*\n(P60, tercile, P75)",
    }

    n_src = len(source_order)
    y_positions = np.arange(n_src - 1, -1, -1, dtype=float)

    # Subtle background tint separating vulnerability-axis vs screening-design choices
    ax_a.axhspan(1.52, 4.58, facecolor=C.AREA_FILL, edgecolor="none", zorder=0)
    ax_a.axhline(1.52, color=C.FRAME_EDGE, linestyle=(0, (3, 2)), linewidth=0.70, zorder=1)
    ax_a.text(
        2.0, 4.46, "Vulnerability-axis perturbations",
        fontsize=C.FS_ANNOT, style="italic", color=C.SOFT, ha="left", va="top", zorder=2,
    )
    ax_a.text(
        2.0, 1.40, "Screening-design choices",
        fontsize=C.FS_ANNOT, style="italic", color=C.SOFT, ha="left", va="top", zorder=2,
    )

    for y, src in zip(y_positions, source_order):
        col = src_colors[src]
        s = summary[src]
        lo = float(s["retained_min"]) * 100.0
        hi = float(s["retained_max"]) * 100.0
        med = float(s["retained_median"]) * 100.0

        # Range bar + end caps
        ax_a.plot([lo, hi], [y, y], color=col, linewidth=3.2, alpha=0.32, solid_capstyle="butt", zorder=3)
        ax_a.plot([lo, lo], [y - 0.14, y + 0.14], color=col, linewidth=1.0, zorder=4)
        ax_a.plot([hi, hi], [y - 0.14, y + 0.14], color=col, linewidth=1.0, zorder=4)

        sub = df[df["source"] == src].copy()
        fixed_sub = sub[sub["perturbation_type"] == "fixed"]
        mc_sub = sub[sub["perturbation_type"] == "mc_summary"]

        if len(fixed_sub):
            fx = (fixed_sub["retained"].to_numpy(float) * 100.0).tolist()
            fy = _dodge_y(fx, y, thresh=2.8, step=0.14)
            ax_a.scatter(fx, fy, s=20, facecolor=col, edgecolor="white", linewidth=0.5, zorder=6)

        if len(mc_sub):
            for r_mc in mc_sub.itertuples(index=False):
                mc_key = r_mc.perturbation.replace("_median", "")
                p05 = float(mc_det[mc_key]["retained_p05"]) * 100.0
                p95 = float(mc_det[mc_key]["retained_p95"]) * 100.0
                x_mc = float(r_mc.retained) * 100.0
                y_mc = y - 0.24 if mc_key == "mc100" else y - 0.40
                ax_a.plot([p05, p95], [y_mc, y_mc], color=col, linewidth=0.9, zorder=5)
                ax_a.scatter(
                    [x_mc], [y_mc], s=20, marker="s",
                    facecolor="white", edgecolor=col, linewidth=1.0, zorder=7,
                )

        # Source median diamond
        ax_a.scatter([med], [y], s=36, marker="D", facecolor=C.INK, edgecolor="white", linewidth=0.65, zorder=9)

        # Direct median [min-max] annotation
        label_str = f"{med:.1f}% [{lo:.1f}–{hi:.1f}]"
        if src in ("indicator provenance", "expert weights", "imputation bounds"):
            ax_a.text(
                lo - 2.4, y, label_str,
                ha="right", va="center", fontsize=C.FS_ANNOT, fontweight="bold", color=C.INK, zorder=10,
            )
        elif src == "centrality measure":
            ax_a.text(
                med, y + 0.35, label_str,
                ha="center", va="bottom", fontsize=C.FS_ANNOT, fontweight="bold", color=C.INK, zorder=10,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.85),
            )
            row_min = fixed_sub.loc[fixed_sub["retained"].idxmin()]
            row_max = fixed_sub.loc[fixed_sub["retained"].idxmax()]
            ax_a.text(
                float(row_min["retained"]) * 100.0, y - 0.25, r"NAIN$_n$",
                ha="center", va="top", fontsize=C.FS_ANNOT, color=C.SOFT, zorder=8,
            )
            ax_a.text(
                float(row_max["retained"]) * 100.0, y - 0.25, "NACH 400",
                ha="center", va="top", fontsize=C.FS_ANNOT, color=C.SOFT, zorder=8,
            )
        elif src == "threshold scheme":
            ax_a.text(
                hi + 2.4, y, label_str,
                ha="left", va="center", fontsize=C.FS_ANNOT, fontweight="bold", color=C.INK, zorder=10,
            )
            short_map = {"p60": "P60", "tercile": "Tercile", "p75": "P75"}
            for r_t in fixed_sub.itertuples(index=False):
                ax_a.text(
                    float(r_t.retained) * 100.0, y - 0.25, short_map[r_t.perturbation],
                    ha="center", va="top", fontsize=C.FS_ANNOT, color=C.PLUM, zorder=8,
                )

    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels([src_labels[s] for s in source_order], fontsize=C.FS_TICK, color=C.INK, linespacing=1.18)
    ax_a.tick_params(axis="y", length=0, pad=3.5)
    ax_a.set_ylim(-0.68, 4.62)
    ax_a.set_xlim(0.0, 102.0)
    ax_a.set_xticks([0, 20, 40, 60, 80, 100])
    ax_a.xaxis.set_minor_locator(MultipleLocator(10))
    ax_a.tick_params(axis="x", labelsize=C.FS_TICK, colors=C.INK)
    ax_a.set_xlabel("Baseline Critical Axis retained (%)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.5)
    ax_a.grid(True, axis="x", color=C.GRID, linewidth=0.45, zorder=0)
    ax_a.grid(False, axis="y")
    ax_a.axvline(100.0, color=C.FRAME_EDGE, linewidth=0.7, linestyle=":", zorder=1)

    C.panel_title(
        fig, ax_a, "a", "Critical Axis retention by source of change",
        sub=f"Baseline CA: n = {base_n:,} of {n_tot:,} streets · median [min–max]",
        x_mm=col1_x_title, top_mm=top_row,
    )

    # Harmonized bottom legend neatly aligned under Panel (a)
    handles = [
        Line2D([0], [0], marker="D", markersize=4.6, linestyle="none",
               markerfacecolor=C.INK, markeredgecolor="white", markeredgewidth=0.6, label="Source median"),
        Line2D([0], [0], color=C.SLATE, linewidth=3.2, alpha=0.55, label="Min–max range"),
        Line2D([0], [0], marker="o", markersize=4.2, linestyle="none",
               markerfacecolor=C.TEAL, markeredgecolor="white", markeredgewidth=0.5, label="Fixed perturbation"),
        Line2D([0], [0], marker="s", markersize=4.2, linestyle="-", linewidth=0.9,
               color=C.NAVY, markerfacecolor="white", markeredgecolor=C.NAVY, markeredgewidth=1.0,
               label="Dirichlet MC (p05–p95)"),
    ]
    leg = fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(C.mm_to_fx(fig, C.MARGIN_MM), C.mm_to_fy(fig, C.MARGIN_MM)),
        ncol=2,
        fontsize=C.FS_LEGEND,
        columnspacing=1.2,
        handlelength=1.6,
        handletextpad=0.45,
        labelspacing=0.32,
        borderpad=0.38,
        borderaxespad=0.0,
        frameon=True,
        facecolor="white",
        edgecolor=C.LEGEND_EDGE,
        framealpha=0.92,
    )
    leg.get_frame().set_linewidth(0.4)

    # -----------------------------------------------------------------------
    # Panel (b): Nested threshold subsets in (p_v, p_i) space
    # -----------------------------------------------------------------------
    ca_df = q[q["quad_baseline"] == "Critical Axis"].copy()
    assert len(ca_df) == base_n

    ax_b.scatter(
        ca_df["pv"].to_numpy(float), ca_df["pi"].to_numpy(float),
        s=1.4, color=C.SLATE, alpha=0.38, linewidths=0, zorder=2, rasterized=True,
    )

    thr_rows = df[df["source"] == "threshold scheme"].set_index("perturbation")
    nested_specs = [
        ("P50", 0.50, base_n, 100.0, C.AREA_FILL, C.NAVY, 0.85, 0.40),
        ("P60", 0.60, int(thr_rows.loc["p60", "ca_n"]), float(thr_rows.loc["p60", "retained"]) * 100.0,
         _blend_white(C.PLUM, 0.12), C.PLUM, 0.85, 0.55),
        ("Tercile", 2.0 / 3.0, int(thr_rows.loc["tercile", "ca_n"]), float(thr_rows.loc["tercile", "retained"]) * 100.0,
         _blend_white(C.PLUM, 0.24), C.PLUM, 0.95, 0.60),
        ("P75", 0.75, int(thr_rows.loc["p75", "ca_n"]), float(thr_rows.loc["p75", "retained"]) * 100.0,
         _blend_white(C.PLUM, 0.38), C.PLUM, 1.15, 0.65),
    ]

    for idx_n, (name, q0, cnt, ret, fc, ec, lw, alph) in enumerate(nested_specs):
        ax_b.add_patch(
            Rectangle(
                (q0, q0), 1.0 - q0, 1.0 - q0,
                facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alph,
                zorder=3 + idx_n,
            )
        )

    label_pos = [
        (0.515, 0.548, "P50 (base)", f"n = {base_n:,} (100%)", C.NAVY, "left"),
        (0.612, 0.631, "P60", f"{int(thr_rows.loc['p60', 'ca_n']):,} ({float(thr_rows.loc['p60', 'retained']) * 100:.1f}%)", C.PLUM, "left"),
        (0.678, 0.706, "Tercile", f"{int(thr_rows.loc['tercile', 'ca_n']):,} ({float(thr_rows.loc['tercile', 'retained']) * 100:.1f}%)", C.PLUM, "left"),
        (0.875, 0.875, "P75", f"n = {int(thr_rows.loc['p75', 'ca_n']):,}\n({float(thr_rows.loc['p75', 'retained']) * 100:.1f}%)", C.INK, "center"),
    ]
    for lx, ly, nm, detail, col, ha in label_pos:
        txt_lbl = f"{nm}: {detail}" if nm != "P75" else f"{nm}\n{detail}"
        ax_b.text(
            lx, ly, txt_lbl,
            fontsize=C.FS_ANNOT, fontweight="bold" if nm in ("P50 (base)", "P75") else "normal",
            color=col, ha=ha, va="center", zorder=10, linespacing=1.15,
            path_effects=C.HALO,
        )

    ax_b.set_xlim(0.50, 1.00)
    ax_b.set_ylim(0.50, 1.00)
    ax_b.set_xticks([0.50, 0.60, 0.75, 1.00])
    ax_b.set_yticks([0.50, 0.60, 0.75, 1.00])
    ax_b.set_xticklabels(["50", "60", "75", "100"], fontsize=C.FS_TICK, color=C.INK)
    ax_b.set_yticklabels(["50", "60", "75", "100"], fontsize=C.FS_TICK, color=C.INK)
    ax_b.grid(False)
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(True)
        ax_b.spines[sp].set_color(C.FRAME_EDGE)
        ax_b.spines[sp].set_linewidth(0.5)
    ax_b.set_xlabel(r"Vulnerability pct. $p_v$ (%)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.5)
    ax_b.set_ylabel(r"Centrality pct. $p_i$ (%)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.0)

    C.panel_title(
        fig, ax_b, "b", "Nested threshold subsets",
        sub="100% inside P50 · zero reshuffling",
        x_mm=col2_x_title, top_mm=top_row,
    )

    # Compact footnote box aligned cleanly under Panel (b) (left edge = ax_b_x0)
    thr_n_min = int(df.loc[df["source"] == "threshold scheme", "ca_n"].min())
    thr_n_max = int(df.loc[df["source"] == "threshold scheme", "ca_n"].max())
    oth_n_min = int(df.loc[df["source"] != "threshold scheme", "ca_n"].min())
    oth_n_max = int(df.loc[df["source"] != "threshold scheme", "ca_n"].max())
    fig.text(
        C.mm_to_fx(fig, ax_b_x0),
        C.mm_to_fy(fig, C.MARGIN_MM + 0.2),
        f"*Thresholds shrink list size (n = {thr_n_min:,}–{thr_n_max:,})\n"
        f"as nested subsets; other perturbations\n"
        f"keep n = {oth_n_min:,}–{oth_n_max:,}.",
        fontsize=6.2, color=C.INK, ha="left", va="bottom", linespacing=1.20,
        bbox=dict(
            facecolor="white", edgecolor=C.LEGEND_EDGE, linewidth=0.4,
            alpha=0.92, boxstyle="round,pad=0.30,rounding_size=0.14",
        ),
    )

    return C.save_nh_figure(fig, C.FIG_MAIN / "fig04_uncertainty")


if __name__ == "__main__":
    build()
