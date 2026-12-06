"""Supplementary Figure S3: Index variants V0--V7 — Critical Axis membership
change maps and pairwise Spearman rank / CA retention heatmaps.

Outputs:
  P/figures/nh/supp/figS3_index_variants.png (600 dpi)
  P/figures/nh/supp/figS3_index_variants.pdf (vector, rasterized streets)
  P/outputs/rev2/figS3_summary.json (runtime numbers for captions)
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from scipy.stats import rankdata

import fig_nh_supp_common as C
import p03_common as common


VARIANTS = [
    ("V0", "V0  Baseline (14 ind.)"),
    ("V1", "V1  Drop B2"),
    ("V2", "V2  Drop B1"),
    ("V3", "V3  Observed A7 only"),
    ("V4", "V4  Drop A7"),
    ("V5", "V5  Drop B2 + obs. A7"),
    ("V6", "V6  Imputed A7 → cls 1"),
    ("V7", "V7  Imputed A7 → cls 5"),
]


def _cell_text_color(cmap, norm: Normalize, val: float) -> str:
    """Return high-contrast text colour (white on dark cells, INK on light)."""
    r, g, b, _ = cmap(norm(val))
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if lum < 0.50 else C.INK


def build_fig_s3() -> dict:
    C.configure_style()
    np.random.seed(C.SEED)

    base = C.load_konak_base()
    w1_str = pd.read_csv(C.OUT_REV2 / "w1_streets.csv").sort_values("OBJECTID").reset_index(drop=True)
    w1_json = C.load_json(C.OUT_REV2 / "w1_results.json")

    assert (w1_str["OBJECTID"].to_numpy() == base["streets"]["OBJECTID"].to_numpy()).all()

    vkeys = [v[0] for v in VARIANTS]
    ke_mat = np.column_stack([w1_str[f"KE_ni_{k}"].to_numpy(float) for k in vkeys])
    ca_mat = np.column_stack([w1_str[f"CA_nach800_{k}"].to_numpy(int).astype(bool) for k in vkeys])

    # Pairwise 8x8 Spearman rho of KE_ni
    ranks = np.column_stack([rankdata(ke_mat[:, j], method="average") for j in range(len(vkeys))])
    rho_mat = np.corrcoef(ranks, rowvar=False)

    # Pairwise 8x8 CA retention: entry (i, j) = % of variant i's CA retained in variant j
    n_v = len(vkeys)
    ret_mat = np.zeros((n_v, n_v), dtype=float)
    jac_mat = np.zeros((n_v, n_v), dtype=float)
    for i in range(n_v):
        for j in range(n_v):
            inter = int((ca_mat[:, i] & ca_mat[:, j]).sum())
            union = int((ca_mat[:, i] | ca_mat[:, j]).sum())
            ret_mat[i, j] = 100.0 * inter / int(ca_mat[:, i].sum())
            jac_mat[i, j] = inter / union

    # Verify V0 vs V1..V7 exact match against w1_results.json
    for j, k in enumerate(vkeys):
        expected_rho = w1_json["variants"][k]["vs_V0"]["spearman_rho"]
        expected_ret = 100.0 * w1_json["variants"][k]["ca_baseline_nach800"]["retained"]
        assert abs(rho_mat[0, j] - expected_rho) < 1e-4, f"{k} rho mismatch"
        assert abs(ret_mat[0, j] - expected_ret) < 0.05, f"{k} ret mismatch"

    # ------------------------------------------------------------------
    # Exact mm-based layout (174 mm wide, height <= 234 mm)
    # Top: 3x3 identical-aspect maps (8 variants + 1 legend card)
    # Bottom: 1x2 aligned square heatmaps (b) Spearman rho & (c) CA retention
    # ------------------------------------------------------------------
    col_gap_map = C.GUTTER_X_MM                                        # 7.0 mm
    map_w = (C.FULL_W_MM - 2.0 * C.MARGIN_MM - 2.0 * col_gap_map) / 3.0  # 51.333 mm
    map_h = map_w / base["map_aspect"]                                 # 31.310 mm
    sub_row_gap = 6.0                                                  # room for V0..V7 sub-titles

    bottom_mm = 10.5                                                   # 3.0 mm + x-ticks/label
    hm_size = 57.0                                                     # identical square heatmaps
    y_bot = bottom_mm
    top_bot = y_bot + hm_size                                          # 67.5 mm

    mid_gap = 12.5                                                     # (b)/(c) title block + air
    y_map_bot = top_bot + mid_gap                                      # 80.0 mm
    map_block_h = 3.0 * map_h + 2.0 * sub_row_gap
    y_map_top = y_map_bot + map_block_h
    top_a_title = y_map_top + 4.8                                      # room for row-0 sub-titles
    fig_h = top_a_title + C.TITLE_BLOCK_MM + C.MARGIN_MM               # ~201.2 mm

    fig = C.new_figure(h_mm=fig_h, w_mm=C.FULL_W_MM)

    segs, parents = base["segs"], base["parents"]
    ca0 = ca_mat[:, 0]
    n_ca0 = int(ca0.sum())

    # Map cell exact coordinates (row 0 at top, row 2 at bottom)
    def _cell_xy(r: int, c: int) -> tuple[float, float]:
        x_mm = C.MARGIN_MM + c * (map_w + col_gap_map)
        y_mm = y_map_top - (r + 1) * map_h - r * sub_row_gap
        return x_mm, y_mm

    ax_first = None
    for idx, (vkey, vtitle) in enumerate(VARIANTS):
        r, c = divmod(idx, 3)
        xm, ym = _cell_xy(r, c)
        ax = C.add_axes_mm(fig, xm, ym, map_w, map_h)
        if idx == 0:
            ax_first = ax
        C.setup_study_map(ax, base)

        if idx == 0:
            C.plot_streets(ax, segs, parents, mask=~ca0, colors=C.ROAD_FAINT, lw=0.25, zorder=2.5)
            C.plot_streets(ax, segs, parents, mask=ca0, colors=C.BRICK, lw=0.62, zorder=4.0)
            C.finish_study_map(ax, base, core_lw=0.75, dist_lw=0.5)
            C.draw_scalebar_north(ax, length_m=2000.0, loc=(0.035, 0.37), fontsize=C.FS_TICK)
            med_ke0 = w1_json["variants"]["V0"]["ke_summary"]["median"]
            ax.text(
                0.035, 0.955,
                f"CA: n = {n_ca0:,} ({100 * n_ca0 / len(w1_str):.1f}%)\nMed. KE = {med_ke0:.2f}",
                transform=ax.transAxes, fontsize=C.FS_ANNOT, color=C.INK, va="top", ha="left",
                linespacing=1.20, zorder=10,
            )
        else:
            cak = ca_mat[:, idx]
            both = ca0 & cak
            lost = ca0 & (~cak)
            gain = (~ca0) & cak
            neither = (~ca0) & (~cak)
            C.plot_streets(ax, segs, parents, mask=neither, colors=C.ROAD_FAINT, lw=0.25, zorder=2.0)
            C.plot_streets(ax, segs, parents, mask=both, colors=C.NAVY, lw=0.60, zorder=3.5)
            C.plot_streets(ax, segs, parents, mask=gain, colors=C.OCHRE, lw=0.68, zorder=4.5)
            C.plot_streets(ax, segs, parents, mask=lost, colors=C.BRICK, lw=0.68, zorder=5.0)
            C.finish_study_map(ax, base, core_lw=0.72, dist_lw=0.5)
            ax.text(
                0.035, 0.955,
                f"ρ = {rho_mat[0, idx]:.3f}\nRet. {ret_mat[0, idx]:.1f}%\nJ = {jac_mat[0, idx]:.2f}",
                transform=ax.transAxes, fontsize=C.FS_ANNOT, color=C.INK, va="top", ha="left",
                linespacing=1.20, zorder=10,
            )

        ax.set_title(vtitle, loc="left", fontsize=C.FS_LABEL, fontweight="bold", pad=2.5, color=C.INK)

    # Panel (a) title placed via harmonized helper at x = 3.0 mm
    C.panel_title(
        fig, ax_first, "a",
        "Critical Axis membership across index variants V0–V7",
        sub=r"Baseline (V0) Critical Axis under $\mathrm{NACH}_{800}$ (median splits) and street-level membership change in V1–V7",
        x_mm=C.MARGIN_MM, top_mm=top_a_title,
    )

    # Cell (2, 2): Harmonized legend & consensus summary card (identical size to maps)
    xl, yl = _cell_xy(2, 2)
    ax_leg = C.add_axes_mm(fig, xl, yl, map_w, map_h)
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)
    ax_leg.set_xticks([])
    ax_leg.set_yticks([])
    ax_leg.grid(False)
    ax_leg.set_facecolor("white")
    for sp in ax_leg.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(C.FRAME_EDGE)
        sp.set_linewidth(0.5)

    ax_leg.text(0.055, 0.925, "Map legend", fontsize=C.FS_LABEL, fontweight="bold", color=C.INK, va="top")
    leg_items = [
        (C.BRICK,      1.6, "V0: Baseline CA · V1–V7: Lost"),
        (C.NAVY,       1.6, "V1–V7: Retained in CA"),
        (C.OCHRE,      1.6, "V1–V7: Added to CA"),
        (C.ROAD_FAINT, 1.2, "Non-CA street"),
        (C.INK,        0.9, "Core outline (13 nbhd)"),
    ]
    for k_i, (col, lw, lbl) in enumerate(leg_items):
        yy = 0.775 - k_i * 0.110
        ax_leg.plot([0.055, 0.155], [yy, yy], color=col, lw=lw, solid_capstyle="round")
        ax_leg.text(0.195, yy, lbl, fontsize=C.FS_LEGEND, color=C.INK, va="center", ha="left")

    cons5 = w1_json["instability_comparison"]["indicator_consensus_V0_to_V5"]
    cons7 = w1_json["instability_comparison"]["indicator_consensus_V0_to_V7"]
    ax_leg.plot([0.055, 0.945], [0.265, 0.265], color=C.LEGEND_EDGE, lw=0.5)
    ax_leg.text(
        0.055, 0.215,
        f"Always CA (V0–V5): {cons5['n_always_ca']:,} ({cons5['always_share_of_V0_ca_pct']:.1f}%)\n"
        f"Always CA (V0–V7): {cons7['n_always_ca']:,} ({cons7['always_share_of_V0_ca_pct']:.1f}%)",
        fontsize=C.FS_ANNOT, color=C.INK, va="top", ha="left", linespacing=1.28,
    )

    # ------------------------------------------------------------------
    # Bottom row: aligned 2-column heatmaps, both using C.SEQ_COOL
    # Left column [3.0 .. 83.5 mm], gutter 7.0 mm, right column [90.5 .. 171.0 mm]
    # ------------------------------------------------------------------
    col1_x_title = C.MARGIN_MM                          # 3.0 mm
    col_w = (C.FULL_W_MM - 2.0 * C.MARGIN_MM - C.GUTTER_X_MM) / 2.0  # 80.5 mm
    col2_x_title = col1_x_title + col_w + C.GUTTER_X_MM  # 90.5 mm
    ylab_pad = 10.5
    cb_gap = 2.0
    cb_w = 2.8

    # Panel (b): Pairwise Spearman rho matrix (V0--V7), C.SEQ_COOL
    ax_b = C.add_axes_mm(fig, col1_x_title + ylab_pad, y_bot, hm_size, hm_size)
    norm_b = Normalize(vmin=0.78, vmax=1.00)
    im_b = ax_b.imshow(rho_mat, cmap=C.SEQ_COOL, norm=norm_b, aspect="equal")
    ax_b.set_xticks(range(n_v))
    ax_b.set_yticks(range(n_v))
    ax_b.set_xticklabels(vkeys, fontsize=C.FS_TICK, color=C.INK)
    ax_b.set_yticklabels(vkeys, fontsize=C.FS_TICK, color=C.INK)
    ax_b.set_xlabel("Variant (column)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.5)
    ax_b.set_ylabel("Variant (row)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.5)
    ax_b.grid(False)
    for sp in ax_b.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(C.FRAME_EDGE)
        sp.set_linewidth(0.5)

    for i in range(n_v):
        for j in range(n_v):
            val = rho_mat[i, j]
            tc = _cell_text_color(C.SEQ_COOL, norm_b, val)
            txt = "1.00" if i == j else f"{val:.2f}"
            ax_b.text(
                j, i, txt, ha="center", va="center", fontsize=C.FS_ANNOT,
                fontweight="bold" if (i == 0 or j == 0) else "normal", color=tc,
            )

    ax_b.add_patch(Rectangle((-0.49, -0.49), n_v - 0.02, 0.98, fill=False, ec=C.INK, lw=1.0, zorder=5))
    cax_b = C.add_axes_mm(fig, col1_x_title + ylab_pad + hm_size + cb_gap, y_bot, cb_w, hm_size)
    cb_b = fig.colorbar(im_b, cax=cax_b)
    cb_b.set_ticks([0.80, 0.85, 0.90, 0.95, 1.00])
    cb_b.ax.tick_params(labelsize=C.FS_TICK, colors=C.INK, length=2.0, pad=1.5)
    cb_b.set_label("Spearman ρ", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.5)
    cb_b.outline.set_linewidth(0.5)
    cb_b.outline.set_edgecolor(C.FRAME_EDGE)

    C.panel_title(
        fig, ax_b, "b",
        r"Pairwise rank correlation of $\mathrm{KE}_{ni}$",
        sub="Spearman ρ across 11,772 streets (V0 row outlined)",
        x_mm=col1_x_title, top_mm=top_bot,
    )

    # Panel (c): Pairwise CA retention matrix (row CA retained in col CA, %), C.SEQ_COOL
    ax_c = C.add_axes_mm(fig, col2_x_title + ylab_pad, y_bot, hm_size, hm_size)
    norm_c = Normalize(vmin=70.0, vmax=100.0)
    im_c = ax_c.imshow(ret_mat, cmap=C.SEQ_COOL, norm=norm_c, aspect="equal")
    ax_c.set_xticks(range(n_v))
    ax_c.set_yticks(range(n_v))
    ax_c.set_xticklabels(vkeys, fontsize=C.FS_TICK, color=C.INK)
    ax_c.set_yticklabels(vkeys, fontsize=C.FS_TICK, color=C.INK)
    ax_c.set_xlabel("Target variant (column)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.5)
    ax_c.set_ylabel("Reference variant (row)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.5)
    ax_c.grid(False)
    for sp in ax_c.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(C.FRAME_EDGE)
        sp.set_linewidth(0.5)

    for i in range(n_v):
        for j in range(n_v):
            val = ret_mat[i, j]
            tc = _cell_text_color(C.SEQ_COOL, norm_c, val)
            txt = "100" if i == j else f"{val:.1f}"
            ax_c.text(
                j, i, txt, ha="center", va="center", fontsize=C.FS_ANNOT,
                fontweight="bold" if i == 0 else "normal", color=tc,
            )

    ax_c.add_patch(Rectangle((-0.49, -0.49), n_v - 0.02, 0.98, fill=False, ec=C.INK, lw=1.0, zorder=5))
    cax_c = C.add_axes_mm(fig, col2_x_title + ylab_pad + hm_size + cb_gap, y_bot, cb_w, hm_size)
    cb_c = fig.colorbar(im_c, cax=cax_c)
    cb_c.set_ticks([70, 75, 80, 85, 90, 95, 100])
    cb_c.ax.tick_params(labelsize=C.FS_TICK, colors=C.INK, length=2.0, pad=1.5)
    cb_c.set_label("CA retained (%)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.5)
    cb_c.outline.set_linewidth(0.5)
    cb_c.outline.set_edgecolor(C.FRAME_EDGE)

    C.panel_title(
        fig, ax_c, "c",
        "Pairwise Critical Axis retention (%)",
        sub=r"Share of row CA retained in column CA ($\mathrm{NACH}_{800}$)",
        x_mm=col2_x_title, top_mm=top_bot,
    )

    meta = C.save_nh_figure(fig, C.FIG_SUPP / "figS3_index_variants")

    summary = {
        "files": meta,
        "variants": {
            k: {
                "ca_n": int(ca_mat[:, i].sum()),
                "rho_vs_V0": round(float(rho_mat[0, i]), 4),
                "ret_vs_V0_pct": round(float(ret_mat[0, i]), 2),
                "jaccard_vs_V0": round(float(jac_mat[0, i]), 4),
            }
            for i, k in enumerate(vkeys)
        },
        "rho_min_offdiag": round(float(rho_mat.min()), 4),
        "ret_min_offdiag_pct": round(float(ret_mat.min()), 2),
        "always_ca_V0_V5": cons5,
        "always_ca_V0_V7": cons7,
    }
    common.write_json(summary, C.OUT_REV2 / "figS3_summary.json")
    return summary


if __name__ == "__main__":
    build_fig_s3()
