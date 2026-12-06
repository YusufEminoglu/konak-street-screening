"""Supplementary Figure S4: Twelve centrality measures — top-quartile maps
(angular vs metric/density families), pairwise CA Jaccard heatmap, and
core/belt spatial allocation.

Outputs:
  P/figures/nh/supp/figS4_centrality_measures.png (600 dpi)
  P/figures/nh/supp/figS4_centrality_measures.pdf (vector, rasterized streets)
  P/outputs/rev2/figS4_summary.json (runtime numbers for captions)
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
from scipy.stats import spearmanr

import fig_nh_supp_common as C
import p03_common as common


MEASURES = [
    # Angular family (6)
    ("nach_800",         r"$\mathrm{NACH}_{800}$ (primary)", r"$\mathrm{NACH}_{800}$",  "angular"),
    ("nach_400",         r"$\mathrm{NACH}_{400}$",           r"$\mathrm{NACH}_{400}$",  "angular"),
    ("nach_n",           r"$\mathrm{NACH}_{n}$",             r"$\mathrm{NACH}_{n}$",    "angular"),
    ("nain_400",         r"$\mathrm{NAIN}_{400}$",           r"$\mathrm{NAIN}_{400}$",  "angular"),
    ("nain_800",         r"$\mathrm{NAIN}_{800}$",           r"$\mathrm{NAIN}_{800}$",  "angular"),
    ("nain_n",           r"$\mathrm{NAIN}_{n}$",             r"$\mathrm{NAIN}_{n}$",    "angular"),
    # Metric & density family (6)
    ("betweenness_400",  r"$\mathrm{Betw.}_{400}$",          r"$\mathrm{Betw}_{400}$",  "density"),
    ("betweenness_800",  r"$\mathrm{Betw.}_{800}$",          r"$\mathrm{Betw}_{800}$",  "density"),
    ("harmonic_400",     r"$\mathrm{Harm.}_{400}$",          r"$\mathrm{Harm}_{400}$",  "density"),
    ("harmonic_800",     r"$\mathrm{Harm.}_{800}$",          r"$\mathrm{Harm}_{800}$",  "density"),
    ("gravity_bina_800", r"$\mathrm{Gravity}_{800}$",        r"$\mathrm{Grav}_{800}$",  "density"),
    ("reach_bina_800",   r"$\mathrm{Reach}_{800}$",          r"$\mathrm{Reach}_{800}$", "density"),
]


def _cell_text_color(cmap, norm: Normalize, val: float) -> str:
    """Return high-contrast text colour (white on dark cells, INK on light)."""
    r, g, b, _ = cmap(norm(val))
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if lum < 0.50 else C.INK


def build_fig_s4() -> dict:
    C.configure_style()
    np.random.seed(C.SEED)

    base = C.load_konak_base()
    ph1 = pd.read_csv(C.OUT / "ph1_streets.csv").sort_values("OBJECTID").reset_index(drop=True)
    w1_json = C.load_json(C.OUT_REV2 / "w1_results.json")
    fam_maj_jac = float(w1_json["instability_comparison"]["centrality_family_split_ph2b"]["ca_jaccard_families"])

    assert (ph1["OBJECTID"].to_numpy() == base["streets"]["OBJECTID"].to_numpy()).all()

    ke = ph1["KE_ni"].to_numpy(float)
    med_ke = float(np.median(ke))
    vuln = ke < med_ke
    is_core = (ph1["level"] == "core").to_numpy()
    core_base_pct = 100.0 * float(is_core.mean())

    n_m = len(MEASURES)
    ca_mat = np.zeros((len(ph1), n_m), dtype=bool)
    q75_mat = np.zeros((len(ph1), n_m), dtype=bool)
    stats_rows = []

    for j, (col, title, short, fam) in enumerate(MEASURES):
        vals = ph1[col].to_numpy(float)
        med_v = float(np.median(vals))
        q75_v = float(np.percentile(vals, 75))
        ca_j = vuln & (vals >= med_v)
        q75_j = vals >= q75_v
        ca_mat[:, j] = ca_j
        q75_mat[:, j] = q75_j
        rho = float(spearmanr(ke, vals).statistic)
        stats_rows.append({
            "measure": col,
            "family": fam,
            "rho_ke": round(rho, 4),
            "ca_n": int(ca_j.sum()),
            "ca_core_pct": round(100.0 * float(is_core[ca_j].mean()), 2),
            "q75_core_pct": round(100.0 * float(is_core[q75_j].mean()), 2),
        })

    # Pairwise 12x12 Jaccard matrix of CA lists
    jac = np.zeros((n_m, n_m), dtype=float)
    for i in range(n_m):
        for j in range(n_m):
            inter = int((ca_mat[:, i] & ca_mat[:, j]).sum())
            union = int((ca_mat[:, i] | ca_mat[:, j]).sum())
            jac[i, j] = inter / union

    within_ang = [jac[i, j] for i in range(6) for j in range(i + 1, 6)]
    within_den = [jac[i, j] for i in range(6, 12) for j in range(i + 1, 12)]
    between_fam = [jac[i, j] for i in range(6) for j in range(6, 12)]

    # ------------------------------------------------------------------
    # Exact mm-based layout (174 mm wide, height <= 234 mm)
    # Top 4x3 identical-aspect maps (rows 0-1 Angular, rows 2-3 Metric & density)
    # Bottom: (b) 12x12 Jaccard heatmap (C.SEQ_COOL) + (c) CA Core share
    # ------------------------------------------------------------------
    x_map0 = 10.0                                                       # room for left family bars inside [3..9] mm
    col_gap_map = C.GUTTER_X_MM                                         # 7.0 mm
    map_w = (C.FULL_W_MM - C.MARGIN_MM - x_map0 - 2.0 * col_gap_map) / 3.0  # 49.0 mm
    map_h = map_w / base["map_aspect"]                                  # 29.887 mm
    sub_row_gap = 5.4
    fam_gap = 7.6

    bottom_mm = 13.5                                                    # room for rotated x-ticks + label
    bot_h = 52.5
    y_bot = bottom_mm
    top_bot = y_bot + bot_h                                             # 66.0 mm

    mid_gap = 12.0                                                      # (b)/(c) title block + air
    y_r3 = top_bot + mid_gap                                            # 78.0 mm
    y_r2 = y_r3 + map_h + sub_row_gap
    y_r1 = y_r2 + map_h + fam_gap
    y_r0 = y_r1 + map_h + sub_row_gap
    row_ys = [y_r0, y_r1, y_r2, y_r3]

    top_a_title = y_r0 + map_h + 4.5
    fig_h = top_a_title + C.TITLE_BLOCK_MM + C.MARGIN_MM                # ~230.95 mm <= 234 mm

    fig = C.new_figure(h_mm=fig_h, w_mm=C.FULL_W_MM)

    # Vertical family bars cleanly inside [3.0 .. 9.0 mm]
    ax_bar = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False)
    ax_bar.set_xlim(0.0, C.FULL_W_MM)
    ax_bar.set_ylim(0.0, fig_h)
    ax_bar.axis("off")

    ang_y0, ang_y1 = y_r1, y_r0 + map_h
    den_y0, den_y1 = y_r3, y_r2 + map_h
    ax_bar.plot([7.8, 7.8], [ang_y0, ang_y1], color=C.NAVY, lw=2.0, solid_capstyle="butt")
    ax_bar.text(5.2, 0.5 * (ang_y0 + ang_y1), "Angular family", fontsize=C.FS_LABEL,
                fontweight="bold", color=C.NAVY, rotation=90, ha="center", va="center")
    ax_bar.plot([7.8, 7.8], [den_y0, den_y1], color=C.DENSITY_BLUE, lw=2.0, solid_capstyle="butt")
    ax_bar.text(5.2, 0.5 * (den_y0 + den_y1), "Metric & density family", fontsize=C.FS_LABEL,
                fontweight="bold", color=C.DENSITY_BLUE, rotation=90, ha="center", va="center")

    segs, parents = base["segs"], base["parents"]
    ax_first = None

    for idx, (col, title, short, fam) in enumerate(MEASURES):
        r, c = divmod(idx, 3)
        xm = x_map0 + c * (map_w + col_gap_map)
        ym = row_ys[r]
        ax = C.add_axes_mm(fig, xm, ym, map_w, map_h)
        if idx == 0:
            ax_first = ax

        hi_col = C.PLUM if col == "nain_400" else (C.NAVY if fam == "angular" else C.DENSITY_BLUE)

        C.setup_study_map(ax, base)
        q75 = q75_mat[:, idx]
        C.plot_streets(ax, segs, parents, mask=~q75, colors=C.ROAD_FAINT, lw=0.25, zorder=2.0)
        C.plot_streets(ax, segs, parents, mask=q75, colors=hi_col, lw=0.62, zorder=4.0)
        C.finish_study_map(ax, base, core_lw=0.72, dist_lw=0.5)

        if idx == 0:
            C.draw_scalebar_north(ax, length_m=2000.0, loc=(0.035, 0.37), fontsize=C.FS_TICK)

        st = stats_rows[idx]
        sign = "+" if st["rho_ke"] >= 0 else ""
        ax.text(
            0.035, 0.955,
            f"ρ = {sign}{st['rho_ke']:.2f}\nQ4 core: {st['q75_core_pct']:.0f}%",
            transform=ax.transAxes, fontsize=C.FS_ANNOT, color=C.INK, va="top", ha="left",
            linespacing=1.18, zorder=10,
        )
        ax.set_title(
            title, loc="left", fontsize=C.FS_LABEL, fontweight="bold", pad=2.2,
            color=C.PLUM if col == "nain_400" else (C.NAVY if fam == "angular" else C.INK),
        )

    C.panel_title(
        fig, ax_first, "a",
        "Top-quartile streets across the 12 centrality measures",
        sub=r"Streets at or above the 75th percentile (coloured) vs remaining network (grey); core outlined; $\rho$ = Spearman with $\mathrm{KE}_{ni}$",
        x_mm=C.MARGIN_MM, top_mm=top_a_title,
    )

    # ------------------------------------------------------------------
    # Bottom Row: (b) 12x12 CA Jaccard heatmap (C.SEQ_COOL) + (c) CA Core share
    # ------------------------------------------------------------------
    b_title_x = C.MARGIN_MM              # 3.0 mm
    b_ax_x = 16.5
    b_ax_w = 66.0                        # [16.5 .. 82.5 mm]
    cax_x = b_ax_x + b_ax_w + 2.0        # 84.5 mm
    cax_w = 2.8                          # [84.5 .. 87.3 mm]

    c_title_x = 105.0                    # >= 7.0 mm clear of (b) colorbar label
    c_ax_x = 118.5
    c_ax_w = C.FULL_W_MM - C.MARGIN_MM - c_ax_x  # 52.5 mm ([118.5 .. 171.0 mm])

    ax_b = C.add_axes_mm(fig, b_ax_x, y_bot, b_ax_w, bot_h)
    norm_j = Normalize(vmin=0.14, vmax=1.00)
    im = ax_b.imshow(jac, cmap=C.SEQ_COOL, norm=norm_j, aspect="auto")

    short_labels = [m[2] for m in MEASURES]
    lbl_colors = [
        C.PLUM if m[0] == "nain_400" else (C.NAVY if m[3] == "angular" else C.DENSITY_BLUE)
        for m in MEASURES
    ]
    ax_b.set_xticks(range(n_m))
    ax_b.set_yticks(range(n_m))
    ax_b.set_xticklabels(short_labels, fontsize=C.FS_TICK, rotation=45, ha="right")
    ax_b.set_yticklabels(short_labels, fontsize=C.FS_TICK)
    for tick_idx, lbl in enumerate(ax_b.get_yticklabels()):
        lbl.set_color(lbl_colors[tick_idx])
    for tick_idx, lbl in enumerate(ax_b.get_xticklabels()):
        lbl.set_color(lbl_colors[tick_idx])

    ax_b.grid(False)
    for sp in ax_b.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(C.FRAME_EDGE)
        sp.set_linewidth(0.5)

    for i in range(n_m):
        for j in range(n_m):
            v = jac[i, j]
            tc = _cell_text_color(C.SEQ_COOL, norm_j, v)
            txt = "1" if i == j else f"{v:.2f}".lstrip("0")
            ax_b.text(j, i, txt, ha="center", va="center", fontsize=6.2, color=tc)

    # Family separator lines and within-family outline boxes
    ax_b.axhline(5.5, color="white", lw=1.6, zorder=5)
    ax_b.axvline(5.5, color="white", lw=1.6, zorder=5)
    ax_b.add_patch(Rectangle((-0.49, -0.49), 5.98, 5.98, fill=False, ec=C.NAVY, lw=1.1, zorder=6))
    ax_b.add_patch(Rectangle((5.51, 5.51), 5.98, 5.98, fill=False, ec=C.DENSITY_BLUE, lw=1.1, zorder=6))

    cax = C.add_axes_mm(fig, cax_x, y_bot, cax_w, bot_h)
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0.2, 0.4, 0.6, 0.8, 1.0])
    cb.ax.tick_params(labelsize=C.FS_TICK, colors=C.INK, length=2.0, pad=1.5)
    cb.set_label("CA Jaccard", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.5)
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor(C.FRAME_EDGE)

    C.panel_title(
        fig, ax_b, "b",
        "Pairwise Jaccard index of the 12 Critical Axis lists",
        sub=(
            f"Mean J: within angular {np.mean(within_ang):.2f} · "
            f"within density {np.mean(within_den):.2f} · "
            f"between families {np.mean(between_fam):.2f}"
        ),
        x_mm=b_title_x, top_mm=top_bot,
    )

    # Panel (c): Core share of each CA list (aligned row-for-row with heatmap)
    ax_c = C.add_axes_mm(fig, c_ax_x, y_bot, c_ax_w, bot_h)
    y_pos = np.arange(n_m)
    core_shares = [st["ca_core_pct"] for st in stats_rows]
    bar_cols = lbl_colors

    ax_c.barh(y_pos, core_shares, height=0.66, color=bar_cols, edgecolor="white", lw=0.4, zorder=3)
    ax_c.axvline(core_base_pct, color=C.BRICK, lw=1.0, ls="--", zorder=4)
    ax_c.axhline(5.5, color=C.FRAME_EDGE, lw=0.7, ls=":", zorder=2)

    for yi, cs in zip(y_pos, core_shares):
        # Keep the district core reference line (20.7%) completely unbroken:
        # place labels that would straddle the dashed line cleanly inside their bar.
        if core_base_pct - 6.0 < cs < core_base_pct:
            ax_c.text(
                cs - 0.7, yi, f"{cs:.1f}%", fontsize=C.FS_ANNOT, color="white",
                va="center", ha="right", zorder=6,
            )
        else:
            ax_c.text(
                cs + 0.6, yi, f"{cs:.1f}%", fontsize=C.FS_ANNOT, color=C.INK,
                va="center", ha="left", zorder=6, path_effects=C.HALO,
            )

    ax_c.text(
        core_base_pct + 0.7, 11.3, f"District core\nshare ({core_base_pct:.1f}%)",
        fontsize=C.FS_ANNOT, color=C.BRICK, ha="left", va="bottom", linespacing=1.15,
    )

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(short_labels, fontsize=C.FS_TICK)
    for tick_idx, lbl in enumerate(ax_c.get_yticklabels()):
        lbl.set_color(lbl_colors[tick_idx])
    ax_c.set_ylim(n_m - 0.5, -0.5)
    ax_c.set_xlim(0.0, 32.0)
    ax_c.set_xticks([0, 10, 20, 30])
    ax_c.tick_params(axis="x", labelsize=C.FS_TICK, colors=C.INK)
    ax_c.set_xlabel("Core share of Critical Axis (%)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.5)
    ax_c.grid(axis="x", color=C.GRID, lw=0.45)
    ax_c.grid(axis="y", visible=False)

    C.panel_title(
        fig, ax_c, "c",
        "Spatial allocation of CA lists",
        sub=f"Family-majority J = {fam_maj_jac:.2f}; density CA sits in belt",
        x_mm=c_title_x, top_mm=top_bot,
    )

    meta = C.save_nh_figure(fig, C.FIG_SUPP / "figS4_centrality_measures")
    summary = {
        "files": meta,
        "measures": stats_rows,
        "jaccard_summary": {
            "within_angular_mean": round(float(np.mean(within_ang)), 4),
            "within_angular_min": round(float(np.min(within_ang)), 4),
            "within_angular_max": round(float(np.max(within_ang)), 4),
            "within_density_mean": round(float(np.mean(within_den)), 4),
            "within_density_min": round(float(np.min(within_den)), 4),
            "within_density_max": round(float(np.max(within_den)), 4),
            "between_families_mean": round(float(np.mean(between_fam)), 4),
            "between_families_min": round(float(np.min(between_fam)), 4),
            "between_families_max": round(float(np.max(between_fam)), 4),
            "family_majority_jaccard": round(fam_maj_jac, 4),
        },
        "district_core_share_pct": round(core_base_pct, 2),
    }
    common.write_json(summary, C.OUT_REV2 / "figS4_summary.json")
    return summary


if __name__ == "__main__":
    build_fig_s4()
