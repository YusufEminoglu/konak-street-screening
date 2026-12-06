"""Natural Hazards Figure 5 -- Ground-condition inversion in Konak District.

Produces 600 dpi PNG and vector PDF (174 mm wide) in P/figures/nh/:
  - fig05_ground.png
  - fig05_ground.pdf

Panels:
  (a) Ground-condition score H across all 11,772 analysed Konak streets
      (H = 3 high BRICK, H = 2 moderate OCHRE, H = 1 low SLATE), with the
      sliver-free 13-neighbourhood core exterior outlined in INK.
  (b) Baseline Critical Axis (NACH 800 m, n = 2,499) highlighted with dark
      casing and coloured by H, on the exact same study-area extent as (a).
  (c) Quantitative comparison: (top) share of street length on H = 3 across
      core, district network, belt, baseline CA, centrality-family CA sets,
      consensus CA (all 12 measures), core CA and belt CA; (bottom) enrichment
      odds ratios (CA on H = 3) with Woolf and neighbourhood-block bootstrap
      95% intervals.

Every printed number is read from P/outputs/rev2/w2_results.json and
r2w2_results.json at run time.

Run:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts\\rev2\\fig_nh_05_ground.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fig_nh_supp_common as C  # noqa: E402


def main() -> None:
    C.configure_style()
    np.random.seed(C.SEED)

    # -----------------------------------------------------------------------
    # 1. Load data from P/outputs/ (strict OBJECTID alignment)
    # -----------------------------------------------------------------------
    w2 = C.load_json(C.OUT_REV2 / "w2_results.json")
    r2w2 = C.load_json(C.OUT_REV2 / "r2w2_results.json")
    base = C.load_konak_base()

    haz = pd.read_csv(C.OUT_REV2 / "w2_streets_hazard.csv")[
        ["OBJECTID", "level", "H", "ca_baseline", "uzunluk_m"]
    ].copy()
    st = base["streets"][["OBJECTID"]].merge(haz, on="OBJECTID", how="left", validate="one_to_one")
    assert len(st) == w2["n_streets"] and not st["H"].isna().any()

    h_arr = st["H"].to_numpy(dtype=int)
    ca_mask = st["ca_baseline"].to_numpy(dtype=int) == 1
    assert int(ca_mask.sum()) == r2w2["ca_district_n"]

    segs, parents = base["segs"], base["parents"]

    # -----------------------------------------------------------------------
    # 2. Exact mm-based 2x2 GridSpec layout (174 mm wide)
    #    Left column: (a) and (b) maps (109.0 x 66.48 mm, matching map_aspect)
    #    Right column: (c) top bar chart & bottom OR plot (52.0 mm wide)
    # -----------------------------------------------------------------------
    map_w = 109.0
    right_w = C.FULL_W_MM - 2.0 * C.MARGIN_MM - C.GUTTER_X_MM - map_w  # 52.0 mm
    map_h = map_w / base["map_aspect"]  # 66.48 mm

    bottom_mm = 11.0
    row_gap_mm = 14.5
    top_mm = C.MARGIN_MM + C.TITLE_BLOCK_MM  # 10.5 mm
    fig_h = bottom_mm + 2.0 * map_h + row_gap_mm + top_mm  # ~167.5 mm

    fig = C.new_figure(h_mm=fig_h, w_mm=C.FULL_W_MM)
    gs = C.mm_gridspec(
        fig,
        nrows=2,
        ncols=2,
        left_mm=C.MARGIN_MM,
        right_mm=C.MARGIN_MM,
        top_mm=top_mm,
        bottom_mm=bottom_mm,
        col_gap_mm=C.GUTTER_X_MM,
        row_gap_mm=row_gap_mm,
        width_ratios=[map_w, right_w],
        height_ratios=[1.0, 1.0],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_ct = fig.add_subplot(gs[0, 1])
    ax_cb = fig.add_subplot(gs[1, 1])

    x_left, _, _, top_row1 = C.axes_box_mm(fig, ax_a)
    x_right, _, _, _ = C.axes_box_mm(fig, ax_ct)
    _, _, _, top_row2 = C.axes_box_mm(fig, ax_b)

    # -----------------------------------------------------------------------
    # Panel (a): All streets coloured by ground-condition score H
    # -----------------------------------------------------------------------
    C.setup_study_map(ax_a, base)
    for hv, lw, z in ((1, 0.38, 3.0), (2, 0.56, 4.0), (3, 0.68, 5.0)):
        C.plot_streets(ax_a, segs, parents, mask=(h_arr == hv), colors=C.H_COLORS[hv], lw=lw, zorder=z, rasterized=True)
    C.finish_study_map(ax_a, base, core_lw=0.95, dist_lw=0.5)

    hd = w2["h_distribution"]["district"]["by_H"]
    leg_a_handles = [
        Line2D([], [], color=C.H_COLORS[3], lw=2.0, label=f"H = 3  High ({hd['3']['n']:,}; {hd['3']['share_len_pct']:.1f}% len)"),
        Line2D([], [], color=C.H_COLORS[2], lw=2.0, label=f"H = 2  Moderate ({hd['2']['n']:,}; {hd['2']['share_len_pct']:.1f}% len)"),
        Line2D([], [], color=C.H_COLORS[1], lw=2.0, label=f"H = 1  Low ({hd['1']['n']:,}; {hd['1']['share_len_pct']:.1f}% len)"),
        Line2D([], [], color=C.INK, lw=1.0, label="Core outline (13 nbhd)"),
    ]
    C.style_legend(ax_a, handles=leg_a_handles, loc="upper left", bbox_to_anchor=(0.015, 0.985))
    C.draw_scalebar_north(ax_a, length_m=2000.0, loc=(0.03, 0.36))

    rho_d = w2["associations"]["district"]["H_vs_KE_ni"]
    rho_c = w2["associations"]["core"]["H_vs_KE_ni"]["rho"]
    rho_b = w2["associations"]["belt"]["H_vs_KE_ni"]["rho"]
    C.callout_box(
        ax_a,
        0.985,
        0.025,
        f"District ρ(H, KE$_{{\\mathrm{{ni}}}}$) = +{rho_d['rho']:.2f}\n"
        f"95% CI [{rho_d['ci_low']:.2f}, {rho_d['ci_high']:.2f}]\n"
        f"Core {rho_c:+.2f} · belt {rho_b:+.2f} (null)",
        ha="right",
        va="bottom",
        fontsize=6.2,
        linespacing=1.18,
    )
    C.panel_title(
        fig,
        ax_a,
        "a",
        "Ground-condition score (H)",
        sub=f"All {w2['n_streets']:,} streets ({w2['total_len_km']:.1f} km) · core outlined",
        x_mm=x_left,
        top_mm=top_row1,
    )

    # -----------------------------------------------------------------------
    # Panel (b): Baseline Critical Axis streets highlighted by H
    # -----------------------------------------------------------------------
    C.setup_study_map(ax_b, base)
    C.plot_streets(ax_b, segs, parents, mask=(~ca_mask), colors=C.ROAD_FAINT, lw=0.25, zorder=2.5, rasterized=True)
    for hv, clw, ilw, z in ((1, 0.92, 0.60, 3.5), (2, 1.02, 0.70, 4.5), (3, 1.26, 0.88, 5.5)):
        m = ca_mask & (h_arr == hv)
        if m.any():
            C.plot_streets(ax_b, segs, parents, mask=m, colors=C.INK, lw=clw, zorder=z, rasterized=True)
            C.plot_streets(ax_b, segs, parents, mask=m, colors=C.H_COLORS[hv], lw=ilw, zorder=z + 0.3, rasterized=True)
    C.finish_study_map(ax_b, base, core_lw=0.95, dist_lw=0.5)

    q_ca = w2["quadrant_x_h"]["district"]["Critical Axis"]
    n_non_ca = w2["n_streets"] - q_ca["n"]
    leg_b_handles = [
        Line2D([], [], color=C.H_COLORS[3], lw=2.0, label=f"CA & H = 3 ({q_ca['by_H_n']['3']:,}; {q_ca['by_H_len_km']['3']:.1f} km; 100% core)"),
        Line2D([], [], color=C.H_COLORS[2], lw=2.0, label=f"CA & H = 2 ({q_ca['by_H_n']['2']:,}; {q_ca['by_H_len_km']['2']:.1f} km)"),
        Line2D([], [], color=C.H_COLORS[1], lw=2.0, label=f"CA & H = 1 ({q_ca['by_H_n']['1']:,}; {q_ca['by_H_len_km']['1']:.1f} km)"),
        Line2D([], [], color=C.ROAD_FAINT, lw=1.2, label=f"Non-CA streets ({n_non_ca:,})"),
    ]
    C.style_legend(ax_b, handles=leg_b_handles, loc="upper left", bbox_to_anchor=(0.015, 0.985))
    C.draw_scalebar_north(ax_b, length_m=2000.0, loc=(0.03, 0.36))

    C.callout_box(
        ax_b,
        0.985,
        0.025,
        f"Belt CA on H = 3: {r2w2['ca_h3_belt_n']} / {r2w2['ca_belt_n']:,}\n"
        f"Core CA on H = 3: {r2w2['ca_h3_core_n']} / {r2w2['ca_core_n']}\n"
        f"(Alsancak: {r2w2['top_nbhd_alsancak_n']})",
        ha="right",
        va="bottom",
        fontsize=6.2,
        linespacing=1.18,
    )
    C.panel_title(
        fig,
        ax_b,
        "b",
        "Baseline Critical Axis by H",
        sub=f"{q_ca['n']:,} CA streets ({q_ca['len_km']:.1f} km) · hazard-blind list misses core alluvium",
        x_mm=x_left,
        top_mm=top_row2,
    )

    # -----------------------------------------------------------------------
    # Panel (c) top: Share of street length on H = 3
    # -----------------------------------------------------------------------
    ca_sets = w2["ca_family_sets_vs_h"]
    or_h3 = w2["ca_vs_hazard_or"]["H_eq_3_high"]

    bar_rows = [
        ("Core CA (NACH 800)", or_h3["core"]["share_ca_len_pct"], C.BRICK, True),
        ("Core (all streets)", w2["h_distribution"]["core"]["by_H"]["3"]["share_len_pct"], C.NAVY, False),
        ("District network", w2["h_distribution"]["district"]["by_H"]["3"]["share_len_pct"], C.INK, False),
        ("Angular-maj. CA", ca_sets["ca_angular_majority"]["h3_pct_len"], C.NAVY, False),
        ("Baseline CA (NACH 800)", ca_sets["ca_baseline"]["h3_pct_len"], C.BRICK, True),
        ("Both-families CA", ca_sets["ca_both_majority"]["h3_pct_len"], C.OCHRE, False),
        ("Belt (all streets)", w2["h_distribution"]["belt"]["by_H"]["3"]["share_len_pct"], C.SLATE, False),
        ("Consensus CA (all 12)", ca_sets["ca_all12"]["h3_pct_len"], C.INK, True),
        ("Belt CA (NACH 800)", or_h3["belt"]["share_ca_len_pct"], C.SLATE, False),
    ]
    n_rows = len(bar_rows)
    ys = np.arange(n_rows - 1, -1, -1, dtype=float)
    dist_ref = w2["h_distribution"]["district"]["by_H"]["3"]["share_len_pct"]

    ax_ct.axvline(dist_ref, color=C.SOFT, linewidth=0.75, linestyle="--", zorder=1)
    for y, (lab, val, col, is_bold) in zip(ys, bar_rows):
        ax_ct.barh(y - 0.17, val, height=0.36, color=col, edgecolor="none", zorder=3)
        ax_ct.text(
            0.0,
            y + 0.08,
            lab,
            ha="left",
            va="bottom",
            fontsize=6.3,
            fontweight="bold" if is_bold else "normal",
            color=C.INK,
            zorder=5,
            path_effects=C.HALO,
        )
        ax_ct.text(
            val + 2.0,
            y - 0.17,
            f"{val:.1f}%",
            ha="left",
            va="center",
            fontsize=6.3,
            fontweight="bold" if is_bold else "normal",
            color=C.INK,
            zorder=6,
            path_effects=C.HALO,
        )

    # Reference callout tucked cleanly in open lower-right area of top chart
    ax_ct.annotate(
        f"District ref. ({dist_ref:.1f}%)",
        xy=(dist_ref, 2.50),
        xytext=(52.0, 2.50),
        fontsize=6.2,
        color=C.SOFT,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=C.SOFT, lw=0.55, shrinkA=1.5, shrinkB=1.5),
        zorder=6,
    )
    ax_ct.set_xlim(0, 108)
    ax_ct.set_ylim(-0.55, n_rows - 0.20)
    ax_ct.set_xticks([0, 25, 50, 75, 100])
    ax_ct.set_yticks([])
    ax_ct.spines["left"].set_visible(False)
    ax_ct.grid(axis="x", color=C.GRID, linewidth=0.45)
    ax_ct.grid(axis="y", visible=False)
    ax_ct.tick_params(axis="x", labelsize=C.FS_TICK, colors=C.INK)
    ax_ct.set_xlabel("Share of street length on H = 3 (%)", fontsize=C.FS_LABEL, labelpad=2.0)

    C.panel_title(
        fig,
        ax_ct,
        "c",
        "Share on H = 3 & odds ratios",
        sub="Network vs. CA sets (length share)",
        x_mm=x_right,
        top_mm=top_row1,
    )

    # -----------------------------------------------------------------------
    # Panel (c) bottom: Enrichment odds ratio forest plot (log scale)
    # -----------------------------------------------------------------------
    ax_cb.set_xscale("log")
    ax_cb.axvspan(0.10, 1.0, facecolor="#FAF2F1", edgecolor="none", zorder=0)
    ax_cb.axvspan(1.0, 6.5, facecolor="#EEF3F8", edgecolor="none", zorder=0)
    ax_cb.axvline(1.0, color=C.INK, linewidth=0.8, linestyle="--", zorder=2)

    d_or = or_h3["district"]
    c_or = or_h3["core"]
    or_items = [
        (
            "District (segments)",
            d_or["or_count"],
            (d_or["or_count_ci95_low"], d_or["or_count_ci95_high"]),
            (d_or["or_count_boot_ci95_low"], d_or["or_count_boot_ci95_high"]),
            C.BRICK,
        ),
        (
            "District (length)",
            d_or["or_length"],
            None,
            (d_or["or_length_boot_ci95_low"], d_or["or_length_boot_ci95_high"]),
            C.BRICK,
        ),
        (
            "Core (segments)",
            c_or["or_count"],
            (c_or["or_count_ci95_low"], c_or["or_count_ci95_high"]),
            (c_or["or_count_boot_ci95_low"], c_or["or_count_boot_ci95_high"]),
            C.NAVY,
        ),
        (
            "Core (length)",
            c_or["or_length"],
            None,
            (c_or["or_length_boot_ci95_low"], c_or["or_length_boot_ci95_high"]),
            C.NAVY,
        ),
    ]
    oy = np.array([3.0, 2.0, 1.0, 0.0])
    for y, (lab, est, wci, bci, col) in zip(oy, or_items):
        if bci is not None and bci[0] is not None and bci[1] is not None:
            ax_cb.plot([bci[0], bci[1]], [y - 0.15, y - 0.15], color=col, linewidth=0.9, alpha=0.8, zorder=3)
            ax_cb.plot([bci[0], bci[0]], [y - 0.23, y - 0.07], color=col, linewidth=0.8, alpha=0.8, zorder=3)
            ax_cb.plot([bci[1], bci[1]], [y - 0.23, y - 0.07], color=col, linewidth=0.8, alpha=0.8, zorder=3)
        if wci is not None:
            ax_cb.plot([wci[0], wci[1]], [y - 0.15, y - 0.15], color=col, linewidth=2.5, solid_capstyle="butt", zorder=4)
        ax_cb.scatter([est], [y - 0.15], s=24, facecolor=col, edgecolor="white", linewidth=0.55, zorder=6)

        ax_cb.text(0.11, y + 0.12, lab, ha="left", va="bottom", fontsize=6.4, fontweight="bold", color=C.INK, zorder=7)
        ci_txt = f"{est:.2f} [{wci[0]:.2f}–{wci[1]:.2f}]" if wci is not None else f"{est:.2f} [{bci[0]:.2f}–{bci[1]:.2f}]"
        ax_cb.text(6.1, y + 0.12, ci_txt, ha="right", va="bottom", fontsize=6.2, color=C.SOFT, zorder=7)

    ax_cb.text(0.11, 3.68, "← under-screened", fontsize=6.2, color=C.BRICK, ha="left", va="bottom", style="italic")
    ax_cb.text(6.1, 3.68, "enriched →", fontsize=6.2, color=C.NAVY, ha="right", va="bottom", style="italic")
    ax_cb.set_xlim(0.10, 6.5)
    ax_cb.set_ylim(-0.52, 4.10)
    ax_cb.set_xticks([0.2, 0.5, 1.0, 2.0, 5.0])
    ax_cb.set_xticklabels(["0.2", "0.5", "1", "2", "5"], fontsize=C.FS_TICK)
    ax_cb.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_cb.set_yticks([])
    ax_cb.spines["left"].set_visible(False)
    ax_cb.grid(axis="x", color=C.GRID, linewidth=0.45)
    ax_cb.grid(axis="y", visible=False)
    ax_cb.tick_params(axis="x", labelsize=C.FS_TICK, colors=C.INK)
    ax_cb.set_xlabel("Odds ratio: CA on H = 3 (log scale)", fontsize=C.FS_LABEL, labelpad=2.0)

    ax_cb.text(
        0.0,
        1.02,
        "Enrichment OR (thick: Woolf; thin: boot 95% CI)",
        transform=ax_cb.transAxes,
        fontsize=6.4,
        fontweight="bold",
        color=C.INK,
        ha="left",
        va="bottom",
    )

    C.save_nh_figure(fig, C.FIG_MAIN / "fig05_ground")


if __name__ == "__main__":
    main()
