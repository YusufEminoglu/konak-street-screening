"""Supplementary Figure S7: Budget curves for all 25 priority lists across the
four failure models (capped-10 km distance loss averted, grouped into four
families with random L6 95% band) plus the harmonic-efficiency variant.

Outputs:
  P/figures/nh/supp/figS7_budget_curves_all25.png (600 dpi)
  P/figures/nh/supp/figS7_budget_curves_all25.pdf (vector)
  P/outputs/rev2/figS7_summary.json (runtime numbers for captions)
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import fig_nh_supp_common as C
import p03_common as common


MODELS = [
    ("B_ke",  "Index-driven"),
    ("B_haz", "Ground-driven"),
    ("B_mix", "Mixed"),
    ("B_emp", "Empirical (2020)"),
]

# All 25 deterministic priority lists partitioned into 4 conceptual families (8 + 6 + 6 + 5 = 25)
# Colours strictly from the binding palette in C; secondary variants distinguished by linestyle.
FAMILY_ROWS = [
    ("Index-based lists (8)", [
        ("L1_twoaxis",        "L1 Two-axis",               C.BRICK,        "-",  1.55, "o"),
        ("L2_composite",      "L2 Composite",              C.OCHRE,        "-",  1.35, "s"),
        ("L4_vuln",           "L4 Vulnerability",          C.TEAL,         "-",  1.40, "^"),
        ("L8_threeaxis_comp", "L8 Three-axis",             C.INK,          "-",  1.55, "D"),
        ("L7_haz_ca",         "L7 Hazard CA",              C.BRICK,        "--", 1.15, None),
        ("L9_consensus_ca",   "L9 Consensus CA",           C.SOFT,         ":",  1.25, None),
        ("L5_robust9",        r"L5 Robust ($n_{12}\geq 9$)", C.INK,        "-.", 1.10, None),
        ("L5_tier5_8",        "L5 Tier 5–8",               C.OCHRE,        "--", 1.15, None),
    ]),
    ("Angular centrality (6)", [
        ("C_nach_800", r"$\mathrm{NACH}_{800}$ (L3)", C.NAVY,         "-",  1.60, "o"),
        ("C_nain_400", r"$\mathrm{NAIN}_{400}$",      C.PLUM,         "-",  1.60, "D"),
        ("C_nach_400", r"$\mathrm{NACH}_{400}$",      C.DENSITY_BLUE, "--", 1.20, None),
        ("C_nach_n",   r"$\mathrm{NACH}_{n}$",        C.NAVY,         "-.", 1.20, None),
        ("C_nain_800", r"$\mathrm{NAIN}_{800}$",      C.PLUM,         "--", 1.20, None),
        ("C_nain_n",   r"$\mathrm{NAIN}_{n}$",        C.PLUM,         ":",  1.25, None),
    ]),
    ("Metric & density (6)", [
        ("C_betweenness_800",  r"$\mathrm{Betw.}_{800}$",   C.DENSITY_BLUE, "-",  1.45, "o"),
        ("C_betweenness_400",  r"$\mathrm{Betw.}_{400}$",   C.DENSITY_BLUE, "--", 1.20, None),
        ("C_harmonic_800",     r"$\mathrm{Harm.}_{800}$",   C.SLATE,        "-",  1.30, "s"),
        ("C_harmonic_400",     r"$\mathrm{Harm.}_{400}$",   C.SLATE,        "--", 1.15, None),
        ("C_gravity_bina_800", r"$\mathrm{Gravity}_{800}$", C.NAVY,         "-.", 1.20, None),
        ("C_reach_bina_800",   r"$\mathrm{Reach}_{800}$",   C.SOFT,         ":",  1.25, None),
    ]),
    ("Centrality + ground (5)", [
        ("G_nach_800",         r"$\mathrm{G\_NACH}_{800}$", C.PINE,         "-",  1.60, "o"),
        ("G_nach_n",           r"$\mathrm{G\_NACH}_{n}$",   C.PINE,         "--", 1.30, "s"),
        ("G_betweenness_800",  r"$\mathrm{G\_Betw.}_{800}$",C.DENSITY_BLUE, "-",  1.25, None),
        ("G_harmonic_800",     r"$\mathrm{G\_Harm.}_{800}$",C.SLATE,        "--", 1.15, None),
        ("G_gravity_bina_800", r"$\mathrm{G\_Grav.}_{800}$",C.SOFT,         ":",  1.25, None),
    ]),
]

# Flagship lists highlighted in Row 5 (Harmonic-efficiency variant; identical style to Part a)
EFF_HIGHLIGHT = [
    ("C_nain_400",        r"$\mathrm{NAIN}_{400}$",      C.PLUM,         "-",  1.50, "D"),
    ("G_nach_800",        r"$\mathrm{G\_NACH}_{800}$",   C.PINE,         "-",  1.50, "o"),
    ("C_nach_800",        r"$\mathrm{NACH}_{800}$ (L3)", C.NAVY,         "-",  1.50, "s"),
    ("L8_threeaxis_comp", "L8 Three-axis",               C.INK,          "-",  1.45, None),
    ("L5_tier5_8",        "L5 Tier 5–8",                 C.OCHRE,        "--", 1.25, None),
    ("L1_twoaxis",        "L1 Two-axis",                 C.BRICK,        "-",  1.40, None),
    ("L4_vuln",           "L4 Vulnerability",            C.TEAL,         "-",  1.30, None),
    ("C_betweenness_800", r"$\mathrm{Betw.}_{800}$",     C.DENSITY_BLUE, "-.", 1.20, None),
]


def build_fig_s7() -> dict:
    C.configure_style()
    np.random.seed(C.SEED)

    c4 = pd.read_csv(C.OUT_REV2 / "w4_curves.csv")
    c7 = pd.read_csv(C.OUT_REV2 / "w7_curves.csv")
    c9 = pd.read_csv(C.OUT_REV2 / "w9_curves.csv")
    w9j = C.load_json(C.OUT_REV2 / "w9_results.json")

    def _flt(df):
        return df[
            (df["scenario"] == "B_protection")
            & (df["origin_scope"] == "district")
            & (df["destination"] == "combined")
            & (df["failure_model"].isin(["B_ke", "B_haz", "B_mix", "B_emp"]))
        ]

    comb = pd.concat([_flt(c9), _flt(c4), _flt(c7)], ignore_index=True).drop_duplicates(
        subset=["failure_model", "list_name", "k"], keep="first"
    )

    # Verify all 25 lists present
    all25 = [item[0] for _, items in FAMILY_ROWS for item in items]
    assert len(all25) == 25 and set(all25) == set(w9j["union_regret"]["det_lists"])

    ks = [100, 250, 500, 589, 1177]

    # ------------------------------------------------------------------
    # Exact mm-based small-multiple layout (174.0 mm x 232.0 mm)
    # Columns aligned identically across Part (a) (4x4) and Part (b) (1x4);
    # right legend strip aligned to x = 136.5..171.0 mm (3.0 mm right margin).
    # ------------------------------------------------------------------
    H_MM = 232.0
    fig = C.new_figure(h_mm=H_MM, w_mm=C.FULL_W_MM)

    M = C.MARGIN_MM          # 3.0 mm
    LEFT_MM = 13.0           # y-label + ticks sit inside [3.0, 13.0]
    LEG_X0_MM = 144.5        # right-strip legend left edge
    LEG_W_MM = (C.FULL_W_MM - M) - LEG_X0_MM  # 26.5 mm
    PLOT_RIGHT_EDGE = 141.0  # 3.5 mm gutter before right legend strip
    RIGHT_MM = C.FULL_W_MM - PLOT_RIGHT_EDGE  # 33.0 mm
    COL_GAP_MM = 8.0         # 4 columns x 26.0 mm each

    # Vertical geometry (bottom-up mm)
    Y_B_BOT = 11.5           # room for x-ticks + x-label + 3.0 mm bottom margin
    H_B = 37.5               # Part (b) row height -> top at 49.0 mm
    Y_B_TOP = Y_B_BOT + H_B  # 49.0 mm

    Y_A_BOT = 65.5           # leaves 16.5 mm for Part (a) x-ticks + gap + (b) title/sub
    Y_A_TOP = H_MM - 15.0    # 217.0 mm (3.0 mm margin + 7.5 mm (a) title/sub + 4.5 mm col titles)
    ROW_GAP_A = 4.5          # 4 rows x 34.5 mm + 3 x 4.5 mm = 151.5 mm

    gs_a = C.mm_gridspec(
        fig, 4, 4,
        left_mm=LEFT_MM, right_mm=RIGHT_MM,
        top_mm=H_MM - Y_A_TOP, bottom_mm=Y_A_BOT,
        col_gap_mm=COL_GAP_MM, row_gap_mm=ROW_GAP_A,
    )
    gs_b = C.mm_gridspec(
        fig, 1, 4,
        left_mm=LEFT_MM, right_mm=RIGHT_MM,
        top_mm=H_MM - Y_B_TOP, bottom_mm=Y_B_BOT,
        col_gap_mm=COL_GAP_MM, row_gap_mm=0.0,
    )

    # Compute consistent y-limit per column (failure model) across rows 1-4
    col_ymax_cap = {}
    for mkey, _ in MODELS:
        sub = comb[(comb["failure_model"] == mkey) & (comb["list_name"].isin(all25 + ["L6_random"]))]
        mx = float(sub["averted_capped10km_loss_m_share_pct"].max())
        col_ymax_cap[mkey] = float(np.ceil((mx + 3.0) / 5.0) * 5.0)

    # Draw Part (a): 4 families x 4 failure models
    ax_a00 = None
    for r_idx, (fam_label, items) in enumerate(FAMILY_ROWS):
        row_axes = []
        for c_idx, (mkey, mtitle) in enumerate(MODELS):
            ax = fig.add_subplot(gs_a[r_idx, c_idx])
            if r_idx == 0 and c_idx == 0:
                ax_a00 = ax
            row_axes.append(ax)
            sub_m = comb[comb["failure_model"] == mkey]

            # Random L6 band
            rnd = sub_m[sub_m["list_name"] == "L6_random"].sort_values("k")
            ax.fill_between(
                rnd["k"], rnd["averted_capped10km_loss_m_share_lo95"],
                rnd["averted_capped10km_loss_m_share_hi95"],
                color=C.RAND_FILL, alpha=0.60, edgecolor="none", zorder=1,
            )
            ax.plot(
                rnd["k"], rnd["averted_capped10km_loss_m_share_pct"],
                color=C.RAND_LINE, lw=0.95, ls=":", zorder=2,
            )

            # Budget reference line at k = 500
            ax.axvline(500, color=C.GRID, lw=0.7, ls="-", zorder=0.5)

            # Plot each list in this family
            for lname, ldisp, col, ls, lw, mk in items:
                df_l = sub_m[sub_m["list_name"] == lname].sort_values("k")
                ax.plot(
                    df_l["k"], df_l["averted_capped10km_loss_m_share_pct"],
                    color=col, ls=ls, lw=lw,
                    marker=mk, ms=2.5 if mk else 0, mec="white", mew=0.35,
                    zorder=4 if lw >= 1.4 else 3,
                )

            ax.set_xlim(60, 1220)
            ax.set_ylim(0, col_ymax_cap[mkey])
            ax.set_xticks([100, 500, 1177])
            if r_idx == 3:
                ax.set_xticklabels(["100", "500", "1,177"], fontsize=C.FS_TICK)
            else:
                ax.set_xticklabels([])

            if r_idx == 0:
                ax.set_title(mtitle, fontsize=C.FS_LABEL, fontweight="bold", color=C.INK, pad=4.0)

            if c_idx == 0:
                ax.set_ylabel("Loss averted (%)", fontsize=C.FS_LABEL, labelpad=2.5)
            ax.tick_params(axis="y", labelsize=C.FS_TICK)
            ax.grid(axis="y", color=C.GRID, lw=0.45)
            ax.grid(axis="x", visible=False)

        # Row family legend aligned identically to this row's vertical bounds
        _, ry0_mm, _, ry1_mm = C.axes_box_mm(fig, row_axes[-1])
        ax_leg = C.add_axes_mm(fig, LEG_X0_MM, ry0_mm, LEG_W_MM, ry1_mm - ry0_mm)
        ax_leg.axis("off")
        handles = [
            Line2D([], [], color=col, ls=ls, lw=lw, marker=mk, ms=2.7 if mk else 0,
                   mec="white", mew=0.35, label=ldisp)
            for _, ldisp, col, ls, lw, mk in items
        ]
        if r_idx == 0:
            handles.append(Patch(fc=C.RAND_FILL, ec=C.RAND_LINE, lw=0.5, ls=":", label="L6 Random (95%)"))
        C.style_legend(
            ax_leg, handles=handles, title=fam_label,
            loc="upper left", bbox_to_anchor=(0.0, 1.0),
            fontsize=C.FS_LEGEND, title_fontsize=6.6, handlelength=1.6,
            handletextpad=0.40, labelspacing=0.19, borderpad=0.32,
        )

    # Top title (Part a) aligned to x = MARGIN_MM = 3.0 mm
    C.panel_title(
        fig, ax_a00, "a", "Capped-distance access loss averted across all 25 priority lists and four failure models",
        sub="Combined hospital + fire loss averted (%) vs budget k (100–1,177 streets; 0.8–10.0% of network); grey band = random L6 95% interval",
        x_mm=M, top_mm=Y_A_TOP + 4.8,
    )

    # ------------------------------------------------------------------
    # Part (b): Harmonic-efficiency variant (Row 5)
    # ------------------------------------------------------------------
    hi_names = {x[0] for x in EFF_HIGHLIGHT}
    other_names = [x for x in all25 if x not in hi_names]

    col_ymax_eff = {}
    for mkey, _ in MODELS:
        sub = comb[(comb["failure_model"] == mkey) & (comb["list_name"].isin(all25 + ["L6_random"]))]
        mx = float(sub["averted_eff_loss_pct_share_pct"].max())
        col_ymax_eff[mkey] = float(np.ceil((mx + 2.5) / 5.0) * 5.0)

    eff_axes = []
    for c_idx, (mkey, _mtitle) in enumerate(MODELS):
        ax = fig.add_subplot(gs_b[0, c_idx])
        eff_axes.append(ax)
        sub_m = comb[comb["failure_model"] == mkey]

        # Random L6 band
        rnd = sub_m[sub_m["list_name"] == "L6_random"].sort_values("k")
        ax.fill_between(
            rnd["k"], rnd["averted_eff_loss_pct_share_lo95"],
            rnd["averted_eff_loss_pct_share_hi95"],
            color=C.RAND_FILL, alpha=0.60, edgecolor="none", zorder=1,
        )
        ax.plot(
            rnd["k"], rnd["averted_eff_loss_pct_share_pct"],
            color=C.RAND_LINE, lw=0.95, ls=":", zorder=2,
        )
        ax.axvline(500, color=C.GRID, lw=0.7, zorder=0.5)

        # Remaining 17 lists as subtle background traces
        for lname in other_names:
            df_l = sub_m[sub_m["list_name"] == lname].sort_values("k")
            ax.plot(
                df_l["k"], df_l["averted_eff_loss_pct_share_pct"],
                color=C.ROAD_MID, lw=0.65, alpha=0.75, zorder=2.5,
            )

        # Highlighted 8 flagship lists
        for lname, ldisp, col, ls, lw, mk in EFF_HIGHLIGHT:
            df_l = sub_m[sub_m["list_name"] == lname].sort_values("k")
            ax.plot(
                df_l["k"], df_l["averted_eff_loss_pct_share_pct"],
                color=col, ls=ls, lw=lw,
                marker=mk, ms=2.4 if mk else 0, mec="white", mew=0.35,
                zorder=4.5,
            )

        ax.set_xlim(60, 1220)
        ax.set_ylim(0, col_ymax_eff[mkey])
        ax.set_xticks([100, 500, 1177])
        ax.set_xticklabels(["100", "500", "1,177"], fontsize=C.FS_TICK)
        ax.set_xlabel("Budget $k$ (streets)", fontsize=C.FS_LABEL, labelpad=2.5)
        if c_idx == 0:
            ax.set_ylabel("Eff. averted (%)", fontsize=C.FS_LABEL, labelpad=2.5)
        ax.tick_params(axis="y", labelsize=C.FS_TICK)
        ax.grid(axis="y", color=C.GRID, lw=0.45)
        ax.grid(axis="x", visible=False)

    # Part (b) title aligned to x = MARGIN_MM = 3.0 mm
    C.panel_title(
        fig, eff_axes[0], "b", "Harmonic-efficiency variant: share of efficiency loss averted across all 25 lists",
        sub=r"Efficiency $1/(d + 100\,\mathrm{m})$ weights short trips; flagship lists highlighted over remaining 17 lists (grey) and random L6 band",
        x_mm=M, top_mm=Y_B_TOP,
    )

    # Legend for Row 5 aligned identically to Row 5's vertical bounds
    _, by0_mm, _, by1_mm = C.axes_box_mm(fig, eff_axes[-1])
    ax_leg_b = C.add_axes_mm(fig, LEG_X0_MM, by0_mm, LEG_W_MM, by1_mm - by0_mm)
    ax_leg_b.axis("off")
    handles_b = [
        Line2D([], [], color=col, ls=ls, lw=lw, marker=mk, ms=2.6 if mk else 0,
               mec="white", mew=0.35, label=ldisp)
        for _, ldisp, col, ls, lw, mk in EFF_HIGHLIGHT
    ]
    handles_b.append(Line2D([], [], color=C.ROAD_MID, lw=0.9, label="Other 17 lists"))
    C.style_legend(
        ax_leg_b, handles=handles_b, title="Highlighted (8 of 25)",
        loc="upper left", bbox_to_anchor=(0.0, 1.0),
        fontsize=C.FS_LEGEND, title_fontsize=6.6, handlelength=1.6,
        handletextpad=0.40, labelspacing=0.18, borderpad=0.32,
    )

    meta = C.save_nh_figure(fig, C.FIG_SUPP / "figS7_budget_curves_all25")

    # Summary JSON of k=500 extremes across all 25 lists
    k500_cap = {}
    k500_eff = {}
    for mkey, _ in MODELS:
        sub5 = comb[(comb["failure_model"] == mkey) & (comb["k"] == 500) & (comb["list_name"].isin(all25))]
        best_c = sub5.loc[sub5["averted_capped10km_loss_m_share_pct"].idxmax()]
        worst_c = sub5.loc[sub5["averted_capped10km_loss_m_share_pct"].idxmin()]
        best_e = sub5.loc[sub5["averted_eff_loss_pct_share_pct"].idxmax()]
        worst_e = sub5.loc[sub5["averted_eff_loss_pct_share_pct"].idxmin()]
        rnd5 = comb[(comb["failure_model"] == mkey) & (comb["k"] == 500) & (comb["list_name"] == "L6_random")].iloc[0]
        k500_cap[mkey] = {
            "best_list": str(best_c["list_name"]),
            "best_pct": round(float(best_c["averted_capped10km_loss_m_share_pct"]), 2),
            "worst_list": str(worst_c["list_name"]),
            "worst_pct": round(float(worst_c["averted_capped10km_loss_m_share_pct"]), 2),
            "random_pct": round(float(rnd5["averted_capped10km_loss_m_share_pct"]), 2),
        }
        k500_eff[mkey] = {
            "best_list": str(best_e["list_name"]),
            "best_pct": round(float(best_e["averted_eff_loss_pct_share_pct"]), 2),
            "worst_list": str(worst_e["list_name"]),
            "worst_pct": round(float(worst_e["averted_eff_loss_pct_share_pct"]), 2),
            "random_pct": round(float(rnd5["averted_eff_loss_pct_share_pct"]), 2),
        }

    summary = {
        "files": meta,
        "n_lists": len(all25),
        "budgets_k": ks,
        "k500_capped_extremes": k500_cap,
        "k500_efficiency_extremes": k500_eff,
    }
    common.write_json(summary, C.OUT_REV2 / "figS7_summary.json")
    return summary


if __name__ == "__main__":
    build_fig_s7()
