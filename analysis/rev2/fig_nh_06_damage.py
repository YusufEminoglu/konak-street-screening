"""Fig. 6 (Natural Hazards) -- Observed 2020 damage check in Konak.

(a) Inspection exposure vs. observed MOD+ damage by assessed-building count class
    in the 30 m street buffer (mean inspection share bars + MOD+ street rate line).
(b) Street-level ROC-AUC (MOD+ >= 1 building in 30 m buffer), raw and controlled
    for inspection exposure (within n_assessed quintiles), with 95% block CIs.
(c) Empirical logistic/cloglog model coefficients for vulnerability (p_v) vs.
    ground condition (H_pct) controlling for log(1 + n_assessed), 95% block CIs.
(d) Aggregate neighbourhood-level choropleth of MOD+ street share (%) across the
    113 analysed Konak neighbourhoods (C.SEQ warm ramp, no individual building points).

Outputs (600 dpi PNG + vector PDF, 174 mm wide, house style):
    P/figures/nh/fig06_damage.png
    P/figures/nh/fig06_damage.pdf

Run:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts\\rev2\\fig_nh_06_damage.py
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fig_nh_supp_common as C  # noqa: E402

STREETS_DMG_CSV = C.OUT_REV2 / "w4_streets_damage.csv"
SNAP_JSON = C.OUT_REV2 / "w4damage_results_snapshot.json"
W7_JSON = C.OUT_REV2 / "w7_results.json"


def build() -> dict:
    C.configure_style()
    np.random.seed(C.SEED)

    # -----------------------------------------------------------------------
    # 1. Load runtime outputs and study-area base
    # -----------------------------------------------------------------------
    sd = pd.read_csv(STREETS_DMG_CSV)
    snap = C.load_json(SNAP_JSON)
    w7 = C.load_json(W7_JSON)
    base = C.load_konak_base()
    mahalle = base["mahalle"]

    n_str = len(sd)
    n_pos = int(sd["y_mod"].sum())
    base_rate_pct = 100.0 * n_pos / n_str
    exp_auc = float(snap["streets"]["exposure_auc"]["n_assessed"])

    # -----------------------------------------------------------------------
    # 2. Exact mm-based 2x2 aligned geometry (174 mm wide)
    #    Left column: titles at x = 3.0 mm; ax_a & ax_c share x = [13.5, 81.5]
    #    Right column: titles at x = 93.0 mm; (b) block & (d) map share [93.0, 171.0]
    #    Row 1 & Row 2 share exact height = map_h = 78.0 / map_aspect = 47.58 mm
    # -----------------------------------------------------------------------
    col1_x_title = C.MARGIN_MM         # 3.0 mm
    col1_ax_x0 = 13.5                  # room for left y-axis ticks + label
    col1_ax_w = 68.0                   # right edge = 81.5 mm (twin-y to ~90.5 mm)

    col2_x_title = 93.0                # right column left edge
    col2_w = C.FULL_W_MM - C.MARGIN_MM - col2_x_title  # 78.0 mm (right edge = 171.0 mm)
    row_h = col2_w / base["map_aspect"]  # 47.58 mm (exact Konak map height)

    bottom_mm = 11.5                   # room for bottom x-axis labels
    row_gap_mm = 18.5                  # room for Row 1 x-label + Row 2 title block
    top_mm = C.MARGIN_MM + C.TITLE_BLOCK_MM  # 10.5 mm

    y_row2 = bottom_mm
    y_row1 = y_row2 + row_h + row_gap_mm
    fig_h = y_row1 + row_h + top_mm    # ~135.7 mm

    fig = C.new_figure(h_mm=fig_h, w_mm=C.FULL_W_MM)

    ax_a = C.add_axes_mm(fig, col1_ax_x0, y_row1, col1_ax_w, row_h)
    # Panel (b): y-labels in [93.0, 111.5], plot in [112.0, 147.0], numeric col in [148.5, 171.0]
    b_ax_x0 = 112.0
    b_ax_w = 35.0
    b_txt_x = 148.5
    ax_b = C.add_axes_mm(fig, b_ax_x0, y_row1, b_ax_w, row_h)
    ax_c = C.add_axes_mm(fig, col1_ax_x0, y_row2, col1_ax_w, row_h)
    ax_d = C.add_axes_mm(fig, col2_x_title, y_row2, col2_w, row_h)

    top_row1 = y_row1 + row_h
    top_row2 = y_row2 + row_h

    # -----------------------------------------------------------------------
    # Panel (a): Inspection exposure vs. MOD+ damage by n_assessed class
    # -----------------------------------------------------------------------
    bins = [(-1, 0, "0"), (0, 2, "1–2"), (2, 5, "3–5"), (5, 10, "6–10"), (10, 20, "11–20"), (20, 10000, ">20")]
    bin_labels, insp_shares, mod_rates = [], [], []
    for lo, hi, lab in bins:
        sub = sd[(sd["n_assessed"] > lo) & (sd["n_assessed"] <= hi)]
        bin_labels.append(lab)
        insp_shares.append(float((sub["n_insp"] / sub["n_bld"].clip(lower=1)).mean() * 100.0))
        mod_rates.append(float(sub["y_mod"].mean() * 100.0))

    xpos = np.arange(len(bins), dtype=float)
    bar_fill = C.SEQ_COOL(0.24)
    ax_a.bar(xpos, insp_shares, width=0.58, color=bar_fill, edgecolor=C.NAVY, linewidth=0.55, zorder=2)
    for x_i, v_i in zip(xpos, insp_shares):
        if v_i >= 18.0:
            ax_a.text(x_i, 4.5, f"{v_i:.0f}%", ha="center", va="bottom", fontsize=6.4, color=C.NAVY, zorder=4)
        else:
            ax_a.text(x_i, v_i + 7.5, f"{v_i:.0f}%", ha="center", va="bottom", fontsize=6.4, color=C.NAVY, zorder=4)

    ax_a.set_ylim(0, 98)
    ax_a.set_yticks([0, 25, 50, 75])
    ax_a.set_ylabel("Mean inspection share (%)", fontsize=C.FS_LABEL, color=C.NAVY, labelpad=2.0)
    ax_a.tick_params(axis="y", labelsize=C.FS_TICK, colors=C.NAVY)
    ax_a.set_xticks(xpos)
    ax_a.set_xticklabels(bin_labels, fontsize=C.FS_TICK, color=C.INK)
    ax_a.set_xlabel(r"Assessed buildings in 30 m buffer ($n_{\mathrm{assessed}}$)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.2)
    ax_a.grid(True, axis="y", color=C.GRID, linewidth=0.45, zorder=0)
    ax_a.grid(False, axis="x")

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(True)
    ax_a2.spines["right"].set_color(C.BRICK)
    ax_a2.spines["right"].set_linewidth(0.6)
    ax_a2.grid(False)
    ax_a2.plot(
        xpos, mod_rates, color=C.BRICK, linewidth=1.6, marker="o", markersize=4.0,
        markerfacecolor=C.BRICK, markeredgecolor="white", markeredgewidth=0.5, zorder=6,
    )
    for x_i, r_i in zip(xpos, mod_rates):
        if x_i == 0:
            dy_off, va_lbl = 4.5, "bottom"
        elif x_i == 3:
            dy_off, va_lbl = -1.15, "top"
        else:
            dy_off, va_lbl = 0.90, "bottom"
        ax_a2.text(
            x_i, r_i + dy_off, f"{r_i:.1f}%", ha="center", va=va_lbl, fontsize=6.4,
            fontweight="bold", color=C.BRICK, zorder=7, path_effects=C.HALO,
        )
    ax_a2.set_ylim(-0.6, 18.8)
    ax_a2.set_yticks([0, 5, 10, 15])
    ax_a2.set_ylabel("MOD+ street rate (%)", fontsize=C.FS_LABEL, color=C.BRICK, labelpad=2.2)
    ax_a2.tick_params(axis="y", labelsize=C.FS_TICK, colors=C.BRICK)

    C.callout_box(
        ax_a,
        0.03,
        0.96,
        f"Exposure AUC = {exp_auc:.3f}\n{n_pos} / {n_str:,} streets ({base_rate_pct:.1f}% MOD+)",
        ha="left",
        va="top",
        fontsize=6.4,
    )
    C.panel_title(
        fig, ax_a, "a", "Inspection exposure and MOD+ rate",
        sub="Bars: inspection share · line: MOD+ streets",
        x_mm=col1_x_title, top_mm=top_row1,
    )

    # -----------------------------------------------------------------------
    # Panel (b): Raw vs. exposure-controlled ROC-AUC forest plot
    # -----------------------------------------------------------------------
    scores_boot = w7["damage_exposure_ctrl_auc_boot"]["scores"]
    score_order = [
        ("pv",        r"Vuln. ($p_v$)"),
        ("pi",        r"Centrality ($p_i$)"),
        ("composite", "Composite"),
        ("twoaxis",   "Two-axis"),
        ("pv_H",      "Vuln. + Ground"),
        ("twoaxis_H", "Three-axis"),
    ]
    n_s = len(score_order)
    y_base = np.arange(n_s - 1, -1, -1, dtype=float)
    dy = 0.17

    ax_b.axvspan(0.36, 0.50, facecolor=C.AREA_FILL, edgecolor="none", zorder=0)
    ax_b.axvline(0.50, color=C.SOFT, linestyle="--", linewidth=0.75, zorder=2)
    ax_b.axhline(3.5, color=C.LEGEND_EDGE, linestyle=":", linewidth=0.55, zorder=1)
    ax_b.axhline(1.5, color=C.LEGEND_EDGE, linestyle=":", linewidth=0.55, zorder=1)

    col_raw = C.NAVY
    col_exp = C.OCHRE
    y_min, y_max = -0.55, n_s + 0.35

    for y, (skey, _lbl) in zip(y_base, score_order):
        d = scores_boot[skey]
        ax_b.plot([d["raw_ci_lo"], d["raw_ci_hi"]], [y + dy, y + dy],
                  color=col_raw, linewidth=1.4, solid_capstyle="round", zorder=4)
        ax_b.scatter([d["raw_auc"]], [y + dy], s=20, marker="o",
                     facecolor=col_raw, edgecolor="white", linewidth=0.5, zorder=6)

        ax_b.plot([d["exp_ctrl_ci_lo"], d["exp_ctrl_ci_hi"]], [y - dy, y - dy],
                  color=col_exp, linewidth=1.4, solid_capstyle="round", zorder=4)
        ax_b.scatter([d["exp_ctrl_auc"]], [y - dy], s=20, marker="D",
                     facecolor=col_exp, edgecolor="white", linewidth=0.5, zorder=6)

        fy_top = (y_row1 + ((y + dy) - y_min) / (y_max - y_min) * row_h) / fig_h
        fy_bot = (y_row1 + ((y - dy) - y_min) / (y_max - y_min) * row_h) / fig_h
        fig.text(
            b_txt_x / C.FULL_W_MM, fy_top,
            f"{d['raw_auc']:.3f} [{d['raw_ci_lo']:.2f},{d['raw_ci_hi']:.2f}]",
            ha="left", va="center", fontsize=6.3, color=col_raw,
        )
        fig.text(
            b_txt_x / C.FULL_W_MM, fy_bot,
            f"{d['exp_ctrl_auc']:.3f} [{d['exp_ctrl_ci_lo']:.2f},{d['exp_ctrl_ci_hi']:.2f}]",
            ha="left", va="center", fontsize=6.3, color=col_exp,
        )

    fig.text(
        b_txt_x / C.FULL_W_MM, (top_row1 + C.SUB_OFFSET_MM) / fig_h, "AUC [95% CI]",
        ha="left", va="bottom", fontsize=6.4, fontweight="bold", color=C.INK,
    )

    ax_b.set_yticks(y_base)
    ax_b.set_yticklabels([lbl for _, lbl in score_order], fontsize=6.6, color=C.INK)
    ax_b.tick_params(axis="y", length=0, pad=2.5)
    ax_b.set_ylim(y_min, y_max)
    ax_b.set_xlim(0.36, 0.72)
    ax_b.set_xticks([0.40, 0.50, 0.60, 0.70])
    ax_b.tick_params(axis="x", labelsize=C.FS_TICK, colors=C.INK)
    ax_b.set_xlabel("Street-level ROC-AUC", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.2)
    ax_b.grid(True, axis="x", color=C.GRID, linewidth=0.45, zorder=0)
    ax_b.grid(False, axis="y")

    leg_b = [
        Line2D([0], [0], color=col_raw, marker="o", ms=3.8, lw=1.4, mec="white", label="Raw"),
        Line2D([0], [0], color=col_exp, marker="D", ms=3.6, lw=1.4, mec="white", label="Exp.-ctrl."),
    ]
    C.style_legend(
        ax_b, handles=leg_b, loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=2,
        columnspacing=0.8, handlelength=1.4, handletextpad=0.35, borderpad=0.25,
    )
    C.panel_title(
        fig, ax_b, "b", "ROC-AUC: raw vs. exposure-controlled",
        sub="Within assessed-count quintiles · 95% block CI",
        x_mm=col2_x_title, top_mm=top_row1,
    )

    # -----------------------------------------------------------------------
    # Panel (c): Empirical logistic/cloglog model coefficients (p_v vs H_pct)
    # -----------------------------------------------------------------------
    ec = w7["empirical_calibration"]
    specs = [
        ("Primary logit (all, n = 11,772)", ec["primary_all_streets_logit"]["B_emp"]["coefficients"]),
        ("Cloglog (all, n = 11,772)", ec["sensitivity_cloglog_all_streets"]["B_emp_cloglog"]["coefficients"]),
        ("Assessed ≥ 1 (n = 4,662)", ec["sensitivity_assessed_ge1_logit"]["B_emp_assessed"]["coefficients"]),
    ]
    yc = np.array([2.0, 1.0, 0.0], dtype=float)
    dy_c = 0.14

    ax_c.axvspan(-0.55, 0.0, facecolor=C.AREA_FILL, edgecolor="none", zorder=0)
    ax_c.axvline(0.0, color=C.SOFT, linestyle="--", linewidth=0.8, zorder=1)

    for y, (sname, coefs) in zip(yc, specs):
        cv_pv = coefs["pv"]
        cv_h = coefs["Hpct"]

        # Model header cleanly above each coefficient pair
        ax_c.text(
            -0.50, y + 0.27, sname,
            ha="left", va="bottom", fontsize=6.5, fontweight="bold", color=C.INK, zorder=7,
            path_effects=C.HALO,
        )

        # Vulnerability p_v in TEAL
        ax_c.plot([cv_pv["ci_lo"], cv_pv["ci_hi"]], [y + 0.08, y + 0.08],
                  color=C.TEAL, linewidth=1.6, solid_capstyle="round", zorder=4)
        ax_c.scatter([cv_pv["coef"]], [y + 0.08], s=24, marker="o",
                     facecolor=C.TEAL, edgecolor="white", linewidth=0.55, zorder=6)
        ax_c.text(
            cv_pv["ci_hi"] + 0.06, y + 0.08,
            f"{cv_pv['coef']:+.2f} [{cv_pv['ci_lo']:+.2f}, {cv_pv['ci_hi']:+.2f}]",
            ha="left", va="center", fontsize=6.3, color=C.TEAL, zorder=7,
        )

        # Ground condition H_pct in BRICK
        ax_c.plot([cv_h["ci_lo"], cv_h["ci_hi"]], [y - dy_c, y - dy_c],
                  color=C.BRICK, linewidth=1.6, solid_capstyle="round", zorder=4)
        ax_c.scatter([cv_h["coef"]], [y - dy_c], s=24, marker="s",
                     facecolor=C.BRICK, edgecolor="white", linewidth=0.55, zorder=6)
        ax_c.text(
            cv_h["ci_hi"] + 0.06, y - dy_c,
            f"{cv_h['coef']:+.2f} [{cv_h['ci_lo']:+.2f}, {cv_h['ci_hi']:+.2f}]",
            ha="left", va="center", fontsize=6.3, fontweight="bold", color=C.BRICK, zorder=7,
        )

    ax_c.set_yticks([])
    ax_c.spines["left"].set_visible(False)
    ax_c.set_ylim(-0.42, 3.05)
    ax_c.set_xlim(-0.55, 2.75)
    ax_c.set_xticks([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax_c.tick_params(axis="x", labelsize=C.FS_TICK, colors=C.INK)
    ax_c.set_xlabel(r"Model coefficient ($\log$-odds / cloglog; +exposure)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.2)
    ax_c.grid(True, axis="x", color=C.GRID, linewidth=0.45, zorder=0)
    ax_c.grid(False, axis="y")

    leg_c = [
        Line2D([0], [0], color=C.TEAL, marker="o", ms=4.0, lw=1.6, mec="white", label=r"Vulnerability ($p_v$)"),
        Line2D([0], [0], color=C.BRICK, marker="s", ms=3.8, lw=1.6, mec="white", label=r"Ground ($H_{\mathrm{pct}}$)"),
    ]
    C.style_legend(
        ax_c, handles=leg_c, loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=2,
        columnspacing=1.0, handlelength=1.6, handletextpad=0.35, borderpad=0.28,
    )
    C.panel_title(
        fig, ax_c, "c", "Empirical damage-model coefficients",
        sub=r"Controlled for $\log(1+n_{\mathrm{assessed}})$ · 95% block CI",
        x_mm=col1_x_title, top_mm=top_row2,
    )

    # -----------------------------------------------------------------------
    # Panel (d): Aggregate neighbourhood-level MOD+ street choropleth (C.SEQ)
    # -----------------------------------------------------------------------
    nb_agg = sd.groupby("nbhd").agg(n_str=("OBJECTID", "count"), n_pos=("y_mod", "sum")).reset_index()
    nb_agg["pos_pct"] = 100.0 * nb_agg["n_pos"] / nb_agg["n_str"]
    mg = mahalle.merge(nb_agg, on="nbhd", how="left")
    assert not mg["pos_pct"].isna().any()

    C.setup_study_map(ax_d, base, draw_fill=True)

    # Zero-MOD+ neighbourhoods in AREA_FILL; positive in unified C.SEQ ramp (capped at 40%)
    # Internal neighbourhood boundaries drawn as delicate 0.2 pt hairlines
    mg_zero = mg[mg["n_pos"] == 0]
    mg_pos = mg[mg["n_pos"] > 0]
    mg_zero.plot(ax=ax_d, facecolor=C.AREA_FILL, edgecolor="#D5DCE5", linewidth=0.2, zorder=2)
    mg_pos.plot(
        ax=ax_d, column="pos_pct", cmap=C.SEQ, vmin=0.0, vmax=40.0,
        edgecolor="white", linewidth=0.2, zorder=3,
    )
    C.finish_study_map(ax_d, base, core_lw=0.9, dist_lw=0.5)

    # Scale bar + north arrow in completely empty SE white corner (never touches SW tail!)
    C.draw_scalebar_north(ax_d, length_m=2000.0, loc=(0.68, 0.055))

    # Colorbar tucked cleanly in empty NW white corner
    cax_d = ax_d.inset_axes([0.04, 0.80, 0.34, 0.052])
    sm = mpl.cm.ScalarMappable(cmap=C.SEQ, norm=mpl.colors.Normalize(vmin=0.0, vmax=40.0))
    cb = fig.colorbar(sm, cax=cax_d, orientation="horizontal", extend="max")
    cb.set_ticks([0, 20, 40])
    cb.set_ticklabels(["0", "20", "40%"])
    cb.ax.tick_params(labelsize=C.FS_TICK, length=1.8, pad=1.2, colors=C.INK)
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor(C.DIST_EDGE)
    ax_d.text(
        0.04, 0.89, "MOD+ street share", transform=ax_d.transAxes, fontsize=C.FS_TICK,
        fontweight="bold", color=C.INK, ha="left", va="bottom", path_effects=C.HALO,
    )

    core_pct = float(100.0 * sd.loc[sd["level"] == "core", "y_mod"].mean())
    belt_pct = float(100.0 * sd.loc[sd["level"] == "belt", "y_mod"].mean())
    n_nb_pos = int((nb_agg["n_pos"] > 0).sum())
    C.callout_box(
        ax_d,
        0.04,
        0.65,
        f"Core (outline): {core_pct:.1f}%\nBelt: {belt_pct:.1f}%\n0% MOD+: {len(nb_agg) - n_nb_pos}/{len(nb_agg)} nbhd",
        ha="left",
        va="top",
        fontsize=6.3,
    )
    C.panel_title(
        fig, ax_d, "d", "Neighbourhood MOD+ street share",
        sub=f"Aggregate of {len(nb_agg)} Konak neighbourhoods",
        x_mm=col2_x_title, top_mm=top_row2,
    )

    return C.save_nh_figure(fig, C.FIG_MAIN / "fig06_damage")


if __name__ == "__main__":
    build()
