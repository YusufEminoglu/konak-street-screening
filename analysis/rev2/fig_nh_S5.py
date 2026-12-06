"""Supplementary Figure S5: Four street failure-probability models (index,
ground, mixed, empirical) — Konak maps on an identical colour scale and
per-model probability histograms (all calibrated to mean = 10% closures).

Outputs:
  P/figures/nh/supp/figS5_failure_models.png (600 dpi)
  P/figures/nh/supp/figS5_failure_models.pdf (vector, rasterized streets)
  P/outputs/rev2/figS5_summary.json (runtime numbers for captions)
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
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from scipy import stats

import fig_nh_supp_common as C
import p03_common as common
import w4_access2 as w4
import w7_empirical as w7


def build_fig_s5() -> dict:
    C.configure_style()
    np.random.seed(C.SEED)

    base = C.load_konak_base()
    ph1 = pd.read_csv(C.OUT / "ph1_streets.csv").sort_values("OBJECTID").reset_index(drop=True)
    ph2 = pd.read_csv(C.OUT / "ph2_streets_quadrants.csv").sort_values("OBJECTID").reset_index(drop=True)
    haz = pd.read_csv(C.OUT_REV2 / "w2_streets_hazard.csv").sort_values("OBJECTID").reset_index(drop=True)
    st_dmg = pd.read_csv(C.OUT_REV2 / "w4_streets_damage.csv").sort_values("OBJECTID").reset_index(drop=True)
    w7j = C.load_json(C.OUT_REV2 / "w7_results.json")

    oid = base["streets"]["OBJECTID"].to_numpy()
    assert (ph1["OBJECTID"].to_numpy() == oid).all()
    assert (ph2["OBJECTID"].to_numpy() == oid).all()
    assert (haz["OBJECTID"].to_numpy() == oid).all()
    assert (st_dmg["OBJECTID"].to_numpy() == oid).all()

    E = len(ph1)
    is_core = (ph1["level"] == "core").to_numpy()
    pv = ph2["pv"].to_numpy(float)
    H = haz["H"].to_numpy(int)
    ls = haz["landslide_flag"].to_numpy(int)

    # Exact failure probabilities matching w4_access2.py and w7_empirical.py (mean = 0.10)
    p_ke = (0.10 / float(pv.mean())) * pv

    r_haz = np.array([w4.HAZ_WEIGHT_MAP[int(h)] for h in H], dtype=float) * np.where(
        ls == 1, w4.LANDSLIDE_MULT, 1.0
    )
    p_haz = (0.10 / float(r_haz.mean())) * r_haz

    r_mix = np.sqrt(p_ke * p_haz)
    p_mix = (0.10 / float(r_mix.mean())) * r_mix

    b_dict = w7j["empirical_calibration"]["primary_all_streets_logit"]["B_emp"]["coefficients"]
    beta = np.array([
        b_dict["intercept"]["coef"],
        b_dict["pv"]["coef"],
        b_dict["Hpct"]["coef"],
        b_dict["log_exp"]["coef"],
    ])
    hkey = st_dmg["H"].to_numpy(float) * 1e4 - st_dmg["vs30_lw_median"].fillna(
        st_dmg["vs30_lw_median"].median()
    ).to_numpy(float)
    hpct = stats.rankdata(hkey) / E
    X_pred = np.column_stack([np.ones(E), pv, hpct, np.zeros(E)])
    p_emp, cal_meta = w7.predict_calibrated_probs(X_pred, beta, 0.10, link="logit")

    models = [
        ("B_ke",  "a", "Index-driven",     r"$p_e \propto p_v$ (vulnerability percentile)", p_ke),
        ("B_haz", "b", "Ground-driven",    r"Relative risk 1:2:4 ($H=1,2,3$), $\times 2$ landslide", p_haz),
        ("B_mix", "c", "Mixed",            r"Geometric mean $(p_{\mathrm{index}} \cdot p_{\mathrm{ground}})^{1/2}$, rescaled", p_mix),
        ("B_emp", "d", "Empirical (2020)", r"Logistic fit to 2020 damage ($p_v$, $p_h$), common exposure", p_emp),
    ]

    for mkey, _, _, _, parr in models:
        assert abs(float(parr.mean()) - 0.10) < 1e-10, f"{mkey} mean != 0.10"

    # Shared colour scale covering 100% of all four models (C.SEQ)
    VMIN, VMAX = 0.0, 0.262
    norm = Normalize(vmin=VMIN, vmax=VMAX)

    # ------------------------------------------------------------------
    # Exact mm-based layout (174 mm wide, height <= 234 mm)
    # Top 2x2 identical-aspect Konak maps + shared horizontal C.SEQ colorbar
    # Bottom (e): 4 aligned histograms on shared x-axis
    # ------------------------------------------------------------------
    col_gap_map = C.GUTTER_X_MM                                        # 7.0 mm
    map_w = (C.FULL_W_MM - 2.0 * C.MARGIN_MM - col_gap_map) / 2.0      # 80.5 mm
    map_h = map_w / base["map_aspect"]                                 # 49.10 mm
    x_col1 = C.MARGIN_MM                                               # 3.0 mm
    x_col2 = x_col1 + map_w + col_gap_map                              # 90.5 mm

    bottom_mm = 10.5                                                   # 3.0 mm + x-ticks/label
    hist_h = 36.0
    y_hist = bottom_mm
    top_hist = y_hist + hist_h                                         # 46.5 mm
    top_e_title = top_hist + 4.8                                       # room for 4 subplot titles

    y_cb = top_e_title + C.TITLE_BLOCK_MM + 11.8                       # clean room for (e) title + cb label/ticks
    cb_h = 3.2
    cb_w = 108.0
    cb_x = 0.5 * (C.FULL_W_MM - cb_w)

    y_r2 = y_cb + cb_h + 4.5
    top_r2 = y_r2 + map_h
    row_gap_map = 11.0                                                 # >= 9 mm (title + subtitle)
    y_r1 = top_r2 + row_gap_map
    top_r1 = y_r1 + map_h
    fig_h = top_r1 + C.TITLE_BLOCK_MM + C.MARGIN_MM                    # ~198.2 mm

    fig = C.new_figure(h_mm=fig_h, w_mm=C.FULL_W_MM)

    segs, parents = base["segs"], base["parents"]
    model_stats = {}

    map_coords = [
        (x_col1, y_r1, top_r1),
        (x_col2, y_r1, top_r1),
        (x_col1, y_r2, top_r2),
        (x_col2, y_r2, top_r2),
    ]

    for idx, (mkey, tag_lbl, title, sub, parr) in enumerate(models):
        xm, ym, top_row = map_coords[idx]
        ax = C.add_axes_mm(fig, xm, ym, map_w, map_h)
        C.setup_study_map(ax, base)

        # Draw segments sorted ascending by p_e so higher failure probabilities sit on top
        seg_p = parr[parents]
        order = np.argsort(seg_p, kind="mergesort")
        ordered_segs = [segs[i] for i in order]
        ordered_cols = C.SEQ(norm(seg_p[order]))
        ordered_lws = np.where(seg_p[order] >= 0.15, 0.68, 0.48)

        lc = LineCollection(
            ordered_segs, colors=ordered_cols, linewidths=ordered_lws,
            capstyle="round", joinstyle="round", zorder=3.5, rasterized=True,
        )
        ax.add_collection(lc)
        C.finish_study_map(ax, base, core_lw=0.85, dist_lw=0.5)

        if idx == 0:
            C.draw_scalebar_north(ax, length_m=2000.0, loc=(0.68, 0.055), fontsize=C.FS_TICK)

        # NW empty white corner summary callout
        c_mean = 100.0 * float(parr[is_core].mean())
        b_mean = 100.0 * float(parr[~is_core].mean())
        p_min, p_max = 100.0 * float(parr.min()), 100.0 * float(parr.max())
        p_sd = 100.0 * float(parr.std(ddof=1))
        C.callout_box(
            ax,
            0.025,
            0.965,
            f"Mean = 10.0%  (SD = {p_sd:.1f}%)\n"
            f"Range: {p_min:.1f}–{p_max:.1f}%\n"
            f"Core: {c_mean:.1f}% · Belt: {b_mean:.1f}%",
            ha="left",
            va="top",
            fontsize=C.FS_ANNOT,
        )

        C.panel_title(fig, ax, tag_lbl, title, sub=sub, x_mm=xm, top_mm=top_row)

        model_stats[mkey] = {
            "mean_pct": round(100.0 * float(parr.mean()), 3),
            "sd_pct": round(p_sd, 3),
            "min_pct": round(p_min, 3),
            "max_pct": round(p_max, 3),
            "core_mean_pct": round(c_mean, 3),
            "belt_mean_pct": round(b_mean, 3),
            "max_over_min": round(float(parr.max() / max(parr.min(), 1e-9)), 3),
        }

    # Shared horizontal colorbar between maps and histograms
    cax = C.add_axes_mm(fig, cb_x, y_cb, cb_w, cb_h)
    sm = plt.cm.ScalarMappable(cmap=C.SEQ, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    cb.set_ticklabels(["0%", "5%", "10% (mean)", "15%", "20%", "25%"])
    cb.ax.tick_params(labelsize=C.FS_TICK, colors=C.INK, length=2.0, pad=1.8)
    cb.ax.axvline(0.10, color=C.INK, lw=1.1, ls="--")
    cb.set_label(
        r"Per-street failure probability $p_e$ (identical scale across all four models; mean = 10% closures)",
        fontsize=C.FS_LABEL, color=C.INK, labelpad=2.5,
    )
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor(C.FRAME_EDGE)

    # Bottom row (e): Four aligned histograms with shared x-axis
    hist_x0 = 12.0                                                     # leaves room for y-label in [3..12] mm
    hist_gap = 9.0                                                     # >= 7 mm + y-ticks for cols 1..3
    hist_w = (C.FULL_W_MM - C.MARGIN_MM - hist_x0 - 3.0 * hist_gap) / 4.0  # 33.0 mm

    bins = np.linspace(0.0, 0.27, 28)  # 1 percentage-point bin width
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    bar_colors = C.SEQ(norm(bin_centers))

    ytick_map = {
        "B_ke":  [0, 2, 4, 6, 8],
        "B_haz": [0, 20, 40, 60, 80],
        "B_mix": [0, 5, 10, 15],
        "B_emp": [0, 10, 20, 30],
    }

    ax_h_first = None
    for idx, (mkey, _, title, _, parr) in enumerate(models):
        xh = hist_x0 + idx * (hist_w + hist_gap)
        ax = C.add_axes_mm(fig, xh, y_hist, hist_w, hist_h)
        if idx == 0:
            ax_h_first = ax

        counts_all, _ = np.histogram(parr, bins=bins)
        shares_all = 100.0 * counts_all / E
        counts_core, _ = np.histogram(parr[is_core], bins=bins)
        shares_core = 100.0 * counts_core / E

        ax.bar(
            bin_centers * 100.0, shares_all, width=(bins[1] - bins[0]) * 100.0 * 0.90,
            color=bar_colors, edgecolor=C.SOFT, linewidth=0.35, zorder=3,
        )
        # Core share step overlay inside the district bars
        ax.bar(
            bin_centers * 100.0, shares_core, width=(bins[1] - bins[0]) * 100.0 * 0.90,
            facecolor="none", edgecolor=C.INK, linewidth=0.70, hatch="////", zorder=4,
            alpha=0.85,
        )

        ax.axvline(10.0, color=C.INK, lw=0.95, ls="--", zorder=5)
        ymax = max(shares_all.max() * 1.24, 8.2)
        ax.set_ylim(0, ymax)
        ax.set_yticks(ytick_map[mkey])
        ax.set_xlim(-0.5, 27.5)
        ax.set_xticks([0, 5, 10, 15, 20, 25])
        ax.set_xticklabels(["0", "5", "10", "15", "20", "25"], fontsize=C.FS_TICK, color=C.INK)
        ax.tick_params(axis="y", labelsize=C.FS_TICK, colors=C.INK)
        ax.set_title(title, fontsize=C.FS_LABEL, fontweight="bold", color=C.INK, pad=3.0)
        ax.set_xlabel("$p_e$ (%)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.2)
        if idx == 0:
            ax.set_ylabel("Streets (%)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.5)
        ax.grid(axis="y", color=C.GRID, lw=0.45)
        ax.grid(axis="x", visible=False)

        if mkey == "B_ke":
            note = "Uniform\n0–20%"
        elif mkey == "B_haz":
            note = "3 discrete\nlevels (72% low)"
        elif mkey == "B_mix":
            note = "Bimodal\n(H × index)"
        else:
            note = f"Narrow range\n({cal_meta['cal_max_over_min']:.2f}× max/min)"
        C.callout_box(ax, 0.96, 0.95, note, ha="right", va="top", fontsize=6.2)

    C.panel_title(
        fig, ax_h_first, "e",
        r"Distribution of per-street failure probability $p_e$ by model",
        sub="Bars coloured by the shared map scale; dashed line = 10% district mean; hatched overlay = core streets (district share)",
        x_mm=C.MARGIN_MM, top_mm=top_e_title,
    )

    meta = C.save_nh_figure(fig, C.FIG_SUPP / "figS5_failure_models")
    summary = {
        "files": meta,
        "models": model_stats,
        "shared_scale": [VMIN, VMAX],
        "expected_closure_rate_pct": 10.0,
        "n_streets": E,
    }
    common.write_json(summary, C.OUT_REV2 / "figS5_summary.json")
    return summary


if __name__ == "__main__":
    build_fig_s5()
