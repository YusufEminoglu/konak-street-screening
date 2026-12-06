"""Rev2 W7 Part 4 -- Build publication figures fig_r2_access and fig_r2_damage.

Outputs (300 dpi PNG + vector PDF, 174 mm wide, figures_style, colour-blind safe)
in figures/rev2/:
  1. fig_r2_access.(png|pdf):
     (a) 2x2 small multiples, one panel per failure model (B_ke, B_haz, B_mix, B_emp),
         x = budget k (% of streets), y = share of expected combined accessibility loss
         averted (capped 10 km), lines for L1 two-axis, L2 composite, L3 centrality,
         L4 vulnerability, L8 three-axis composite, and L6 random mean with 95% band.
     (b) Maximum regret (pp) across {B_ke, B_haz, B_mix, B_emp} per priority list at
         k = 500 (4.25% of streets), ordered from lowest to highest max regret, with
         worst-case model annotations.
  2. fig_r2_damage.(png|pdf):
     Street-level ROC-AUC (MOD+ >= 1 damaged building in 30 m buffer) with 95%
     neighbourhood-block bootstrap CIs for pv, pi, composite, twoaxis, pv_H, and
     twoaxis_H -- raw district AUC and exposure-controlled AUC (within n_assessed
     quintiles) side by side, with chance reference line at 0.50.

Run with:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts/rev2/w7_figures.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

SCRIPT_DIR = Path(__file__).resolve().parent
P_SCRIPTS = SCRIPT_DIR.parent
PAPER_DIR = P_SCRIPTS.parent
for _p in (str(P_SCRIPTS), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import figures_style as S  # noqa: E402
import w7_regret as W7R  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

MM = 1.0 / 25.4
DPI = 300
OUT_REV2 = PAPER_DIR / "outputs" / "rev2"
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
# FIGURE 1: fig_r2_access
# =============================================================================
def build_fig_access() -> tuple[Path, Path]:
    S.apply_style()
    plt.rcParams["savefig.bbox"] = "standard"

    comb = W7R.load_w4_w7_curves()
    df_b = comb[
        (comb["scenario"] == "B_protection")
        & (comb["origin_scope"] == "district")
        & (comb["destination"] == "combined")
        & (comb["failure_model"].isin(["B_ke", "B_haz", "B_mix", "B_emp"]))
    ].copy()
    reg_df = pd.read_csv(OUT_REV2 / "w7_regret.csv")
    reg500 = reg_df[
        (reg_df["destination"] == "combined")
        & (reg_df["metric"] == "cap")
        & (reg_df["k"] == 500)
    ].copy()

    fig_w_mm = 174.0
    fig_h_mm = 160.0
    fig = plt.figure(figsize=(fig_w_mm * MM, fig_h_mm * MM), dpi=DPI, facecolor=S.SURFACE)

    canvas = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    canvas.set_xlim(0.0, fig_w_mm)
    canvas.set_ylim(0.0, fig_h_mm)
    canvas.axis("off")
    canvas.patch.set_alpha(0.0)

    # Colour-blind safe Okabe-Ito / figures_style encoding (distinct hue + linestyle + marker)
    line_styles = [
        ("L1_twoaxis",        "L1 Two-axis (CA)",       "#C84B5B", "-",  "o", 1.55, 3.6, 5),
        ("L2_composite",      "L2 Composite",           "#E69F00", "--", "s", 1.45, 3.3, 4),
        ("L3_centrality",     "L3 Centrality (NACH)",   "#0072B2", "-",  "^", 1.65, 3.8, 6),
        ("L4_vuln",           "L4 Vulnerability (KE)",  "#2A9D8F", "-.", "D", 1.45, 3.3, 4),
        ("L8_threeaxis_comp", "L8 Three-axis comp.",    "#2C3E50", "-",  "P", 1.85, 4.1, 7),
    ]

    model_specs = [
        ("B_ke",  r"$\mathbf{B_{\mathrm{ke}}}$  (Vulnerability-driven)"),
        ("B_haz", r"$\mathbf{B_{\mathrm{haz}}}$  (Ground-condition 1:2:4)"),
        ("B_mix", r"$\mathbf{B_{\mathrm{mix}}}$  (Mixed $\mathrm{KE}_{\mathrm{ni}} \times$ Hazard)"),
        ("B_emp", r"$\mathbf{B_{\mathrm{emp}}}$  (Empirical 2020 damage)"),
    ]

    # Panel (a) title & top legend
    canvas.text(
        2.5, fig_h_mm - 2.0,
        "(a) Combined emergency-accessibility loss averted across failure models (capped 10 km)",
        fontsize=8.3, fontweight="bold", color=S.INK, ha="left", va="top",
    )

    legend_handles = [
        Line2D([0], [0], color=col, linestyle=ls, marker=mk, markersize=ms, linewidth=lw, label=lbl)
        for _, lbl, col, ls, mk, lw, ms, _ in line_styles
    ] + [
        Patch(facecolor="#94A3B8", edgecolor="#475569", alpha=0.35, linewidth=0.9, linestyle=":",
              label="L6 Random (dotted mean & 95% band)")
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, (fig_h_mm - 6.8) / fig_h_mm),
        ncol=3,
        fontsize=6.9,
        columnspacing=1.2,
        handlelength=2.1,
        handletextpad=0.5,
        labelspacing=0.35,
        frameon=False,
    )

    # 2x2 small-multiples grid in mm:
    # Top row y = [106 .. 138], bottom row y = [65.5 .. 97.5]
    pw, ph = 72.0, 32.0
    col_x = [16.0, 98.0]
    row_y = [106.0, 65.5]
    ymax = float(df_b["averted_capped10km_loss_m_share_pct"].max())
    y_top = float(np.ceil((ymax + 3.0) / 5.0) * 5.0)
    k500_pct = 100.0 * 500.0 / 11772.0

    for idx, (mkey, mtitle) in enumerate(model_specs):
        r, c = divmod(idx, 2)
        ax = fig.add_axes([col_x[c] / fig_w_mm, row_y[r] / fig_h_mm, pw / fig_w_mm, ph / fig_h_mm])
        sub = df_b[df_b["failure_model"] == mkey].sort_values("k")

        # Vertical guide at k = 500 (links to Panel b)
        ax.axvline(k500_pct, color=S.INK_FAINT, linewidth=0.65, linestyle=":", zorder=1)

        # Random band first
        rnd = sub[sub["list_name"] == "L6_random"].sort_values("k")
        ax.fill_between(
            rnd["k_pct"],
            rnd["averted_capped10km_loss_m_share_lo95"],
            rnd["averted_capped10km_loss_m_share_hi95"],
            color="#94A3B8", alpha=0.22, edgecolor="none", zorder=2,
        )
        ax.plot(
            rnd["k_pct"], rnd["averted_capped10km_loss_m_share_pct"],
            color="#475569", linestyle=":", linewidth=1.15, zorder=3,
        )

        for lname, _lbl, col, ls, mk, lw, ms, z in line_styles:
            s_ln = sub[sub["list_name"] == lname].sort_values("k")
            ax.plot(
                s_ln["k_pct"], s_ln["averted_capped10km_loss_m_share_pct"],
                color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=ms,
                markeredgecolor=S.SURFACE, markeredgewidth=0.4, zorder=z,
            )

        ax.set_title(mtitle, loc="left", fontsize=7.4, fontweight="bold", color=S.INK, pad=3.0)
        ax.set_xlim(0.3, 10.5)
        ax.set_ylim(0.0, y_top)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.yaxis.set_major_locator(MultipleLocator(10))
        ax.yaxis.set_minor_locator(MultipleLocator(5))
        ax.grid(True, axis="y", color=S.GRID, linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=6.8)
        if r == 1:
            ax.set_xlabel("Protected budget $k$ (% of Konak streets)", fontsize=7.1, color=S.INK, labelpad=2.5)
        else:
            ax.set_xticklabels([])
        if c == 0:
            ax.set_ylabel("Loss averted (%)", fontsize=7.1, color=S.INK, labelpad=2.5)
        else:
            ax.set_yticklabels([])

        if idx == 0:
            ax.text(
                k500_pct + 0.22, y_top * 0.93, "$k = 500$",
                fontsize=6.4, style="italic", color=S.INK_SOFT, ha="left", va="top",
            )

    # Subtle divider between (a) and (b)
    canvas.plot([2.5, fig_w_mm - 2.5], [54.5, 54.5], color=S.EDGE, linewidth=0.6)

    # --- Panel (b): Max regret across {B_ke, B_haz, B_mix, B_emp} at k = 500 ---
    canvas.text(
        2.5, 52.5,
        r"(b) Maximum regret across $\{B_{\mathrm{ke}}, B_{\mathrm{haz}}, B_{\mathrm{mix}}, B_{\mathrm{emp}}\}$ at $k = 500$ (4.2% of streets)",
        fontsize=8.3, fontweight="bold", color=S.INK, ha="left", va="top",
    )

    list_nice = {
        "L1_twoaxis":        "L1 Two-axis (CA)",
        "L2_composite":      "L2 Composite",
        "L3_centrality":     "L3 Centrality (NACH)",
        "L4_vuln":           "L4 Vulnerability (KE)",
        "L5_robust9":        r"L5 Robust CA ($\geq$ 9/12)",
        "L5_tier5_8":        "L5 Moderate CA (5–8/12)",
        "L6_random":         "L6 Random (reference)",
        "L7_haz_ca":         "L7 Hazard-cond. CA",
        "L8_threeaxis_comp": "L8 Three-axis comp.",
        "L9_consensus_ca":   "L9 Consensus CA",
    }
    model_tex = {
        "B_ke":  r"$B_{\mathrm{ke}}$",
        "B_haz": r"$B_{\mathrm{haz}}$",
        "B_mix": r"$B_{\mathrm{mix}}$",
        "B_emp": r"$B_{\mathrm{emp}}$",
    }
    reg_models = ["B_ke", "B_haz", "B_mix", "B_emp"]

    # Sort by max_regret ascending (best minimax list at top)
    reg500 = reg500.sort_values("max_regret", ascending=True).reset_index(drop=True)
    det_only = reg500[reg500["list"] != "L6_random"]
    minimax_winner = str(det_only.iloc[0]["list"])

    ax_b = fig.add_axes([43.0 / fig_w_mm, 9.5 / fig_h_mm, 127.0 / fig_w_mm, 37.5 / fig_h_mm])
    y_pos = np.arange(len(reg500) - 1, -1, -1, dtype=float)
    bar_colors = []
    for ln in reg500["list"]:
        if ln == minimax_winner:
            bar_colors.append("#0072B2")
        elif ln == "L8_threeaxis_comp":
            bar_colors.append("#2C3E50")
        elif ln == "L6_random":
            bar_colors.append("#94A3B8")
        elif ln in ("L1_twoaxis", "L2_composite"):
            bar_colors.append("#C84B5B")
        else:
            bar_colors.append("#64748B")

    vals = reg500["max_regret"].to_numpy(float)
    ax_b.barh(y_pos, vals, height=0.64, color=bar_colors, edgecolor="none", alpha=0.90, zorder=3)

    for y, row in zip(y_pos, reg500.itertuples(index=False)):
        reg_dict = {m: getattr(row, f"regret_{m}") for m in reg_models}
        worst_m = max(reg_dict, key=reg_dict.get)
        v = float(row.max_regret)
        fw = "bold" if row.list in (minimax_winner, "L8_threeaxis_comp") else "normal"
        ax_b.text(
            v + 0.45, y,
            f"{v:.1f} pp ({model_tex[worst_m]})",
            ha="left", va="center", fontsize=6.7, fontweight=fw, color=S.INK, zorder=5,
        )

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([list_nice[ln] for ln in reg500["list"]], fontsize=6.9, color=S.INK)
    ax_b.tick_params(axis="y", length=0, pad=3.5)
    ax_b.set_xlim(0.0, 32.5)
    ax_b.xaxis.set_major_locator(MultipleLocator(5))
    ax_b.tick_params(axis="x", labelsize=6.8)
    ax_b.set_xlabel("Maximum regret across failure models (percentage points; lower is more robust)",
                    fontsize=7.1, color=S.INK, labelpad=2.5)
    ax_b.grid(True, axis="x", color=S.GRID, linewidth=0.45, zorder=0)
    ax_b.set_axisbelow(True)

    return _save_fig(fig, "fig_r2_access", fig_w_mm, fig_h_mm)


# =============================================================================
# FIGURE 2: fig_r2_damage
# =============================================================================
def build_fig_damage() -> tuple[Path, Path]:
    S.apply_style()
    plt.rcParams["savefig.bbox"] = "standard"

    w7 = json.loads((OUT_REV2 / "w7_results.json").read_text(encoding="utf-8"))
    snap = json.loads((OUT_REV2 / "w4damage_results_snapshot.json").read_text(encoding="utf-8"))
    scores_boot = w7["damage_exposure_ctrl_auc_boot"]["scores"]

    score_order = [
        ("pv",        r"Vulnerability ($p_v$)"),
        ("pi",        r"Centrality ($p_i$)"),
        ("composite", r"Composite $(p_v + p_i)/2$"),
        ("twoaxis",   r"Two-axis $\min(p_v, p_i)$"),
        ("pv_H",      r"Vuln. + Ground $(p_v + H_{\mathrm{pct}})/2$"),
        ("twoaxis_H", r"Three-axis $\min(p_v, p_i, H_{\mathrm{pct}})$"),
    ]

    fig_w_mm = 174.0
    fig_h_mm = 94.0
    fig = plt.figure(figsize=(fig_w_mm * MM, fig_h_mm * MM), dpi=DPI, facecolor=S.SURFACE)

    canvas = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    canvas.set_xlim(0.0, fig_w_mm)
    canvas.set_ylim(0.0, fig_h_mm)
    canvas.axis("off")
    canvas.patch.set_alpha(0.0)

    # Left labels [2..50], plot [52..120], right summary table [123..172]
    ax_x0, ax_y0, ax_w, ax_h = 52.0, 18.0, 68.0, 60.5
    ax = fig.add_axes([ax_x0 / fig_w_mm, ax_y0 / fig_h_mm, ax_w / fig_w_mm, ax_h / fig_h_mm])

    col_raw = "#0072B2"   # Okabe-Ito deep blue
    col_exp = "#D55E00"   # Okabe-Ito vermilion

    n_s = len(score_order)
    y_base = np.arange(n_s - 1, -1, -1, dtype=float)
    dy = 0.16

    # Shading for <= 0.50 (no better than chance) and conceptual group dividers
    ax.axvspan(0.35, 0.50, facecolor="#F8FAFC", edgecolor="none", zorder=0)
    ax.axvline(0.50, color=S.INK_SOFT, linestyle="--", linewidth=0.85, zorder=2)
    ax.axhline(3.5, color=S.EDGE, linestyle=":", linewidth=0.65, zorder=1)
    ax.axhline(1.5, color=S.EDGE, linestyle=":", linewidth=0.65, zorder=1)

    y_min, y_max = -0.56, n_s - 0.36
    for y, (skey, _lbl) in zip(y_base, score_order):
        d = scores_boot[skey]
        # Raw AUC + 95% CI (top dot)
        ax.plot([d["raw_ci_lo"], d["raw_ci_hi"]], [y + dy, y + dy],
                color=col_raw, linewidth=1.6, solid_capstyle="round", zorder=4)
        ax.scatter([d["raw_auc"]], [y + dy], s=28, marker="o",
                   facecolor=col_raw, edgecolor=S.SURFACE, linewidth=0.6, zorder=6)

        # Exposure-controlled AUC + 95% CI (bottom dot)
        ax.plot([d["exp_ctrl_ci_lo"], d["exp_ctrl_ci_hi"]], [y - dy, y - dy],
                color=col_exp, linewidth=1.6, solid_capstyle="round", zorder=4)
        ax.scatter([d["exp_ctrl_auc"]], [y - dy], s=28, marker="D",
                   facecolor=col_exp, edgecolor=S.SURFACE, linewidth=0.6, zorder=6)

        # Right-hand numeric table aligned to each dot row
        y_mm_top = ax_y0 + ((y + dy) - y_min) / (y_max - y_min) * ax_h
        y_mm_bot = ax_y0 + ((y - dy) - y_min) / (y_max - y_min) * ax_h
        canvas.text(
            123.0, y_mm_top,
            f"{d['raw_auc']:.3f} [{d['raw_ci_lo']:.3f}, {d['raw_ci_hi']:.3f}]",
            ha="left", va="center", fontsize=6.6, color=col_raw,
        )
        canvas.text(
            123.0, y_mm_bot,
            f"{d['exp_ctrl_auc']:.3f} [{d['exp_ctrl_ci_lo']:.3f}, {d['exp_ctrl_ci_hi']:.3f}]",
            ha="left", va="center", fontsize=6.6, color=col_exp,
        )

    # Right column header
    canvas.text(
        123.0, ax_y0 + ax_h + 1.8,
        "AUC [95% block CI]",
        ha="left", va="bottom", fontsize=7.0, fontweight="bold", color=S.INK,
    )

    ax.set_yticks(y_base)
    ax.set_yticklabels([lbl for _, lbl in score_order], fontsize=7.0, color=S.INK)
    ax.tick_params(axis="y", length=0, pad=3.5)
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(0.36, 0.72)
    ax.set_xticks([0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
    ax.tick_params(axis="x", labelsize=6.9)
    ax.set_xlabel("Street-level ROC-AUC (MOD+ damage in 30 m buffer)", fontsize=7.4, fontweight="bold",
                  color=S.INK, labelpad=3.0)
    ax.grid(True, axis="x", color=S.GRID, linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)

    # Place Chance (0.50) cleanly in open upper-left whitespace beside Vulnerability (pv)
    ax.text(
        0.494, y_max - 0.08, "Chance (0.50)",
        fontsize=6.4, style="italic", color=S.INK_SOFT, ha="right", va="top",
    )

    # Legend above plot
    handles = [
        Line2D([0], [0], color=col_raw, marker="o", markersize=5.0, linewidth=1.6,
               markeredgecolor=S.SURFACE, markeredgewidth=0.5,
               label="Raw district AUC (unadjusted)"),
        Line2D([0], [0], color=col_exp, marker="D", markersize=4.8, linewidth=1.6,
               markeredgecolor=S.SURFACE, markeredgewidth=0.5,
               label=r"Exposure-controlled AUC (within $n_{\mathrm{assessed}}$ quintiles)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(12.0 / fig_w_mm, 0.985),
        ncol=2,
        fontsize=6.9,
        columnspacing=1.2,
        handletextpad=0.5,
        frameon=False,
    )

    # Footnote comfortably inside 174 mm width
    exp_auc_na = snap["streets"]["exposure_auc"]["n_assessed"]
    canvas.text(
        2.5, 2.0,
        f"Outcome: $\\geq$1 MOD+ building in 30 m buffer (402 / 11,772 streets; 3.4%). "
        f"95% CIs: 1,000 block bootstrap reps (113 neighbourhoods).\n"
        f"Exposure alone achieves AUC = {exp_auc_na:.3f} ($n_{{\\mathrm{{assessed}}}}$); "
        f"stratifying within $n_{{\\mathrm{{assessed}}}}$ quintiles removes inspection-selection inflation.",
        ha="left", va="bottom", fontsize=6.2, style="italic", color=S.INK_SOFT, linespacing=1.28,
    )

    # Verify zero right-edge clipping on canvas text
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for txt in canvas.texts:
        bb = txt.get_window_extent(ren)
        (_, _), (fx1, _) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        assert fx1 * fig_w_mm < fig_w_mm - 1.5, f"Text exceeds right margin: {fx1 * fig_w_mm:.1f} mm"

    return _save_fig(fig, "fig_r2_damage", fig_w_mm, fig_h_mm)


def main() -> None:
    build_fig_access()
    build_fig_damage()


if __name__ == "__main__":
    main()
