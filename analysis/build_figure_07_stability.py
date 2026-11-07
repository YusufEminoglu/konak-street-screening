"""Figure 07 -- stability of the Critical Axis (centrality measure, weights, thresholds).

(a) share of the baseline Critical Axis retained under the 11 alternative centrality
    measures and the three threshold schemes (``ph2_quadrant_stability.csv``);
(b) weight scenarios: Kendall tau-b and top-500 overlap for the five fixed
    scenarios, plus the two Monte Carlo summaries with their 5th-95th percentile
    range (``ph2_weight_scenarios.csv``, ``ph2_weight_mc_summary.csv``);
(c) distribution of the Critical Axis probability over 100 Monte Carlo weight draws
    for the baseline Critical Axis streets (``ph2_streets_quadrants.csv``);
(d) how many of the 12 centrality measures call a street Critical Axis
    (``ph2b_ca_counts.csv``, ``ph2b_results.json``).

Direction contract: a higher KE_ni means a *less* vulnerable street, so "Critical
Axis" is the vulnerable-and-central quadrant throughout; the retention share is the
share of the 2,499 baseline Critical Axis streets recovered by the alternative.

Run:  python scripts/build_figure_07_stability.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(HERE))

import figures_style as S  # noqa: E402

MM = 1.0 / 25.4
DPI = 400
FIG_W_MM = 190.0
FIG_H_MM = 158.0
FIG_W_PX = int(np.ceil(FIG_W_MM / 25.4 * DPI))
FIG_H_PX = int(np.ceil(FIG_H_MM / 25.4 * DPI))
FIG_SIZE_IN = (FIG_W_PX / DPI, FIG_H_PX / DPI)

STAB_CSV = PAPER / "outputs" / "tables" / "ph2_quadrant_stability.csv"
SCEN_CSV = PAPER / "outputs" / "tables" / "ph2_weight_scenarios.csv"
MC_CSV = PAPER / "outputs" / "tables" / "ph2_weight_mc_summary.csv"
COUNTS_CSV = PAPER / "outputs" / "tables" / "ph2b_ca_counts.csv"
RES_JSON = PAPER / "outputs" / "ph2_results.json"
RES2_JSON = PAPER / "outputs" / "ph2b_results.json"
QUAD_CSV = PAPER / "outputs" / "ph2_streets_quadrants.csv"
FIG_DIR = PAPER / "figures" / "main"
OUT_PNG = FIG_DIR / "figure_07_stability.png"
OUT_PDF = FIG_DIR / "figure_07_stability.pdf"

KE = r"KE$_{\mathrm{ni}}$"

ANGULAR = ["nach_400", "nain_400", "nain_800", "nach_n", "nain_n"]
DENSITY = ["betweenness_400", "betweenness_800", "harmonic_400", "harmonic_800",
           "gravity_bina_800", "reach_bina_800"]
THRESHOLDS = ["tercile", "p60", "p75"]
FAMILY_COLOURS = {"angular": S.COLOR_TEAL, "metric / density": S.COLOR_TERRACOTTA,
                  "threshold scheme": S.COLOR_SLATE}

NICE = {
    "nach_400": "NACH 400",
    "nain_400": "NAIN 400",
    "nain_800": "NAIN 800",
    "nach_n": "NACH network",
    "nain_n": "NAIN network",
    "betweenness_400": "Betweenness 400",
    "betweenness_800": "Betweenness 800",
    "harmonic_400": "Harmonic 400",
    "harmonic_800": "Harmonic 800",
    "gravity_bina_800": "Gravity 800",
    "reach_bina_800": "Reach 800",
    "tercile": "Tercile cut",
    "p60": "P60 cut",
    "p75": "P75 cut",
}
SCEN_LABELS = {
    "equal_weights": "equal weights",
    "bwm_only_dim_equal": "BWM only\n(dimension equal)",
    "ahp_only_indicator_equal": "AHP only\n(indicator equal)",
    "critic": "CRITIC",
    "legacy_null_as_1": "legacy rule:\nmissing as class 1",
    "experts_cr_lt_010": "experts with\nCR < 0.10",
}

# --- layout (millimetres) -----------------------------------------------------
AX_A = (34.0, 89.0, 62.0, 64.0)      # x0, y0, w, h
AX_B = (118.0, 89.0, 70.0, 64.0)
AX_C = (24.0, 21.0, 72.0, 50.0)
AX_D = (112.0, 21.0, 76.0, 50.0)


def family(name: str) -> str:
    if name in ANGULAR:
        return "angular"
    if name in DENSITY:
        return "metric / density"
    if name in THRESHOLDS:
        return "threshold scheme"
    raise KeyError(name)


def add_axes(fig, rect) -> plt.Axes:
    x0, y0, w, h = rect
    return fig.add_axes([x0 / FIG_W_MM, y0 / FIG_H_MM, w / FIG_W_MM, h / FIG_H_MM])


def draw_stability(ax: plt.Axes, stab: pd.DataFrame):
    """(a) horizontal bars of the retained share, sorted, coloured by family."""
    order = stab.sort_values("share_of_baseline_critical_axis_retained")
    y = np.arange(len(order))
    labels = []
    for i, row in enumerate(order.itertuples(index=False)):
        fam = family(row.scheme)
        ax.barh(i, row.share_of_baseline_critical_axis_retained * 100.0, height=0.68,
                color=FAMILY_COLOURS[fam], edgecolor="none", zorder=3)
        labels.append(ax.text(
            row.share_of_baseline_critical_axis_retained * 100.0 + 1.2, i,
            f"{row.share_of_baseline_critical_axis_retained * 100:.0f}",
            va="center", ha="left", fontsize=7.0, color=S.INK))
    ax.set_yticks(y)
    ax.set_yticklabels([NICE[s] for s in order["scheme"]], fontsize=7.0, color=S.INK)
    ax.set_xlim(0.0, 110.0)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.xaxis.set_minor_locator(MultipleLocator(10))
    ax.tick_params(axis="x", labelsize=7.0)
    ax.tick_params(axis="y", length=0, pad=2.0)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel("baseline Critical Axis retained (%)", fontsize=7.2, labelpad=2.5)
    ax.grid(axis="x", color=S.GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)

    handles = [Patch(facecolor=FAMILY_COLOURS[f], label=f)
               for f in ("angular", "metric / density", "threshold scheme")]
    leg = ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.0),
                    fontsize=7.0, handlelength=1.1, handleheight=0.7,
                    labelspacing=0.16, borderaxespad=0.15, frameon=False)
    return leg, list(ax.patches) + labels


def draw_weights(ax: plt.Axes, scen: pd.DataFrame, mc: pd.DataFrame, res: dict):
    """(b) Kendall tau-b and top-500 overlap per weight scenario."""
    fixed = scen[scen["scenario"] != "baseline"].copy()
    # five fixed scenarios, plus the consistent-expert subset (CR < 0.10) once
    # ph2_association_quadrants.py has written it
    assert len(fixed) in (5, 6), len(fixed)
    assert set(fixed["scenario"]) <= set(SCEN_LABELS), set(fixed["scenario"])
    labels = list(fixed["scenario"]) + ["mc30", "mc100"]
    y = np.arange(len(labels))[::-1]
    dy = 0.19
    artists = []

    for i, row in enumerate(fixed.itertuples(index=False)):
        artists.append(ax.plot([row.kendall_tau], [y[i] + dy], marker="o", markersize=3.4,
                               markerfacecolor=S.INK, markeredgecolor=S.INK,
                               linestyle="none", zorder=4)[0])
        artists.append(ax.plot([row.topk500], [y[i] - dy], marker="D", markersize=3.2,
                               markerfacecolor="white", markeredgecolor=S.INK,
                               markeredgewidth=0.8, linestyle="none", zorder=4)[0])

    for k, (alpha, row) in enumerate(mc.iterrows()):
        i = len(fixed) + k
        artists.append(ax.plot([row["tau_p05"], row["tau_p95"]], [y[i] + dy] * 2,
                               color=S.INK, linewidth=1.0, solid_capstyle="butt",
                               zorder=3)[0])
        artists.append(ax.plot([row["tau_mean"]], [y[i] + dy], marker="o", markersize=3.4,
                               markerfacecolor=S.INK, markeredgecolor=S.INK,
                               linestyle="none", zorder=4)[0])
        artists.append(ax.plot([row["top500_p05"], row["top500_p95"]], [y[i] - dy] * 2,
                               color=S.INK, linewidth=1.0, solid_capstyle="butt",
                               zorder=3)[0])
        artists.append(ax.plot([row["top500_mean"]], [y[i] - dy], marker="D", markersize=3.2,
                               markerfacecolor="white", markeredgecolor=S.INK,
                               markeredgewidth=0.8, linestyle="none", zorder=4)[0])

    ax.axhline(len(mc) - 0.5, color=S.EDGE, linewidth=0.6, zorder=1)   # fixed scenarios | Monte Carlo
    def _scen_label(name: str) -> str:
        lab = SCEN_LABELS[name]
        n_cr = res.get("wt_experts_cr_lt_010_n_experts")
        n_all = res.get("wt_experts_cr_lt_010_n_experts_total")
        if name == "experts_cr_lt_010" and n_cr is not None and n_all is not None:
            lab += f" ({int(n_cr)} of {int(n_all)})"
        return lab

    tick_labels = [_scen_label(s) for s in fixed["scenario"]] + [
        "Monte Carlo\n" + KE + ", $\\alpha$ = 30", "Monte Carlo\n" + KE + ", $\\alpha$ = 100"]
    ax.set_yticks(y)
    ax.set_yticklabels(tick_labels, fontsize=7.0, color=S.INK, linespacing=1.15)
    ax.tick_params(axis="y", length=0, pad=2.0)
    ax.set_ylim(y.min() - 2.3, y.max() + 0.6)   # free band at the bottom for the legend
    ax.set_xlim(0.30, 1.03)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.tick_params(axis="x", labelsize=7.0)
    ax.set_xlabel("rank agreement with the baseline", fontsize=7.2, labelpad=2.5)
    ax.grid(axis="x", color=S.GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)

    handles = [
        Line2D([0], [0], marker="o", markersize=3.4, linestyle="none",
               markerfacecolor=S.INK, markeredgecolor=S.INK, label="Kendall tau-b"),
        Line2D([0], [0], marker="D", markersize=3.2, linestyle="none",
               markerfacecolor="white", markeredgecolor=S.INK, markeredgewidth=0.8,
               label="top-500 overlap"),
        Line2D([0], [0], color=S.INK, linewidth=1.0,
               label="5th-95th percentile"),
    ]
    leg = ax.legend(handles=handles, loc="lower left", fontsize=7.0, handlelength=1.4,
                    labelspacing=0.35, borderaxespad=0.2, frameon=False)
    return leg, artists


def draw_hist(ax: plt.Axes, quad: pd.DataFrame, res: dict) -> None:
    """(c) Monte Carlo Critical-Axis probability for the baseline Critical Axis."""
    ca = quad[quad["quad_baseline"] == "Critical Axis"]
    p = ca["p_critical_axis_mc100"].to_numpy(float)
    assert len(p) == res["quad_district_ca_n"], (len(p), res["quad_district_ca_n"])
    bins = np.arange(0.0, 1.0001, 0.05)
    ax.hist(p, bins=bins, color=S.COLOR_SLATE, edgecolor=S.SURFACE, linewidth=0.4,
            zorder=3)
    ax.axvline(0.5, color=S.INK, linestyle=(0, (4, 2.5)), linewidth=0.8, zorder=4)
    ax.axvline(0.8, color=S.COLOR_CRIMSON, linestyle=(0, (4, 2.5)), linewidth=0.8, zorder=4)

    p50 = (p >= 0.5).mean()
    p80 = (p >= 0.8).mean()
    assert abs(p50 - res["mc100_ca_p50_share"]) < 5e-6, (p50, res["mc100_ca_p50_share"])
    assert abs(p80 - res["mc100_ca_p80_share"]) < 5e-6, (p80, res["mc100_ca_p80_share"])
    ax.text(0.03, 0.95, f"{p50 * 100:.1f} % at p \u2265 0.5", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.0, color=S.INK)
    ax.text(0.03, 0.87, f"{p80 * 100:.1f} % at p \u2265 0.8", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.0, color=S.COLOR_CRIMSON)

    ax.set_xlabel("Monte Carlo Critical Axis probability\n"
                  f"(concentration 100, {int(res['mc_M']):,} draws)",
                  fontsize=7.2, labelpad=2.5)
    ax.set_ylabel(f"baseline Critical Axis\nstreets (n = {len(p):,})", fontsize=7.2,
                  labelpad=2.5)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlim(0.0, 1.02)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(labelsize=7.0)
    ax.grid(axis="y", color=S.GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def draw_counts(ax: plt.Axes, counts: pd.DataFrame, res2: dict) -> None:
    """(d) how many measures call a street Critical Axis."""
    dist = counts[counts["section"] == "distribution"].copy()
    dist["k"] = dist["item"].astype(int)
    dist = dist[dist["k"].between(0, 12)].sort_values("k")
    assert len(dist) == 13, len(dist)
    assert int(dist["n"].sum()) == res2["n_streets"], (dist["n"].sum(), res2["n_streets"])
    k = dist["k"].to_numpy()
    n = dist["n"].to_numpy(float)
    colours = [S.COLOR_SLATE] * len(k)
    colours[-1] = S.COLOR_CRIMSON
    ax.bar(k, n, width=0.72, color=colours, edgecolor=S.SURFACE, linewidth=0.4, zorder=3)
    ax.set_xticks(k)
    ax.set_xticklabels([str(v) for v in k], fontsize=7.0)
    ax.set_xlabel("measures (of 12) calling a street Critical Axis", fontsize=7.2,
                  labelpad=2.5)
    ax.set_ylabel("streets", fontsize=7.2, labelpad=2.5)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(labelsize=7.0)
    ax.set_ylim(0, n.max() * 1.18)
    ax.grid(axis="y", color=S.GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)

    # label the two extreme counts directly
    ax.text(0, n[0] + n.max() * 0.03, f"{int(n[0]):,}", ha="center", va="bottom",
            fontsize=7.0, color=S.INK)
    ax.text(12, n[-1] + n.max() * 0.03, f"{int(n[-1]):,}", ha="center", va="bottom",
            fontsize=7.0, color=S.COLOR_CRIMSON, fontweight="bold")

    lines = [("angular majority", res2["ca_angular_majority_n"]),
             ("density majority", res2["ca_density_majority_n"]),
             ("both majorities", res2["ca_both_majority_n"]),
             ("all 12 measures", res2["ca_all12_n"])]
    txt = "\n".join(f"{lab}: {val:,}" for lab, val in lines)
    ax.text(0.985, 0.97, txt, transform=ax.transAxes, ha="right", va="top",
            fontsize=7.0, color=S.INK, linespacing=1.45,
            bbox=dict(facecolor=S.SURFACE, edgecolor=S.EDGE, linewidth=0.4, pad=2.2))


def build() -> tuple[Path, Path]:
    S.apply_style()
    plt.rcParams["savefig.bbox"] = "standard"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    stab = pd.read_csv(STAB_CSV)
    scen = pd.read_csv(SCEN_CSV)
    mc = pd.read_csv(MC_CSV).sort_values("alpha").reset_index(drop=True)
    counts = pd.read_csv(COUNTS_CSV)
    res = json.loads(RES_JSON.read_text(encoding="utf-8"))
    res2 = json.loads(RES2_JSON.read_text(encoding="utf-8"))
    quad = pd.read_csv(QUAD_CSV)

    assert len(stab) == 14, len(stab)
    assert set(stab["scheme"]) == set(ANGULAR + DENSITY + THRESHOLDS)
    base = scen[scen["scenario"] == "baseline"]
    assert len(base) == 1 and abs(float(base["kendall_tau"].iloc[0]) - 1.0) < 1e-4
    assert float(base["topk500"].iloc[0]) == 1.0
    assert len(mc) == 2 and list(mc["alpha"]) == [30, 100]
    print("retention: min "
          f"{stab['share_of_baseline_critical_axis_retained'].min():.3f}, max "
          f"{stab['share_of_baseline_critical_axis_retained'].max():.3f}; "
          f"{len(stab)} schemes")

    fig = plt.figure(figsize=FIG_SIZE_IN, dpi=DPI, facecolor=S.SURFACE)
    ax_a = add_axes(fig, AX_A)
    ax_b = add_axes(fig, AX_B)
    ax_c = add_axes(fig, AX_C)
    ax_d = add_axes(fig, AX_D)

    leg_a, bars = draw_stability(ax_a, stab)
    leg_b, marks = draw_weights(ax_b, scen, mc, res)
    draw_hist(ax_c, quad, res)
    draw_counts(ax_d, counts, res2)

    S.panel_tag(ax_a, "a", inside=True, x=-0.36, y=1.05, fontsize=8.5)
    S.panel_tag(ax_b, "b", inside=True, x=-0.30, y=1.05, fontsize=8.5)
    S.panel_tag(ax_c, "c", inside=True, x=-0.14, y=1.06, fontsize=8.5)
    S.panel_tag(ax_d, "d", inside=True, x=-0.09, y=1.06, fontsize=8.5)

    fig.text(2.0 / FIG_W_MM, 4.0 / FIG_H_MM,
             f"share retained = share of the {int(res['quad_district_ca_n']):,} baseline "
             "Critical Axis streets that "
             "the alternative also calls Critical Axis; higher " + KE + " = less vulnerable",
             ha="left", va="bottom", fontsize=7.0, style="italic", color=S.INK_SOFT)

    fig.canvas.draw()
    for ax in (ax_a, ax_b, ax_c, ax_d):
        pos = ax.get_position()
        assert pos.x0 > 0 and pos.y0 > 0 and pos.x1 < 1 and pos.y1 < 1

    check_legend_clear(fig, leg_a, bars, label="(a) legend")
    check_legend_clear(fig, leg_b, marks, label="(b) legend")

    fig.savefig(OUT_PNG, dpi=DPI, facecolor=S.SURFACE, bbox_inches=None)
    fig.savefig(OUT_PDF, facecolor=S.SURFACE, bbox_inches=None,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    report(OUT_PNG)
    print(f"{OUT_PDF.name}: vector PDF, {FIG_W_MM:.0f} x {FIG_H_MM:.0f} mm")
    return OUT_PNG, OUT_PDF


def check_legend_clear(fig, leg, artists, *, label: str) -> None:
    """Assert that a legend box does not overlap the marks it explains."""
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    lb = leg.get_window_extent(ren)
    hits = []
    for a in artists:
        bb = a.get_window_extent(ren)
        if lb.overlaps(bb):
            hits.append(getattr(a, "get_label", lambda: "")())
    print(f"{label}: box clear of {len(artists)} marks")
    assert not hits, f"{label} overlaps {hits[:3]}"


def report(path: Path) -> None:
    """Print and assert the pixel size of a saved figure."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        dpi = im.info.get("dpi", ("?", "?"))
    print(f"{path.name}: {w} x {h} px, dpi={dpi} ({w / DPI * 25.4:.1f} x "
          f"{h / DPI * 25.4:.1f} mm)")
    assert w >= FIG_W_MM / 25.4 * DPI, f"PNG width {w} px is below {FIG_W_MM / 25.4 * DPI:.0f}"


if __name__ == "__main__":
    build()



