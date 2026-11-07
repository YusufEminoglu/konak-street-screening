"""Figure 05 -- association between KE_ni and the network-centrality measures.

(a) forest plot of the 12 centrality measures in their two families, with the
    district estimate and the core / belt replications and their 95 %
    neighbourhood-block bootstrap intervals (``ph2_association.csv``);
(b) 2-D histogram of KE_ni against NACH 800 m with the district medians, the four
    quadrant names and the district Spearman rho with its bootstrap interval
    (``ph2_streets_quadrants.csv``, ``ph2_results.json``).

Direction contract: a higher KE_ni means a *less* vulnerable 
street.  It is printed on the KE_ni axis and in the note under the panels.

Run:  python scripts/build_figure_05_association.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(HERE))

import figures_style as S  # noqa: E402

MM = 1.0 / 25.4
DPI = 400
FIG_W_MM = 190.0
FIG_H_MM = 108.0
FIG_W_PX = int(np.ceil(FIG_W_MM / 25.4 * DPI))
FIG_H_PX = int(np.ceil(FIG_H_MM / 25.4 * DPI))
FIG_SIZE_IN = (FIG_W_PX / DPI, FIG_H_PX / DPI)

ASSOC_CSV = PAPER / "outputs" / "tables" / "ph2_association.csv"
QUAD_CSV = PAPER / "outputs" / "ph2_streets_quadrants.csv"
RESULTS_JSON = PAPER / "outputs" / "ph2_results.json"
FIG_DIR = PAPER / "figures" / "main"
OUT_PNG = FIG_DIR / "figure_05_association.png"
OUT_PDF = FIG_DIR / "figure_05_association.pdf"

KE = r"KE$_{\mathrm{ni}}$"

# --- families and labels (order fixed by the specification) -------------------
FAMILIES = [
    ("angular", ["nach_800", "nach_400", "nach_n", "nain_400", "nain_800", "nain_n"]),
    ("metric / density", ["betweenness_400", "betweenness_800", "harmonic_400",
                          "harmonic_800", "gravity_bina_800", "reach_bina_800"]),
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
    "gravity_bina_800": "Gravity (buildings) 800 m",
    "reach_bina_800": "Reach (buildings) 800 m",
}
PRIMARY = "nach_800"

GROUPS = {
    "district": dict(marker="o", colour=S.INK, filled=True, dy=0.20,
                     label="district"),
    "core": dict(marker="^", colour=S.COLOR_TEAL, filled=False, dy=0.0,
                 label="core"),
    "belt": dict(marker="s", colour=S.COLOR_TERRACOTTA, filled=False, dy=-0.20,
                 label="belt"),
}

# --- layout in millimetres ----------------------------------------------------
MARGIN = 2.0
AX_Y0 = 23.0
AX_H = 80.0
AX_A_X0, AX_A_W = 41.5, 47.0
AX_B_X0, AX_B_W = 104.0, 66.0
CBAR_X, CBAR_W = 171.5, 3.2

# --- forest rows --------------------------------------------------------------
ROWS: list[tuple[str, str, float]] = []
FAMILY_LINES: list[tuple[str, float]] = []
_y = 12.9
for k, (fam, measures) in enumerate(FAMILIES):
    FAMILY_LINES.append((fam, _y + 0.65))
    for m in measures:
        ROWS.append((fam, m, _y))
        _y -= 1.0
    _y -= 0.9                     # gap between the two families
Y_SEP = ROWS[len(FAMILIES[0][1]) - 1][2] - 0.45
Y_TOP, Y_BOT = ROWS[0][2] + 0.95, ROWS[-1][2] - 0.75

HEX_CMAP = LinearSegmentedColormap.from_list(
    "slate_ink", [S.COLOR_SLATE_LIGHT, S.COLOR_SLATE, S.INK], N=256)


def load_association() -> pd.DataFrame:
    df = pd.read_csv(ASSOC_CSV)
    assert set(df["group"]) == {"district", "core", "belt"}
    assert len(df) == 36, f"expected 36 rows, found {len(df)}"
    for _fam, measures in FAMILIES:
        for m in measures:
            sub = df[df["measure"] == m]
            assert set(sub["group"]) == {"district", "core", "belt"}, m
            assert (sub["ci_low"] <= sub["rho"]).all() and (sub["rho"] <= sub["ci_high"]).all()
    return df


def draw_forest(ax: plt.Axes, assoc: pd.DataFrame, fig) -> None:
    for fam, label_y in FAMILY_LINES:
        ax.text(0.995, label_y, fam, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=7.4, fontweight="bold",
                style="italic", color=S.INK_SOFT)

    # light band behind the primary measure
    for fam, m, y in ROWS:
        if m == PRIMARY:
            ax.add_patch(Rectangle((-0.56, y - 0.46), 1.12, 0.92,
                                   facecolor="#EDF1F5", edgecolor="none", zorder=0))

    ax.axvline(0.0, color=S.INK_SOFT, linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
    ax.axhline(Y_SEP, color=S.EDGE, linewidth=0.6, zorder=1)

    for fam, m, y in ROWS:
        for gname, g in GROUPS.items():
            row = assoc[(assoc["measure"] == m) & (assoc["group"] == gname)].iloc[0]
            yy = y + g["dy"]
            ax.plot([row.ci_low, row.ci_high], [yy, yy], color=g["colour"],
                    linewidth=0.7, solid_capstyle="butt", zorder=3)
            ax.plot([row.ci_low, row.ci_low], [yy - 0.08, yy + 0.08],
                    color=g["colour"], linewidth=0.7, zorder=3)
            ax.plot([row.ci_high, row.ci_high], [yy - 0.08, yy + 0.08],
                    color=g["colour"], linewidth=0.7, zorder=3)
            ax.plot([row.rho], [yy], linestyle="none", marker=g["marker"],
                    markersize=3.6, markeredgewidth=0.8, zorder=4,
                    markeredgecolor=g["colour"],
                    markerfacecolor=g["colour"] if g["filled"] else "white")

    ax.set_yticks([y for _f, _m, y in ROWS])
    ax.set_yticklabels([NICE[m] for _f, m, _y in ROWS], fontsize=7.0, color=S.INK)
    for tick, (_f, m, _y) in zip(ax.get_yticklabels(), ROWS):
        if m == PRIMARY:
            tick.set_fontweight("bold")
    ax.set_ylim(Y_BOT, Y_TOP)
    ax.set_xlim(-0.56, 0.44)
    ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax.tick_params(axis="x", labelsize=7.0)
    ax.tick_params(axis="y", length=0, pad=2.0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Spearman rho between\n" + KE + " and centrality", fontsize=7.2,
                  labelpad=2.5)

    handles = []
    n = assoc.groupby("group")["n"].first().to_dict()
    for gname, g in GROUPS.items():
        handles.append(Line2D([0], [0], linestyle="none", marker=g["marker"],
                              markersize=3.6, markeredgewidth=0.8,
                              markeredgecolor=g["colour"],
                              markerfacecolor=g["colour"] if g["filled"] else "white",
                              label=f"{g['label']} (n = {n[gname]:,})"))
    handles.append(Line2D([0], [0], color=S.INK_SOFT, linewidth=0.7,
                          label="95 % bootstrap CI"))
    leg = ax.legend(handles=handles, loc="lower left",
                    bbox_to_anchor=(MARGIN / FIG_W_MM, 6.5 / FIG_H_MM),
                    bbox_transform=fig.transFigure, ncol=4,
                    fontsize=7.0, handlelength=1.4, handletextpad=0.55,
                    columnspacing=2.2, labelspacing=0.3, borderaxespad=0.0,
                    frameon=False)
    for t in leg.get_texts():
        t.set_color(S.INK)


def load_quadrants() -> tuple[pd.DataFrame, dict, dict]:
    q = pd.read_csv(QUAD_CSV)
    res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    for col in ("KE_ni", "nach_800", "quad_baseline"):
        assert col in q.columns, col
    assert q["OBJECTID"].is_unique
    counts = q["quad_baseline"].value_counts().to_dict()
    return q, res, counts


def draw_hexbin(ax: plt.Axes, q: pd.DataFrame, res: dict, counts: dict) -> None:
    x = q["KE_ni"].to_numpy(float)
    y = q["nach_800"].to_numpy(float)
    assert np.isfinite(x).all() and np.isfinite(y).all()

    ax.set_xlim(1.5, 4.4)
    ax.set_ylim(-0.03, 1.75)
    hb = ax.hexbin(x, y, gridsize=45, cmap=HEX_CMAP, bins="log", mincnt=1,
                   linewidths=0.0, zorder=2)

    med_x, med_y = res["median_ke_str_district"], res["median_nach800_district"]
    assert abs(np.median(x) - med_x) < 1e-5, (np.median(x), med_x)
    assert abs(np.median(y) - med_y) < 1e-5, (np.median(y), med_y)
    ax.axvline(med_x, color=S.INK, linestyle=(0, (4, 3)), linewidth=0.8, zorder=5)
    ax.axhline(med_y, color=S.INK, linestyle=(0, (4, 3)), linewidth=0.8, zorder=5)

    labels = {
        "Critical Axis": (0.02, 0.985, "left", "top"),
        "Resilient Backbone": (0.98, 0.985, "right", "top"),
        "Locally Vulnerable": (0.02, 0.02, "left", "bottom"),
        "Secondary": (0.98, 0.02, "right", "bottom"),
    }
    for name, (fx, fy, ha, va) in labels.items():
        n = counts[name]
        ax.text(fx, fy, f"{name}\nn = {n:,}", transform=ax.transAxes, ha=ha, va=va,
                fontsize=7.0, color=S.INK, linespacing=1.25, zorder=7,
                fontweight="bold",
                bbox=dict(facecolor=S.SURFACE, edgecolor="none", alpha=0.82,
                          pad=1.4))

    rho, lo, hi = (res["assoc_district_nach_800_rho"], res["assoc_district_nach_800_ci_low"],
                   res["assoc_district_nach_800_ci_high"])
    ax.text(0.02, 0.895, rf"$\rho$ = {rho:.3f} [{lo:.3f}, {hi:.3f}]",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.0,
            color=S.INK, zorder=8,
            bbox=dict(facecolor=S.SURFACE, edgecolor="none", alpha=0.85, pad=1.4))

    ax.set_xlabel(KE + " (higher = less vulnerable)", fontsize=7.2, labelpad=2.5)
    ax.set_ylabel("NACH 800 m", fontsize=7.2, labelpad=2.5)
    ax.tick_params(labelsize=7.0)
    return hb


def build() -> tuple[Path, Path]:
    S.apply_style()
    plt.rcParams["savefig.bbox"] = "standard"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    assoc = load_association()
    q, res, counts = load_quadrants()
    print("district rho: " + ", ".join(
        f"{NICE[m]} {r.rho:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
        for m, r in assoc[assoc["group"] == "district"].set_index("measure").iterrows()))
    print("quadrant counts: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))

    fig = plt.figure(figsize=FIG_SIZE_IN, dpi=DPI, facecolor=S.SURFACE)
    ax_a = fig.add_axes([AX_A_X0 / FIG_W_MM, AX_Y0 / FIG_H_MM,
                         AX_A_W / FIG_W_MM, AX_H / FIG_H_MM])
    ax_b = fig.add_axes([AX_B_X0 / FIG_W_MM, AX_Y0 / FIG_H_MM,
                         AX_B_W / FIG_W_MM, AX_H / FIG_H_MM])

    draw_forest(ax_a, assoc, fig)
    hb = draw_hexbin(ax_b, q, res, counts)

    cax = fig.add_axes([CBAR_X / FIG_W_MM, (AX_Y0 + 8.0) / FIG_H_MM,
                        CBAR_W / FIG_W_MM, (AX_H - 16.0) / FIG_H_MM])
    cb = fig.colorbar(hb, cax=cax)
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=7.0, length=1.8, width=0.5, pad=1.2)
    cb.outline.set_linewidth(0.4)
    cb.outline.set_edgecolor(S.EDGE)
    cb.set_label("streets per hexagon (log scale)", fontsize=7.0, labelpad=2.0)
    cb.ax.yaxis.set_label_position("right")

    S.panel_tag(ax_a, "a", inside=True, x=0.0, y=1.02, fontsize=8.5)
    S.panel_tag(ax_b, "b", inside=True, x=0.0, y=1.02, fontsize=8.5)

    fig.text(MARGIN / FIG_W_MM, 2.0 / FIG_H_MM,
             "higher " + KE + " = less vulnerable; intervals are 95 % "
             "neighbourhood-block bootstrap intervals",
             ha="left", va="bottom", fontsize=7.0, style="italic", color=S.INK_SOFT)

    pos_a = ax_a.get_position()
    assert abs(pos_a.width * FIG_W_MM - AX_A_W) < 0.3
    fig.canvas.draw()
    check_no_clipping(fig, ax_a, ax_b, cax)

    fig.savefig(OUT_PNG, dpi=DPI, facecolor=S.SURFACE, bbox_inches=None)
    fig.savefig(OUT_PDF, facecolor=S.SURFACE, bbox_inches=None,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    report(OUT_PNG)
    print(f"{OUT_PDF.name}: vector PDF, {FIG_W_MM:.0f} x {FIG_H_MM:.0f} mm")
    return OUT_PNG, OUT_PDF


def check_no_clipping(fig, *axes) -> None:
    """Assert that every visible tick / axis label sits inside the canvas."""
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for ax in axes:
        for axis, name in ((ax.xaxis, "x"), (ax.yaxis, "y")):
            if not axis.get_visible():
                continue
            lo, hi = (ax.get_xlim() if name == "x" else ax.get_ylim())
            artists = [axis.label]
            for tick in axis.get_major_ticks():
                if tick.label1.get_visible() and lo <= tick.get_loc() <= hi:
                    artists.append(tick.label1)
            for a in artists:
                if not a.get_text():
                    continue
                bb = a.get_window_extent(ren)
                (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
                assert x0 > -0.002 and x1 < 1.002 and y0 > -0.002 and y1 < 1.002, (
                    f"text {a.get_text()!r} leaves the canvas: x {x0:.3f}-{x1:.3f}, "
                    f"y {y0:.3f}-{y1:.3f}")


def report(path: Path) -> None:
    """Print and assert the pixel size of a saved figure."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        dpi = im.info.get("dpi", ("?", "?"))
    print(f"{path.name}: {w} x {h} px, dpi={dpi} ({w / DPI * 25.4:.1f} x "
          f"{h / DPI * 25.4:.1f} mm)")
    assert w >= FIG_W_MM / 25.4 * DPI, (
        f"PNG width {w} px is below {FIG_W_MM / 25.4 * DPI:.0f} px")


if __name__ == "__main__":
    build()

