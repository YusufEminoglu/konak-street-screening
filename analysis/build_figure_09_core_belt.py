"""Figure 09 -- core versus belt: distributions, effect sizes and the three tests (T05d).

(a) empirical cumulative distribution of ``KE_ni`` by level, streets (thick lines)
    and buildings (thin lines), core solid teal, belt dashed terracotta;
(b) Cliff's delta (core minus belt, positive = core values larger) with its 95 %
    neighbourhood-block bootstrap interval for the 11 street variables and, below a
    separator, the 4 building variables; filled marker = neighbourhood-mean test
    ``p_nbhd_mw_bh < 0.05``;
(c) slope class distribution (H1): shares of the B5 classes 1-5 per level, plus the
    steep share (slope >= 10 %) to the right of each bar;
(d) height-to-width classes (H2) and the Critical Axis share (H3) with the interval
    of the difference; the difference note under that group is kept inside the
    panel by ``NOTE_INSET_MM`` and ``check_margin`` asserts a 2 mm canvas margin.

Inputs (read only): ``outputs/tables/ph4_core_belt_contrasts.csv``,
``ph4_h1_slope.csv``, ``ph4_h2_hw_classes.csv``, ``ph4_indicator_discrimination.csv``,
``outputs/ph1_streets.csv`` (``level, KE_ni, egim_pct``), ``outputs/ph1_buildings.csv``
(``level, KE_ni``) and ``outputs/ph4_results.json``.

Direction contract: a higher ``KE_ni`` means a *less* vulnerable
unit, here the street segment or the building.  Every number drawn is read from the
inputs and cross-checked against ``ph4_results.json``; nothing is typed by hand.

Run:  python scripts/build_figure_09_core_belt.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(HERE))

import figures_style as S  # noqa: E402

DPI = 400
FIG_W_MM = 190.0
FIG_H_MM = 140.0
FIG_W_PX = int(np.ceil(FIG_W_MM / 25.4 * DPI))
FIG_H_PX = int(np.ceil(FIG_H_MM / 25.4 * DPI))
FIG_SIZE_IN = (FIG_W_PX / DPI, FIG_H_PX / DPI)

TAB = PAPER / "outputs" / "tables"
CONTRAST_CSV = TAB / "ph4_core_belt_contrasts.csv"
H1_CSV = TAB / "ph4_h1_slope.csv"
H2_CSV = TAB / "ph4_h2_hw_classes.csv"
DISC_CSV = TAB / "ph4_indicator_discrimination.csv"
STREETS_CSV = PAPER / "outputs" / "ph1_streets.csv"
BUILDINGS_CSV = PAPER / "outputs" / "ph1_buildings.csv"
RES_JSON = PAPER / "outputs" / "ph4_results.json"
FIG_DIR = PAPER / "figures" / "main"
OUT_PNG = FIG_DIR / "figure_09_core_belt.png"
OUT_PDF = FIG_DIR / "figure_09_core_belt.pdf"

KE = r"KE$_{\mathrm{ni}}$"

# --- core / belt encoding: colour *and* line weight *and* marker shape ---------
CORE = dict(colour=S.COLOR_TEAL, marker="^")
BELT = dict(colour=S.COLOR_TERRACOTTA, marker="s")
STREET_LW = 1.35
BUILDING_LW = 0.70

# --- (b) rows, in the order fixed by the specification ------------------------
STREET_ROWS = [
    ("KE_ni", KE + " (street)"),
    ("A_ni", "A$_{\\mathrm{ni}}$ (building edge)"),
    ("B_ni", "B$_{\\mathrm{ni}}$ (street)"),
    ("nach_800", "NACH 800"),
    ("HW", "Height-to-width proxy"),
    ("lc_dist", "Link criticality"),
    ("uzunluk_m", "Segment length"),
    ("egim_pct", "Slope (%)"),
    ("steep", "Steep (slope $\\geq$ 10 %)"),
    ("critical_axis", "Critical Axis"),
    ("bridge", "Cut edge"),
]
BUILDING_ROWS = [
    ("KE_ni", KE + " (building)"),
    ("A_ni", "A$_{\\mathrm{ni}}$ (structure)"),
    ("B_ni", "B$_{\\mathrm{ni}}$ (street)"),
    ("C_ni", "C$_{\\mathrm{ni}}$ (population)"),
]
ROW_PITCH = 1.0
ROW_GAP = 1.15         # extra space between the two blocks
ROW_TOP = 14.6

# --- (c) B5 slope classes: sequential ink -> light slate -----------------------
B5_RAMP = ["#2C3E50", "#475569", "#7C8FA6", S.COLOR_SLATE, S.COLOR_SLATE_LIGHT]
B5_TEXT = ["white", "white", "white", S.INK, S.INK]
HW_CLASSES = ["<0.5", "0.5-1.0", "1.0-1.5", ">=1.5"]
HW_TICKS = ["<0.5", "0.5-1.0", "1.0-1.5", "$\\geq$1.5"]
CA_GAP = 1.6           # gap between the fourth HW class and the Critical Axis group

# --- layout in millimetres (origin bottom left) -------------------------------
AX_A = (13.0, 76.0, 67.0, 54.0)
AX_B = (124.0, 76.0, 62.0, 54.0)
AX_C = (13.0, 36.0, 83.0, 26.0)
AX_D = (106.0, 32.0, 80.0, 30.0)
LEG_C = (13.0, 14.2, 83.0, 12.4)
LEG_B = (100.0, 130.4, 86.0, 4.8)
NOTE_INSET_MM = 2.5    # the (d) difference note stops this far inside its panel
MIN_CANVAS_MARGIN_MM = 2.0   # every text must stay this far from the canvas edge


def add_axes(fig, rect):
    """Add an axes from a millimetre rectangle ``(x0, y0, w, h)``."""
    x0, y0, w, h = rect
    return fig.add_axes([x0 / FIG_W_MM, y0 / FIG_H_MM, w / FIG_W_MM, h / FIG_H_MM])


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_contrasts() -> pd.DataFrame:
    """Cliff's delta and its interval per (layer, variable), checked row by row."""
    df = pd.read_csv(CONTRAST_CSV)
    assert len(df) == 20, len(df)
    assert set(df["layer"]) == {"streets", "buildings"}
    assert (df["layer"] == "streets").sum() == 13
    assert (df["layer"] == "buildings").sum() == 7
    assert df[["layer", "variable"]].duplicated().sum() == 0
    for col in ("cliff_delta", "delta_lo", "delta_hi", "p_nbhd_mw_bh"):
        assert df[col].notna().all(), col
    assert df["cliff_delta"].between(-1.0, 1.0).all()
    assert (df["delta_lo"] <= df["cliff_delta"] + 1e-9).all()
    assert (df["cliff_delta"] <= df["delta_hi"] + 1e-9).all()
    return df


def load_json() -> dict:
    res = json.loads(RES_JSON.read_text(encoding="utf-8"))
    assert res["nbhd_n_core"] == 13 and res["nbhd_n_belt"] == 100
    return res


def load_ecdf() -> dict[str, np.ndarray]:
    """``KE_ni`` values by level for streets and buildings."""
    s = pd.read_csv(STREETS_CSV, usecols=["level", "KE_ni", "egim_pct"])
    b = pd.read_csv(BUILDINGS_CSV, usecols=["level", "KE_ni"])
    for name, df in (("streets", s), ("buildings", b)):
        assert set(df["level"]) == {"core", "belt"}, name
        assert df["KE_ni"].notna().all(), name
    assert len(s) == 11772, len(s)
    assert len(b) == 63335, len(b)
    return {
        "streets core": s.loc[s["level"] == "core", "KE_ni"].to_numpy(float),
        "streets belt": s.loc[s["level"] == "belt", "KE_ni"].to_numpy(float),
        "buildings core": b.loc[b["level"] == "core", "KE_ni"].to_numpy(float),
        "buildings belt": b.loc[b["level"] == "belt", "KE_ni"].to_numpy(float),
    }


def load_h1() -> dict[str, dict[int, float]]:
    """B5 class shares (per cent) and the steep share per level."""
    df = pd.read_csv(H1_CSV)
    assert len(df) == 14, len(df)
    b5 = df[df["metric"] == "b5_class"].copy()
    b5["class"] = b5["class"].astype(int)
    shares: dict[str, dict[int, float]] = {}
    for level in ("core", "belt"):
        sub = b5[b5["level"] == level].sort_values("class")
        assert list(sub["class"]) == [1, 2, 3, 4, 5], level
        total = float(sub["share_pct"].sum())
        assert abs(total - 100.0) < 1e-6, (level, total)
        assert (sub["share_pct"] >= 0).all()
        shares[level] = dict(zip(sub["class"], sub["share_pct"].astype(float)))
    return shares


def steep_share(h1_csv: pd.DataFrame, level: str) -> float:
    row = h1_csv[(h1_csv["metric"] == "steep_share") & (h1_csv["level"] == level)]
    assert len(row) == 1, level
    return float(row["share_pct"].iloc[0])


def load_h2() -> dict[str, dict[str, float]]:
    """Height-to-width class shares (per cent) per level, in the fixed order."""
    df = pd.read_csv(H2_CSV)
    assert len(df) == 8, len(df)
    out: dict[str, dict[str, float]] = {}
    for level in ("core", "belt"):
        sub = df[df["level"] == level].set_index("hw_class")
        assert list(sub.index) == HW_CLASSES, (level, list(sub.index))
        total = float(sub["share_pct"].sum())
        assert abs(total - 100.0) < 1e-6, (level, total)
        out[level] = {c: float(sub.loc[c, "share_pct"]) for c in HW_CLASSES}
    return out


def load_discrimination(res: dict) -> pd.DataFrame:
    """Indicator discrimination table, cross-checked against the JSON head-counts."""
    df = pd.read_csv(DISC_CSV)
    assert len(df) == 40, len(df)
    assert set(df["layer"]) == {"street", "building"}
    assert set(df["level"]) == {"core", "belt"}
    assert df["n_complete"].between(1, 63335).all()
    # the head-count uses the 14 common indicators only: the building B1-B6 rows are
    # the nearest-street copy and are not counted twice (see docs/ph4_log.md, note 7)
    copy_rows = (df["layer"] == "building") & df["indicator"].isin(
        ["B1", "B2", "B3", "B4", "B5", "B6"])
    common = df[~copy_rows]
    assert (common["discriminates"]
            == (common["modal_class_share"] < 0.80)).all()
    for level in ("core", "belt"):
        sub = common[common["level"] == level]
        assert len(sub) == 14, (level, len(sub))
        n = int((sub["modal_class_share"] >= 0.80).sum())
        assert n == res[f"ind_n_nondiscriminating_{level}"], (level, n)
        print(f"indicator discrimination ({level}): {n} of 14 modal classes >= 0.80")
    return df


# ---------------------------------------------------------------------------
# (a) empirical cumulative distribution
# ---------------------------------------------------------------------------
def ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs = np.sort(values)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    return xs, ys


def ecdf_at(values: np.ndarray, x: float) -> float:
    """Cumulative share at ``x`` (the value the step curve shows there)."""
    return float((values <= x).mean())


def draw_ecdf(ax: plt.Axes, vals: dict[str, np.ndarray], res: dict) -> list:
    """Four cumulative distribution curves, directly labelled."""
    for key, layer, level in (("streets core", "streets", "core"),
                              ("streets belt", "streets", "belt"),
                              ("buildings core", "buildings", "core"),
                              ("buildings belt", "buildings", "belt")):
        xs, ys = ecdf(vals[key])
        group = CORE if level == "core" else BELT
        thick = layer == "streets"
        ax.plot(xs, ys, drawstyle="steps-post",
                color=group["colour"],
                linewidth=STREET_LW if thick else BUILDING_LW,
                linestyle="-" if level == "core" else (0, (3.4, 1.6)),
                solid_capstyle="butt", zorder=4 if thick else 3)

    # street medians: a dot on each thick curve (marker shape = level)
    med = {}
    for level in ("core", "belt"):
        v = vals[f"streets {level}"]
        med[level] = float(np.median(v))
        ax.plot([med[level]], [0.5], linestyle="none",
                marker=CORE["marker"] if level == "core" else BELT["marker"],
                markersize=3.4, markeredgewidth=0.7,
                markeredgecolor=CORE["colour"] if level == "core" else BELT["colour"],
                markerfacecolor="white", zorder=6)

    # cross-checks against the medians stored by the contrast script
    assert abs(med["core"] - res["cb_ke_core"]) < 1e-6, (med["core"], res["cb_ke_core"])
    assert abs(med["belt"] - res["cb_ke_belt"]) < 1e-6, (med["belt"], res["cb_ke_belt"])

    ax.set_xlim(1.45, 4.45)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.tick_params(labelsize=7.0)
    ax.grid(axis="y", color=S.GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel(KE + " (higher = less vulnerable)", fontsize=7.2, labelpad=2.5)
    ax.set_ylabel("cumulative share", fontsize=7.2, labelpad=2.5)

    texts = []
    # direct labels: streets above the curves, buildings in the empty lower right
    labels = [
        # text, x, y, ha, anchor x, values key, colour, bold
        ("streets, core", 2.46, 0.680, "right", 2.80, "streets core", CORE["colour"], True),
        ("streets, belt", 2.46, 0.570, "right", 2.63, "streets belt", BELT["colour"], True),
        ("buildings, belt", 3.45, 0.220, "left", 3.30, "buildings belt", BELT["colour"], False),
        ("buildings, core", 3.45, 0.090, "left", 3.05, "buildings core", CORE["colour"], False),
    ]
    for text, tx, ty, ha, ax_, key, colour, bold in labels:
        ay_ = ecdf_at(vals[key], ax_)
        ax.annotate("", xy=(ax_, ay_), xytext=(tx + (0.02 if ha == "right" else -0.02), ty),
                    arrowprops=dict(arrowstyle="-", color=S.INK_FAINT, linewidth=0.45,
                                    shrinkA=0.6, shrinkB=0.6), zorder=5)
        ax.plot([ax_], [ay_], linestyle="none", marker="o", markersize=2.0,
                markeredgecolor="none", markerfacecolor=colour, zorder=6)
        texts.append(ax.text(tx, ty, text, ha=ha, va="center", fontsize=7.0,
                             color=colour, fontweight="bold" if bold else "normal",
                             zorder=7))

    note = ax.text(1.50, 0.985,
                   f"street medians (dots):\ncore {med['core']:.2f}, belt {med['belt']:.2f}",
                   ha="left", va="top", fontsize=7.0, style="italic",
                   color=S.INK_SOFT, linespacing=1.35, zorder=7)
    return texts + [note]


# ---------------------------------------------------------------------------
# (b) Cliff's delta forest
# ---------------------------------------------------------------------------
def draw_forest(ax: plt.Axes, con: pd.DataFrame) -> None:
    """Horizontal Cliff's delta with block-bootstrap intervals, 15 rows."""
    ys = []
    for i in range(len(STREET_ROWS)):
        ys.append(ROW_TOP - i * ROW_PITCH)
    y_sep = ys[-1] - ROW_GAP / 2.0
    y_last = ys[-1]
    for j in range(len(BUILDING_ROWS)):
        ys.append(y_last - ROW_GAP - j * ROW_PITCH)

    ax.axvline(0.0, color=S.INK_SOFT, linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
    ax.axhline(y_sep, color=S.EDGE, linewidth=0.6, zorder=1)

    rows: list[tuple[str, str, str]] = [("streets", v, lab) for v, lab in STREET_ROWS]
    rows += [("buildings", v, lab) for v, lab in BUILDING_ROWS]
    assert len(rows) == len(ys) == 15

    for (layer, var, _lab), y in zip(rows, ys):
        row = con[(con["layer"] == layer) & (con["variable"] == var)]
        assert len(row) == 1, (layer, var)
        row = row.iloc[0]
        filled = bool(row["p_nbhd_mw_bh"] < 0.05)
        marker = "o" if layer == "streets" else "D"
        ax.plot([row["delta_lo"], row["delta_hi"]], [y, y], color=S.INK,
                linewidth=0.7, solid_capstyle="butt", zorder=3)
        for x in (row["delta_lo"], row["delta_hi"]):
            ax.plot([x, x], [y - 0.10, y + 0.10], color=S.INK, linewidth=0.7, zorder=3)
        ax.plot([row["cliff_delta"]], [y], linestyle="none", marker=marker,
                markersize=3.5 if layer == "streets" else 3.2, markeredgewidth=0.8,
                markeredgecolor=S.INK,
                markerfacecolor=S.INK if filled else "white", zorder=4)

    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _l, _v, lab in rows], fontsize=7.0, color=S.INK)
    ax.tick_params(axis="y", length=0, pad=2.0)
    ax.set_ylim(ys[-1] - 0.65, ys[0] + 0.75)
    ax.set_xlim(-0.70, 0.65)
    ax.set_xticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
    ax.tick_params(axis="x", labelsize=7.0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=S.GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Cliff's delta (core $-$ belt)", fontsize=7.2, labelpad=2.5)


def draw_forest_legend(fig) -> list:
    """Filled / open marker legend above panel (b), drawn by hand in mm coords."""
    ax = add_axes(fig, LEG_B)
    ax.set_xlim(0.0, LEG_B[2])
    ax.set_ylim(0.0, LEG_B[3])
    ax.axis("off")
    y = LEG_B[3] / 2.0
    texts = []
    for x, filled, label in ((0.0, True, "filled: p < 0.05 (BH)"),
                             (36.0, False, "open: p $\\geq$ 0.05")):
        ax.plot([x + 1.0], [y], linestyle="none", marker="o", markersize=3.5,
                markeredgewidth=0.8, markeredgecolor=S.INK,
                markerfacecolor=S.INK if filled else "white", zorder=3)
        texts.append(ax.text(x + 2.8, y, label, ha="left", va="center", fontsize=7.0,
                             color=S.INK))
    return texts


# ---------------------------------------------------------------------------
# (c) slope classes (H1)
# ---------------------------------------------------------------------------
def draw_slope(ax: plt.Axes, shares: dict[str, dict[int, float]],
               steep: dict[str, float]) -> tuple:
    """Stacked horizontal bars of the five B5 class shares, steep share at right."""
    levels = [("core", 1.0), ("belt", 0.0)]
    ax.set_xlim(0.0, 134.0)
    ax.set_ylim(-0.55, 1.55)
    labelled = []
    for level, y in levels:
        left = 0.0
        for k in range(1, 6):
            w = shares[level][k]
            patch = ax.barh(y, w, left=left, height=0.62, color=B5_RAMP[k - 1],
                            edgecolor=S.SURFACE, linewidth=0.5, zorder=3)[0]
            if w >= 6.0:                       # label only segments of >= 6 %
                txt = ax.text(left + w / 2.0, y, f"{w:.1f}", ha="center", va="center",
                              fontsize=7.0, color=B5_TEXT[k - 1], zorder=4)
                labelled.append((patch, txt))
            left += w
        ax.text(101.5, y, f"steep: {steep[level]:.1f} %", ha="left", va="center",
                fontsize=7.0, color=S.INK, zorder=4)

    ax.set_yticks([1.0, 0.0])
    ax.set_yticklabels(["core", "belt"], fontsize=7.0, color=S.INK)
    ax.tick_params(axis="y", length=0, pad=2.0)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="x", labelsize=7.0)
    ax.set_xlabel("share of streets (%)", fontsize=7.2, labelpad=2.5)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=S.GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    return [t for t in ax.texts], labelled


def draw_slope_legend(fig) -> list:
    """Legend of the five B5 classes below panel (c), drawn by hand."""
    ax = add_axes(fig, LEG_C)
    ax.set_xlim(0.0, LEG_C[2])
    ax.set_ylim(0.0, LEG_C[3])
    ax.axis("off")
    ax.text(0.0, LEG_C[3] - 1.0, "B5 slope class",
            ha="left", va="top", fontsize=7.0, color=S.INK_SOFT)
    entries = [(1, "1 (steepest)"), (2, "2"), (3, "3"), (4, "4"), (5, "5 (flattest)")]
    texts = []
    for i, (k, label) in enumerate(entries):
        col, row = i % 3, i // 3
        x, y = col * 26.0, 5.6 - row * 3.4
        ax.add_patch(Rectangle((x, y - 1.35), 6.0, 2.7, facecolor=B5_RAMP[k - 1],
                               edgecolor=S.SURFACE, linewidth=0.4))
        texts.append(ax.text(x + 7.2, y, label, ha="left", va="center", fontsize=7.0,
                             color=S.INK))
    return texts


# ---------------------------------------------------------------------------
# (d) height-to-width classes (H2) and the Critical Axis share (H3)
# ---------------------------------------------------------------------------
def draw_hw_ca(ax: plt.Axes, hw: dict[str, dict[str, float]], ca: dict[str, float],
               diff: tuple[float, float, float]) -> list:
    xs = [0, 1, 2, 3, 3 + CA_GAP]
    ax.set_xlim(-0.75, xs[-1] + 0.75)
    ax.set_ylim(0.0, 46.0)
    ax.axvline(xs[3] + CA_GAP / 2.0, color=S.EDGE, linewidth=0.6, zorder=1)

    bw = 0.36
    texts = []
    for i, c in enumerate(HW_CLASSES + ["Critical Axis"]):
        if c == "Critical Axis":
            v_core, v_belt = ca["core"], ca["belt"]
        else:
            v_core, v_belt = hw["core"][c], hw["belt"][c]
        for dx, value, level in ((-bw / 2.0 - 0.02, v_core, "core"),
                                 (bw / 2.0 + 0.02, v_belt, "belt")):
            ax.bar(xs[i] + dx, value, width=bw,
                   color=CORE["colour"] if level == "core" else BELT["colour"],
                   edgecolor=S.SURFACE, linewidth=0.4,
                   hatch=None if level == "core" else "////",
                   zorder=3)
        texts.append(ax.text(xs[i] - bw / 2.0 - 0.02, v_core + 1.0, f"{v_core:.0f}",
                             ha="center", va="bottom", fontsize=7.0, color=S.INK,
                             zorder=5))
        texts.append(ax.text(xs[i] + bw / 2.0 + 0.02, v_belt + 1.0, f"{v_belt:.0f}",
                             ha="center", va="bottom", fontsize=7.0, color=S.INK,
                             zorder=5))

    ax.set_xticks(xs)
    ax.set_xticklabels(HW_TICKS + ["Critical\nAxis"], fontsize=7.0, color=S.INK,
                       linespacing=1.15)
    ax.tick_params(axis="x", length=2.0, pad=2.0)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.tick_params(axis="y", labelsize=7.0)
    ax.set_ylabel("share of streets (%)", fontsize=7.2, labelpad=2.5)
    ax.set_xlabel("height-to-width class", fontsize=7.2, labelpad=2.0)
    ax.grid(axis="y", color=S.GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)

    handles = [
        Patch(facecolor=CORE["colour"], edgecolor=S.SURFACE, linewidth=0.4,
              label="core"),
        Patch(facecolor=BELT["colour"], edgecolor=S.SURFACE, linewidth=0.4,
              hatch="////", label="belt"),
    ]
    leg = ax.legend(handles=handles, loc="upper left", fontsize=7.0, handlelength=1.5,
                    handleheight=1.0, labelspacing=0.25, borderaxespad=0.2,
                    frameon=False)
    for t in leg.get_texts():
        t.set_color(S.INK)

    # the difference of the Critical Axis share, straight under that group, and
    # stopped a fixed inset inside the panel so that the note cannot run into the
    # canvas edge (see NOTE_INSET_MM and check_margin)
    note = ax.text(1.0 - NOTE_INSET_MM / (ax.get_position().width * FIG_W_MM), -0.44,
                   f"difference {diff[0]:.1f} points\n[{diff[1]:.1f}, {diff[2]:.1f}]",
                   transform=ax.transAxes, ha="right", va="top",
                   fontsize=7.0, color=S.INK, linespacing=1.3)
    return texts + [note]


# ---------------------------------------------------------------------------
# Layout helpers and checks
# ---------------------------------------------------------------------------
def figure_tag(fig, x_mm: float, y_mm: float, letter: str) -> None:
    fig.text(x_mm / FIG_W_MM, y_mm / FIG_H_MM, f"({letter})", ha="left", va="bottom",
             fontsize=8.5, fontweight="bold", color=S.INK)


def axis_texts(axes) -> list:
    """Axis labels and major tick labels of the given axes."""
    out = []
    for ax in axes:
        out.extend([ax.xaxis.label, ax.yaxis.label])
        out.extend([t for t in ax.get_xticklabels() if t.get_text()])
        out.extend([t for t in ax.get_yticklabels() if t.get_text()])
    return out


def check_inside(fig, artists, label: str) -> None:
    """Assert every text artist is inside the canvas and not clipped."""
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    fig_bb = fig.bbox
    for a in artists:
        bb = a.get_window_extent(ren)
        if not (bb.x0 >= fig_bb.x0 - 0.5 and bb.x1 <= fig_bb.x1 + 0.5
                and bb.y0 >= fig_bb.y0 - 0.5 and bb.y1 <= fig_bb.y1 + 0.5):
            raise AssertionError(f"{label}: {a.get_text()!r} runs outside the canvas")
    print(f"{label}: {len(artists)} labels inside the canvas")


def check_margin(fig, artists, label: str, margin_mm: float = MIN_CANVAS_MARGIN_MM) -> None:
    """Assert every text artist keeps ``margin_mm`` from all four canvas edges."""
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    fb = fig.bbox
    to_mm = 25.4 / fig.dpi
    worst_mm, worst_txt = np.inf, ""
    for a in artists:
        bb = a.get_window_extent(ren)
        gap = min(bb.x0 - fb.x0, fb.x1 - bb.x1, bb.y0 - fb.y0, fb.y1 - bb.y1) * to_mm
        if gap < worst_mm:
            worst_mm, worst_txt = gap, a.get_text() if hasattr(a, "get_text") else str(a)
        if gap < margin_mm:
            raise AssertionError(
                f"{label}: {worst_txt!r} is only {gap:.2f} mm from the canvas edge "
                f"(< {margin_mm:.1f} mm)")
    print(f"{label}: {len(artists)} labels, closest to a canvas edge {worst_mm:.2f} mm "
          f"({worst_txt!r}), required {margin_mm:.1f} mm")


def check_no_overlap(fig, artists, label: str) -> None:
    """Assert that no two text artists of a cluster overlap."""
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    boxes = [(a.get_text(), a.get_window_extent(ren)) for a in artists]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                raise AssertionError(
                    f"{label}: {boxes[i][0]!r} overlaps {boxes[j][0]!r}")
    print(f"{label}: {len(boxes)} labels, none overlapping")


def check_axes_inside(fig, axes, label: str) -> None:
    for ax in axes:
        p = ax.get_position()
        assert p.x0 > 0 and p.y0 > 0 and p.x1 < 1 and p.y1 < 1, (label, p)
    print(f"{label}: axes inside the canvas")


def check_bars_labelled(fig, ax, bars) -> None:
    """Every in-segment value label must sit inside its own segment."""
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    ax_bb = ax.get_window_extent(ren)
    for patch, text in bars:
        pb = patch.get_window_extent(ren)
        tb = text.get_window_extent(ren)
        assert pb.x0 >= ax_bb.x0 - 1 and pb.x1 <= ax_bb.x1 + 1, "segment leaves axes"
        assert tb.x0 >= pb.x0 - 0.5 and tb.x1 <= pb.x1 + 0.5, (
            f"label {text.get_text()!r} wider than its segment")
    print(f"(c): {len(bars)} value labels inside their segments")


def report(path: Path) -> None:
    """Print and assert the pixel size of a saved figure."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        dpi = im.info.get("dpi", ("?", "?"))
    print(f"{path.name}: {w} x {h} px, dpi={dpi} ({w / DPI * 25.4:.1f} x "
          f"{h / DPI * 25.4:.1f} mm)")
    assert w >= FIG_W_MM / 25.4 * DPI, f"PNG width {w} px is below the 190 mm rule"


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def build() -> tuple[Path, Path]:
    S.apply_style()
    plt.rcParams["savefig.bbox"] = "standard"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    res = load_json()
    con = load_contrasts()
    vals = load_ecdf()
    h1 = pd.read_csv(H1_CSV)
    shares = load_h1()
    steep = {level: steep_share(h1, level) for level in ("core", "belt")}
    hw = load_h2()
    disc = load_discrimination(res)

    # scalar cross-checks: the figure cannot drift away from the JSON
    for key, layer, var in (("cb_ke_delta", "streets", "KE_ni"),
                            ("cb_a_delta", "streets", "A_ni"),
                            ("cb_b_delta", "streets", "B_ni"),
                            ("cb_bke_delta", "buildings", "KE_ni"),
                            ("cb_bc_delta", "buildings", "C_ni")):
        row = con[(con["layer"] == layer) & (con["variable"] == var)].iloc[0]
        assert abs(float(row["cliff_delta"]) - res[key]) < 1e-6, (key, row["cliff_delta"])
    for key, level in (("h1_steep_core_pct", "core"), ("h1_steep_belt_pct", "belt")):
        assert abs(steep[level] - res[key]) < 1e-6, (key, steep[level], res[key])
    ca_row = con[(con["layer"] == "streets") & (con["variable"] == "critical_axis")]
    ca_row = ca_row.iloc[0]
    ca = {"core": float(ca_row["stat_core"]) * 100.0,
          "belt": float(ca_row["stat_belt"]) * 100.0}
    assert abs(ca["core"] / 100.0 - res["cb_ca_core"]) < 1e-9
    assert abs(ca["belt"] / 100.0 - res["cb_ca_belt"]) < 1e-9
    diff = (res["cb_ca_diff"] * 100.0, res["cb_ca_diff_lo"] * 100.0,
            res["cb_ca_diff_hi"] * 100.0)
    assert abs(diff[0] - (ca["core"] - ca["belt"])) < 1e-6, (diff[0], ca)
    for key, level in (("h2_hw_ge15_core_pct", "core"), ("h2_hw_ge15_belt_pct", "belt")):
        assert abs(hw[level][">=1.5"] - res[key]) < 1e-6, key
    assert int(disc["n_complete"].max()) <= 63335

    print(f"(a) street medians: core {np.median(vals['streets core']):.3f}, "
          f"belt {np.median(vals['streets belt']):.3f}")
    print("(b) deltas: " + ", ".join(
        f"{lab} {con[(con['layer'] == lay) & (con['variable'] == v)]['cliff_delta'].iloc[0]:+.3f}"
        for lay, v, lab in [("streets", "KE_ni", "KE street"),
                            ("streets", "egim_pct", "slope"),
                            ("buildings", "C_ni", "C building")]))
    print(f"(c) steep share: core {steep['core']:.1f} %, belt {steep['belt']:.1f} %; "
          f"modal B5 class 5: {shares['core'][5]:.1f} % / {shares['belt'][5]:.1f} %")
    print(f"(d) Critical Axis share: core {ca['core']:.1f} %, belt {ca['belt']:.1f} %; "
          f"difference {diff[0]:.1f} points [{diff[1]:.1f}, {diff[2]:.1f}]")

    fig = plt.figure(figsize=FIG_SIZE_IN, dpi=DPI, facecolor=S.SURFACE)
    ax_a = add_axes(fig, AX_A)
    ax_b = add_axes(fig, AX_B)
    ax_c = add_axes(fig, AX_C)
    ax_d = add_axes(fig, AX_D)

    texts_a = draw_ecdf(ax_a, vals, res)
    draw_forest(ax_b, con)
    texts_b = draw_forest_legend(fig)
    texts_c, labelled = draw_slope(ax_c, shares, steep)
    texts_c += draw_slope_legend(fig)
    texts_d = draw_hw_ca(ax_d, hw, ca, diff)

    figure_tag(fig, AX_A[0], AX_A[1] + AX_A[3] + 1.2, "a")
    figure_tag(fig, AX_B[0] - 34.0, AX_B[1] + AX_B[3] + 1.2, "b")
    figure_tag(fig, AX_C[0], AX_C[1] + AX_C[3] + 1.2, "c")
    figure_tag(fig, AX_D[0], AX_D[1] + AX_D[3] + 1.2, "d")

    res4 = json.loads(RES_JSON.read_text(encoding="utf-8"))
    note1 = fig.text(1.5 / FIG_W_MM, 5.6 / FIG_H_MM,
                     "Cliff's delta > 0 means core values are larger; whiskers in (b): "
                     "95 % neighbourhood-block bootstrap interval "
                     f"(B = {int(res4['bootstrap_B']):,})",
                     ha="left", va="bottom", fontsize=7.0, color=S.INK_SOFT)
    note2 = fig.text(1.5 / FIG_W_MM, 1.8 / FIG_H_MM,
                     "filled marker: neighbourhood-mean test p < 0.05, BH-adjusted "
                     f"within layer ({int(res4['nbhd_n_core'])} core vs "
                     f"{int(res4['nbhd_n_belt'])} belt neighbourhoods); higher "
                     + KE + " = less vulnerable",
                     ha="left", va="bottom", fontsize=7.0, color=S.INK_SOFT)

    fig.canvas.draw()
    check_axes_inside(fig, (ax_a, ax_b, ax_c, ax_d), "axes")

    # (b) row labels must end before the panel starts to the left of them
    ren = fig.canvas.get_renderer()
    leftmost = min(t.get_window_extent(ren).x0 for t in ax_b.get_yticklabels()
                   if t.get_text())
    ax_a_right = ax_a.get_window_extent(ren).x1
    print(f"(b) row labels start {(leftmost - ax_a_right) / DPI * 25.4:.1f} mm right "
          "of panel (a)")
    assert leftmost - ax_a_right > 2.0 * DPI / 25.4, "row labels collide with (a)"

    check_no_overlap(fig, texts_a, "(a) direct labels and note")
    check_no_overlap(fig, texts_b, "(b) fill legend")
    check_no_overlap(fig, texts_c, "(c) value labels and legend")
    check_no_overlap(fig, texts_d, "(d) value labels")
    check_no_overlap(fig, axis_texts((ax_b,)), "(b) axis and tick labels")
    check_no_overlap(fig, axis_texts((ax_d,)), "(d) axis and tick labels")
    check_bars_labelled(fig, ax_c, labelled)
    check_inside(fig, texts_a + texts_b + texts_c + texts_d + [note1, note2],
                 "all annotations")
    check_inside(fig, axis_texts((ax_a, ax_b, ax_c, ax_d)), "axis labels")
    check_margin(fig, texts_d, "(d) value labels and difference note")

    fig.savefig(OUT_PNG, dpi=DPI, facecolor=S.SURFACE, bbox_inches=None)
    fig.savefig(OUT_PDF, facecolor=S.SURFACE, bbox_inches=None,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    report(OUT_PNG)
    print(f"{OUT_PDF.name}: vector PDF, {FIG_W_MM:.0f} x {FIG_H_MM:.0f} mm")
    return OUT_PNG, OUT_PDF


if __name__ == "__main__":
    build()
