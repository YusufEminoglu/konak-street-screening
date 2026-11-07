"""Figure 04 -- overlap of the 14 building indicators (Spearman correlation matrix).

One square heat map at 140 mm width, cells carrying their own value, a diverging
teal-white-crimson ramp clipped to [-1, 1], thin white separators between the three
dimension blocks and dimension labels on both axes.

Input (read only): ``outputs/tables/ph2_indicator_correlation.csv`` (long table
``ind1, ind2, rho, n``).  The symmetric matrix is rebuilt here; the diagonal is 1
by definition and is not in the table.

Run:  python scripts/build_figure_04_indicator_overlap.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(HERE))

import figures_style as S  # noqa: E402
import p03_common as C  # noqa: E402

MM = 1.0 / 25.4
DPI = 400
FIG_W_MM = 140.0
FIG_H_MM = 149.0
# the canvas is snapped up to a whole pixel so that the saved PNG is never a pixel
# narrower than mm/25.4*400 (matplotlib truncates the canvas size)
FIG_W_PX = int(np.ceil(FIG_W_MM / 25.4 * DPI))
FIG_H_PX = int(np.ceil(FIG_H_MM / 25.4 * DPI))
FIG_SIZE_IN = (FIG_W_PX / DPI, FIG_H_PX / DPI)

CORR_CSV = PAPER / "outputs" / "tables" / "ph2_indicator_correlation.csv"
FIG_DIR = PAPER / "figures" / "main"
OUT_PNG = FIG_DIR / "figure_04_indicator_overlap.png"
OUT_PDF = FIG_DIR / "figure_04_indicator_overlap.pdf"

ORDER = C.DIM_A + C.DIM_B + C.DIM_C          # A2 A3 A4 A5 A7 | B1..B6 | C1 C5 C6
BLOCKS = [("A", len(C.DIM_A)), ("B", len(C.DIM_B)), ("C", len(C.DIM_C))]

# --- layout in millimetres (origin bottom left) -------------------------------
MARGIN_L = 1.5
MARGIN_R = 1.5
MARGIN_TOP = 1.5
Y_DIM_COL = 5.4          # the rotated A / B / C letters on the left
Y_TICK_COL = 7.0         # the indicator codes
GAP = 1.6
HEAT = 118.0             # square heat map, cell = 118 / 14 = 8.43 mm
HEAT_X0 = MARGIN_L + Y_DIM_COL + GAP + Y_TICK_COL + GAP
HEAT_Y0 = FIG_H_MM - MARGIN_TOP - HEAT
CBAR_H = 3.0
CBAR_Y = 15.5
NOTE_Y = 7.5

NOTE = "B1-B6 of a building are those of its nearest street segment"

CMAP = LinearSegmentedColormap.from_list(
    "teal_white_crimson", [S.COLOR_TEAL, "#FFFFFF", S.COLOR_CRIMSON], N=256
)


def load_matrix() -> tuple[pd.DataFrame, pd.Series]:
    """Rebuild the symmetric 14 x 14 matrix and the pairwise n from the long table."""
    long = pd.read_csv(CORR_CSV)
    expected = len(ORDER) * (len(ORDER) - 1) // 2
    assert len(long) == expected, f"expected {expected} pairs, found {len(long)}"
    pos = {code: i for i, code in enumerate(ORDER)}
    arr = np.full((len(ORDER), len(ORDER)), np.nan, dtype=float)
    ns_arr = np.full((len(ORDER), len(ORDER)), np.nan, dtype=float)
    for row in long.itertuples(index=False):
        assert row.ind1 in pos and row.ind2 in pos, f"unknown indicator {row.ind1}/{row.ind2}"
        assert row.ind1 != row.ind2, f"diagonal pair present: {row.ind1}"
        i, j = pos[row.ind1], pos[row.ind2]
        arr[i, j] = arr[j, i] = float(row.rho)
        ns_arr[i, j] = ns_arr[j, i] = float(row.n)
    np.fill_diagonal(arr, 1.0)
    if np.isnan(arr).any():
        raise RuntimeError("correlation table is not complete for the 14 indicators")
    assert np.allclose(arr, arr.T), "matrix is not symmetric"
    assert arr.min() >= -1.0 and arr.max() <= 1.0
    mat = pd.DataFrame(arr, index=ORDER, columns=ORDER)
    return mat, pd.Series(ns_arr[np.triu_indices(len(ORDER), k=1)])


def text_colour(value: float) -> str:
    """White on dark cells, ink on light cells (by the rendered luminance)."""
    r, g, b, _a = CMAP(Normalize(-1.0, 1.0)(value))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.62 else S.INK


def build() -> tuple[Path, Path]:
    S.apply_style()
    plt.rcParams["savefig.bbox"] = "standard"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    mat, ns = load_matrix()
    print(f"matrix {mat.shape[0]} x {mat.shape[1]}: min {mat.to_numpy().min():+.3f}, "
          f"max {mat.to_numpy().max():+.3f}; pairwise n {int(ns.min()):,}-{int(ns.max()):,}")

    fig = plt.figure(figsize=FIG_SIZE_IN, dpi=DPI, facecolor=S.SURFACE)
    ax = fig.add_axes([HEAT_X0 / FIG_W_MM, HEAT_Y0 / FIG_H_MM,
                       HEAT / FIG_W_MM, HEAT / FIG_H_MM])

    norm = Normalize(-1.0, 1.0)
    ax.imshow(mat.to_numpy(), cmap=CMAP, norm=norm, interpolation="nearest",
              origin="upper", zorder=1)

    n = len(ORDER)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(ORDER, fontsize=7.0, color=S.INK)
    ax.set_yticklabels(ORDER, fontsize=7.0, color=S.INK)
    ax.set_xticks(np.arange(-0.5, n, 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1.0), minor=True)
    ax.grid(which="minor", color=S.SURFACE, linewidth=0.4, zorder=2)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0, pad=2.2)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # --- block separators (white, heavier than the cell grid) -----------------
    cut = 0
    for _name, size in BLOCKS[:-1]:
        cut += size
        ax.axhline(cut - 0.5, color=S.SURFACE, linewidth=1.8, zorder=3)
        ax.axvline(cut - 0.5, color=S.SURFACE, linewidth=1.8, zorder=3)

    # --- cell values ----------------------------------------------------------
    vals = mat.to_numpy()
    for i in range(n):
        for j in range(n):
            v = vals[i, j]
            label = f"{v:.2f}"
            if label == "-0.00":
                label = "0.00"
            ax.text(j, i, label, ha="center", va="center", fontsize=7.0,
                    color=text_colour(v), zorder=4)

    # --- dimension labels on both axes ---------------------------------------
    start = 0
    for name, size in BLOCKS:
        centre = start + (size - 1) / 2.0
        ax.annotate(name, xy=(centre, 0.0), xycoords=("data", "axes fraction"),
                    xytext=(0, -18.0), textcoords="offset points",
                    ha="center", va="center", fontsize=7.5, fontweight="bold",
                    color=S.INK, annotation_clip=False)
        ax.annotate(name, xy=(0.0, centre), xycoords=("axes fraction", "data"),
                    xytext=(-21.0, 0), textcoords="offset points",
                    ha="center", va="center", fontsize=7.5, fontweight="bold",
                    color=S.INK, rotation=90, annotation_clip=False)
        start += size

    # --- colour bar -----------------------------------------------------------
    cax = fig.add_axes([HEAT_X0 / FIG_W_MM, CBAR_Y / FIG_H_MM,
                        HEAT / FIG_W_MM, CBAR_H / FIG_H_MM])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=CMAP), cax=cax,
                      orientation="horizontal", ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
    cb.outline.set_linewidth(0.4)
    cb.outline.set_edgecolor(S.EDGE)
    cb.ax.tick_params(labelsize=7.0, length=2.0, width=0.5, color=S.INK_SOFT, pad=1.5)
    cb.ax.set_xticklabels(["\u22121", "\u22120.5", "0", "0.5", "1"])
    fig.text(HEAT_X0 / FIG_W_MM, (CBAR_Y + CBAR_H + 1.4) / FIG_H_MM, "Spearman rho",
             ha="left", va="bottom", fontsize=7.0, color=S.INK)

    fig.text(MARGIN_L / FIG_W_MM, NOTE_Y / FIG_H_MM, NOTE, ha="left", va="bottom",
             fontsize=7.0, style="italic", color=S.INK_SOFT)

    # --- geometry checks ------------------------------------------------------
    pos = ax.get_position()
    assert abs(pos.width * FIG_W_MM - HEAT) < 0.3
    assert abs(pos.height * FIG_H_MM - HEAT) < 0.3
    assert HEAT_X0 + HEAT <= FIG_W_MM - MARGIN_R + 1e-6
    fig.canvas.draw()

    fig.savefig(OUT_PNG, dpi=DPI, facecolor=S.SURFACE, bbox_inches=None)
    fig.savefig(OUT_PDF, facecolor=S.SURFACE, bbox_inches=None,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    report(OUT_PNG)
    print(f"{OUT_PDF.name}: vector PDF, {FIG_W_MM:.0f} x {FIG_H_MM:.0f} mm")
    return OUT_PNG, OUT_PDF


def report(path: Path) -> None:
    """Print and assert the pixel size of a saved figure."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        dpi = im.info.get("dpi", ("?", "?"))
    print(f"{path.name}: {w} x {h} px, dpi={dpi} ({w / DPI * 25.4:.1f} x "
          f"{h / DPI * 25.4:.1f} mm)")
    assert w >= FIG_W_MM / 25.4 * DPI, (
        f"PNG width {w} px is below {FIG_W_MM / 25.4 * DPI:.0f} px "
        f"({FIG_W_MM:.0f} mm at {DPI} dpi)")


if __name__ == "__main__":
    build()

