"""Figure 7 (Natural Hazards manuscript): emergency-access test.

(a) Share of the expected loss of access to hospitals and fire stations (capped 10 km, combined)
    averted versus the protected budget k, one panel per failure model, five highlighted lists and
    the 95% band of 200 random lists; lists are labelled directly at the line ends.
(b) Share averted at k = 500 with 95% CRN bootstrap intervals, all four models side by side.

All numbers are read from outputs/rev2/w9_curves.csv (which replays common random numbers).
Output: figures/nh/fig07_access.png (600 dpi) and .pdf.

Run:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts/rev2/fig_nh_07_access.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fig_nh_supp_common as C  # noqa: E402

MODELS = [
    ("B_ke", "Index-driven failures"),
    ("B_haz", "Ground-driven failures"),
    ("B_mix", "Mixed failures"),
    ("B_emp", "Empirical failures (2020 damage)"),
]
SUBS = {
    "B_ke": r"$p_e \propto p_v$",
    "B_haz": "Relative risk 1 : 2 : 4 by H",
    "B_mix": "Geometric mean of index and ground",
    "B_emp": "Logistic fit to 2020 MOD+ damage",
}
SHORT_TITLES = {
    "B_ke": "Index-driven",
    "B_haz": "Ground-driven",
    "B_mix": "Mixed",
    "B_emp": "Empirical (2020)",
}
LISTS = [  # name, label, colour, style, lw
    ("C_nain_400", r"NAIN$_{400}$", C.PLUM, "-", 1.5),
    ("G_nach_800", r"NACH$_{800}$ + ground", C.PINE, "-", 1.5),
    ("C_nach_800", r"NACH$_{800}$ (L3)", C.NAVY, "-", 1.35),
    ("L1_twoaxis", "Two-axis (L1)", C.BRICK, "-", 1.35),
    ("L2_composite", "Composite (L2)", C.OCHRE, (0, (3, 1.5)), 1.25),
]
COL = "averted_capped10km_loss_m_share_pct"


def load() -> pd.DataFrame:
    d = pd.read_csv(C.OUT_REV2 / "w9_curves.csv")
    d = d[(d.scenario == "B_protection") & (d.origin_scope == "district") & (d.destination == "combined")]
    return d


def _solve_nonoverlap(y0s: np.ndarray, ymin: float, ymax: float, min_gap: float) -> np.ndarray:
    """Find closest non-overlapping vertical positions to sorted `y0s` within [ymin, ymax]."""
    n = len(y0s)
    if n <= 1:
        return np.clip(y0s.copy(), ymin, ymax)
    max_feasible_gap = (ymax - ymin) / max(n - 1, 1) * 0.98
    gap = min(min_gap, max_feasible_gap)

    # Shift to transformed variable z_i = y_i - i * gap, then isotonic regression (PAVA)
    z = y0s - np.arange(n, dtype=float) * gap
    z_lo = ymin
    z_hi = ymax - (n - 1) * gap

    # Pool Adjacent Violators Algorithm (exact L2 projection onto monotone non-decreasing)
    blocks: list[list[float]] = []  # [sum_val, count]
    for val in z:
        blocks.append([float(val), 1])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            blocks[-1][0] += b2[0]
            blocks[-1][1] += b2[1]

    z_opt = np.empty(n, dtype=float)
    pos = 0
    for s_val, cnt in blocks:
        mean_v = float(np.clip(s_val / cnt, z_lo, z_hi))
        z_opt[pos : pos + cnt] = mean_v
        pos += cnt

    return z_opt + np.arange(n, dtype=float) * gap


def end_labels(
    ax: plt.Axes,
    items: list[tuple[float, str, str]],
    x_end: float,
    ymin: float,
    ymax: float,
    panel_h_mm: float,
    min_gap_mm: float = 3.5,
) -> None:
    """Place non-overlapping direct labels at line ends with crisp leader ticks."""
    items_sorted = sorted(items, key=lambda t: t[0])
    y0s = np.array([t[0] for t in items_sorted], dtype=float)
    y_span = ymax - ymin
    min_gap = y_span * (min_gap_mm / panel_h_mm)
    ys = _solve_nonoverlap(y0s, ymin + 0.03 * y_span, ymax - 0.02 * y_span, min_gap)

    for (y0, lab, col), y in zip(items_sorted, ys):
        need_leader = abs(y - y0) > 0.012 * y_span
        ax.annotate(
            lab,
            xy=(x_end + 0.08, y0),
            xytext=(x_end + 0.42, y),
            textcoords="data",
            fontsize=C.FS_ANNOT,
            color=col,
            va="center",
            ha="left",
            fontweight="bold",
            annotation_clip=False,
            arrowprops=(
                dict(arrowstyle="-", color=col, lw=0.45, alpha=0.80, shrinkA=0, shrinkB=0)
                if need_leader
                else None
            ),
        )


def build() -> dict:
    C.configure_style()
    d = load()
    E = 11772

    # -----------------------------------------------------------------------
    # Exact mm-based layout (174 mm wide, 3 mm outer margins)
    # -----------------------------------------------------------------------
    # Section (b): 1x4 equal panels at bottom
    y_b = 11.0
    h_b = 40.0
    top_b = y_b + h_b                      # 51.0 mm
    b_x0 = 32.0                            # room for list names in [3.0, 31.0]
    b_right = C.FULL_W_MM - C.MARGIN_MM    # 171.0 mm
    b_gap = C.GUTTER_X_MM                  # 7.0 mm
    b_w = (b_right - b_x0 - 3 * b_gap) / 4.0  # 29.5 mm each

    # Section (b) title baseline above sub-panel titles
    b_title_top = top_b + 6.5              # 57.5 mm (title top ~ 64.5 mm)

    # Section (a): 2x2 identical curve panels
    h_a = 38.0
    w_a = 48.5                             # identical width for all 4 curve panels
    a_x0_col0 = 13.0                       # room for y-label + ticks in [3.0, 13.0]; right = 61.5 mm
    a_x0_col1 = 96.0                       # end-labels in [62.5, 88.0], gutter + y-ticks in [88.0, 96.0]
                                           # col1 right = 144.5 mm; end-labels in [145.5, 171.0]

    y_a_row1 = b_title_top + C.TITLE_BLOCK_MM + 12.5   # 77.5 mm (room for x-label of row 2)
    y_a_row0 = y_a_row1 + h_a + 13.5                   # 129.0 mm (room for model title+sub above row 2)
    top_a_row0 = y_a_row0 + h_a                        # 167.0 mm

    a_title_top = top_a_row0 + 7.5                     # 174.5 mm (room for row 1 model title+sub)
    fig_h = a_title_top + C.TITLE_BLOCK_MM + C.MARGIN_MM  # 185.0 mm

    fig = C.new_figure(h_mm=fig_h, w_mm=C.FULL_W_MM)

    # -----------------------------------------------------------------------
    # Panel (a): 2x2 budget curves with direct end labels
    # -----------------------------------------------------------------------
    a_coords = [
        (a_x0_col0, y_a_row0),
        (a_x0_col1, y_a_row0),
        (a_x0_col0, y_a_row1),
        (a_x0_col1, y_a_row1),
    ]
    ax_a0 = None
    for i, (m, title) in enumerate(MODELS):
        ax_x, ax_y = a_coords[i]
        ax = C.add_axes_mm(fig, ax_x, ax_y, w_a, h_a)
        if i == 0:
            ax_a0 = ax

        dm = d[d.failure_model == m]
        r = dm[dm.list_name == "L6_random"].sort_values("k")
        x = 100.0 * r.k / E
        ax.fill_between(
            x, r[f"{COL[:-4]}_lo95"], r[f"{COL[:-4]}_hi95"],
            color=C.RAND_FILL, alpha=0.75, lw=0, zorder=1,
        )
        ax.plot(x, r[COL], color=C.RAND_LINE, ls=":", lw=1.0, zorder=2)

        ymax = 0.0
        items: list[tuple[float, str, str]] = []
        for name, lab, col, ls, lw in LISTS:
            s = dm[dm.list_name == name].sort_values("k")
            assert len(s) == 5, (m, name, len(s))
            xs = 100.0 * s.k / E
            ax.plot(
                xs, s[COL], color=col, ls=ls, lw=lw,
                marker="o", ms=2.4, mec="white", mew=0.4, zorder=4,
            )
            ymax = max(ymax, float(s[COL].max()), float(r[f"{COL[:-4]}_hi95"].max()))
            items.append((float(s[COL].iloc[-1]), lab, col))
        items.append((float(r[COL].iloc[-1]), "Random", C.RAND_LINE))

        top = ymax * 1.12
        ax.set_ylim(0.0, top)
        ax.set_xlim(0.0, 10.2)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.tick_params(labelsize=C.FS_TICK, colors=C.INK)
        ax.grid(True, color=C.GRID, linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)

        ax.axvline(100.0 * 500.0 / E, color=C.SOFT, lw=0.55, ls=(0, (1.5, 2)), zorder=1)
        if i == 0:
            ax.text(
                100.0 * 500.0 / E + 0.22, top * 0.95, "k = 500",
                fontsize=C.FS_ANNOT, color=C.SOFT, va="top", ha="left",
            )

        end_labels(ax, items, 10.0, 0.0, top, panel_h_mm=h_a, min_gap_mm=3.55)

        # Crisp model sub-header & formula/subtitle aligned to panel left edge
        ax_top_mm = ax_y + h_a
        fig.text(
            C.mm_to_fx(fig, ax_x), C.mm_to_fy(fig, ax_top_mm + 3.65),
            title, fontsize=7.2, fontweight="bold", color=C.INK, ha="left", va="bottom",
        )
        fig.text(
            C.mm_to_fx(fig, ax_x), C.mm_to_fy(fig, ax_top_mm + 0.95),
            SUBS[m], fontsize=C.FS_ANNOT, color=C.SOFT, ha="left", va="bottom",
        )

        if i % 2 == 0:
            ax.set_ylabel("Loss averted (%)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.2)
        if i >= 2:
            ax.set_xlabel("Protected streets k (% of network)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.5)

    C.panel_title(
        fig, ax_a0, "a", "Access loss averted by the protected streets",
        sub="Expected loss of access to 37 hospitals and 4 fire stations (capped 10 km), "
            "share averted (%) vs. budget; grey: 95% band of 200 random lists",
        x_mm=C.MARGIN_MM, top_mm=a_title_top,
    )

    # -----------------------------------------------------------------------
    # Panel (b): k = 500 dot-interval across all 4 failure models
    # -----------------------------------------------------------------------
    order = LISTS + [
        ("L8_threeaxis_comp", "Three-axis (L8)", C.INK, "-", 1.2),
        ("C_betweenness_800", r"Betweenness$_{800}$", C.DENSITY_BLUE, "-", 1.2),
    ]
    order = [order[0], order[1], order[2], order[5], order[4], order[3], order[6]]

    xtick_map = {
        "B_ke": ([0, 5, 10], 13.0),
        "B_haz": ([0, 20, 40], 45.0),
        "B_mix": ([0, 5, 10, 15], 17.5),
        "B_emp": ([0, 10, 20], 24.5),
    }

    ax_b0 = None
    for j, (m, _title) in enumerate(MODELS):
        bx = b_x0 + j * (b_w + b_gap)
        ax = C.add_axes_mm(fig, bx, y_b, b_w, h_b)
        if j == 0:
            ax_b0 = ax

        dm = d[(d.failure_model == m) & (d.k == 500)]
        rnd = float(dm[dm.list_name == "L6_random"][COL].iloc[0])

        for yi, (name, lab, col, _, _) in enumerate(order):
            row = dm[dm.list_name == name].iloc[0]
            y = len(order) - 1 - yi
            ax.plot(
                [row[f"{COL[:-4]}_lo95"], row[f"{COL[:-4]}_hi95"]], [y, y],
                color=col, lw=1.4, solid_capstyle="round", zorder=3,
            )
            ax.scatter(row[COL], y, s=18, color=col, edgecolor="white", lw=0.5, zorder=4)

        ax.axvline(rnd, color=C.RAND_LINE, ls=":", lw=0.95, zorder=1)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_yticks(range(len(order)))
        if j == 0:
            ax.set_yticklabels([o[1] for o in order][::-1], fontsize=C.FS_TICK, color=C.INK)
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0, pad=3.0)

        ticks_j, xmax_j = xtick_map[m]
        hi_data = max(float(dm[f"{COL[:-4]}_hi95"].max()), rnd)
        ax.set_xlim(0.0, max(xmax_j, hi_data * 1.08))
        ax.set_xticks(ticks_j)
        ax.tick_params(axis="x", labelsize=C.FS_TICK, colors=C.INK)
        ax.grid(True, axis="x", color=C.GRID, linewidth=0.45, zorder=0)
        ax.grid(False, axis="y")
        ax.set_axisbelow(True)
        ax.set_xlabel("Averted (%)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.2)

        fig.text(
            C.mm_to_fx(fig, bx + b_w / 2.0), C.mm_to_fy(fig, top_b + 1.3),
            SHORT_TITLES[m], fontsize=7.0, fontweight="bold", color=C.INK,
            ha="center", va="bottom",
        )

    C.panel_title(
        fig, ax_b0, "b", "Share averted at k = 500 (4.2% of streets) with 95% intervals",
        sub="Common random numbers across lists (200 failure draws, 2,000 bootstrap resamples); "
            "dotted line: mean of random lists",
        x_mm=C.MARGIN_MM, top_mm=b_title_top,
    )

    return C.save_nh_figure(fig, C.FIG_MAIN / "fig07_access")


if __name__ == "__main__":
    build()
