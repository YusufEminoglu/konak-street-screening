"""Figure 08 -- consequence benchmark and decision loss (T05c).

(a) map of the district street segments in the four benchmark x screening classes:
    ``both`` (benchmark-critical and screening-critical), ``benchmark only``,
    ``screening only`` and ``neither``; streets without ``HW`` or ``lc_dist`` are
    drawn in white-grey.
(b) hexbin (log cell counts) of the blockage proxy ``HW`` against the link
    criticality ``log10(1 + lc_dist)`` with the two district medians and the
    Spearman rho computed from the data.
(c) capture curves of the four screening strategies and of random selection
    against the budget ``k`` for the variant ``KE_ni`` and ``q = 10``.
(d) decision loss ``capture(S4) - capture(S3)`` for ``q = 10`` with the 95 %
    neighbourhood-block bootstrap intervals, full index and index without A3/B1.

Direction contract: a higher ``KE_ni`` means a *less* vulnerable street, so
"screening only" is the baseline Critical Axis (vulnerable and central).  The
benchmark is an internal consistency check, not an independent validation: HW and
lc_dist are inputs of the index (A3, B1 and the network measures), which is why
the class map, not the kappa, carries the message.

Run:  python scripts/build_figure_08_benchmark.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(HERE))

import figures_style as S  # noqa: E402
import p03_common as C  # noqa: E402

DPI = 400
FIG_W_MM = 190.0
FIG_H_MM = 150.0
FIG_W_PX = int(np.ceil(FIG_W_MM / 25.4 * DPI))
FIG_H_PX = int(np.ceil(FIG_H_MM / 25.4 * DPI))
FIG_SIZE_IN = (FIG_W_PX / DPI, FIG_H_PX / DPI)

BENCH_CSV = PAPER / "outputs" / "ph3_streets_benchmark.csv"
DL_CSV = PAPER / "outputs" / "tables" / "ph3_decision_loss.csv"
BOOT_CSV = PAPER / "outputs" / "tables" / "ph3_decision_loss_boot.csv"
AGREE_CSV = PAPER / "outputs" / "tables" / "ph3_benchmark_agreement.csv"
RES_JSON = PAPER / "outputs" / "ph3_results.json"
LAYERS = PAPER / "outputs" / "ph1_layers.gpkg"
FIG_DIR = PAPER / "figures" / "main"
OUT_PNG = FIG_DIR / "figure_08_benchmark.png"
OUT_PDF = FIG_DIR / "figure_08_benchmark.pdf"

KE = r"KE$_{\mathrm{ni}}$"

# --- map classes: draw order + stroke width (a second channel beside colour) ---
NODATA = ("no data", "#DCE3EA", 0.34)
CLASSES = [
    ("neither", S.COLOR_SLATE_LIGHT, 0.32),
    ("screening only", S.COLOR_TEAL, 0.48),
    ("benchmark only", S.COLOR_TERRACOTTA, 0.62),
    ("both", S.COLOR_CRIMSON, 0.80),
]
MAP_BACKDROP = "#F8FAFC"

# --- strategies (panel c) ------------------------------------------------------
STRATEGIES = [
    ("s1", "KE only", S.COLOR_CRIMSON, "o", "-"),
    ("s2", "centrality only", S.COLOR_TERRACOTTA, "s", (0, (4.0, 2.0))),
    ("s3", "composite", S.COLOR_TEAL, "^", (0, (6.0, 1.8, 1.2, 1.8))),
    ("s4", "two-axis", S.INK, "D", (0, (9.0, 2.0))),
    ("s0", "random", S.COLOR_SLATE, "x", (0, (1.2, 1.6))),
]
VARIANT_FULL = "KE_ni"
VARIANT_NO = "KE_ni_no_A3_B1"
Q_PRIMARY = 10

HEX_CMAP = LinearSegmentedColormap.from_list(
    "slate_ink", [S.COLOR_SLATE_LIGHT, S.COLOR_SLATE, S.INK], N=256)

# --- layout in millimetres (origin bottom left) --------------------------------
LEFT_X, COL_W = 12.0, 82.0
RIGHT_X, RIGHT_W = 112.0, 73.0
MAP_TOP = 145.5
LEG_H = 28.5
ROW2_Y0 = 9.0
TAG_PAD = 0.9


def add_axes(fig, rect):
    """Add an axes from a millimetre rectangle ``(x0, y0, w, h)``."""
    x0, y0, w, h = rect
    return fig.add_axes([x0 / FIG_W_MM, y0 / FIG_H_MM, w / FIG_W_MM, h / FIG_H_MM])


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_benchmark() -> tuple[pd.DataFrame, dict]:
    """Read the benchmark table, the agreement table and the results JSON."""
    bench = pd.read_csv(BENCH_CSV)
    assert bench["OBJECTID"].is_unique and len(bench) == 11772, len(bench)
    for col in ("HW", "lc_dist", "bench_critical", "quad_baseline"):
        assert col in bench.columns, col
    agree = pd.read_csv(AGREE_CSV)
    res = json.loads(RES_JSON.read_text(encoding="utf-8"))
    row = agree[agree["variant"] == VARIANT_FULL]
    assert len(row) == 1, len(row)
    row = row.iloc[0]
    assert int(row["n"]) == res["ph3_n_valid"] == 11737
    assert abs(row["kappa_critical"] - res["bench_ke_kappa"]) < 1e-6
    assert abs(row["pct_agreement"] - res["bench_ke_agreement_pct"]) < 1e-6
    core = _agreement(bench[bench["level"] == "core"])
    dist = _agreement(bench)
    # the district values recomputed here must reproduce the ph3 outputs
    assert dist["n"] == int(row["n"]), (dist["n"], row["n"])
    assert abs(dist["kappa"] - row["kappa_critical"]) < 1e-9, dist
    assert abs(dist["agree"] - row["pct_agreement"]) < 1e-9, dist
    return bench, dict(kappa=float(row["kappa_critical"]), agree=float(row["pct_agreement"]),
                       n=int(row["n"]), core=core)


def _agreement(frame: pd.DataFrame) -> dict:
    """Cohen's kappa and % agreement of benchmark-critical vs Critical Axis.

    Same rule as ph3: streets with both HW and link criticality; benchmark-critical
    = ``bench_critical``; screening-critical = baseline Critical Axis.
    """
    v = frame[frame["HW"].notna() & frame["lc_dist"].notna()]
    x = v["bench_critical"].astype(bool).to_numpy()
    y = v["quad_baseline"].eq("Critical Axis").to_numpy()
    po = float((x == y).mean())
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return dict(kappa=(po - pe) / (1 - pe), agree=100.0 * po, n=int(len(v)))


def classify(bench: pd.DataFrame) -> pd.Series:
    """Four benchmark x screening classes, plus ``no data`` for HW/lc NaN."""
    missing = bench["HW"].isna() | bench["lc_dist"].isna()
    crit = bench["bench_critical"].astype(bool).to_numpy()
    central = bench["quad_baseline"].eq("Critical Axis").to_numpy()
    # a street with a missing benchmark value can never be bench-critical (NaN
    # compares False), so the two conditions below are disjoint by construction
    assert not (crit & missing).any()
    cls = np.select(
        [crit & central, crit & ~central, ~crit & central],
        ["both", "benchmark only", "screening only"],
        default="neither",
    )
    cls = np.where(missing, "no data", cls)
    return pd.Series(cls, index=bench.index, name="cls")


def district_layers(bench: pd.DataFrame) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame,
                                                  np.ndarray]:
    """Street geometry joined to the class labels, plus the core backdrop."""
    streets_all = gpd.read_file(LAYERS, layer="streets")[["OBJECTID", "geometry", "core"]].copy()
    assert len(streets_all) == len(bench), (len(streets_all), len(bench))
    streets_all = streets_all.merge(bench[["OBJECTID", "cls"]], on="OBJECTID", how="left",
                            validate="one_to_one")
    assert streets_all["cls"].notna().all()

    mahalle = gpd.read_file(C.KONAK_GPKG, layer="mahalle")
    mahalle = mahalle.copy()
    mahalle["nbhd"] = mahalle["mahalle"].map(C.fold_name)
    cnames = set(C.core_names())
    mahalle = mahalle[mahalle["nbhd"].isin(cnames)].copy()
    assert len(mahalle) == 13, len(mahalle)

    streets = streets_all[streets_all["core"]].copy()

    b = np.array(mahalle.total_bounds, float)
    s = np.array(streets.total_bounds, float)
    bounds = np.array([min(b[0], s[0]), min(b[1], s[1]),
                       max(b[2], s[2]), max(b[3], s[3])], float)
    
    # Pad bounds to match aspect ratio 82.0 / 50.0 = 1.64 for pixel-perfect panel layout
    target_aspect = 82.0 / 50.0
    dx = bounds[2] - bounds[0]
    dy = bounds[3] - bounds[1]
    curr_aspect = dx / dy
    if curr_aspect < target_aspect:
        diff = dy * target_aspect - dx
        bounds[0] -= diff / 2
        bounds[2] += diff / 2
    else:
        diff = dx / target_aspect - dy
        bounds[1] -= diff / 2
        bounds[3] += diff / 2

    pad = 0.02 * np.array([bounds[2] - bounds[0], bounds[3] - bounds[1]] * 2)
    bounds = bounds + np.array([-pad[0], -pad[1], pad[0], pad[1]])
    dx = bounds[2] - bounds[0]
    dy = bounds[3] - bounds[1]
    diff = dy * target_aspect - dx
    bounds[0] -= diff / 2
    bounds[2] += diff / 2
    return streets, mahalle, bounds


def load_decision_loss() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Capture table (variant x q x k x strategy) and the bootstrap intervals."""
    dl = pd.read_csv(DL_CSV)
    assert set(dl["variant"]) == {VARIANT_FULL, VARIANT_NO}
    assert set(dl["strategy"]) == {"s0", "s1", "s2", "s3", "s4"}
    ks = sorted(dl["k"].unique())
    assert ks == list(range(25, 501, 25)), ks
    boot = pd.read_csv(BOOT_CSV)
    assert set(boot["variant"]) == {VARIANT_FULL, VARIANT_NO}
    assert sorted(boot["k"].unique()) == [100, 250, 500]
    assert (boot["q"] == Q_PRIMARY).all()
    return dl, boot


# ---------------------------------------------------------------------------
# (a) class map
# ---------------------------------------------------------------------------
def draw_map(ax: plt.Axes, streets: gpd.GeoDataFrame, mahalle: gpd.GeoDataFrame,
             bounds: np.ndarray) -> None:
    mahalle.plot(ax=ax, facecolor=MAP_BACKDROP, edgecolor="none", zorder=1)
    mahalle.dissolve().boundary.plot(ax=ax, color=S.EDGE, linewidth=0.35, zorder=2)

    nd = streets[streets["cls"] == NODATA[0]]
    nd.plot(ax=ax, color=NODATA[1], linewidth=NODATA[2], zorder=3, rasterized=True)
    for name, colour, lw in CLASSES:
        sub = streets[streets["cls"] == name]
        assert len(sub) > 0, name
        sub.plot(ax=ax, color=colour, linewidth=lw, zorder=4, rasterized=True)

    # every geopandas plot call re-applies autoscaling and axis labels
    S.set_clean_map_bounds(ax, tuple(bounds), pad=0.0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    assert np.allclose(ax.get_xlim(), (bounds[0], bounds[2]), rtol=1e-6)
    assert np.allclose(ax.get_ylim(), (bounds[1], bounds[3]), rtol=1e-6)


def draw_map_legend(fig, leg_y0: float, counts: dict[str, int],
                    agree: dict) -> tuple:
    """Unframed legend block under the map; returns its artists."""
    ax = add_axes(fig, (LEFT_X, leg_y0, COL_W, LEG_H))
    ax.set_xlim(0.0, COL_W)
    ax.set_ylim(0.0, LEG_H)
    ax.axis("off")

    artists = []
    rows = [("both", 0.0), ("benchmark only", 0.0), ("screening only", 0.0),
            ("neither", 50.0), ("no data", 50.0)]
    y = LEG_H - 1.8
    for name, xoff in rows:
        if name == "neither":
            y = LEG_H - 1.8
        if name == "no data":
            colour, lw = NODATA[1], NODATA[2]
        else:
            colour, lw = [(c, w) for n, c, w in CLASSES if n == name][0]
        y_line = y - 0.35
        ax.plot([xoff, xoff + 5.2], [y_line, y_line], color=colour,
                linewidth=max(lw * 2.4, 0.9), solid_capstyle="butt", zorder=3)
        artists.append(ax.text(xoff + 6.4, y_line, f"{name} (n = {counts[name]:,})",
                               fontsize=7.0, color=S.INK, va="center", ha="left"))
        y -= 3.1

    notes = [
        "benchmark-critical: HW and link criticality both at or above",
        "the district median (cut edges count as above)",
        "screening-critical: baseline Critical Axis (low " + KE + ")",
        "no data: HW or link criticality missing (grey)",
        f"agreement, core ({agree['core']['n']:,} streets with both values): "
        f"$\\kappa$ = {agree['core']['kappa']:.2f}, {agree['core']['agree']:.1f} %",
        f"agreement, district ({agree['n']:,} streets): "
        f"$\\kappa$ = {agree['kappa']:.2f}, {agree['agree']:.1f} %",
    ]
    y_note = LEG_H - 11.5
    for line in notes:
        artists.append(ax.text(0.0, y_note, line, fontsize=7.0, style="italic",
                               color=S.INK_SOFT, va="center", ha="left"))
        y_note -= 2.9
    return ax, artists


def draw_scale_bar(ax: plt.Axes, bounds: np.ndarray) -> None:
    """Four-block 2 km scale bar in the empty bay in the north-west of the map."""
    from matplotlib.patches import Rectangle

    pos = ax.get_position()
    w_mm = pos.width * FIG_W_MM
    h_mm = pos.height * FIG_H_MM
    dx = bounds[2] - bounds[0]
    dy = bounds[3] - bounds[1]
    m_per_mm_x = dx / w_mm
    m_per_mm_y = dy / h_mm

    total_m = 1000.0
    seg = total_m / 4.0
    x0 = bounds[0] + 0.04 * dx
    y0 = bounds[1] + 0.88 * dy
    bar_h = 1.05 * m_per_mm_y
    for i in range(4):
        ax.add_patch(Rectangle((x0 + i * seg, y0), seg, bar_h,
                               facecolor=S.INK if i % 2 == 0 else S.SURFACE,
                               edgecolor=S.INK, linewidth=0.55, zorder=45))
    for i, lab in ((0, "0"), (2, "0.5"), (4, "1 km")):
        ax.text(x0 + i * seg, y0 - 0.55 * m_per_mm_y, lab, ha="center", va="top",
                fontsize=7.0, color=S.INK, zorder=46)
    assert x0 + total_m <= bounds[2], "scale bar runs out of the map"


# ---------------------------------------------------------------------------
# (b) hexbin
# ---------------------------------------------------------------------------
def draw_hexbin(ax: plt.Axes, bench: pd.DataFrame, res: dict) -> tuple:
    """Hexbin of HW against log10(1 + lc_dist), log cell counts."""
    n_str = res["ph3_n_streets"]
    assert n_str == 11772, n_str
    hw = bench["HW"].to_numpy(float)
    lc = bench["lc_dist"].to_numpy(float)
    valid = ~np.isnan(hw) & ~np.isnan(lc)
    assert int(valid.sum()) == res["ph3_n_valid"], int(valid.sum())
    hw_p99 = float(np.percentile(hw[valid], 99))
    x = np.minimum(hw[valid], hw_p99)
    y = np.log10(1.0 + lc[valid])
    assert np.isfinite(x).all() and np.isfinite(y).all() and (y >= 0.0).all()

    med_hw = float(np.median(hw[valid]))
    med_lc = float(np.median(lc[valid]))
    rho = _spearman(hw[valid], lc[valid])

    x_top = hw_p99 * 1.02
    y_top = float(y.max()) * 1.03
    ax.set_xlim(0.0, x_top)
    ax.set_ylim(-0.05, y_top)
    hb = ax.hexbin(x, y, gridsize=55, cmap=HEX_CMAP, bins="log", mincnt=1,
                   linewidths=0.0, zorder=2)

    ax.axvline(med_hw, color=S.INK, linestyle=(0, (4.0, 3.0)), linewidth=0.8, zorder=5)
    ax.axhline(np.log10(1.0 + med_lc), color=S.INK, linestyle=(0, (4.0, 3.0)),
               linewidth=0.8, zorder=5)

    boxed = dict(facecolor=S.SURFACE, edgecolor="none", alpha=0.88, pad=1.3)
    t_rho = ax.text(0.985, 0.985,
                    f"Spearman $\\rho$ = {rho:.3f}\n(n = {len(x):,})",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.0,
                    color=S.INK, zorder=8, linespacing=1.3, bbox=boxed)
    t_v = ax.text(med_hw + 0.08, 0.955, f"median HW = {med_hw:.2f}",
                  transform=ax.get_xaxis_transform(), ha="left", va="top",
                  fontsize=7.0, color=S.INK, zorder=8, bbox=boxed)
    t_h = ax.text(0.985, np.log10(1.0 + med_lc) + 0.10,
                  f"median lc_dist = {med_lc:.0f} m",
                  transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                  fontsize=7.0, color=S.INK, zorder=8, bbox=boxed)

    ax.set_xlabel(f"blockage proxy HW (clipped at p99 = {hw_p99:.2f})",
                  fontsize=7.2, labelpad=2.5)
    ax.set_ylabel("log$_{10}$(1 + link criticality $lc_{dist}$ [m])",
                  fontsize=7.2, labelpad=2.5)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.tick_params(labelsize=7.0)
    ax.grid(False)
    return hb, (t_rho, t_v, t_h)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho on pairwise-complete observations (ranks + Pearson)."""
    ra = rankdata(a, method="average")
    rb = rankdata(b, method="average")
    return float(np.corrcoef(ra, rb)[0, 1])


def add_hex_colorbar(fig, hb) -> None:
    cax = add_axes(fig, (RIGHT_X, 81.6, 32.0, 2.3))
    cb = fig.colorbar(hb, cax=cax, orientation="horizontal")
    cb.ax.minorticks_off()
    vmax = float(np.asarray(hb.get_array()).max())
    ticks = [t for t in (1, 10, 100, 1000) if t <= vmax]
    cb.set_ticks(ticks)
    cb.ax.set_xticklabels([f"{t:,}" for t in ticks])
    cb.ax.tick_params(labelsize=7.0, length=1.6, width=0.5, pad=1.4)
    cb.outline.set_linewidth(0.4)
    cb.outline.set_edgecolor(S.EDGE)
    fig.text((RIGHT_X + 35.0) / FIG_W_MM, 82.75 / FIG_H_MM,
             "streets per cell\n(log scale)", ha="left", va="center",
             fontsize=7.0, color=S.INK_SOFT, linespacing=1.3)


# ---------------------------------------------------------------------------
# (c) capture curves
# ---------------------------------------------------------------------------
def draw_capture(ax: plt.Axes, dl: pd.DataFrame, res: dict) -> list:
    sub = dl[(dl["variant"] == VARIANT_FULL) & (dl["q"] == Q_PRIMARY)]
    piv = sub.pivot(index="k", columns="strategy", values="capture") * 100.0
    ks = piv.index.to_numpy(float)
    assert list(piv.columns) == ["s0", "s1", "s2", "s3", "s4"]
    assert list(ks) == list(range(25, 501, 25))

    # the stored capture at the three headline budgets must match the JSON
    for k in (100, 250, 500):
        for tag in ("s1", "s2", "s3", "s4"):
            stored = float(piv.loc[k, tag]) / 100.0
            assert abs(stored - res[f"dl_ke_q10_k{k}_cap_{tag}"]) < 1e-6

    xlim = (0.0, 720.0)
    ax.set_xlim(*xlim)
    ax.set_ylim(0.0, 13.6)
    ends = []
    for tag, label, colour, marker, ls in STRATEGIES:
        y = piv[tag].to_numpy(float)
        ax.plot(ks, y, color=colour, linestyle=ls, linewidth=1.05, marker=marker,
                markersize=2.9, markevery=2, markeredgewidth=0.7,
                markerfacecolor=colour if marker != "x" else "none",
                zorder=4, clip_on=False)
        ends.append([label, float(y[-1]), colour])

    # direct end labels, spread vertically so that they cannot touch (7 pt floor)
    span = 13.6
    min_gap = 0.072 * span
    ends.sort(key=lambda r: -r[1])
    placed = []
    prev = None
    for row in ends:
        y = row[1] if prev is None else min(row[1], prev - min_gap)
        placed.append(row + [y])
        prev = y
    labels = []
    for label, y_end, colour, y_lab in placed:
        labels.append(ax.annotate(
            label, xy=(ks[-1] + 4.0, y_end), xycoords="data",
            xytext=(ks[-1] + 22.0, y_lab), textcoords="data",
            ha="left", va="center", fontsize=7.0, color=colour,
            zorder=6,
            arrowprops=dict(arrowstyle="-", color=colour, linewidth=0.45,
                            shrinkA=0.5, shrinkB=0.5)))

    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.set_yticks([0, 3, 6, 9, 12])
    ax.tick_params(labelsize=7.0)
    ax.grid(axis="y", color=S.GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("budget k (streets inspected)", fontsize=7.2, labelpad=2.5)
    ax.set_ylabel("benchmark-critical streets captured (%)", fontsize=7.2,
                  labelpad=2.5)

    n_b = int(round(Q_PRIMARY / 100.0 * res["ph3_n_valid"]))
    t_note = ax.text(0.015, 0.975,
                     f"|B$_{{{Q_PRIMARY}}}$| = {n_b:,} benchmark-critical streets "
                     f"(Q{Q_PRIMARY} of {res['ph3_n_valid']:,})",
                     transform=ax.transAxes, ha="left", va="top",
                     fontsize=7.0, color=S.INK_SOFT)
    return [t_note] + labels


# ---------------------------------------------------------------------------
# (d) decision loss
# ---------------------------------------------------------------------------
def draw_loss(ax: plt.Axes, dl: pd.DataFrame, boot: pd.DataFrame) -> tuple:
    styles = {
        VARIANT_FULL: dict(label="full index (" + KE + ")", colour=S.INK,
                           marker="o", ls="-", filled=True),
        VARIANT_NO: dict(label="without A3 and B1", colour=S.COLOR_TERRACOTTA,
                         marker="s", ls=(0, (4.0, 2.2)), filled=False),
    }
    ax.axhline(0.0, color=S.INK_SOFT, linestyle=(0, (4.0, 3.0)), linewidth=0.7,
               zorder=1)

    for variant, st in styles.items():
        sub = dl[(dl["variant"] == variant) & (dl["q"] == Q_PRIMARY)]
        piv = sub.pivot(index="k", columns="strategy", values="capture") * 100.0
        ks = piv.index.to_numpy(float)
        loss = (piv["s4"] - piv["s3"]).to_numpy(float)

        b = boot[boot["variant"] == variant].sort_values("k")
        assert (b["k"].to_numpy() == np.array([100, 250, 500])).all()
        lo = b["loss_lo"].to_numpy(float) * 100.0
        hi = b["loss_hi"].to_numpy(float) * 100.0
        mean = b["loss_mean"].to_numpy(float) * 100.0
        at = np.isin(ks, b["k"].to_numpy())
        assert np.allclose(loss[at], mean, atol=1e-6), (loss[at], mean)

        ax.errorbar(ks[at], loss[at], yerr=np.vstack([loss[at] - lo, hi - loss[at]]),
                    fmt="none", ecolor=st["colour"], elinewidth=0.7,
                    capsize=1.6, capthick=0.7, zorder=3)
        ax.plot(ks, loss, color=st["colour"], linestyle=st["ls"], linewidth=1.0,
                marker=st["marker"], markersize=2.9, markevery=2,
                markeredgewidth=0.8, markeredgecolor=st["colour"],
                markerfacecolor=st["colour"] if st["filled"] else "none",
                zorder=4)

    ax.set_xlim(0.0, 720.0)
    ax.set_ylim(-2.0, 2.15)
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax.tick_params(labelsize=7.0)
    ax.grid(axis="y", color=S.GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("budget k (streets inspected)", fontsize=7.2, labelpad=2.5)
    ax.set_ylabel("decision loss: capture S4 $-$ S3\n(percentage points)",
                  fontsize=7.2, labelpad=2.5)

    t_pos = ax.text(0.015, 0.985,
                    "positive: two-axis captures more\nbenchmark-critical streets",
                    transform=ax.transAxes, ha="left", va="top", fontsize=7.0,
                    color=S.INK, linespacing=1.3,
                    bbox=dict(facecolor=S.SURFACE, edgecolor="none", alpha=0.9,
                              pad=1.3), zorder=8)
    ax.text(0.985, 0.985, f"q = {Q_PRIMARY}", transform=ax.transAxes, ha="right",
            va="top", fontsize=7.0, color=S.INK_SOFT, zorder=8)

    handles = [
        Line2D([0], [0], color=st["colour"], linestyle=st["ls"], linewidth=1.0,
               marker=st["marker"], markersize=2.9, markeredgewidth=0.8,
               markeredgecolor=st["colour"],
               markerfacecolor=st["colour"] if st["filled"] else "none",
               label=st["label"])
        for st in styles.values()
    ]
    handles.append(Line2D([0], [0], color=S.INK_SOFT, linestyle="none", marker="|",
                          markersize=6.0, markeredgewidth=0.7,
                          label="95 % bootstrap interval"))
    leg = ax.legend(handles=handles, loc="lower left", fontsize=7.0,
                    handlelength=1.5, labelspacing=0.28, borderaxespad=0.25,
                    frameon=False)
    for t in leg.get_texts():
        t.set_color(S.INK)
    return leg, t_pos


# ---------------------------------------------------------------------------
# Layout helpers and checks
# ---------------------------------------------------------------------------
def compute_layout(bounds: np.ndarray) -> dict:
    """Derive the four axes rectangles from the map aspect ratio."""
    aspect = (bounds[2] - bounds[0]) / (bounds[3] - bounds[1])
    map_h = COL_W / aspect
    map_y0 = MAP_TOP - map_h
    leg_y0 = map_y0 - 1.5 - LEG_H
    row2_top = leg_y0 - 4.6
    rects = {
        "a": (LEFT_X, map_y0, COL_W, map_h),
        "leg": (LEFT_X, leg_y0, COL_W, LEG_H),
        "b": (RIGHT_X, map_y0, RIGHT_W, MAP_TOP - map_y0),
        "c": (LEFT_X, ROW2_Y0, COL_W, row2_top - ROW2_Y0),
        "d": (RIGHT_X, ROW2_Y0, RIGHT_W, row2_top - ROW2_Y0),
    }
    return rects


def figure_tag(fig, x_mm: float, y_mm: float, letter: str) -> None:
    fig.text(x_mm / FIG_W_MM, y_mm / FIG_H_MM, f"({letter})", ha="left", va="bottom",
             fontsize=8.5, fontweight="bold", color=S.INK)


def axis_texts(axes) -> list:
    """Axis labels and major tick labels of the given axes (clipping check)."""
    out = []
    for ax in axes:
        out.extend([ax.xaxis.label, ax.yaxis.label])
        out.extend(ax.get_xticklabels())
        out.extend(ax.get_yticklabels())
    return out


def check_inside(fig, artists, label: str) -> None:
    """Assert that every text artist is inside the figure and not clipped."""
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    fig_bb = fig.bbox
    for a in artists:
        bb = a.get_window_extent(ren)
        if not (bb.x0 >= fig_bb.x0 - 0.5 and bb.x1 <= fig_bb.x1 + 0.5
                and bb.y0 >= fig_bb.y0 - 0.5 and bb.y1 <= fig_bb.y1 + 0.5):
            raise AssertionError(f"{label}: {a.get_text()!r} runs outside the canvas")
    print(f"{label}: {len(artists)} labels inside the canvas")


def check_no_overlap(fig, artists, label: str) -> None:
    """Assert that no two text artists in ``artists`` overlap."""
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


def report(path: Path) -> None:
    """Print and assert the pixel size of the saved figure."""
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

    bench, agree = load_benchmark()
    bench["cls"] = classify(bench)
    streets, mahalle, bounds = district_layers(bench)
    counts = streets["cls"].value_counts().to_dict()
    for k, _c, _w in CLASSES:
        counts.setdefault(k, 0)
    counts.setdefault("no data", 0)
    dl, boot = load_decision_loss()
    res = json.loads(RES_JSON.read_text(encoding="utf-8"))

    print("class counts: " + ", ".join(f"{k} {counts[k]:,}" for k, _c, _w in CLASSES)
          + f", no data {counts['no data']:,}")
    print(f"benchmark agreement: kappa = {agree['kappa']:.3f}, "
          f"{agree['agree']:.2f} % agreement on n = {agree['n']:,}")

    rects = compute_layout(bounds)
    print("axes (mm): " + "; ".join(
        f"{k} {x0:.1f},{y0:.1f} {w:.1f}x{h:.1f}" for k, (x0, y0, w, h) in rects.items()))

    fig = plt.figure(figsize=FIG_SIZE_IN, dpi=DPI, facecolor=S.SURFACE)
    ax_a = add_axes(fig, rects["a"])
    ax_b = add_axes(fig, rects["b"])
    ax_c = add_axes(fig, rects["c"])
    ax_d = add_axes(fig, rects["d"])

    draw_map(ax_a, streets, mahalle, bounds)
    draw_scale_bar(ax_a, bounds)
    _leg_ax, leg_texts = draw_map_legend(fig, rects["leg"][1], counts, agree)

    hb, hex_texts = draw_hexbin(ax_b, bench, res)
    add_hex_colorbar(fig, hb)

    cap_texts = draw_capture(ax_c, dl, res)
    loss_leg, loss_text = draw_loss(ax_d, dl, boot)

    figure_tag(fig, LEFT_X, rects["a"][1] + rects["a"][3] + TAG_PAD, "a")
    fig.text((LEFT_X + 7.0) / FIG_W_MM, (rects["a"][1] + rects["a"][3] + TAG_PAD) / FIG_H_MM,
             f"core only: {int(sum(counts.values())):,} street segments "
             "(district thresholds)",
             ha="left", va="bottom", fontsize=7.0, color=S.INK_SOFT)
    figure_tag(fig, RIGHT_X, rects["b"][1] + rects["b"][3] + TAG_PAD, "b")
    figure_tag(fig, LEFT_X, rects["c"][1] + rects["c"][3] + TAG_PAD, "c")
    figure_tag(fig, RIGHT_X, rects["d"][1] + rects["d"][3] + TAG_PAD, "d")

    fig.canvas.draw()
    check_axes_inside(fig, (ax_a, ax_b, ax_c, ax_d), "axes")
    check_no_overlap(fig, hex_texts, "(b) annotations")
    check_no_overlap(fig, cap_texts, "(c) annotations")
    check_inside(fig, list(leg_texts) + list(hex_texts) + list(cap_texts)
                 + [loss_text, loss_leg.get_texts()[0]], "all labels")
    check_inside(fig, axis_texts((ax_a, ax_b, ax_c, ax_d)), "axis labels")
    _check_legend_block(fig, leg_texts)

    fig.savefig(OUT_PNG, dpi=DPI, facecolor=S.SURFACE, bbox_inches=None)
    fig.savefig(OUT_PDF, facecolor=S.SURFACE, bbox_inches=None,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    report(OUT_PNG)
    print(f"{OUT_PDF.name}: vector PDF, {FIG_W_MM:.0f} x {FIG_H_MM:.0f} mm")
    return OUT_PNG, OUT_PDF


def _check_legend_block(fig, texts) -> None:
    """The two legend columns must not run into each other, nor the notes."""
    left = [t for t in texts if abs(t.get_position()[0] - 6.4) < 0.01]
    right = [t for t in texts if abs(t.get_position()[0] - 56.4) < 0.01]
    assert len(left) == 3 and len(right) == 2, (len(left), len(right))
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    worst = max(t.get_window_extent(ren).x1 for t in left)
    first = min(t.get_window_extent(ren).x0 for t in right)
    print(f"(a) legend columns: {len(left)} + {len(right)} entries, "
          f"gap {first - worst:.1f} px")
    assert first - worst > 6.0, "legend columns collide"
    check_no_overlap(fig, texts, "(a) legend")


if __name__ == "__main__":
    build()
