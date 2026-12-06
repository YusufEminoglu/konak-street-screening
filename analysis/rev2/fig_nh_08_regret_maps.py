"""Figure 8 (Natural Hazards manuscript): robustness across failure models and where the lists protect.

(a) Heat-table of all 25 distinct lists x 4 failure models: share of access loss averted at k = 500
    (combined, capped 10 km) and the maximum regret across the models; rows grouped by list family
    and ordered by maximum regret within each group. Values: outputs/rev2/w9_results.json
    (union_regret, combined/cap/500).
(b)-(d) The 500 streets selected by the two-axis list (L1), local angular integration (NAIN400) and
    NACH800 combined with ground conditions, coloured by ground-condition class H. Selections are
    rebuilt with the same ordering and tie-breaking rules as scripts/rev2/w4_access2.py (L1: Critical
    Axis streets by t = min(pv, pi), stable) and w9_centrality.py (C_/G_ lists: descending score, ties by
    OBJECTID); the reconstructed top-500 sets are checked against summary counts in w9_results.json.
Output: figures/nh/fig08_regret_maps.png (600 dpi) and .pdf.

Run:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts/rev2/fig_nh_08_regret_maps.py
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
from matplotlib.patches import Rectangle  # noqa: E402
from scipy import stats  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fig_nh_supp_common as C  # noqa: E402

K = 500
MODELS = ["B_ke", "B_haz", "B_mix", "B_emp"]
MODEL_LAB = ["Index", "Ground", "Mixed", "Empirical"]
GROUPS = [
    ("Angular centrality", ["C_nain_400", "C_nain_800", "C_nach_800", "C_nach_400", "C_nain_n", "C_nach_n"]),
    ("Angular + ground", ["G_nach_800", "G_nach_n"]),
    ("Metric/density + ground", ["G_betweenness_800", "G_harmonic_800", "G_gravity_bina_800"]),
    ("Index-based", [
        "L8_threeaxis_comp", "L7_haz_ca", "L5_tier5_8", "L4_vuln", "L2_composite", "L1_twoaxis",
        "L9_consensus_ca", "L5_robust9",
    ]),
    ("Metric/density centrality", [
        "C_betweenness_800", "C_betweenness_400", "C_reach_bina_800",
        "C_gravity_bina_800", "C_harmonic_800", "C_harmonic_400",
    ]),
]
LABEL = {
    "C_nain_400": r"NAIN$_{400}$",
    "C_nain_800": r"NAIN$_{800}$",
    "C_nach_800": r"NACH$_{800}$ (L3)",
    "C_nach_400": r"NACH$_{400}$",
    "C_nain_n": r"NAIN$_{n}$",
    "C_nach_n": r"NACH$_{n}$",
    "G_nach_800": r"NACH$_{800}$ + ground",
    "G_nach_n": r"NACH$_{n}$ + ground",
    "G_betweenness_800": r"Betweenness$_{800}$ + ground",
    "G_harmonic_800": r"Harmonic$_{800}$ + ground",
    "G_gravity_bina_800": r"Gravity$_{800}$ + ground",
    "L8_threeaxis_comp": "Three-axis composite (L8)",
    "L7_haz_ca": "Hazard-conditioned CA (L7)",
    "L5_tier5_8": "Moderate CA tier (L5)",
    "L4_vuln": "Vulnerability only (L4)",
    "L2_composite": "Composite (L2)",
    "L1_twoaxis": "Two-axis (L1)",
    "L9_consensus_ca": "Consensus CA (L9)",
    "L5_robust9": "Robust CA tier (L5)",
    "C_betweenness_800": r"Betweenness$_{800}$",
    "C_betweenness_400": r"Betweenness$_{400}$",
    "C_reach_bina_800": r"Reach$_{800}$",
    "C_gravity_bina_800": r"Gravity$_{800}$",
    "C_harmonic_800": r"Harmonic$_{800}$",
    "C_harmonic_400": r"Harmonic$_{400}$",
}
GROUP_COL = {
    "Angular centrality": C.NAVY,
    "Angular + ground": C.PINE,
    "Metric/density + ground": C.DENSITY_BLUE,
    "Index-based": C.BRICK,
    "Metric/density centrality": C.DENSITY_BLUE,
}


def _is_dark(rgba: tuple[float, float, float, float]) -> bool:
    r, g, b = rgba[:3]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return lum < 0.42


def regret_table() -> tuple[pd.DataFrame, dict]:
    j = C.load_json(C.OUT_REV2 / "w9_results.json")
    blk = j["union_regret"]["by_dest_metric_k"]["combined"]["cap"][str(K)]
    rows = []
    for r in blk["ranked_det_lists"]:
        name = r["list"]
        rows.append({
            "list": name,
            **{m: r["shares_pct"][m] for m in MODELS},
            "max_regret": r["max_regret_pp"],
            "rank": r["rank"],
        })
    df = pd.DataFrame(rows).set_index("list")
    if df["max_regret"].isna().any():
        best = df[MODELS].max()
        df["max_regret"] = (best - df[MODELS]).max(axis=1)
    rnd = blk.get("random_reference") or blk.get("L6_random")
    return df, {"block": blk, "random": rnd}


def selections() -> dict[str, np.ndarray]:
    strs = pd.read_csv(C.OUT / "ph1_streets.csv")
    ph2 = pd.read_csv(C.OUT / "ph2_streets_quadrants.csv")
    haz = pd.read_csv(C.OUT_REV2 / "w2_streets_hazard.csv")
    assert (strs.OBJECTID.values == ph2.OBJECTID.values).all() and (strs.OBJECTID.values == haz.OBJECTID.values).all()
    E = len(strs)
    oids = strs.OBJECTID.to_numpy(np.int64)
    ca = (ph2.quad_baseline == "Critical Axis").to_numpy()
    two = ph2.twoaxis.to_numpy(float)
    idx = np.where(ca)[0]
    l1 = idx[np.argsort(-two[idx], kind="stable")][:K]
    nain = strs.nain_400.to_numpy(float)
    c_nain = np.lexsort((oids, -nain))[:K]
    ph = stats.rankdata(haz.H.to_numpy(int), method="average") / E
    pi = stats.rankdata(strs.nach_800.to_numpy(float), method="average") / E
    g_nach = np.lexsort((oids, -0.5 * (pi + ph)))[:K]
    return {
        "L1_twoaxis": l1,
        "C_nain_400": c_nain,
        "G_nach_800": g_nach,
        "H": haz.H.to_numpy(int),
        "core": (strs.level == "core").to_numpy(),
        "OBJECTID": oids,
    }


def build() -> dict:
    C.configure_style()
    df, _meta = regret_table()
    assert len(df) == 25, len(df)
    sel = selections()
    base = C.load_konak_base()
    assert (base["streets"].OBJECTID.to_numpy() == sel["OBJECTID"]).all()

    # -----------------------------------------------------------------------
    # Exact mm-based layout (174 mm wide, 3 mm outer margins, 7 mm map gutter)
    # -----------------------------------------------------------------------
    # Bottom row: three equal Konak maps + harmonized legend bar underneath
    map_gap = C.GUTTER_X_MM                              # 7.0 mm
    map_w = (C.FULL_W_MM - 2.0 * C.MARGIN_MM - 2.0 * map_gap) / 3.0  # 51.333 mm
    map_h = map_w / base["map_aspect"]                   # 31.31 mm
    y_map = 11.5                                         # room for centered legend at y = 3.0 mm
    top_map = y_map + map_h                              # 42.81 mm

    # Top panel (a): heat-table + max-regret bars
    y_heat = top_map + C.TITLE_BLOCK_MM + C.GUTTER_Y_MM  # 59.31 mm
    h_heat = 132.0                                       # ~4.1 mm per row unit
    top_heat = y_heat + h_heat                           # 191.31 mm
    a_title_top = top_heat + 4.8                         # room for column headers above table
    fig_h = a_title_top + C.TITLE_BLOCK_MM + C.MARGIN_MM  # ~206.6 mm (<= 234 mm)

    fig = C.new_figure(h_mm=fig_h, w_mm=C.FULL_W_MM)

    # Heat-table horizontal geometry (exact mm, inside [3.0, 171.0])
    heat_x0 = 49.0                                       # list names sit right-aligned in [3.0, 47.5]
    heat_w = 88.0                                        # 4 columns x 22.0 mm (right = 137.0 mm)
    reg_x0 = 142.0                                       # 5.0 mm gap to max-regret bars
    reg_w = C.FULL_W_MM - C.MARGIN_MM - reg_x0           # 29.0 mm (right = 171.0 mm)

    ax = C.add_axes_mm(fig, heat_x0, y_heat, heat_w, h_heat)
    axr = C.add_axes_mm(fig, reg_x0, y_heat, reg_w, h_heat)

    # -----------------------------------------------------------------------
    # Panel (a): 25-list x 4-model heat-table (C.SEQ_COOL) + max-regret (C.SEQ)
    # -----------------------------------------------------------------------
    order: list[str] = []
    ylab: list[str] = []
    ygroups: list[tuple[str, float, float]] = []
    ys_list: list[float] = []
    y = 0.75
    for g, names in GROUPS:
        names_sorted = sorted(names, key=lambda n: df.loc[n, "max_regret"])
        ygroups.append((g, y, y + len(names_sorted) - 1))
        for n in names_sorted:
            order.append(n)
            ylab.append(LABEL[n])
            ys_list.append(y)
            y += 1.0
        y += 1.35
    ys = np.array(ys_list, dtype=float)
    y_ylim_bot = ys.max() + 0.65
    y_ylim_top = -0.55

    vals = df.loc[order, MODELS].to_numpy(float)
    # Column-wise normalisation so each model's best list is darkest NAVY in C.SEQ_COOL
    for jcol, _m in enumerate(MODELS):
        v = vals[:, jcol]
        norm = v / max(float(v.max()), 1e-9)
        for i in range(len(order)):
            rgba = C.SEQ_COOL(norm[i])
            ax.add_patch(Rectangle((jcol + 0.02, ys[i] - 0.43), 0.96, 0.86, facecolor=rgba, edgecolor="none"))
            ax.text(
                jcol + 0.50, ys[i], f"{v[i]:.1f}",
                ha="center", va="center", fontsize=C.FS_ANNOT,
                color="white" if _is_dark(rgba) else C.INK,
                fontweight="bold" if v[i] == v.max() else "normal",
            )

    ax.set_xlim(0.0, 4.0)
    ax.set_ylim(y_ylim_bot, y_ylim_top)
    ax.set_xticks([])
    ax.set_yticks(ys)
    ax.set_yticklabels(ylab, fontsize=C.FS_TICK, color=C.INK)
    ax.tick_params(axis="y", length=0, pad=3.0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(False)

    # Column headers aligned cleanly above ax in mm
    col_hdr_y = top_heat + 1.0
    for jcol, lab in enumerate(MODEL_LAB):
        cx_mm = heat_x0 + (jcol + 0.5) * (heat_w / 4.0)
        fig.text(
            C.mm_to_fx(fig, cx_mm), C.mm_to_fy(fig, col_hdr_y),
            lab, ha="center", va="bottom", fontsize=C.FS_LABEL, fontweight="bold", color=C.INK,
        )
    fig.text(
        C.mm_to_fx(fig, reg_x0), C.mm_to_fy(fig, col_hdr_y),
        "Max. regret (pp)", ha="left", va="bottom", fontsize=C.FS_LABEL, fontweight="bold", color=C.INK,
    )

    # Group headers aligned strictly at left outer margin (3.0 mm) + clean full-width rule
    for g, y0_g, _y1_g in ygroups:
        # Map data y coordinate to figure y in mm
        frac_hdr = (y_ylim_bot - (y0_g - 0.92)) / (y_ylim_bot - y_ylim_top)
        hdr_y_mm = y_heat + frac_hdr * h_heat
        fig.text(
            C.mm_to_fx(fig, C.MARGIN_MM), C.mm_to_fy(fig, hdr_y_mm),
            g, ha="left", va="center", fontsize=6.6, fontweight="bold", color=GROUP_COL[g],
        )
        # Subtle divider line spanning from x = 3.0 mm to right edge of heat table (137.0 mm)
        frac_ln = (y_ylim_bot - (y0_g - 0.54)) / (y_ylim_bot - y_ylim_top)
        ln_y_mm = y_heat + frac_ln * h_heat
        line = Line2D(
            [C.mm_to_fx(fig, C.MARGIN_MM), C.mm_to_fx(fig, C.FULL_W_MM - C.MARGIN_MM)],
            [C.mm_to_fy(fig, ln_y_mm), C.mm_to_fy(fig, ln_y_mm)],
            transform=fig.transFigure, color=GROUP_COL[g], linewidth=0.55, alpha=0.80,
        )
        fig.add_artist(line)

    # Max-regret bars in unified C.SEQ warm ramp (higher regret = worse = darker brick)
    reg = df.loc[order, "max_regret"].to_numpy(float)
    rmax = float(np.ceil(reg.max() / 5.0) * 5.0)
    for i, r in enumerate(reg):
        t = 0.06 + 0.72 * (r / rmax)
        axr.barh(ys[i], r, height=0.78, color=C.SEQ(t), edgecolor="none")
        axr.text(
            r + 0.8, ys[i], f"{r:.1f}",
            va="center", ha="left", fontsize=C.FS_ANNOT, color=C.INK,
            fontweight="bold" if r == reg.min() else "normal",
        )
    axr.set_ylim(y_ylim_bot, y_ylim_top)
    axr.set_xlim(0.0, rmax * 1.28)
    axr.set_yticks([])
    axr.set_xticks([])
    for sp in axr.spines.values():
        sp.set_visible(False)
    axr.grid(False)

    C.panel_title(
        fig, ax, "a", "Robustness of all 25 lists across failure models (k = 500)",
        sub="Share of access loss averted (%) under each model; maximum regret = largest shortfall "
            "from the best list of a model (pp, lower is more robust)",
        x_mm=C.MARGIN_MM, top_mm=a_title_top,
    )

    # -----------------------------------------------------------------------
    # Panels (b)-(d): Three equal Konak maps of the 500 protected streets by H
    # -----------------------------------------------------------------------
    H = sel["H"]
    maps = [
        ("L1_twoaxis", "b", "Two-axis list (L1)"),
        ("C_nain_400", "c", r"NAIN$_{400}$"),
        ("G_nach_800", "d", r"NACH$_{800}$ + ground"),
    ]
    h_cols_arr = np.array([C.H_COLORS[int(h)] for h in H], dtype=object)

    for i, (name, tag, title) in enumerate(maps):
        mx = C.MARGIN_MM + i * (map_w + map_gap)
        axm = C.add_axes_mm(fig, mx, y_map, map_w, map_h)

        C.setup_study_map(axm, base)
        C.plot_streets(axm, base["segs"], base["parents"], colors=C.ROAD_FAINT, lw=0.25, zorder=2)

        mask = np.zeros(len(H), dtype=bool)
        mask[sel[name]] = True
        assert mask.sum() == K
        C.plot_streets(axm, base["segs"], base["parents"], mask=mask, colors=h_cols_arr, lw=0.85, zorder=4)
        C.finish_study_map(axm, base, core_lw=0.85, dist_lw=0.5)

        n3 = int(((H == 3) & mask).sum())
        ncore = int((sel["core"] & mask).sum())
        r_val = float(df.loc[name, "max_regret"])

        # Compact callout in empty NW white bay area (never covers any street)
        C.callout_box(
            axm, 0.03, 0.96,
            f"Max. regret: {r_val:.1f} pp",
            ha="left", va="top", fontsize=6.2, fontweight="bold",
        )

        # Scale bar + north arrow in empty NW bay area on panel (b) (clear of streets & callout)
        if i == 0:
            C.draw_scalebar_north(axm, length_m=2000.0, loc=(0.04, 0.42), fontsize=6.2)

        C.panel_title(
            fig, axm, tag, title,
            sub=f"{n3}/{K} on H = 3 · {ncore} in core",
            x_mm=mx, top_mm=top_map,
        )

    # Harmonized bottom legend centered cleanly under the three maps
    hs = [
        Line2D([], [], color=C.H_COLORS[3], lw=2.0, label="H = 3 (soft soil / high liq.)"),
        Line2D([], [], color=C.H_COLORS[2], lw=2.0, label="H = 2 (site class ZD)"),
        Line2D([], [], color=C.H_COLORS[1], lw=2.0, label="H = 1 (stiff ground)"),
        Line2D([], [], color=C.INK, lw=0.9, label="Core outline (13 nbhd)"),
    ]
    leg = fig.legend(
        handles=hs,
        loc="lower center",
        bbox_to_anchor=(0.5, C.mm_to_fy(fig, C.MARGIN_MM)),
        ncol=4,
        fontsize=C.FS_LEGEND,
        handlelength=1.6,
        handletextpad=0.45,
        columnspacing=1.15,
        borderpad=0.35,
        borderaxespad=0.0,
        frameon=True,
        facecolor="white",
        edgecolor=C.LEGEND_EDGE,
        framealpha=0.92,
    )
    leg.get_frame().set_linewidth(0.4)

    out = C.save_nh_figure(fig, C.FIG_MAIN / "fig08_regret_maps")
    for name in ("L1_twoaxis", "C_nain_400", "G_nach_800"):
        m = np.zeros(len(H), dtype=bool)
        m[sel[name]] = True
        print(name, "H3", int(((H == 3) & m).sum()), "core", int((sel["core"] & m).sum()))
    return out


if __name__ == "__main__":
    build()
