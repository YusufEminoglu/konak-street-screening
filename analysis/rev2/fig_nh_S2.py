"""Supplementary Figure S2: Indicator provenance, B1/B2 functional dependence,
and 14-indicator class distributions (core vs belt).

Outputs:
  P/figures/nh/supp/figS2_indicator_provenance.png (600 dpi)
  P/figures/nh/supp/figS2_indicator_provenance.pdf (vector, rasterized streets)
  P/outputs/rev2/figS2_summary.json (runtime numbers for captions)
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import sparse

import fig_nh_supp_common as C
import p03_common as common


def build_fig_s2() -> dict:
    C.configure_style()
    np.random.seed(C.SEED)

    # ------------------------------------------------------------------
    # 1. Load data with strict ID / OBJECTID alignment
    # ------------------------------------------------------------------
    base = C.load_konak_base()
    w1 = C.load_json(C.OUT_REV2 / "w1_results.json")

    bina, yol, _, _ = common.load_district()
    bina = bina.sort_values("ID").reset_index(drop=True)
    yol = yol.sort_values("OBJECTID").reset_index(drop=True)

    M = sparse.load_npz(C.OUT / "ph1_membership.npz").tocsr()
    idx_df = pd.read_csv(C.OUT / "ph1_membership_index.csv")
    str_idx = idx_df[idx_df["kind"] == "street"].sort_values("row").reset_index(drop=True)
    bld_idx = idx_df[idx_df["kind"] == "building"].sort_values("row").reset_index(drop=True)

    assert (str_idx["id"].astype("int64").to_numpy() == yol["OBJECTID"].to_numpy()).all()
    assert (str_idx["id"].astype("int64").to_numpy() == base["streets"]["OBJECTID"].to_numpy()).all()
    assert (bld_idx["id"].astype(str).to_numpy() == bina["ID"].astype(str).to_numpy()).all()

    # Street-level A7 provenance in 30 m buffer (raw field values preserved in code)
    srcs = ["maks", "dask", "ada_mod", "yok"]
    cnt_mat = np.column_stack([
        np.asarray(M @ (bina["A7_kaynak"] == s).to_numpy(dtype=float)).ravel()
        for s in srcs
    ])
    tot_bld = cnt_mat.sum(axis=1)
    has_bld = tot_bld > 0
    obs_zero_n = int(((cnt_mat[:, 0] + cnt_mat[:, 1]) == 0)[has_bld].sum())
    assert obs_zero_n == w1["provenance"]["a7_street_30m_exposure"]["district"]["n_streets_zero_observed_a7_in_30m"]

    # Dominant provenance class per street (tie-break: recorded year > parcel class > imputed > missing)
    dom_cls = np.where(has_bld, np.argmax(cnt_mat, axis=1), -1)
    dom_counts = {
        "maks": int((dom_cls == 0).sum()),
        "dask": int((dom_cls == 1).sum()),
        "ada_mod": int((dom_cls == 2).sum()),
        "yok": int((dom_cls == 3).sum()),
        "none": int((dom_cls == -1).sum()),
    }

    # B1 vs B2 continuous values & counts
    b1_b2 = (
        yol.groupby(["yol_genislik_m", "kaldirim_m", "B1", "B2"], dropna=False)
        .size()
        .reset_index(name="n")
        .sort_values("yol_genislik_m")
    )

    # 14-indicator class distributions (Core vs Belt)
    ind_meta = [
        ("A2", "A2  Building coverage", "bina"),
        ("A3", "A3  Storeys", "bina"),
        ("A4", "A4  Building order", "bina"),
        ("A5", "A5  Setback", "bina"),
        ("A7", "A7  Construction period", "bina"),
        ("B1", "B1  Carriageway width", "yol"),
        ("B2", "B2  Pavement width", "yol"),
        ("B3", "B3  Road type", "yol"),
        ("B4", "B4  Segment length", "yol"),
        ("B5", "B5  Slope", "yol"),
        ("B6", "B6  Surface", "yol"),
        ("C1", "C1  Residents", "bina"),
        ("C5", "C5  Assembly distance", "bina"),
        ("C6", "C6  Assembly capacity", "bina"),
    ]
    dist_rows = []
    for code, label, src_tbl in ind_meta:
        df_src = bina if src_tbl == "bina" else yol
        for lvl in ("core", "belt"):
            sub = df_src.loc[df_src["level"] == lvl, code]
            n_tot = len(sub)
            shares = [100.0 * float((sub == k).sum()) / n_tot for k in range(1, 6)]
            miss_pct = 100.0 * float(sub.isna().sum()) / n_tot
            dist_rows.append({
                "code": code, "label": label, "level": lvl, "n": n_tot,
                "c1": shares[0], "c2": shares[1], "c3": shares[2], "c4": shares[3], "c5": shares[4],
                "miss": miss_pct,
            })
    dist_df = pd.DataFrame(dist_rows)

    # ------------------------------------------------------------------
    # 2. Exact mm-based layout (174 mm wide)
    #    Row 1: (a) map [3.0 .. 97.0] + (b) scatter [113.0 .. 171.0], same h_row1
    #    Row 2: (c) 14-indicator bars [46.5 .. 171.0], title & dim labels at x = 3.0 mm
    # ------------------------------------------------------------------
    map_w = 94.0
    h_row1 = map_w / base["map_aspect"]  # 57.34 mm
    b_x0 = 113.0                         # 7 mm gutter + 9 mm y-axis label room
    b_w = C.FULL_W_MM - C.MARGIN_MM - b_x0  # 58.0 mm (right edge = 171.0 mm)

    c_x0 = 46.5
    c_w = C.FULL_W_MM - C.MARGIN_MM - c_x0  # 124.5 mm (right edge = 171.0 mm)
    h_row2 = 100.0

    bottom_mm = 11.0
    row_gap_mm = 19.0  # room for Row 1 x-label + Row 2 title/subtitle + class legend
    top_mm = C.MARGIN_MM + C.TITLE_BLOCK_MM  # 10.5 mm

    y_row2 = bottom_mm
    y_row1 = y_row2 + h_row2 + row_gap_mm
    fig_h = y_row1 + h_row1 + top_mm  # ~197.8 mm

    fig = C.new_figure(h_mm=fig_h, w_mm=C.FULL_W_MM)
    ax_a = C.add_axes_mm(fig, C.MARGIN_MM, y_row1, map_w, h_row1)
    ax_b = C.add_axes_mm(fig, b_x0, y_row1, b_w, h_row1)
    ax_c = C.add_axes_mm(fig, c_x0, y_row2, c_w, h_row2)

    top_row1 = y_row1 + h_row1
    top_row2 = y_row2 + h_row2

    # ------------------------------------------------------------------
    # Panel (a): Map of dominant A7 provenance per street (30 m buffer)
    # ------------------------------------------------------------------
    C.setup_study_map(ax_a, base)
    segs, parents = base["segs"], base["parents"]
    layer_spec = [
        (-1, C.ROAD_FAINT, 0.25, 2.5),
        (2,  C.OCHRE,      0.48, 3.0),
        (3,  C.BRICK,      0.54, 3.5),
        (1,  C.TEAL,       0.66, 4.0),
        (0,  C.NAVY,       0.84, 4.5),
    ]
    for code_i, col, lw, z in layer_spec:
        m = dom_cls == code_i
        if m.any():
            C.plot_streets(ax_a, segs, parents, mask=m, colors=col, lw=lw, zorder=z, rasterized=True)

    C.finish_study_map(ax_a, base, core_lw=0.9, dist_lw=0.5)
    C.draw_scalebar_north(ax_a, length_m=2000.0, loc=(0.68, 0.055))

    # Legend in empty NW white quadrant (renamed observed sources: never show MAKS/DASK)
    n_str = len(yol)
    handles_a = [
        Line2D([], [], color=C.NAVY, lw=1.8, label=f"Observed: recorded year ({100*dom_counts['maks']/n_str:.1f}%)"),
        Line2D([], [], color=C.TEAL, lw=1.8, label=f"Observed: parcel class ({100*dom_counts['dask']/n_str:.1f}%)"),
        Line2D([], [], color=C.OCHRE, lw=1.8, label=f"Block-imputed ({100*dom_counts['ada_mod']/n_str:.1f}%)"),
        Line2D([], [], color=C.BRICK, lw=1.8, label=f"Missing ({100*dom_counts['yok']/n_str:.1f}%)"),
        Line2D([], [], color=C.ROAD_FAINT, lw=1.4, label=f"No buildings ({100*dom_counts['none']/n_str:.1f}%)"),
        Line2D([], [], color=C.INK, lw=0.95, label="Core outline (13 nbhd)"),
    ]
    C.style_legend(
        ax_a, handles=handles_a, loc="upper left", bbox_to_anchor=(0.015, 0.985),
        fontsize=6.3, handlelength=1.4, labelspacing=0.20, borderpad=0.28,
        title="Dominant A7 source (30 m buffer)", title_fontsize=6.4,
    )

    # Compact building-level summary box cleanly below legend in empty NW space
    a7_d = w1["provenance"]["a7_by_level"]["district"]
    a7_c = w1["provenance"]["a7_by_level"]["core"]
    a7_b = w1["provenance"]["a7_by_level"]["belt"]
    a7_s = w1["provenance"]["a7_street_30m_exposure"]["district"]
    C.callout_box(
        ax_a,
        0.015,
        0.52,
        f"Buildings (n = {a7_d['n_buildings']:,}): obs. {a7_d['directly_observed_share_pct']:.1f}%\n"
        f"(core {a7_c['directly_observed_share_pct']:.1f}%, belt {a7_b['directly_observed_share_pct']:.1f}%)\n"
        f"Imputed {a7_d['imputed_share_pct']:.1f}% · miss. {a7_d['missing_share_pct']:.1f}%\n"
        f"Streets with 0 obs. A7: {a7_s['share_streets_zero_observed_a7_pct']:.1f}%",
        ha="left",
        va="top",
        fontsize=6.2,
        linespacing=1.18,
    )
    C.panel_title(
        fig, ax_a, "a", "Construction-period (A7) provenance per street",
        sub="Dominant source among buildings in 30 m street buffer (n = 11,772 streets)",
        x_mm=C.MARGIN_MM, top_mm=top_row1,
    )

    # ------------------------------------------------------------------
    # Panel (b): B1 vs B2 functional dependence (pavement = 0.20 * road width)
    # ------------------------------------------------------------------
    ax_b.axhspan(0.0, 2.0, facecolor="#FBF3EA", edgecolor="none", zorder=0)

    for xv in [8.0, 12.0, 17.0]:
        ax_b.axvline(xv, color=C.LEGEND_EDGE, lw=0.65, ls=":", zorder=1)
    for yv in [2.0, 4.0]:
        ax_b.axhline(yv, color=C.LEGEND_EDGE, lw=0.65, ls=":", zorder=1)

    x_line = np.linspace(0, 24.0, 200)
    ax_b.plot(x_line, 0.20 * x_line, color=C.NAVY, lw=1.2, ls="--", zorder=2)

    xs = b1_b2["yol_genislik_m"].to_numpy(float)
    ys = b1_b2["kaldirim_m"].to_numpy(float)
    ns = b1_b2["n"].to_numpy(int)
    sizes = 20.0 + 340.0 * np.sqrt(ns / ns.max())
    b_cols = [C.OCHRE if int(b2c) == 2 else C.NAVY for b2c in b1_b2["B2"].to_numpy()]

    ax_b.scatter(xs, ys, s=sizes, facecolor=b_cols, edgecolor="white", linewidth=0.85, zorder=5, alpha=0.93)

    # Clean direct count labels with zero overlap on line or thresholds
    offsets = {
        0.0:    (0.0,  0.62, "left"),
        4.375:  (1.6, -0.46, "left"),
        8.75:   (1.9, -0.46, "left"),
        13.125: (1.2,  0.02, "left"),
        17.5:   (1.2, -0.25, "left"),
        21.875: (-1.1, 0.42, "right"),
    }
    lane_map = {0.0: "0", 4.375: "1", 8.75: "2", 13.125: "3", 17.5: "4", 21.875: "5"}
    for xv, yv, nv in zip(xs, ys, ns):
        dx, dy, ha = offsets[xv]
        lbl = f"{lane_map[xv]}L: n={nv:,}" if nv >= 50 else f"{lane_map[xv]}L: {nv}"
        ax_b.text(
            xv + dx, yv + dy, lbl, fontsize=6.3, color=C.INK, ha=ha, va="center",
            zorder=8, path_effects=C.HALO,
        )

    b2_c2_pct = w1["b1_b2_dependence"]["class_dependence_district"]["share_b2_constant_class2_pct"]
    rho_cont = w1["b1_b2_dependence"]["continuous_dependence"]["spearman_rho"]
    rho_cls = w1["b1_b2_dependence"]["class_dependence_district"]["spearman_rho"]
    b2_w_pct = w1["b1_b2_dependence"]["weight_shares"]["b2_share_in_dim_B_pct"]

    ax_b.text(
        23.5, 0.14, f"B2 = class 2 (< 2 m)\n{b2_c2_pct:.1f}% of streets",
        fontsize=6.3, color=C.OCHRE, fontweight="bold", ha="right", va="bottom", zorder=7,
    )
    C.callout_box(
        ax_b,
        0.04,
        0.96,
        f"Continuous: ρ = {rho_cont:.2f}, r = 1.00\n"
        f"Class (B1 vs B2): ρ = {rho_cls:.3f}\n"
        f"0 discordant pairs\n"
        f"B2 weight in Dim. B: {b2_w_pct:.1f}%",
        ha="left",
        va="top",
        fontsize=6.2,
        linespacing=1.20,
    )

    # B1 class boundary labels placed clear of the diagonal line y = 0.20*x
    ax_b.text(4.0, 2.08, "B1=1", fontsize=6.3, color=C.SOFT, ha="center", va="bottom")
    ax_b.text(8.9, 2.08, "2", fontsize=6.3, color=C.SOFT, ha="center", va="bottom", path_effects=C.HALO)
    ax_b.text(14.5, 2.08, "3", fontsize=6.3, color=C.SOFT, ha="center", va="bottom")
    ax_b.text(20.5, 2.08, "4", fontsize=6.3, color=C.SOFT, ha="center", va="bottom")

    ax_b.set_xlim(-1.0, 24.4)
    ax_b.set_ylim(-0.35, 5.05)
    ax_b.tick_params(labelsize=C.FS_TICK, colors=C.INK)
    ax_b.set_xlabel("B1 road width input (m)", fontsize=C.FS_LABEL, labelpad=2.2)
    ax_b.set_ylabel("B2 pavement width input (m)", fontsize=C.FS_LABEL, labelpad=2.2)
    ax_b.grid(False)
    C.panel_title(
        fig, ax_b, "b", "Functional dependence of B1 and B2",
        sub="Pavement width = 0.20 × road width (6 lane levels)",
        x_mm=b_x0, top_mm=top_row1,
    )

    # ------------------------------------------------------------------
    # Panel (c): 14-indicator class distributions (Core vs Belt)
    # ------------------------------------------------------------------
    y_centers = []
    cur_y = 0.0
    dim_spans = {}
    prev_dim = None
    for code, _label, _ in ind_meta:
        d = code[0]
        if prev_dim is not None and d != prev_dim:
            cur_y += 0.65
        if d not in dim_spans:
            dim_spans[d] = [cur_y, cur_y]
        else:
            dim_spans[d][1] = cur_y
        y_centers.append(cur_y)
        cur_y += 1.0
        prev_dim = d

    max_y = cur_y - 1.0
    y_centers = [max_y - y for y in y_centers]
    for d in dim_spans:
        dim_spans[d] = [max_y - dim_spans[d][1], max_y - dim_spans[d][0]]

    bar_h = 0.34
    bar_off = 0.19
    cols_stack = [
        C.CLASS5_COLORS[1],
        C.CLASS5_COLORS[2],
        C.CLASS5_COLORS[3],
        C.CLASS5_COLORS[4],
        C.CLASS5_COLORS[5],
        C.AREA_FILL,
    ]
    # White text on dark cells (BRICK, OCHRE, NAVY); INK on light cells (sand, SLATE); SOFT on Missing
    text_cols = ["white", "white", C.INK, C.INK, "white", C.SOFT]

    for (code, _label, _), yc in zip(ind_meta, y_centers):
        for lvl, dy in (("core", +bar_off), ("belt", -bar_off)):
            row = dist_df[(dist_df["code"] == code) & (dist_df["level"] == lvl)].iloc[0]
            vals = [row["c1"], row["c2"], row["c3"], row["c4"], row["c5"], row["miss"]]
            left = 0.0
            for idx_k, (vi, col, tc) in enumerate(zip(vals, cols_stack, text_cols)):
                if vi <= 0.01:
                    continue
                ec = C.LEGEND_EDGE if idx_k == 5 else "white"
                ax_c.barh(
                    yc + dy, vi, left=left, height=bar_h,
                    color=col, edgecolor=ec, linewidth=0.4, zorder=3,
                )
                if vi >= 8.5:
                    ax_c.text(
                        left + vi / 2.0, yc + dy, f"{vi:.0f}",
                        fontsize=6.3, color=tc, ha="center", va="center", zorder=4,
                    )
                left += vi
            ax_c.text(
                100.9, yc + dy, "C" if lvl == "core" else "B",
                fontsize=6.3, color=C.INK if lvl == "core" else C.SOFT,
                fontweight="bold" if lvl == "core" else "normal",
                ha="left", va="center",
            )

    dim_names = {
        "A": "Dim. A\nBuilt form\n(buildings)",
        "B": "Dim. B\nStreet env.\n(segments)",
        "C": "Dim. C\nPop. &\nemergency",
    }
    for d_prev, d_next in (("A", "B"), ("B", "C")):
        y_sep = 0.5 * (dim_spans[d_prev][0] + dim_spans[d_next][1])
        ax_c.axhline(y_sep, color=C.LEGEND_EDGE, lw=0.7, ls="--", zorder=2)

    y_lo_ax, y_hi_ax = -0.65, max_y + 0.65
    for d, (y_lo, y_hi) in dim_spans.items():
        ym = 0.5 * (y_lo + y_hi)
        fy = (y_row2 + (ym - y_lo_ax) / (y_hi_ax - y_lo_ax) * h_row2) / fig_h
        fig.text(
            C.MARGIN_MM / C.FULL_W_MM, fy, dim_names[d],
            fontsize=6.5, fontweight="bold", color=C.NAVY,
            ha="left", va="center", linespacing=1.15,
        )

    ax_c.set_yticks(y_centers)
    ax_c.set_yticklabels([lbl for _, lbl, _ in ind_meta], fontsize=6.6, color=C.INK)
    ax_c.tick_params(axis="y", length=0, pad=4)
    ax_c.set_xlim(0, 103.5)
    ax_c.set_xticks([0, 20, 40, 60, 80, 100])
    ax_c.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax_c.tick_params(axis="x", labelsize=C.FS_TICK, colors=C.INK)
    ax_c.set_ylim(y_lo_ax, y_hi_ax)
    ax_c.set_xlabel("Share of units in class (%) — top bar: Core (C), bottom bar: Belt (B)", fontsize=C.FS_LABEL, labelpad=2.5)
    ax_c.grid(axis="x", color=C.GRID, lw=0.45)
    ax_c.grid(axis="y", visible=False)
    ax_c.spines["left"].set_visible(False)

    leg_c_handles = [
        Patch(fc=C.CLASS5_COLORS[1], ec="white", label="1 (most vuln.)"),
        Patch(fc=C.CLASS5_COLORS[2], ec="white", label="2"),
        Patch(fc=C.CLASS5_COLORS[3], ec="white", label="3"),
        Patch(fc=C.CLASS5_COLORS[4], ec="white", label="4"),
        Patch(fc=C.CLASS5_COLORS[5], ec="white", label="5 (least vuln.)"),
        Patch(fc=C.AREA_FILL, ec=C.LEGEND_EDGE, label="Missing"),
    ]
    C.style_legend(
        ax_c, handles=leg_c_handles, loc="lower right", bbox_to_anchor=(1.0, 1.012),
        ncol=6, fontsize=6.3, handlelength=1.1, handletextpad=0.35, columnspacing=0.85,
        borderpad=0.28,
    )

    C.panel_title(
        fig, ax_c, "c", "Class distributions of all 14 indicators: core versus belt",
        sub="Class 1 = most vulnerable, class 5 = least vulnerable; numbers inside bars show % ≥ 9",
        x_mm=C.MARGIN_MM, top_mm=top_row2,
    )

    meta = C.save_nh_figure(fig, C.FIG_SUPP / "figS2_indicator_provenance")
    summary = {
        "files": meta,
        "a7_dominant_street_counts": dom_counts,
        "a7_building_district": {
            "n": a7_d["n_buildings"],
            "obs_pct": a7_d["directly_observed_share_pct"],
            "maks_pct": a7_d["sources"]["maks"]["share_pct"],
            "dask_pct": a7_d["sources"]["dask"]["share_pct"],
            "imp_pct": a7_d["imputed_share_pct"],
            "miss_pct": a7_d["missing_share_pct"],
            "core_obs_pct": a7_c["directly_observed_share_pct"],
            "belt_obs_pct": a7_b["directly_observed_share_pct"],
            "zero_obs_streets_pct": a7_s["share_streets_zero_observed_a7_pct"],
        },
        "b1_b2": {
            "rho_cont": rho_cont,
            "rho_cls": rho_cls,
            "b2_class2_pct": b2_c2_pct,
            "b2_weight_dim_b_pct": b2_w_pct,
            "lane_counts": b1_b2.to_dict(orient="records"),
        },
    }
    common.write_json(summary, C.OUT_REV2 / "figS2_summary.json")
    return summary


if __name__ == "__main__":
    build_fig_s2()
