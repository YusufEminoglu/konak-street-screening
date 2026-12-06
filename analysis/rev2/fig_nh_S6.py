"""Supplementary Figure S6: Emergency-access setting — (a) Konak study area with
+3 km access-graph buffer outline and emergency facilities (hospitals and fire
stations), plus baseline buffer-effect summary; (b, c) baseline network distance
from residential origins to nearest hospital and fire station (street-level,
clipped to Konak); (d) hospital-only vs fire-only share averted at k = 500 across
the four failure models.

Outputs:
  P/figures/nh/supp/figS6_emergency_access_setting.png (600 dpi)
  P/figures/nh/supp/figS6_emergency_access_setting.pdf (vector, rasterized streets)
  P/outputs/rev2/figS6_summary.json (runtime numbers for captions)
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

import fig_nh_supp_common as C
import p02style as P
import p03_common as common
import w3_access as w3
import w4_access2 as w4


MAIN_LISTS = [
    ("C_nain_400",        r"$\mathrm{NAIN}_{400}$",      C.PLUM),
    ("G_nach_800",        r"$\mathrm{G\_NACH}_{800}$",   C.PINE),
    ("C_nach_800",        r"$\mathrm{NACH}_{800}$ (L3)", C.NAVY),
    ("L8_threeaxis_comp", "Three-axis (L8)",             C.INK),
    ("L4_vuln",           "Vuln. only (L4)",             C.TEAL),
    ("L2_composite",      "Composite (L2)",              C.OCHRE),
    ("L1_twoaxis",        "Two-axis (L1)",               C.BRICK),
    ("C_betweenness_800", r"$\mathrm{Betw.}_{800}$",     C.DENSITY_BLUE),
    ("L5_robust9",        "Robust CA (L5)",              C.SOFT),
]


def _plot_other_hospital(ax: plt.Axes, x, y, s: float = 22.0, z: float = 7.0) -> None:
    """Non-emergency hospital marker using palette OCHRE cross in white circle."""
    ax.scatter(x, y, s=s, marker="o", facecolor="white", edgecolor=C.OCHRE, lw=0.8, zorder=z)
    ax.scatter(x, y, s=s * 0.50, marker="P", color=C.OCHRE, lw=0, zorder=z + 0.1)


def build_fig_s6() -> dict:
    C.configure_style()
    np.random.seed(C.SEED)

    # ------------------------------------------------------------------
    # 1. Load geometries, facilities, extended graph, baseline distances
    # ------------------------------------------------------------------
    base = C.load_konak_base()
    gdf_str = base["streets"]
    mahalle = base["mahalle"]
    bina, _, _, _ = common.load_district()
    bina = bina.sort_values("ID").reset_index(drop=True)

    fac_gdf = gpd.read_file(w4.FACILITIES_GPKG, layer="facilities")
    if fac_gdf.crs != gdf_str.crs:
        fac_gdf = fac_gdf.to_crs(gdf_str.crs)

    r4a = C.load_json(C.OUT_REV2 / "r2w4a_results.json")

    # Build extended graph exactly as in w4_access2.py
    graph_konak = w3.build_lcc_graph(gdf_str.geometry.values)
    graph_ext = w4.build_extended_lcc_graph(gdf_str, mahalle)
    origins_ext, _, dests_ext, _ = w4.snap_origins_and_destinations(
        graph_ext, graph_konak, bina, fac_gdf
    )

    # Baseline network distance on extended graph from every LCC node
    d0_hosp = dijkstra(graph_ext["A0"], directed=False, indices=dests_ext["hospital"]["nodes"], min_only=True)
    d0_fire = dijkstra(graph_ext["A0"], directed=False, indices=dests_ext["fire"]["nodes"], min_only=True)

    # Verify exact parity with r2w4a_results.json population-weighted baseline means
    npop = origins_ext["district"]["node_pop"]
    tpop = origins_ext["district"]["total_pop"]
    chk_hosp_mean = float(np.sum(npop * np.minimum(d0_hosp, w3.D_CAP_M)) / tpop)
    chk_fire_mean = float(np.sum(npop * np.minimum(d0_fire, w3.D_CAP_M)) / tpop)
    assert abs(chk_hosp_mean - r4a["base_ext_hosp_mean_m"]) < 1.0, (chk_hosp_mean, r4a["base_ext_hosp_mean_m"])
    assert abs(chk_fire_mean - r4a["base_ext_fire_mean_m"]) < 1.0, (chk_fire_mean, r4a["base_ext_fire_mean_m"])

    # Assign each Konak street its midpoint nearest Konak-LCC node baseline distance
    konak_lcc_idx = np.where(graph_ext["is_konak_lcc_node"])[0]
    k_tree = cKDTree(graph_ext["coords_lcc"][konak_lcc_idx])
    mids = gdf_str.geometry.interpolate(0.5, normalized=True)
    mid_xy = np.column_stack([mids.x.to_numpy(float), mids.y.to_numpy(float)])
    _, nn = k_tree.query(mid_xy)
    str_lcc_nid = konak_lcc_idx[nn]
    str_d_hosp_km = np.minimum(d0_hosp[str_lcc_nid], w3.D_CAP_M) / 1000.0
    str_d_fire_km = np.minimum(d0_fire[str_lcc_nid], w3.D_CAP_M) / 1000.0

    # +3 km buffer outline ONLY (no roads or land outside Konak)
    konak_poly = base["dist_geom"]
    buf3_poly = konak_poly.buffer(w4.BUFFER_M)
    bx0, by0, bx1, by1 = buf3_poly.bounds
    buf_aspect = (bx1 - bx0) / (by1 - by0)

    # Load k=500 hospital-only and fire-only curves across the 4 failure models
    c4 = pd.read_csv(C.OUT_REV2 / "w4_curves.csv")
    c7 = pd.read_csv(C.OUT_REV2 / "w7_curves.csv")
    c9 = pd.read_csv(C.OUT_REV2 / "w9_curves.csv")
    c4b = c4[(c4["scenario"] == "B_protection") & (c4["origin_scope"] == "district") & (c4["k"] == 500)]
    c7b = c7[(c7["scenario"] == "B_protection") & (c7["origin_scope"] == "district") & (c7["k"] == 500)]
    c9b = c9[(c9["scenario"] == "B_protection") & (c9["origin_scope"] == "district") & (c9["k"] == 500)]
    curves500 = pd.concat([c9b, c4b, c7b], ignore_index=True).drop_duplicates(
        subset=["failure_model", "destination", "list_name"], keep="first"
    )

    # ------------------------------------------------------------------
    # 2. Exact mm-based figure layout (174.0 mm x 232.0 mm)
    # ------------------------------------------------------------------
    H_MM = 232.0
    fig = C.new_figure(h_mm=H_MM, w_mm=C.FULL_W_MM)

    M = C.MARGIN_MM                          # 3.0 mm
    col_w = (C.FULL_W_MM - 2.0 * M - C.GUTTER_X_MM) / 2.0   # 80.5 mm
    col_r_x0 = M + col_w + C.GUTTER_X_MM     # 90.5 mm

    # Row 1: (a) map (exact buf_aspect aligned to left column) + companion bar chart (aligned right)
    h_r1 = col_w / buf_aspect                # 60.50 mm
    y1_top = H_MM - M - C.TITLE_BLOCK_MM     # 221.5 mm
    y1_bot = y1_top - h_r1                   # 161.0 mm

    ax_a = C.add_axes_mm(fig, M, y1_bot, col_w, h_r1)
    buf_x0 = col_r_x0 + 18.5                 # 109.0 mm (clean room for 2-line y-tick labels from 90.5 mm)
    buf_w = (C.FULL_W_MM - M) - buf_x0       # 62.0 mm
    ax_buf = C.add_axes_mm(fig, buf_x0, y1_bot, buf_w, h_r1)

    # Row 2: (b) & (c) Konak distance maps (identical size & aspect, aligned columns)
    h_r2 = col_w / base["map_aspect"]        # 49.10 mm
    y2_top = y1_bot - 18.0                   # 143.0 mm (8.0 mm x-label + 2.5 mm gap + 7.5 mm title block)
    y2_bot = y2_top - h_r2                   # 93.90 mm

    ax_b = C.add_axes_mm(fig, M, y2_bot, col_w, h_r2)
    ax_c = C.add_axes_mm(fig, col_r_x0, y2_bot, col_w, h_r2)

    # Shared horizontal colorbar beneath Row 2
    cb_w, cb_h = 88.0, 2.6
    cb_y = y2_bot - 3.5 - cb_h               # 87.80 mm
    cax_d = C.add_axes_mm(fig, (C.FULL_W_MM - cb_w) / 2.0, cb_y, cb_w, cb_h)

    # Row 3: (d) 4-column dumbbell grid (mm_gridspec, right edge aligned to 171.0 mm)
    d_bot_mm = 11.5
    d_top_axes_mm = 63.0                     # height = 51.5 mm; leaves 24.8 mm below colorbar for cb label + (d) title + subpanel titles
    gs_bot = C.mm_gridspec(
        fig, 1, 4,
        left_mm=26.5, right_mm=M,
        top_mm=H_MM - d_top_axes_mm,
        bottom_mm=d_bot_mm,
        col_gap_mm=5.0,
    )

    # ------------------------------------------------------------------
    # Panel (a): Konak study area + dashed +3 km buffer outline & facilities
    # ------------------------------------------------------------------
    C.setup_map_ax(ax_a, (bx0, by0, bx1, by1), pad_frac=0.03, border_color=C.FRAME_EDGE, border_lw=0.5)

    # Buffer perimeter ONLY (dashed outline; NO roads or land outside Konak)
    C.draw_polygon_outline(ax_a, buf3_poly, color=C.DIST_EDGE, lw=0.65, ls="--", zorder=2.0, halo=False)

    # Konak study area fill, faint context streets, district & core outlines
    C.draw_polygon_fill(ax_a, base["dist_geom"], fc=C.AREA_FILL, ec="none", zorder=2.5)
    C.plot_streets(ax_a, base["segs"], base["parents"], colors=C.ROAD_FAINT, lw=0.25, zorder=3.0)
    C.draw_polygon_outline(ax_a, base["dist_geom"], color=C.DIST_EDGE, lw=0.5, zorder=4.5, halo=False)
    C.draw_polygon_outline(ax_a, base["core_geom"], color=C.INK, lw=0.9, zorder=5.5, halo=True)

    # Facilities: emergency hospitals (BRICK), other hospitals (OCHRE), fire stations (NAVY)
    h_em = fac_gdf[(fac_gdf["facility_type"] == "hospital") & (fac_gdf["emergency_yes"] == 1)]
    h_ot = fac_gdf[(fac_gdf["facility_type"] == "hospital") & (fac_gdf["emergency_yes"] == 0)]
    fire = fac_gdf[fac_gdf["facility_type"] == "fire_station"]

    _plot_other_hospital(ax_a, h_ot.geometry.x, h_ot.geometry.y, s=20, z=7.0)
    P.hospital(ax_a, h_em.geometry.x, h_em.geometry.y, s=26, z=8.0)
    ax_a.scatter(
        fire.geometry.x, fire.geometry.y, s=34, marker="D",
        facecolor=C.NAVY, edgecolor="white", lw=0.8, zorder=9.0,
    )

    C.draw_scalebar_north(ax_a, length_m=2000.0, loc=(0.74, 0.035))

    # Compact legend in the empty NW white space
    leg_a_handles = [
        Line2D([], [], marker="P", ms=4.8, color=C.BRICK, mec="white", lw=0,
               label=f"Emerg. hosp. ({r4a['hosp_emergency_konak_n']}+{r4a['hosp_emergency_buf3km_n']} buf.)"),
        Line2D([], [], marker="P", ms=4.4, color=C.OCHRE, mec="white", lw=0,
               label=f"Other hosp. ({r4a['hosp_konak_n']-r4a['hosp_emergency_konak_n']}+{r4a['hosp_buf3km_n']-r4a['hosp_emergency_buf3km_n']} buf.)"),
        Line2D([], [], marker="D", ms=4.5, color=C.NAVY, mec="white", lw=0,
               label=f"Fire station ({r4a['fire_konak_n']}+{r4a['fire_buf3km_n']} buf.)"),
        Line2D([], [], color=C.INK, lw=0.9, label="Core outline (13 nbhd)"),
        Line2D([], [], color=C.DIST_EDGE, lw=0.55, label="Konak study area"),
        Line2D([], [], color=C.DIST_EDGE, lw=0.65, ls="--", label="+3 km buffer outline"),
    ]
    C.style_legend(
        ax_a, handles=leg_a_handles, loc="upper left", bbox_to_anchor=(0.015, 0.985),
        fontsize=C.FS_LEGEND, handlelength=1.6, labelspacing=0.26, borderpad=0.32,
    )

    C.panel_title(
        fig, ax_a, "a", "Study area, +3 km buffer and facilities",
        sub=f"{r4a['hosp_total_n']} hospitals ({r4a['hosp_emergency_yes_n']} emergency) · {r4a['fire_total_n']} fire stations",
        x_mm=M, top_mm=y1_top,
    )

    # ------------------------------------------------------------------
    # Companion chart right of (a): Effect of +3 km buffer on baseline distance
    # ------------------------------------------------------------------
    cats = ["Hospitals\n(all 37)", "Hospitals\n(emerg. 19)", "Fire stations\n(all 4)"]
    ext_vals = [r4a["base_ext_hosp_mean_m"], r4a["base_ext_hosp_emerg_mean_m"], r4a["base_ext_fire_mean_m"]]

    y_b = np.arange(3)
    h_bar = 0.34
    ax_buf.barh(
        y_b - h_bar / 2, [v / 1000.0 for v in ext_vals], height=h_bar,
        color=C.NAVY, edgecolor="white", lw=0.4, label="Konak + 3 km buffer", zorder=3,
    )
    for yi, nv in zip([0, 2], [r4a["base_noext_hosp_mean_m"], r4a["base_noext_fire_mean_m"]]):
        ax_buf.barh(
            yi + h_bar / 2, nv / 1000.0, height=h_bar,
            color=C.RAND_FILL, edgecolor=C.DIST_EDGE, lw=0.45,
            label="Konak only (no buffer)" if yi == 0 else None, zorder=3,
        )

    for yi, ev in enumerate(ext_vals):
        ax_buf.text(
            ev / 1000.0 + 0.06, yi - h_bar / 2, f"{ev / 1000:.2f} km",
            fontsize=C.FS_TICK, color=C.NAVY, fontweight="bold", va="center", ha="left",
        )
    for yi, nv in zip([0, 2], [r4a["base_noext_hosp_mean_m"], r4a["base_noext_fire_mean_m"]]):
        ax_buf.text(
            nv / 1000.0 + 0.06, yi + h_bar / 2, f"{nv / 1000:.2f} km",
            fontsize=C.FS_TICK, color=C.SOFT, va="center", ha="left",
        )

    ax_buf.set_yticks(y_b)
    ax_buf.set_yticklabels(cats, fontsize=C.FS_TICK, color=C.INK)
    ax_buf.invert_yaxis()
    ax_buf.set_ylim(2.55, -0.60)
    ax_buf.set_xlim(0, 3.65)
    ax_buf.set_xticks([0, 1, 2, 3])
    ax_buf.set_xlabel("Pop.-weighted mean distance (km)", fontsize=C.FS_LABEL, labelpad=2.5)
    ax_buf.grid(axis="x", color=C.GRID, lw=0.45)
    ax_buf.grid(axis="y", visible=False)
    C.style_legend(ax_buf, loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=C.FS_LEGEND)

    # Companion title aligned on exact same row baseline as (a), x aligned with right column (col_r_x0)
    fw, fh = C.fig_size_mm(fig)
    fig.text(
        col_r_x0 / fw, (y1_top + C.TITLE_OFFSET_WITH_SUB_MM) / fh,
        "Effect of +3 km buffer",
        fontsize=C.FS_TITLE, fontweight="bold", color=C.INK, ha="left", va="bottom",
    )
    fig.text(
        col_r_x0 / fw, (y1_top + C.SUB_OFFSET_MM) / fh,
        "Baseline distance reduction from boundary facilities",
        fontsize=C.FS_SUB, color=C.SOFT, ha="left", va="bottom",
    )

    # ------------------------------------------------------------------
    # Panels (b) and (c): Baseline network distance maps (Konak study area)
    # ------------------------------------------------------------------
    VMIN_D, VMAX_D = 0.0, 4.2
    norm_d = Normalize(vmin=VMIN_D, vmax=VMAX_D)
    segs, parents = base["segs"], base["parents"]

    hosp_em_k = fac_gdf[(fac_gdf["facility_type"] == "hospital") & (fac_gdf["in_konak"] == 1) & (fac_gdf["emergency_yes"] == 1)]
    hosp_ot_k = fac_gdf[(fac_gdf["facility_type"] == "hospital") & (fac_gdf["in_konak"] == 1) & (fac_gdf["emergency_yes"] == 0)]
    fire_k = fac_gdf[(fac_gdf["facility_type"] == "fire_station") & (fac_gdf["in_konak"] == 1)]

    for ax_m, tag_l, x_tag, title_m, d_arr, mean_m, med_m, gt2_pct, is_hosp in [
        (ax_b, "b", M, "Baseline distance to nearest hospital",
         str_d_hosp_km, r4a["base_ext_hosp_mean_m"], r4a["base_ext_hosp_median_m"], r4a["base_ext_hosp_gt2km_pct"], True),
        (ax_c, "c", col_r_x0, "Baseline distance to nearest fire station",
         str_d_fire_km, r4a["base_ext_fire_mean_m"], r4a["base_ext_fire_median_m"], r4a["base_ext_fire_gt2km_pct"], False),
    ]:
        C.setup_study_map(ax_m, base, pad_frac=0.02)
        seg_v = d_arr[parents]
        order = np.argsort(seg_v, kind="mergesort")
        lc_m = LineCollection(
            [segs[i] for i in order],
            colors=C.SEQ(norm_d(np.clip(seg_v[order], VMIN_D, VMAX_D))),
            linewidths=0.45, capstyle="round", joinstyle="round", zorder=3.5, rasterized=True,
        )
        ax_m.add_collection(lc_m)
        C.finish_study_map(ax_m, base, pad_frac=0.02, draw_core=True, draw_dist_edge=True, core_lw=0.85, dist_lw=0.5)

        if is_hosp:
            _plot_other_hospital(ax_m, hosp_ot_k.geometry.x, hosp_ot_k.geometry.y, s=18, z=8.5)
            P.hospital(ax_m, hosp_em_k.geometry.x, hosp_em_k.geometry.y, s=22, z=9.0)
            C.draw_scalebar_north(ax_m, length_m=2000.0, loc=(0.68, 0.055))
        else:
            ax_m.scatter(
                fire_k.geometry.x, fire_k.geometry.y, s=36, marker="D",
                facecolor=C.NAVY, edgecolor="white", lw=0.85, zorder=9.0,
            )

        C.callout_box(
            ax_m, 0.025, 0.96,
            f"Mean: {mean_m / 1000:.2f} km\nMedian: {med_m / 1000:.2f} km\n> 2 km: {gt2_pct:.1f}% pop.",
            ha="left", va="top", fontsize=C.FS_ANNOT, zorder=15,
        )
        C.panel_title(
            fig, ax_m, tag_l, title_m,
            sub="Extended-graph shortest path (Konak study area)",
            x_mm=x_tag, top_mm=y2_top,
        )

    sm_d = plt.cm.ScalarMappable(cmap=C.SEQ, norm=norm_d)
    sm_d.set_array([])
    cb_d = fig.colorbar(sm_d, cax=cax_d, orientation="horizontal", extend="max")
    cb_d.set_ticks([0, 1, 2, 3, 4])
    cb_d.set_ticklabels(["0 km", "1 km", "2 km", "3 km", "≥ 4 km"])
    cb_d.ax.tick_params(labelsize=C.FS_TICK, pad=1.5)
    cb_d.set_label("Baseline network distance to nearest facility (km)", fontsize=C.FS_LABEL, color=C.INK, labelpad=2.0)
    cb_d.outline.set_linewidth(0.45)
    cb_d.outline.set_edgecolor(C.FRAME_EDGE)

    # ------------------------------------------------------------------
    # Panel (d): Hospital-only vs Fire-only share averted at k = 500
    # ------------------------------------------------------------------
    fmodels = [
        ("B_ke",  "Index-driven"),
        ("B_haz", "Ground-driven"),
        ("B_mix", "Mixed"),
        ("B_emp", "Empirical (2020)"),
    ]
    n_l = len(MAIN_LISTS)
    y_l = np.arange(n_l)
    k500_summary = {}
    ax_d0 = None

    for m_idx, (mkey, mtitle) in enumerate(fmodels):
        ax = fig.add_subplot(gs_bot[0, m_idx])
        if m_idx == 0:
            ax_d0 = ax
        sub_m = curves500[curves500["failure_model"] == mkey]

        # Random L6 reference lines for hospital (BRICK dotted) and fire (NAVY dashed)
        rnd_h = sub_m[(sub_m["list_name"] == "L6_random") & (sub_m["destination"] == "hospital")].iloc[0]
        rnd_f = sub_m[(sub_m["list_name"] == "L6_random") & (sub_m["destination"] == "fire")].iloc[0]
        ax.axvline(float(rnd_h["averted_capped10km_loss_m_share_pct"]), color=C.BRICK, lw=0.85, ls=":", alpha=0.80, zorder=2)
        ax.axvline(float(rnd_f["averted_capped10km_loss_m_share_pct"]), color=C.NAVY, lw=0.85, ls="--", alpha=0.80, zorder=2)

        k500_summary[mkey] = {
            "random_hosp_pct": round(float(rnd_h["averted_capped10km_loss_m_share_pct"]), 2),
            "random_fire_pct": round(float(rnd_f["averted_capped10km_loss_m_share_pct"]), 2),
            "lists": {},
        }

        xmax_m = max(float(rnd_h["averted_capped10km_loss_m_share_pct"]), float(rnd_f["averted_capped10km_loss_m_share_pct"]))
        for li, (lname, ldisp, _lcol) in enumerate(MAIN_LISTS):
            rh = sub_m[(sub_m["list_name"] == lname) & (sub_m["destination"] == "hospital")].iloc[0]
            rf = sub_m[(sub_m["list_name"] == lname) & (sub_m["destination"] == "fire")].iloc[0]
            vh, loh, hih = (
                float(rh["averted_capped10km_loss_m_share_pct"]),
                float(rh["averted_capped10km_loss_m_share_lo95"]),
                float(rh["averted_capped10km_loss_m_share_hi95"]),
            )
            vf, lof, hif = (
                float(rf["averted_capped10km_loss_m_share_pct"]),
                float(rf["averted_capped10km_loss_m_share_lo95"]),
                float(rf["averted_capped10km_loss_m_share_hi95"]),
            )
            xmax_m = max(xmax_m, hih, hif)

            # Connecting dumbbell segment
            ax.plot([vh, vf], [li, li], color=C.ROAD_MID, lw=1.0, zorder=2.5)
            # 95% CI whiskers
            ax.plot([loh, hih], [li - 0.14, li - 0.14], color=C.BRICK, lw=0.85, alpha=0.85, zorder=3)
            ax.plot([lof, hif], [li + 0.14, li + 0.14], color=C.NAVY, lw=0.85, alpha=0.85, zorder=3)
            # Markers
            ax.scatter(
                vh, li - 0.14, s=18, marker="o", facecolor=C.BRICK, edgecolor="white", lw=0.4, zorder=5,
                label="Hospital-only" if (m_idx == 3 and li == 0) else None,
            )
            ax.scatter(
                vf, li + 0.14, s=18, marker="D", facecolor=C.NAVY, edgecolor="white", lw=0.4, zorder=5,
                label="Fire-only" if (m_idx == 3 and li == 0) else None,
            )

            k500_summary[mkey]["lists"][lname] = {"hosp_pct": round(vh, 2), "fire_pct": round(vf, 2)}

        ax.set_yticks(y_l)
        if m_idx == 0:
            ax.set_yticklabels([x[1] for x in MAIN_LISTS], fontsize=C.FS_TICK, color=C.INK)
        else:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.set_xlim(0, max(19.0, xmax_m * 1.16))
        ax.set_title(mtitle, fontsize=C.FS_LABEL, fontweight="bold", color=C.INK, pad=3.5)
        ax.set_xlabel("Loss averted (%)", fontsize=C.FS_LABEL, labelpad=2.0)
        ax.tick_params(axis="x", labelsize=C.FS_TICK)
        ax.grid(axis="x", color=C.GRID, lw=0.45)
        ax.grid(axis="y", color=C.AREA_FILL, lw=0.4)

        if m_idx == 3:
            C.style_legend(ax, loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=C.FS_LEGEND, handlelength=1.2)

    # Panel (d) title placed cleanly above the 4 sub-panel titles (4.5 mm clearance)
    C.panel_title(
        fig, ax_d0, "d", "Hospital-only versus fire-only share of access loss averted at k = 500",
        sub="Capped-10 km distance loss averted (%) with 95% CRN bootstrap intervals; vertical lines = random L6 mean (hospital dotted, fire dashed)",
        x_mm=M, top_mm=d_top_axes_mm + 5.0,
    )

    meta = C.save_nh_figure(fig, C.FIG_SUPP / "figS6_emergency_access_setting")
    summary = {
        "files": meta,
        "facilities": {
            "hosp_total": r4a["hosp_total_n"],
            "hosp_konak": r4a["hosp_konak_n"],
            "hosp_buf3km": r4a["hosp_buf3km_n"],
            "hosp_emergency": r4a["hosp_emergency_yes_n"],
            "fire_total": r4a["fire_total_n"],
            "fire_konak": r4a["fire_konak_n"],
            "fire_buf3km": r4a["fire_buf3km_n"],
        },
        "baseline_distances_m": {
            "ext_hosp_mean": round(r4a["base_ext_hosp_mean_m"], 1),
            "noext_hosp_mean": round(r4a["base_noext_hosp_mean_m"], 1),
            "ext_hosp_emerg_mean": round(r4a["base_ext_hosp_emerg_mean_m"], 1),
            "ext_fire_mean": round(r4a["base_ext_fire_mean_m"], 1),
            "noext_fire_mean": round(r4a["base_noext_fire_mean_m"], 1),
            "ext_hosp_gt2km_pct": round(r4a["base_ext_hosp_gt2km_pct"], 2),
            "ext_fire_gt2km_pct": round(r4a["base_ext_fire_gt2km_pct"], 2),
        },
        "k500_hospital_vs_fire": k500_summary,
    }
    common.write_json(summary, C.OUT_REV2 / "figS6_summary.json")
    return summary


if __name__ == "__main__":
    build_fig_s6()
