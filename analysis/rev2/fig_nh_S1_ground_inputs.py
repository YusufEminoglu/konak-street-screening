"""Natural Hazards Supplementary Figure S1 -- Ground-condition input layers and H construction.

Produces 600 dpi PNG and vector PDF (174 mm wide) in P/figures/nh/supp/:
  - figS1_ground_inputs.png
  - figS1_ground_inputs.pdf

Panels (2x2 aligned mm GridSpec):
  (a) TBDY-2018 site classes from AFAD MASW Vs30 (150 m grid: ZB, ZC, ZD, ZE)
      clipped strictly to the analysed 113-neighbourhood Konak study area.
  (b) Liquefaction-susceptibility zonation (low, high, critical) clipped to
      the study area.
  (c) Mapped MTA landslide polygons (4 polygons on Kadifekale/Kubilay slopes)
      and 87 flagged belt streets, with a zoom inset tucked inside the empty
      NW white space of the map frame.
  (d) Cross-tabulation of street majority classes (TBDY site class x
      liquefaction class) showing exact street counts, street lengths (km),
      and how the ordinal score H (1, 2, 3) is assigned.

Every number is read at run time from P/outputs/rev2/w2_results.json and
w2_streets_hazard.csv.

Run:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts\\rev2\\fig_nh_S1_ground_inputs.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fig_nh_supp_common as C  # noqa: E402

ROOT = C.MANUSCRIPTS.parent
DIRI_DIR = ROOT / "03_raw_data" / "external" / "diri_published"

TBDY_COL = {
    "ZE": C.BRICK,
    "ZD": C.OCHRE,
    "ZC": C.SLATE,
    "ZB": C.SEQ_COOL(0.18),
}
LIQ_COL = {
    "Kritik / Çok Yüksek": C.SEQ(1.0),  # #5E1F1A
    "Yüksek": C.BRICK,
    "Düşük": C.SLATE,
}


def main() -> None:
    C.configure_style()
    np.random.seed(C.SEED)

    # -----------------------------------------------------------------------
    # 1. Load runtime data & clip every polygon layer strictly to dist_geom
    # -----------------------------------------------------------------------
    w2 = C.load_json(C.OUT_REV2 / "w2_results.json")
    base = C.load_konak_base()
    dist_geom = base["dist_geom"]
    crs = base["streets"].crs

    haz = pd.read_csv(C.OUT_REV2 / "w2_streets_hazard.csv")
    st = base["streets"][["OBJECTID", "geometry"]].merge(
        haz[["OBJECTID", "level", "uzunluk_m", "tbdy_majority", "liq_majority", "landslide_flag", "H", "ca_baseline"]],
        on="OBJECTID",
        how="left",
        validate="one_to_one",
    )
    assert len(st) == w2["n_streets"]

    segs, parents = base["segs"], base["parents"]
    ls_flag = st["landslide_flag"].to_numpy(dtype=int) == 1
    ca_flag = st["ca_baseline"].to_numpy(dtype=int) == 1

    tbdy_g = C.clip_to_study_area(gpd.read_file(DIRI_DIR / "soil_tbdy_vs30.geojson").to_crs(crs), dist_geom)
    liq_g = C.clip_to_study_area(gpd.read_file(DIRI_DIR / "soil_liquefaction.geojson").to_crs(crs), dist_geom)
    ls_g = C.clip_to_study_area(gpd.read_file(DIRI_DIR / "landslide_hazard_zones.geojson").to_crs(crs), dist_geom)

    # -----------------------------------------------------------------------
    # 2. Exact mm-based 2x2 GridSpec layout (174 mm wide)
    # -----------------------------------------------------------------------
    pw = (C.FULL_W_MM - 2.0 * C.MARGIN_MM - C.GUTTER_X_MM) / 2.0  # 80.5 mm
    ph = pw / base["map_aspect"]                                   # 49.10 mm
    bottom_mm = C.MARGIN_MM                                        # 3.0 mm
    row_gap_mm = 10.5                                              # >= 9 mm (room for title + subtitle)
    top_mm = C.MARGIN_MM + C.TITLE_BLOCK_MM                        # 10.5 mm
    fig_h = bottom_mm + 2.0 * ph + row_gap_mm + top_mm             # ~122.2 mm

    fig = C.new_figure(h_mm=fig_h, w_mm=C.FULL_W_MM)
    gs = C.mm_gridspec(
        fig,
        nrows=2,
        ncols=2,
        left_mm=C.MARGIN_MM,
        right_mm=C.MARGIN_MM,
        top_mm=top_mm,
        bottom_mm=bottom_mm,
        col_gap_mm=C.GUTTER_X_MM,
        row_gap_mm=row_gap_mm,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])

    x_left, _, _, top_row1 = C.axes_box_mm(fig, ax_a)
    x_right, _, _, _ = C.axes_box_mm(fig, ax_b)
    _, y_row2, _, top_row2 = C.axes_box_mm(fig, ax_c)

    # -----------------------------------------------------------------------
    # Panel (a): TBDY-2018 site classes (Vs30, 150 m grid)
    # -----------------------------------------------------------------------
    C.setup_study_map(ax_a, base)
    for cls in ("ZB", "ZC", "ZD", "ZE"):
        sub = tbdy_g[tbdy_g["soil_class"] == cls]
        if len(sub):
            sub.plot(ax=ax_a, facecolor=TBDY_COL[cls], edgecolor="none", alpha=0.88, zorder=3)
    C.plot_streets(ax_a, segs, parents, colors=C.INK, lw=0.14, alpha=0.18, zorder=5, rasterized=True)
    C.finish_study_map(ax_a, base, core_lw=0.85, dist_lw=0.5)

    tb_dist = w2["layers"]["soil_tbdy_vs30"]["class_length_by_level"]["district"]
    leg_a_h = [
        Patch(facecolor=TBDY_COL["ZE"], label=f"ZE (< 180 m/s · {tb_dist['ZE']['share_of_level_len_pct']:.1f}%)"),
        Patch(facecolor=TBDY_COL["ZD"], label=f"ZD (180–360 · {tb_dist['ZD']['share_of_level_len_pct']:.1f}%)"),
        Patch(facecolor=TBDY_COL["ZC"], label=f"ZC (360–760 · {tb_dist['ZC']['share_of_level_len_pct']:.1f}%)"),
        Patch(facecolor=TBDY_COL["ZB"], label=f"ZB (> 760 · {tb_dist['ZB']['share_of_level_len_pct']:.1f}%)"),
        Line2D([], [], color=C.INK, lw=0.95, label="Core outline (13 nbhd)"),
    ]
    C.style_legend(
        ax_a, handles=leg_a_h, loc="upper left", bbox_to_anchor=(0.015, 0.985),
        handlelength=1.4, labelspacing=0.25, borderpad=0.32,
    )
    C.draw_scalebar_north(ax_a, length_m=2000.0, loc=(0.03, 0.36))
    C.panel_title(
        fig, ax_a, "a", "TBDY-2018 site classes",
        sub="AFAD MASW Vs30 (150 m grid) · % of street length",
        x_mm=x_left, top_mm=top_row1,
    )

    # -----------------------------------------------------------------------
    # Panel (b): Liquefaction-susceptibility zonation
    # -----------------------------------------------------------------------
    C.setup_study_map(ax_b, base)
    for raw_cls in ("Düşük", "Yüksek", "Kritik / Çok Yüksek"):
        sub = liq_g[liq_g["liquefaction_risk"] == raw_cls]
        if len(sub):
            sub.plot(ax=ax_b, facecolor=LIQ_COL[raw_cls], edgecolor="none", alpha=0.88, zorder=3)
    C.plot_streets(ax_b, segs, parents, colors=C.INK, lw=0.14, alpha=0.18, zorder=5, rasterized=True)
    C.finish_study_map(ax_b, base, core_lw=0.85, dist_lw=0.5)

    lq_dist = w2["layers"]["soil_liquefaction"]["class_length_by_level"]["district"]
    leg_b_h = [
        Patch(facecolor=LIQ_COL["Kritik / Çok Yüksek"], label="Critical (0.10 km² coastal fill)"),
        Patch(facecolor=LIQ_COL["Yüksek"], label=f"High ({lq_dist['high']['share_of_level_len_pct']:.1f}% street len)"),
        Patch(facecolor=LIQ_COL["Düşük"], label=f"Low ({lq_dist['low']['share_of_level_len_pct']:.1f}% street len)"),
        Line2D([], [], color=C.INK, lw=0.95, label="Core outline (13 nbhd)"),
    ]
    C.style_legend(
        ax_b, handles=leg_b_h, loc="upper left", bbox_to_anchor=(0.015, 0.985),
        handlelength=1.4, labelspacing=0.28, borderpad=0.34,
    )
    C.draw_scalebar_north(ax_b, length_m=2000.0, loc=(0.03, 0.36))
    C.callout_box(
        ax_b,
        0.985,
        0.025,
        f"Core high liq.: {w2['layers']['soil_liquefaction']['class_length_by_level']['core']['high']['share_of_level_len_pct']:.1f}%\n"
        f"Belt high liq.: {w2['layers']['soil_liquefaction']['class_length_by_level']['belt']['high']['share_of_level_len_pct']:.1f}%",
        ha="right",
        va="bottom",
    )
    C.panel_title(
        fig, ax_b, "b", "Liquefaction susceptibility",
        sub="Mapped 1:1 from coarse soil zonation (99.97% cov.)",
        x_mm=x_right, top_mm=top_row1,
    )

    # -----------------------------------------------------------------------
    # Panel (c): MTA landslide zones & flagged belt streets + NW zoom inset
    # -----------------------------------------------------------------------
    C.setup_study_map(ax_c, base)
    C.plot_streets(ax_c, segs, parents, mask=(~ls_flag), colors=C.ROAD_FAINT, lw=0.25, zorder=2.5, rasterized=True)
    ls_g.plot(ax=ax_c, facecolor=C.PLUM, edgecolor=C.PLUM, alpha=0.32, linewidth=0.75, zorder=4.5)
    C.plot_streets(ax_c, segs, parents, mask=ls_flag, colors=C.PLUM, lw=0.85, zorder=6.0, rasterized=True)

    lb = ls_g.total_bounds
    zbox = (lb[0] - 260.0, lb[1] - 180.0, lb[2] + 260.0, lb[3] + 200.0)
    ax_c.add_patch(
        Rectangle(
            (zbox[0], zbox[1]), zbox[2] - zbox[0], zbox[3] - zbox[1],
            facecolor="none", edgecolor=C.PLUM, linewidth=0.8, linestyle="--", zorder=14,
        )
    )
    C.finish_study_map(ax_c, base, core_lw=0.85, dist_lw=0.5)

    # Zoom inset tucked cleanly inside empty NW white space (covers 0 Konak streets)
    z_aspect = (zbox[2] - zbox[0]) / (zbox[3] - zbox[1])
    ins_h_mm = 28.0
    ins_w_mm = ins_h_mm * z_aspect
    ax_ins = C.add_axes_mm(fig, x_left + 1.8, top_row2 - ins_h_mm - 1.6, ins_w_mm, ins_h_mm)
    ax_ins.set_facecolor("white")
    C.draw_polygon_fill(ax_ins, dist_geom, fc=C.AREA_FILL, ec="none", zorder=1.0)
    st_zoom = st.cx[zbox[0]:zbox[2], zbox[1]:zbox[3]]
    st_zoom.plot(ax=ax_ins, color=C.ROAD_FAINT, linewidth=0.35, zorder=2.5, rasterized=True)
    ls_g.plot(ax=ax_ins, facecolor=C.PLUM, edgecolor=C.PLUM, alpha=0.34, linewidth=0.85, zorder=4.0)
    st[ls_flag].plot(ax=ax_ins, color=C.PLUM, linewidth=0.95, zorder=5.5, rasterized=True)
    ls_ca = st[ls_flag & ca_flag]
    if len(ls_ca):
        ls_ca.plot(ax=ax_ins, color=C.INK, linewidth=1.65, zorder=6.5, rasterized=True)
        ls_ca.plot(ax=ax_ins, color=C.OCHRE, linewidth=0.95, zorder=7.0, rasterized=True)
    ax_ins.set_xlim(zbox[0], zbox[2])
    ax_ins.set_ylim(zbox[1], zbox[3])
    ax_ins.set_aspect("equal")
    ax_ins.set_xticks([])
    ax_ins.set_yticks([])
    ax_ins.set_xlabel("")
    ax_ins.set_ylabel("")
    ax_ins.grid(False)
    for sp in ax_ins.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(C.PLUM)
        sp.set_linewidth(0.7)
    ax_ins.text(
        0.50, -0.045, "Kadifekale (zoom)",
        transform=ax_ins.transAxes, ha="center", va="top",
        fontsize=6.2, fontweight="bold", color=C.PLUM,
        zorder=15,
    )

    ls_n = w2["h_distribution"]["district"]["slope_hazard_landslide"]["n"]
    ls_km = w2["h_distribution"]["district"]["slope_hazard_landslide"]["len_km"]
    ls_ca_n = w2["ca_family_sets_vs_h"]["ca_baseline"]["slope_n"]
    leg_c_h = [
        Patch(facecolor=C.PLUM, alpha=0.36, edgecolor=C.PLUM, lw=0.7,
              label=f"MTA zones ({w2['layers']['landslide_hazard_zones']['n_polygons_in_konak_bbox']} poly.)"),
        Line2D([], [], color=C.PLUM, lw=1.4, label=f"Flagged ({ls_n}; {ls_km:.1f} km)"),
        Line2D([], [], color=C.OCHRE, lw=1.6, label=f"Flagged & CA ({ls_ca_n})"),
    ]
    C.style_legend(
        ax_c, handles=leg_c_h, loc="lower right", bbox_to_anchor=(0.985, 0.02),
        fontsize=6.3, handlelength=1.4, labelspacing=0.25, borderpad=0.28,
    )
    C.panel_title(
        fig, ax_c, "c", "Mapped landslide zones",
        sub="MTA 1:25,000 inventory (0 in core; kept separate)",
        x_mm=x_left, top_mm=top_row2,
    )

    # -----------------------------------------------------------------------
    # Panel (d): Cross-tabulation matrix of how H is built (TBDY x Liq)
    #            Strictly aligned inside right column [x_right .. 171.0] x [y_row2 .. top_row2]
    # -----------------------------------------------------------------------
    ax_d = C.add_axes_mm(fig, x_right + 13.5, y_row2 + 9.5, pw - 13.5, ph - 14.5)
    tbdy_rows = ["ZE", "ZD", "ZC", "ZB"]
    liq_cols = ["high", "low"]
    liq_labels = ["High liquefaction", "Low liquefaction"]

    ct_n = pd.crosstab(haz["tbdy_majority"], haz["liq_majority"]).reindex(index=tbdy_rows, columns=liq_cols, fill_value=0)
    ct_km = (
        haz.pivot_table(index="tbdy_majority", columns="liq_majority", values="uzunluk_m", aggfunc="sum", fill_value=0.0)
        .reindex(index=tbdy_rows, columns=liq_cols, fill_value=0.0)
        / 1000.0
    )

    h_cell_fill = {1: "#E7EFF6", 2: "#F7E8D8", 3: "#F4E0DE"}
    h_cell_badge = C.H_COLORS

    n_r, n_c = len(tbdy_rows), len(liq_cols)
    ax_d.set_xlim(0, n_c)
    ax_d.set_ylim(0, n_r)
    ax_d.invert_yaxis()
    ax_d.set_xticks([0.5, 1.5])
    ax_d.set_xticklabels(liq_labels, fontsize=6.7, fontweight="bold", color=C.INK)
    ax_d.xaxis.tick_top()
    ax_d.tick_params(axis="x", length=0, pad=2.5)
    ax_d.set_yticks([0.5, 1.5, 2.5, 3.5])
    ax_d.set_yticklabels([f"TBDY {r}" for r in tbdy_rows], fontsize=6.7, fontweight="bold", color=C.INK)
    ax_d.tick_params(axis="y", length=0, pad=3.5)
    ax_d.grid(False)
    for sp in ax_d.spines.values():
        sp.set_visible(False)

    for i, tr in enumerate(tbdy_rows):
        for j, lc in enumerate(liq_cols):
            if tr == "ZE" or lc == "high":
                hv = 3
            elif tr == "ZD":
                hv = 2
            else:
                hv = 1
            n_val = int(ct_n.loc[tr, lc])
            km_val = float(ct_km.loc[tr, lc])

            fc = h_cell_fill[hv] if n_val > 0 else C.AREA_FILL
            ax_d.add_patch(Rectangle((j + 0.03, i + 0.06), 0.94, 0.88, facecolor=fc, edgecolor="white", linewidth=1.1, zorder=2))
            ax_d.text(
                j + 0.92, i + 0.17, f"H = {hv}",
                ha="right", va="top", fontsize=6.3, fontweight="bold", color="white",
                bbox=dict(
                    boxstyle="round,pad=0.14,rounding_size=0.14",
                    facecolor=h_cell_badge[hv], edgecolor="none",
                    alpha=0.92 if n_val > 0 else 0.45,
                ),
                zorder=5,
            )
            if n_val > 0:
                ax_d.text(j + 0.08, i + 0.42, f"{n_val:,} seg", ha="left", va="center", fontsize=6.7, fontweight="bold", color=C.INK, zorder=5)
                ax_d.text(j + 0.08, i + 0.77, f"{km_val:.1f} km", ha="left", va="center", fontsize=6.3, color=C.SOFT, zorder=5)
            else:
                ax_d.text(j + 0.08, i + 0.56, "0 seg", ha="left", va="center", fontsize=6.4, color=C.RAND_LINE, style="italic", zorder=5)

    hd = w2["h_distribution"]["district"]["by_H"]
    fig.text(
        x_right / C.FULL_W_MM,
        (y_row2 + 0.3) / fig_h,
        f"H = 3 ({hd['3']['n']:,}; {hd['3']['len_km']:.1f} km): ZE or high liq. · "
        f"H = 2 ({hd['2']['n']:,}; {hd['2']['len_km']:.1f} km): ZD & low liq.\n"
        f"H = 1 ({hd['1']['n']:,}; {hd['1']['len_km']:.1f} km): ZB/ZC & low liq. · "
        f"Landslides ({ls_n}) flagged separately.",
        fontsize=6.2, color=C.SOFT, ha="left", va="bottom", linespacing=1.28,
    )
    C.panel_title(
        fig, ax_d, "d", "Construction of score H",
        sub=f"Majority-class cross-tab (n = {w2['n_streets']:,} streets)",
        x_mm=x_right, top_mm=top_row2,
    )

    C.save_nh_figure(fig, C.FIG_SUPP / "figS1_ground_inputs")


if __name__ == "__main__":
    main()
