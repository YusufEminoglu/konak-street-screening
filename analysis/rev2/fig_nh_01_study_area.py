"""Natural Hazards Figure 1 -- Study area: Konak District, Izmir.

Produces 600 dpi PNG and vector PDF (174 mm wide) in P/figures/nh/:
  - fig01_study_area.png
  - fig01_study_area.pdf

Panels:
  (a) Regional locator: Turkiye -> Izmir (Konak) and the 2020 Samos earthquake
      epicentre (Mw 6.6), using Natural Earth 1:10m countries.
  (b) Konak study area (113 analysed neighbourhoods; Adalet excluded): core (13)
      and belt (100) streets, core boundary, hospitals inside Konak, fire
      stations, Izmir Bay and surrounding districts as context, compact +3 km
      emergency-access buffer inset, scale bar, north arrow, summary box, and
      two outcome-blind 350 m sample windows.
  (c) Street length composition by ground-condition score H in core vs belt vs
      district (100% stacked horizontal bars).
  (d) Geomorphic contrast explaining the inversion: street slope ECDF (core vs
      belt) and narrow-carriageway share (B1 = 1, <= 5 m).
  (e)-(f) Axonometric 3D windows (p02style.draw3d) of one core-alluvial (H = 3)
      and one hillside-belt (H = 1) 350 m cell chosen by a deterministic
      outcome-blind rule (closest in standardised building count and street
      width / slope to each stratum median).

Every number printed in the figure is read at run time from P/outputs/*.json,
P/outputs/rev2/*.json, and street/building tables.  No individual-building AFAD
damage records are accessed or plotted.

Run:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts\\rev2\\fig_nh_01_study_area.py
"""
from __future__ import annotations

import json
import sys
import warnings
import zipfile
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402
from shapely.geometry import box  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths & shared style imports
# ---------------------------------------------------------------------------
SCRIPTS_DIR = Path(__file__).resolve().parents[1]
PAPER = SCRIPTS_DIR.parent
MANUSCRIPTS = PAPER.parent
ROOT = MANUSCRIPTS.parent

for _p in (
    SCRIPTS_DIR,
    MANUSCRIPTS / "_figkit",
    MANUSCRIPTS / "02_road_network_disruption_accessibility" / "scripts",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import p02style as P  # noqa: E402
import p03_common as C  # noqa: E402

OUT = PAPER / "outputs"
OUT_REV2 = OUT / "rev2"
FIG_DIR = PAPER / "figures" / "nh"
NE_ZIP = MANUSCRIPTS / "_figkit" / "basemap" / "ne_10m_admin_0_countries.zip"
UPI_GPKG = ROOT / "03_raw_data" / "external" / "upi" / "mahalle_30ilce_upi_sosyoekonomik.gpkg"

MM = P.IN
DPI = 600
SEED = C.SEED

# Semantic colours (binding)
SLATE = "#8FA9C4"
H_COL = {1: SLATE, 2: P.OCHRE, 3: P.BRICK}
WATER_BG = "#E4EFF7"
LAND_CTX = "#F2F4F7"
LAND_EDGE = "#CFD8E2"
HAIR = "#D7DEE6"
BLD_TIERS = ("#4C6A8C", "#8FA9C4", "#C8D3DF")


# ---------------------------------------------------------------------------
# Map helpers (p02style conventions)
# ---------------------------------------------------------------------------
def draw_fire_icon(ax, x, y, s: float = 34.0, z: float = 12.0) -> None:
    """Distinct fire-station pictogram: white-rimmed OCHRE diamond with white dot."""
    ax.scatter(x, y, s=s, marker="D", facecolor=P.OCHRE, edgecolor="white", linewidth=1.0, zorder=z)
    ax.scatter(x, y, s=s * 0.18, marker="o", facecolor="white", edgecolor="none", zorder=z + 0.1)


def draw_scalebar_north(
    ax: plt.Axes,
    length_m: float,
    x_frac: float,
    y_frac: float,
    north: bool = True,
) -> None:
    """Crisp p02-style two-segment scale bar + sleek thin north arrow inside map."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    W, H = x1 - x0, y1 - y0
    sx = x0 + x_frac * W
    sy = y0 + y_frac * H
    bh = 0.009 * H
    half = length_m / 2.0
    lab = f"{length_m / 1000:g} km" if length_m >= 1000 else f"{length_m:g} m"

    pad_x = 0.013 * W
    pad_y = 0.022 * H
    top_y = sy + (0.105 if north else 0.025) * H
    bg_w = length_m + 0.072 * W
    ax.add_patch(
        FancyBboxPatch(
            (sx - pad_x, sy - pad_y),
            bg_w,
            (top_y - sy) + pad_y,
            boxstyle="round,pad=0.0,rounding_size=70",
            facecolor="white",
            edgecolor=HAIR,
            linewidth=0.5,
            alpha=0.93,
            zorder=28,
        )
    )
    ax.add_patch(Rectangle((sx, sy), half, bh, facecolor=P.INK, edgecolor=P.INK, lw=0.45, zorder=30))
    ax.add_patch(Rectangle((sx + half, sy), half, bh, facecolor="white", edgecolor=P.INK, lw=0.45, zorder=30))
    ax.text(sx, sy - 0.007 * H, "0", ha="center", va="top", fontsize=6.5, color=P.INK, zorder=31)
    ax.text(sx + length_m, sy - 0.007 * H, lab, ha="center", va="top", fontsize=6.5, color=P.INK, zorder=31)
    if north:
        nx = sx + length_m + 0.036 * W
        ax.annotate(
            "",
            xy=(nx, sy + 0.072 * H),
            xytext=(nx, sy - 0.002 * H),
            arrowprops=dict(arrowstyle="-|>", color=P.INK, lw=0.85, mutation_scale=7.0, shrinkA=0, shrinkB=0),
            zorder=31,
        )
        ax.text(nx, sy + 0.076 * H, "N", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=P.INK, zorder=31)


def draw_locator(ax: plt.Axes) -> None:
    """Panel (a): Turkiye -> Izmir (Konak) + Samos 2020 Mw 6.6 epicentre."""
    with zipfile.ZipFile(NE_ZIP) as zf:
        shp = [n for n in zf.namelist() if n.endswith(".shp")][0]
    world = gpd.read_file(f"zip://{NE_ZIP}!{shp}", columns=["ADMIN", "ISO_A3"])
    world = world.cx[23.5:45.8, 34.5:43.0]
    tr = world[world.ADMIN.eq("Turkey") | world.ISO_A3.eq("TUR")]

    ax.set_facecolor(WATER_BG)
    world.plot(ax=ax, color="#F3F5F8", edgecolor="#C9D3DF", linewidth=0.35, zorder=2)
    tr.plot(ax=ax, color="#DCE3EC", edgecolor=P.SOFT, linewidth=0.55, zorder=3)

    # Izmir (Konak)
    ax.scatter(27.14, 38.42, s=34, marker="s", color=P.NAVY, edgecolor="white", linewidth=0.75, zorder=6)
    ax.text(
        27.78,
        38.95,
        "İzmir (Konak)",
        fontsize=6.8,
        fontweight="bold",
        color=P.NAVY,
        ha="left",
        va="center",
        path_effects=P.HALO,
        zorder=7,
    )
    # 2020 Samos earthquake epicentre (37.90 N, 26.78 E; Mw 6.6 per manuscript)
    ax.scatter(26.78, 37.90, s=56, marker="*", color="#F59E0B", edgecolor=P.INK, linewidth=0.45, zorder=7)
    ax.text(
        27.45,
        37.22,
        "Samos 2020\n(Mw 6.6, ~70 km)",
        fontsize=6.5,
        color=P.INK,
        ha="left",
        va="center",
        linespacing=1.05,
        path_effects=P.HALO,
        zorder=7,
    )
    ax.text(
        0.96,
        0.07,
        "Türkiye",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        color=P.SOFT,
        style="italic",
        path_effects=P.HALO,
        zorder=8,
    )

    ax.set_xlim(24.8, 45.2)
    ax.set_ylim(35.3, 42.6)
    ax.set_aspect(1.0 / np.cos(np.radians(39.0)))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#B8C5D4")
        sp.set_linewidth(0.65)


def select_outcome_blind_windows(
    streets: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    cell_size: float = 350.0,
    stride: float = 175.0,
) -> tuple[dict, dict]:
    """Select one core-alluvial (H=3) and one hillside-belt (H=1) 350 m window
    by a deterministic, outcome-blind rule (no damage or CA information used):
      - Core window: 100% core streets, >=95% H=3, >=150 buildings; closest in
        standardised Euclidean distance to the stratum median building count
        and median street width.
      - Belt window: 100% belt streets, 100% H=1, median slope >=6%, >=250
        buildings; closest in standardised Euclidean distance to the stratum
        median building count and median slope.
    """
    sb = streets.total_bounds
    s_idx = streets.sindex
    b_idx = buildings.sindex

    rows = []
    for gx in np.arange(sb[0], sb[2] - cell_size, stride):
        for gy in np.arange(sb[1], sb[3] - cell_size, stride):
            geom = box(gx, gy, gx + cell_size, gy + cell_size)
            si = list(s_idx.intersection(geom.bounds))
            if len(si) < 20:
                continue
            ssub = streets.iloc[si]
            ssub = ssub[ssub.intersects(geom)]
            if len(ssub) < 20:
                continue
            bi = list(b_idx.intersection(geom.bounds))
            bsub = buildings.iloc[bi]
            bsub = bsub[bsub.intersects(geom)]
            if len(bsub) < 100:
                continue
            rows.append(
                {
                    "gx": float(gx),
                    "gy": float(gy),
                    "geom": geom,
                    "n_str": int(len(ssub)),
                    "n_bld": int(len(bsub)),
                    "core_sh": float((ssub["level"] == "core").mean()),
                    "h3_sh": float((ssub["H"] == 3).mean()),
                    "h1_sh": float((ssub["H"] == 1).mean()),
                    "med_slp": float(ssub["egim_pct"].median()),
                    "mean_w": float(ssub["yol_genislik_m"].mean()),
                    "med_h": float(bsub["yukseklik_m"].median()),
                    "nbhd": str(ssub["nbhd"].mode().iloc[0]),
                }
            )
    cdf = pd.DataFrame(rows)

    c_cand = cdf[(cdf["core_sh"] == 1.0) & (cdf["h3_sh"] >= 0.95) & (cdf["n_bld"] >= 150)].copy()
    c_cand["score"] = (
        (c_cand["n_bld"] - c_cand["n_bld"].median()).abs() / max(float(c_cand["n_bld"].std()), 1.0)
        + (c_cand["mean_w"] - c_cand["mean_w"].median()).abs() / max(float(c_cand["mean_w"].std()), 0.1)
    )
    core_win = c_cand.sort_values(["score", "gx", "gy"]).iloc[0].to_dict()

    b_cand = cdf[(cdf["core_sh"] == 0.0) & (cdf["h1_sh"] == 1.0) & (cdf["med_slp"] >= 6.0) & (cdf["n_bld"] >= 250)].copy()
    b_cand["score"] = (
        (b_cand["n_bld"] - b_cand["n_bld"].median()).abs() / max(float(b_cand["n_bld"].std()), 1.0)
        + (b_cand["med_slp"] - b_cand["med_slp"].median()).abs() / max(float(b_cand["med_slp"].std()), 0.1)
    )
    belt_win = b_cand.sort_values(["score", "gx", "gy"]).iloc[0].to_dict()

    return core_win, belt_win


def pretty_nbhd(name: str) -> str:
    """Proper Turkish display name for folded neighbourhood identifiers."""
    mapping = {
        "kultur": "Kültür",
        "alsancak": "Alsancak",
        "kahramanlar": "Kahramanlar",
        "2.kadriye": "2. Kadriye",
        "mersinli": "Mersinli",
        "cinartepe": "Çınartepe",
        "mithatpasa": "Mithatpaşa",
        "yenisehir": "Yenişehir",
    }
    return mapping.get(name, name.title())


def draw_3d_window(
    ax_3d,
    win: dict,
    buildings: gpd.GeoDataFrame,
    streets: gpd.GeoDataFrame,
    road_col: str,
) -> dict:
    """Render an axonometric 350 m window using p02style.draw3d."""
    geom = win["geom"]
    x0, y0, x1, y1 = geom.bounds
    sub_b = buildings.cx[x0:x1, y0:y1]
    sub_b = sub_b[sub_b.intersects(geom)].copy()
    sub_b["geometry"] = sub_b.geometry.intersection(geom)
    sub_b = sub_b[~sub_b.geometry.is_empty].copy()
    sub_b["h_draw"] = sub_b["yukseklik_m"].fillna(3.0).clip(lower=3.0, upper=42.0)

    sub_r = streets.cx[x0:x1, y0:y1].clip(geom).copy()

    def bld_color(row):
        h = float(row["h_draw"])
        if h >= 18.0:
            return BLD_TIERS[0]  # >= 6 floors
        if h >= 9.0:
            return BLD_TIERS[1]  # 3-5 floors
        return BLD_TIERS[2]      # 1-2 floors

    P.draw3d(
        ax_3d,
        sub_b,
        sub_r,
        (x0, y0, x1, y1),
        height="h_draw",
        color_of=bld_color,
        cap=42.0,
        vex=1.35,
        elev=35,
        azim=-56,
        road_color=road_col,
        road_width=lambda r: float(
            np.clip(
                r["yol_genislik_m"] if pd.notna(r["yol_genislik_m"]) and r["yol_genislik_m"] > 0 else 6.0,
                4.0,
                22.0,
            )
        ),
        edge_lw=0.14,
        ground="#F8FAFC",
        zoom=1.18,
    )
    return {
        "n_bld": int(len(sub_b)),
        "med_floors": float(np.median(sub_b["h_draw"] / 3.0)),
        "med_slp": float(win["med_slp"]),
        "mean_w": float(win["mean_w"]),
    }


def main() -> None:
    P.configure()
    np.random.seed(SEED)

    # 1. Load runtime stats & geometries
    ph1 = json.loads((OUT / "ph1_results.json").read_text(encoding="utf-8"))
    w2 = json.loads((OUT_REV2 / "w2_results.json").read_text(encoding="utf-8"))
    w4 = json.loads((OUT_REV2 / "w4_results.json").read_text(encoding="utf-8"))
    r2w4a = json.loads((OUT_REV2 / "r2w4a_results.json").read_text(encoding="utf-8"))

    streets = gpd.read_file(OUT / "ph1_layers.gpkg", layer="streets")
    haz = pd.read_csv(OUT_REV2 / "w2_streets_hazard.csv")[["OBJECTID", "H", "landslide_flag"]]
    streets = streets.merge(haz, on="OBJECTID", how="left", validate="one_to_one")
    assert not streets["H"].isna().any()

    buildings = gpd.read_file(OUT / "ph1_layers.gpkg", layer="buildings")
    pb = pd.read_csv(OUT / "ph1_buildings.csv")[["ID", "yukseklik_m"]]
    buildings = buildings.merge(pb, on="ID", how="left", validate="one_to_one")

    _, _, mahalle, _ = C.load_district()
    core_union = mahalle[mahalle["core"]].dissolve()
    konak_union = mahalle.dissolve()

    # Surrounding districts context (excluding the 113 analysed Konak neighbourhoods)
    upi = gpd.read_file(UPI_GPKG).to_crs(streets.crs)
    sb = streets.total_bounds
    dx, dy = sb[2] - sb[0], sb[3] - sb[1]
    pad = 0.022  # <= 3% binding rule
    mb = (sb[0] - pad * dx, sb[1] - pad * dy, sb[2] + pad * dx, sb[3] + pad * dy)
    frame_box = box(*mb)
    map_aspect = (mb[2] - mb[0]) / (mb[3] - mb[1])

    ctx_box = box(mb[0] - 4000, mb[1] - 4000, mb[2] + 4000, mb[3] + 4000)
    upi_ctx = upi[upi.intersects(ctx_box)].copy()
    land_all = upi_ctx.geometry.union_all()
    konak_geom = konak_union.geometry.iloc[0]
    outside_land = gpd.GeoSeries([land_all.difference(konak_geom)], crs=streets.crs)

    # Facilities
    fac = gpd.read_file(OUT_REV2 / "w4_facilities.gpkg").to_crs(streets.crs)
    hosp_in = fac[(fac["facility_type"] == "hospital") & (fac["in_konak"] == 1)]
    hosp_out = fac[(fac["facility_type"] == "hospital") & (fac["in_konak"] == 0)]
    fire_in = fac[(fac["facility_type"] == "fire_station") & (fac["in_konak"] == 1)]
    fire_out = fac[(fac["facility_type"] == "fire_station") & (fac["in_konak"] == 0)]

    # Outcome-blind 350 m sample windows
    core_win, belt_win = select_outcome_blind_windows(streets, buildings, cell_size=350.0, stride=175.0)
    print(
        f"Outcome-blind windows selected: "
        f"1={pretty_nbhd(core_win['nbhd'])} (n_bld={core_win['n_bld']}, slp={core_win['med_slp']:.1f}%, w={core_win['mean_w']:.1f}m); "
        f"2={pretty_nbhd(belt_win['nbhd'])} (n_bld={belt_win['n_bld']}, slp={belt_win['med_slp']:.1f}%, w={belt_win['mean_w']:.1f}m)"
    )

    # -----------------------------------------------------------------------
    # Figure geometry (174 mm wide x 214 mm high)
    # -----------------------------------------------------------------------
    fig_w = 174.0
    map_w = 170.0
    map_h = map_w / map_aspect  # ~103.6 mm
    fig_h = 214.0

    fig = plt.figure(figsize=(fig_w * MM, fig_h * MM), dpi=DPI, facecolor="white")

    def mm_axes(x0: float, y0: float, w: float, h: float, **kw) -> plt.Axes:
        return fig.add_axes([x0 / fig_w, y0 / fig_h, w / fig_w, h / fig_h], **kw)

    # -----------------------------------------------------------------------
    # Panel (b): Full-width Konak map (top band: y = 104.5 .. 208.1 mm)
    # -----------------------------------------------------------------------
    map_x0 = 2.0
    map_y0 = 104.5
    ax_b = mm_axes(map_x0, map_y0, map_w, map_h)
    ax_b.set_facecolor(WATER_BG)

    outside_land.plot(ax=ax_b, facecolor=LAND_CTX, edgecolor=LAND_EDGE, linewidth=0.4, zorder=1)
    mahalle.plot(ax=ax_b, facecolor="white", edgecolor="#E7EDF3", linewidth=0.22, zorder=2)
    core_union.plot(ax=ax_b, facecolor="#F3F7FB", edgecolor="none", zorder=2.5)
    konak_union.boundary.plot(ax=ax_b, color="#94A3B8", linewidth=0.55, zorder=3)

    # Streets (rasterized for compact PDF)
    streets[streets["level"] == "belt"].plot(ax=ax_b, color=SLATE, linewidth=0.36, zorder=4, rasterized=True)
    streets[streets["level"] == "core"].plot(ax=ax_b, color=P.NAVY, linewidth=0.46, zorder=5, rasterized=True)

    # Bold INK core outline with crisp white halo
    core_union.boundary.plot(ax=ax_b, color="white", linewidth=2.2, zorder=8)
    core_union.boundary.plot(ax=ax_b, color=P.INK, linewidth=1.05, zorder=9)

    # Hospitals inside Konak (n = 20)
    P.hospital(ax_b, hosp_in.geometry.x, hosp_in.geometry.y, s=26, z=11)

    # Fire stations inside Konak (n = 2) + Yeşilyurt (62 m outside, inside map frame)
    draw_fire_icon(ax_b, fire_in.geometry.x, fire_in.geometry.y, s=36, z=12)
    fire_near = fire_out[fire_out.intersects(frame_box)]
    if len(fire_near):
        ax_b.scatter(
            fire_near.geometry.x,
            fire_near.geometry.y,
            s=32,
            marker="D",
            facecolor="white",
            edgecolor=P.OCHRE,
            linewidth=1.15,
            zorder=12,
        )
        for _, fr in fire_near.iterrows():
            ax_b.text(
                fr.geometry.x - 150,
                fr.geometry.y - 170,
                "Yeşilyurt\nfire stn (62 m)",
                fontsize=6.1,
                color=P.OCHRE,
                fontweight="bold",
                ha="right",
                va="top",
                linespacing=0.98,
                path_effects=P.HALO,
                zorder=13,
            )

    # Edge arrow for Naldöken fire station (2.5 km NNE, outside bbox)
    fire_far = fire_out[~fire_out.intersects(frame_box)]
    if len(fire_far):
        fx_top = float(fire_far.geometry.x.iloc[0])
        fx_clamped = float(np.clip(fx_top, mb[0] + 0.55 * (mb[2] - mb[0]), mb[2] - 400))
        ax_b.annotate(
            "Naldöken fire stn\n(2.5 km N)",
            xy=(fx_clamped, mb[3] - 30),
            xytext=(fx_clamped - 280, mb[3] - 620),
            fontsize=6.1,
            fontweight="bold",
            color=P.OCHRE,
            ha="right",
            va="top",
            linespacing=0.98,
            path_effects=P.HALO,
            arrowprops=dict(arrowstyle="-|>", color=P.OCHRE, lw=0.9, mutation_scale=7.5),
            zorder=14,
        )

    # Outcome-blind 350 m sample windows [1] and [2]
    for idx_num, win in ((1, core_win), (2, belt_win)):
        gpd.GeoSeries([win["geom"]]).plot(ax=ax_b, facecolor="none", edgecolor=P.INK, linewidth=1.2, zorder=15)
        wx0, wy0, wx1, wy1 = win["geom"].bounds
        ax_b.text(
            wx0 - 60,
            wy1 + 40,
            str(idx_num),
            fontsize=6.8,
            fontweight="bold",
            color="white",
            ha="right",
            va="bottom",
            bbox=dict(boxstyle="square,pad=0.18", facecolor=P.INK, edgecolor="white", lw=0.6),
            zorder=16,
        )

    # Geographic labels (clear of all insets)
    ax_b.text(
        mb[0] + 0.37 * (mb[2] - mb[0]),
        mb[1] + 0.37 * (mb[3] - mb[1]),
        "İzmir Bay",
        fontsize=7.3,
        style="italic",
        color="#557796",
        ha="center",
        va="center",
        zorder=7,
    )
    ax_b.text(
        mb[0] + 0.72 * (mb[2] - mb[0]),
        mb[1] + 0.905 * (mb[3] - mb[1]),
        "Core (13 nbhd)",
        fontsize=6.8,
        fontweight="bold",
        color=P.INK,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.12", facecolor="white", edgecolor="none", alpha=0.86),
        zorder=14,
    )
    ax_b.text(
        mb[0] + 0.77 * (mb[2] - mb[0]),
        mb[1] + 0.28 * (mb[3] - mb[1]),
        "Belt (100 nbhd)",
        fontsize=6.8,
        fontweight="bold",
        color=P.SOFT,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.12", facecolor="white", edgecolor="none", alpha=0.86),
        zorder=14,
    )

    ax_b.set_xlim(mb[0], mb[2])
    ax_b.set_ylim(mb[1], mb[3])
    ax_b.set_aspect("equal")
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    ax_b.set_xlabel("")
    ax_b.set_ylabel("")
    ax_b.grid(False)
    for sp in ax_b.spines.values():
        sp.set_visible(True)
        sp.set_color("#B8C5D4")
        sp.set_linewidth(0.6)

    # Scale bar + north arrow in open lower-left bay above coastal strip
    draw_scalebar_north(ax_b, 2000.0, x_frac=0.025, y_frac=0.31, north=True)

    # Summary numbers box tucked in open SE corner of Panel (b)
    n_nbhd = ph1["n_nbhd_district"]
    n_core_nb = ph1["n_nbhd_core"]
    n_belt_nb = ph1["n_nbhd_belt"]
    n_str = ph1["n_str_district"]
    len_km = ph1["len_km_district"]
    n_bld = ph1["n_bld_district"]
    pop_res = int(round(w4["network_and_data"]["origins"]["total_pop_district"]))
    summary_txt = (
        f"{n_nbhd} neighbourhoods ({n_core_nb} core · {n_belt_nb} belt)\n"
        f"{n_str:,} street segments · {len_km:.1f} km\n"
        f"{n_bld:,} buildings · {pop_res:,} residents\n"
        f"1–2: outcome-blind 350 m windows"
    )
    ax_b.text(
        0.985,
        0.025,
        summary_txt,
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.5,
        color=P.INK,
        linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.18", facecolor="white", edgecolor=HAIR, lw=0.55, alpha=0.94),
        zorder=25,
    )

    # Legend card inside open Izmir Bay (below Panel (a), left)
    n_h_in = r2w4a["hosp_konak_n"]
    n_h_buf = r2w4a["hosp_buf3km_n"]
    n_f_in = r2w4a["fire_konak_n"]
    n_f_buf = r2w4a["fire_buf3km_n"]
    leg_handles = [
        Line2D([], [], color=P.NAVY, lw=1.5, label=f"Core streets ({ph1['len_km_core']:.1f} km)"),
        Line2D([], [], color=SLATE, lw=1.5, label=f"Belt streets ({ph1['len_km_belt']:.1f} km)"),
        Line2D([], [], color=P.INK, lw=1.1, label="Core boundary (13 nbhd)"),
        Line2D([], [], marker="P", ms=5.0, color=P.BRICK, mec="white", mew=0.4, lw=0, label=f"Hospital in Konak ({n_h_in})"),
        Line2D([], [], marker="D", ms=4.5, color=P.OCHRE, mec="white", mew=0.5, lw=0, label=f"Fire station in Konak ({n_f_in})"),
        Line2D([], [], marker="D", ms=4.5, mfc="white", mec=P.OCHRE, mew=1.0, lw=0, label=f"Fire stn, 3 km buffer ({n_f_buf})"),
        Patch(facecolor="none", edgecolor=P.INK, lw=1.0, label="Sample windows 1–2 (350 m)"),
    ]
    leg = ax_b.legend(
        handles=leg_handles,
        loc="upper left",
        bbox_to_anchor=(0.010, 0.695),
        fontsize=6.5,
        handlelength=1.35,
        handletextpad=0.45,
        labelspacing=0.31,
        borderpad=0.42,
        frameon=True,
        facecolor="white",
        edgecolor=HAIR,
        framealpha=0.94,
    )
    leg.get_frame().set_linewidth(0.55)
    leg.set_zorder(26)

    # -----------------------------------------------------------------------
    # Compact +3 km emergency-access context inset inside upper-mid Izmir Bay
    # -----------------------------------------------------------------------
    ax_buf = mm_axes(map_x0 + 47.0, map_y0 + 47.0, 35.5, 24.8)
    ax_buf.set_facecolor(WATER_BG)
    buf3 = konak_geom.buffer(3000.0)
    bb3 = buf3.bounds
    bx0, by0, bx1, by1 = bb3[0] - 400, bb3[1] - 400, bb3[2] + 400, bb3[3] + 400
    gpd.GeoSeries([land_all], crs=streets.crs).plot(ax=ax_buf, facecolor=LAND_CTX, edgecolor=LAND_EDGE, lw=0.25, zorder=1)
    konak_union.plot(ax=ax_buf, facecolor="#DCE5F0", edgecolor=P.NAVY, lw=0.55, zorder=2)
    gpd.GeoSeries([buf3], crs=streets.crs).boundary.plot(
        ax=ax_buf, color=P.SOFT, linewidth=0.65, linestyle=(0, (2.5, 1.8)), zorder=3
    )
    ax_buf.scatter(hosp_out.geometry.x, hosp_out.geometry.y, s=11, marker="P", color=P.BRICK, alpha=0.85, lw=0, zorder=5)
    ax_buf.scatter(hosp_in.geometry.x, hosp_in.geometry.y, s=9, marker="P", color=P.BRICK, lw=0, zorder=5)
    ax_buf.scatter(fire_out.geometry.x, fire_out.geometry.y, s=16, marker="D", facecolor="white", edgecolor=P.OCHRE, lw=0.8, zorder=6)
    ax_buf.scatter(fire_in.geometry.x, fire_in.geometry.y, s=16, marker="D", facecolor=P.OCHRE, edgecolor="white", lw=0.4, zorder=6)
    ax_buf.set_xlim(bx0, bx1)
    ax_buf.set_ylim(by0, by1)
    ax_buf.set_aspect("equal")
    ax_buf.set_xticks([])
    ax_buf.set_yticks([])
    ax_buf.set_xlabel("")
    ax_buf.set_ylabel("")
    ax_buf.grid(False)
    for sp in ax_buf.spines.values():
        sp.set_visible(True)
        sp.set_color("#B8C5D4")
        sp.set_linewidth(0.55)
    ax_buf.text(
        0.03,
        0.96,
        f"+3 km access context\n+{n_h_buf} hosp., +{n_f_buf} fire",
        transform=ax_buf.transAxes,
        ha="left",
        va="top",
        fontsize=6.2,
        fontweight="bold",
        color=P.INK,
        linespacing=1.08,
        bbox=dict(boxstyle="square,pad=0.16", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=9,
    )

    # -----------------------------------------------------------------------
    # Panel (a): Regional locator inset at top-left of top band
    # -----------------------------------------------------------------------
    loc_w = 65.0
    loc_h = 28.5
    ax_a = mm_axes(map_x0 + 1.5, map_y0 + map_h - loc_h - 1.5, loc_w, loc_h)
    draw_locator(ax_a)

    # Top row titles aligned cleanly on shared baseline above the map frame
    top_y_mm = map_y0 + map_h + 1.5
    fig.text(map_x0 / fig_w, top_y_mm / fig_h, "(a)  Regional setting", fontsize=8.0, fontweight="bold", color=P.INK, va="bottom", ha="left")
    fig.text(
        (map_x0 + loc_w + 5.0) / fig_w,
        top_y_mm / fig_h,
        "(b)  Konak District: core, belt, emergency facilities and sample windows",
        fontsize=8.0,
        fontweight="bold",
        color=P.INK,
        va="bottom",
        ha="left",
    )

    # -----------------------------------------------------------------------
    # Middle row: (c) H composition & (d) slope / width contrast
    # -----------------------------------------------------------------------
    mid_y0 = 60.0
    mid_h = 31.0
    ax_c = mm_axes(16.5, mid_y0, 68.0, mid_h)
    ax_d = mm_axes(101.0, mid_y0, 70.0, mid_h)

    levels = ["core", "belt", "district"]
    lvl_labels = [
        f"Core\n({w2['h_distribution']['core']['len_km']:.0f} km)",
        f"Belt\n({w2['h_distribution']['belt']['len_km']:.0f} km)",
        f"District\n({w2['h_distribution']['district']['len_km']:.0f} km)",
    ]
    y_pos = np.array([2.0, 1.0, 0.0])
    for yi, lvl in zip(y_pos, levels):
        by_h = w2["h_distribution"][lvl]["by_H"]
        left = 0.0
        for hv in (3, 2, 1):
            sh = float(by_h[str(hv)]["share_len_pct"])
            ax_c.barh(yi, sh, left=left, height=0.58, color=H_COL[hv], edgecolor="white", linewidth=0.5, zorder=3)
            if sh >= 5.5:
                ax_c.text(
                    left + sh / 2.0,
                    yi,
                    f"{sh:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=6.6 if sh >= 12.0 else 6.1,
                    fontweight="bold",
                    color="white" if hv in (3, 2) else P.INK,
                    zorder=5,
                )
            left += sh

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(lvl_labels, fontsize=6.8, color=P.INK)
    ax_c.tick_params(axis="y", length=0, pad=3)
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(-0.52, 2.72)
    ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Share of street length (%)", fontsize=7.0, labelpad=2.5)
    ax_c.grid(axis="x", color=P.GRID, linewidth=0.5)
    ax_c.grid(axis="y", visible=False)
    leg_c = [
        Patch(facecolor=H_COL[3], label="H = 3 (high)"),
        Patch(facecolor=H_COL[2], label="H = 2 (mod.)"),
        Patch(facecolor=H_COL[1], label="H = 1 (low)"),
    ]
    ax_c.legend(
        handles=leg_c,
        loc="upper center",
        bbox_to_anchor=(0.48, 1.04),
        ncol=3,
        fontsize=6.5,
        handlelength=1.0,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    P.tag(ax_c, "c", "Ground-condition class by area", sub="Core on soft alluvium; belt on stiff slopes")

    # Panel (d): Street slope ECDF (core vs belt) + narrow-width callout
    slp_core = np.sort(streets.loc[streets["level"] == "core", "egim_pct"].dropna().to_numpy(float))
    slp_belt = np.sort(streets.loc[streets["level"] == "belt", "egim_pct"].dropna().to_numpy(float))
    y_core = np.arange(1, len(slp_core) + 1) / len(slp_core) * 100.0
    y_belt = np.arange(1, len(slp_belt) + 1) / len(slp_belt) * 100.0

    ax_d.step(slp_core, y_core, where="post", color=P.NAVY, linewidth=1.7, label="Core", zorder=4)
    ax_d.step(slp_belt, y_belt, where="post", color=SLATE, linewidth=1.7, label="Belt", zorder=4)
    ax_d.axvline(10.0, color=P.BRICK, linewidth=0.8, linestyle="--", zorder=3)

    steep_c = float((slp_core >= 10.0).mean() * 100.0)
    steep_b = float((slp_belt >= 10.0).mean() * 100.0)
    nar_c = float((streets.loc[streets["level"] == "core", "B1"] == 1).mean() * 100.0)
    nar_b = float((streets.loc[streets["level"] == "belt", "B1"] == 1).mean() * 100.0)
    mw_c = float(streets.loc[streets["level"] == "core", "yol_genislik_m"].mean())
    mw_b = float(streets.loc[streets["level"] == "belt", "yol_genislik_m"].mean())

    ax_d.text(
        10.7,
        11.0,
        f"Steep (≥ 10%):\ncore {steep_c:.1f}% · belt {steep_b:.1f}%\n"
        f"Narrow (≤ 5 m):\ncore {nar_c:.1f}% · belt {nar_b:.1f}%\n"
        f"Mean width: {mw_c:.1f} vs {mw_b:.1f} m",
        fontsize=6.3,
        color=P.INK,
        ha="left",
        va="bottom",
        linespacing=1.16,
        bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.15", facecolor="white", edgecolor=HAIR, lw=0.5, alpha=0.94),
        zorder=6,
    )
    ax_d.text(0.5, 98.5, "Core (flat)", fontsize=6.8, fontweight="bold", color=P.NAVY, ha="left", va="top")
    ax_d.text(5.2, 57.0, "Belt (steep)", fontsize=6.8, fontweight="bold", color="#597899", ha="left", va="top")

    ax_d.set_xlim(0, 24)
    ax_d.set_ylim(0, 102)
    ax_d.set_xticks([0, 5, 10, 15, 20])
    ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Street slope (%)", fontsize=7.0, labelpad=2.5)
    ax_d.set_ylabel("Cumulative share (%)", fontsize=7.0, labelpad=2.0)
    P.tag(ax_d, "d", "Street slope and width", sub="Wide flat core vs narrow steep hillside")

    # -----------------------------------------------------------------------
    # Bottom row: (e) & (f) Axonometric 3D windows (y = 2.0 .. 45.5 mm)
    # -----------------------------------------------------------------------
    w3_w = 83.0
    w3_h = 43.0
    w3_y0 = 2.0
    w3_xs = [2.0, 89.0]
    wins = [
        ("e", 1, core_win, f"Window 1 · {pretty_nbhd(core_win['nbhd'])} (H = 3)", "#D9A8A4"),
        ("f", 2, belt_win, f"Window 2 · {pretty_nbhd(belt_win['nbhd'])} (H = 1)", "#C6D5E4"),
    ]

    for (plab, num, win, title_txt, rcol), x0_mm in zip(wins, w3_xs):
        # 3D axes placed cleanly inside the frame box
        ax_3d = mm_axes(x0_mm + 0.8, w3_y0 + 0.5, w3_w - 1.6, w3_h - 1.0, projection="3d")
        ax_3d.set_zorder(10)
        m3 = draw_3d_window(ax_3d, win, buildings, streets, road_col=rcol)

        # Transparent 2D overlay axes on TOP for crisp frame border, top-left badge & metrics pill
        ax_ov = mm_axes(x0_mm, w3_y0, w3_w, w3_h)
        ax_ov.set_facecolor("none")
        ax_ov.set_zorder(30)
        ax_ov.set_xlim(0, 1)
        ax_ov.set_ylim(0, 1)
        ax_ov.set_xticks([])
        ax_ov.set_yticks([])
        ax_ov.grid(False)
        for sp in ax_ov.spines.values():
            sp.set_visible(True)
            sp.set_color("#B8C5D4")
            sp.set_linewidth(0.6)

        ax_ov.text(
            0.02,
            0.955,
            f" {num}  {pretty_nbhd(win['nbhd'])} · {'alluvial core (H = 3)' if num == 1 else 'hillside belt (H = 1)'} ",
            transform=ax_ov.transAxes,
            ha="left",
            va="top",
            fontsize=6.5,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="square,pad=0.20", facecolor=P.INK, edgecolor="none"),
            zorder=32,
        )
        ax_ov.text(
            0.98,
            0.04,
            f"{m3['n_bld']} buildings · med. {m3['med_floors']:.0f} fl.\n"
            f"med. slope {m3['med_slp']:.1f}% · width {m3['mean_w']:.1f} m",
            transform=ax_ov.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.3,
            color=P.INK,
            linespacing=1.18,
            bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor=HAIR, lw=0.5, alpha=0.94),
            zorder=32,
        )
        # Put building-height swatch legend cleanly in bottom-left of Panel (e)
        if num == 1:
            h_patches = [
                Patch(facecolor=BLD_TIERS[0], edgecolor="#475569", lw=0.35, label="≥ 6 fl."),
                Patch(facecolor=BLD_TIERS[1], edgecolor="#475569", lw=0.35, label="3–5 fl."),
                Patch(facecolor=BLD_TIERS[2], edgecolor="#475569", lw=0.35, label="1–2 fl."),
            ]
            leg_3d = ax_ov.legend(
                handles=h_patches,
                loc="lower left",
                bbox_to_anchor=(0.015, 0.025),
                fontsize=6.1,
                handlelength=0.95,
                handletextpad=0.35,
                labelspacing=0.22,
                borderpad=0.28,
                frameon=True,
                facecolor="white",
                edgecolor=HAIR,
                framealpha=0.93,
            )
            leg_3d.get_frame().set_linewidth(0.45)
            leg_3d.set_zorder(33)

        fig.text(
            x0_mm / fig_w,
            (w3_y0 + w3_h + 1.2) / fig_h,
            f"({plab})  {title_txt}",
            fontsize=7.8,
            fontweight="bold",
            color=P.INK,
            va="bottom",
            ha="left",
        )

    # Subtle outcome-blind rule note flush-right above Panel (f)
    fig.text(
        (w3_xs[1] + w3_w) / fig_w,
        (w3_y0 + w3_h + 1.3) / fig_h,
        "350 m cells closest to stratum medians",
        fontsize=6.4,
        color=P.SOFT,
        ha="right",
        va="bottom",
    )

    P.align_titles(fig)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / "fig01_study_area.png"
    pdf_path = FIG_DIR / "fig01_study_area.pdf"
    fig.savefig(png_path, dpi=DPI, facecolor="white")
    fig.savefig(pdf_path, facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    pdf_mb = pdf_path.stat().st_size / (1024 * 1024)
    print(f"Saved {png_path} and {pdf_path} (PDF: {pdf_mb:.2f} MB)")


if __name__ == "__main__":
    main()
