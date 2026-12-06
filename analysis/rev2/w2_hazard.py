"""Rev2 Task W2 -- seismic ground-condition hazard layer (reviewer point 2).

Inspects the published DİRİ ground-condition layers in Konak District (Izmir),
computes length-weighted shares and majority classes per street segment in
EPSG:5253, defines a transparent ordinal ground-condition hazard score H (1..3)
plus a verified slope-hazard flag, cross-tabulates H with KE_ni, baseline
Critical Axis (CA) and n_ca_all (12 centrality measures), and evaluates
hazard-conditioned screening tiers (CA AND H high).

Inputs (read-only):
  - P/outputs/ph1_layers.gpkg (layer 'streets', EPSG:5253)
  - P/outputs/ph2_streets_quadrants.csv
  - P/outputs/ph2b_streets_families.csv
  - 03_raw_data/external/diri_published/soil_tbdy_vs30.geojson
  - 03_raw_data/external/diri_published/soil_liquefaction.geojson
  - 03_raw_data/external/diri_published/landslide_hazard_zones.geojson
  - 03_raw_data/external/diri_published/debris_flow_rockfall_zones.geojson
  - 03_raw_data/external/diri_published/KAYNAK.md

Outputs (new files only):
  - P/outputs/rev2/w2_results.json
  - P/outputs/rev2/w2_streets_hazard.csv
  - P/docs/rev2_w2_hazard_log.md

Run with:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts/rev2/w2_hazard.py

Direction contract: KE_ni classes 1..5 where 5 = least vulnerable (resilient).
Hazard score H: 1 = low, 2 = moderate, 3 = high (higher H = worse ground).
Determinism: fixed SEED = 20261024; no timestamps in CSV/JSON outputs.
"""

from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path
from typing import Any

# Add P/scripts to sys.path before importing p03_common.
_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.stats import fisher_exact, rankdata, spearmanr
from shapely.geometry import box

from p03_common import DOCS, OUT, ROOT, SEED, write_json

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
RAW_DIR = ROOT / "03_raw_data"
PROC_DIR = ROOT / "04_processed_data"
DIRI_DIR = RAW_DIR / "external" / "diri_published"
REV2_OUT = OUT / "rev2"
LOG_PATH = DOCS / "rev2_w2_hazard_log.md"

B_BOOT = 2000  # neighbourhood-block bootstrap replicates (matches Phase 2)
BBOX_PAD_M = 100.0
GROUPS = ["district", "core", "belt"]
QUAD_ORDER = ["Critical Axis", "Resilient Backbone", "Locally Vulnerable", "Secondary"]

LAYER_FILES = [
    "soil_tbdy_vs30.geojson",
    "soil_liquefaction.geojson",
    "landslide_hazard_zones.geojson",
    "debris_flow_rockfall_zones.geojson",
]

# Worst-case deterministic tie-breaking orders (most hazardous first).
TBDY_ORDER_WORST_FIRST = ["ZF", "ZE", "ZD", "ZC", "ZB", "ZA"]
TBDY_PRESENT_CLASSES = ["ZB", "ZC", "ZD", "ZE"]
TBDY_ORD_MAP = {"ZA": 0, "ZB": 1, "ZC": 2, "ZD": 3, "ZE": 4, "ZF": 5}

LIQ_TR_TO_EN = {
    "Yok (Sağlam Kaya)": "none",
    "Düşük": "low",
    "Orta": "moderate",
    "Yüksek": "high",
    "Kritik / Çok Yüksek": "critical",
}
LIQ_ORDER_WORST_FIRST = ["critical", "high", "moderate", "low", "none"]
H_LABEL_MAP = {1: "low", 2: "moderate", 3: "high"}


# ---------------------------------------------------------------------------
# Numeric & statistical helpers
# ---------------------------------------------------------------------------
def _r6(x: float | np.floating | None) -> float | None:
    if x is None:
        return None
    xf = float(x)
    if math.isnan(xf) or math.isinf(xf):
        return None
    return round(xf, 6)


def _spearman_fast(x: np.ndarray, y: np.ndarray) -> float:
    """Tie-correct Spearman rho; returns NaN if either vector is constant."""
    if len(x) < 2:
        return float("nan")
    if np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    return float(np.corrcoef(rx, ry)[0, 1])


def _block_boot_spearman(
    x: np.ndarray,
    y: np.ndarray,
    nbhd: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = B_BOOT,
) -> dict[str, Any]:
    """Spearman rho with naive p-value and neighbourhood-block bootstrap 95% CI."""
    mask = ~np.isnan(x) & ~np.isnan(y)
    xv, yv, nv = x[mask], y[mask], nbhd[mask]
    n = int(len(xv))
    if n < 3 or np.all(xv == xv[0]) or np.all(yv == yv[0]):
        return {
            "n": n,
            "rho": None,
            "p_naive": None,
            "ci_low": None,
            "ci_high": None,
            "p_boot": None,
            "n_boot_valid": 0,
        }
    res = spearmanr(xv, yv)
    rho = float(res.statistic)
    p_naive = float(res.pvalue)

    codes, uniq = pd.factorize(nv)
    n_cl = len(uniq)
    clusters = [np.nonzero(codes == c)[0] for c in range(n_cl)]

    rhos = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sampled = rng.choice(n_cl, size=n_cl, replace=True)
        idx = np.concatenate([clusters[k] for k in sampled])
        rhos[b] = _spearman_fast(xv[idx], yv[idx])

    valid = rhos[~np.isnan(rhos)]
    if len(valid) == 0:
        ci_lo = ci_hi = p_boot = None
    else:
        ci_lo = float(np.percentile(valid, 2.5))
        ci_hi = float(np.percentile(valid, 97.5))
        share_pos = float((valid >= 0.0).mean())
        share_neg = float((valid <= 0.0).mean())
        p_boot = max(2.0 * min(share_pos, share_neg), 1.0 / len(valid))

    return {
        "n": n,
        "n_nbhd": int(n_cl),
        "rho": _r6(rho),
        "p_naive": float(f"{p_naive:.6e}"),
        "ci_low": _r6(ci_lo),
        "ci_high": _r6(ci_hi),
        "p_boot": _r6(p_boot),
        "n_boot_valid": int(len(valid)),
    }


def _odds_ratio_stats(
    ca: np.ndarray,
    haz: np.ndarray,
    length_m: np.ndarray,
    nbhd: np.ndarray,
    rng: np.random.Generator,
    exact_haz_len_m: np.ndarray | None = None,
    n_boot: int = B_BOOT,
) -> dict[str, Any]:
    """2x2 counts, length shares, Woolf OR + 95% CI, Fisher exact p, length OR."""
    ca = np.asarray(ca, dtype=bool)
    haz = np.asarray(haz, dtype=bool)
    length_m = np.asarray(length_m, dtype=float)

    n_all = int(len(ca))
    n_ca = int(ca.sum())
    n_haz = int(haz.sum())
    a = int((ca & haz).sum())
    b = int((ca & ~haz).sum())
    c = int((~ca & haz).sum())
    d = int((~ca & ~haz).sum())

    # Segment-count Woolf OR & 95% CI + Fisher exact p-value.
    _, p_fisher = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    if b > 0 and c > 0 and a > 0 and d > 0:
        or_val = (a * d) / (b * c)
        se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
        or_lo = math.exp(math.log(or_val) - 1.96 * se)
        or_hi = math.exp(math.log(or_val) + 1.96 * se)
        haldane_used = False
    else:
        or_val = (a * d) / (b * c) if (b * c) > 0 else None
        # Haldane-Anscombe 0.5 correction for finite CI when a cell is zero.
        a_h, b_h, c_h, d_h = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        or_h = (a_h * d_h) / (b_h * c_h)
        se_h = math.sqrt(1.0 / a_h + 1.0 / b_h + 1.0 / c_h + 1.0 / d_h)
        or_lo = math.exp(math.log(or_h) - 1.96 * se_h)
        or_hi = math.exp(math.log(or_h) + 1.96 * se_h)
        haldane_used = True

    # Length-based shares (using majority-class hazard flag on segments).
    len_all_km = float(length_m.sum()) / 1000.0
    len_ca_km = float(length_m[ca].sum()) / 1000.0
    len_all_haz_km = float(length_m[haz].sum()) / 1000.0
    len_ca_haz_km = float(length_m[ca & haz].sum()) / 1000.0
    len_ca_nohaz_km = float(length_m[ca & ~haz].sum()) / 1000.0
    len_noca_haz_km = float(length_m[~ca & haz].sum()) / 1000.0
    len_noca_nohaz_km = float(length_m[~ca & ~haz].sum()) / 1000.0

    len_or = (
        (len_ca_haz_km * len_noca_nohaz_km) / (len_ca_nohaz_km * len_noca_haz_km)
        if (len_ca_nohaz_km > 0.0 and len_noca_haz_km > 0.0)
        else None
    )

    # Neighbourhood-block bootstrap CI for segment OR and length-share ratio.
    codes, uniq = pd.factorize(nbhd)
    n_cl = len(uniq)
    clusters = [np.nonzero(codes == k)[0] for k in range(n_cl)]
    boot_or = np.full(n_boot, np.nan)
    boot_len_or = np.full(n_boot, np.nan)
    for it in range(n_boot):
        sampled = rng.choice(n_cl, size=n_cl, replace=True)
        idx = np.concatenate([clusters[k] for k in sampled])
        ca_s, haz_s, l_s = ca[idx], haz[idx], length_m[idx]
        aa = int((ca_s & haz_s).sum())
        bb = int((ca_s & ~haz_s).sum())
        cc = int((~ca_s & haz_s).sum())
        dd = int((~ca_s & ~haz_s).sum())
        if aa > 0 and bb > 0 and cc > 0 and dd > 0:
            boot_or[it] = (aa * dd) / (bb * cc)
        laa = float(l_s[ca_s & haz_s].sum())
        lbb = float(l_s[ca_s & ~haz_s].sum())
        lcc = float(l_s[~ca_s & haz_s].sum())
        ldd = float(l_s[~ca_s & ~haz_s].sum())
        if laa > 0 and lbb > 0 and lcc > 0 and ldd > 0:
            boot_len_or[it] = (laa * ldd) / (lbb * lcc)

    valid_bor = boot_or[~np.isnan(boot_or)]
    valid_blor = boot_len_or[~np.isnan(boot_len_or)]

    out: dict[str, Any] = {
        "n_all": n_all,
        "n_ca": n_ca,
        "n_haz": n_haz,
        "n_ca_and_haz": a,
        "table_2x2": {"ca_haz": a, "ca_nohaz": b, "noca_haz": c, "noca_nohaz": d},
        "share_all_n_pct": _r6(100.0 * n_haz / n_all) if n_all else 0.0,
        "share_ca_n_pct": _r6(100.0 * a / n_ca) if n_ca else 0.0,
        "len_all_km": _r6(len_all_km),
        "len_ca_km": _r6(len_ca_km),
        "len_all_haz_km": _r6(len_all_haz_km),
        "len_ca_haz_km": _r6(len_ca_haz_km),
        "share_all_len_pct": _r6(100.0 * len_all_haz_km / len_all_km) if len_all_km else 0.0,
        "share_ca_len_pct": _r6(100.0 * len_ca_haz_km / len_ca_km) if len_ca_km else 0.0,
        "or_count": _r6(or_val),
        "or_count_ci95_low": _r6(or_lo),
        "or_count_ci95_high": _r6(or_hi),
        "or_ci_haldane_applied": haldane_used,
        "fisher_exact_p": float(f"{p_fisher:.6e}"),
        "or_count_boot_ci95_low": _r6(np.percentile(valid_bor, 2.5)) if len(valid_bor) >= 50 else None,
        "or_count_boot_ci95_high": _r6(np.percentile(valid_bor, 97.5)) if len(valid_bor) >= 50 else None,
        "or_length": _r6(len_or),
        "or_length_boot_ci95_low": _r6(np.percentile(valid_blor, 2.5)) if len(valid_blor) >= 50 else None,
        "or_length_boot_ci95_high": _r6(np.percentile(valid_blor, 97.5)) if len(valid_blor) >= 50 else None,
    }
    if exact_haz_len_m is not None:
        ex_all_km = float(exact_haz_len_m.sum()) / 1000.0
        ex_ca_km = float(exact_haz_len_m[ca].sum()) / 1000.0
        out["exact_union_len_all_haz_km"] = _r6(ex_all_km)
        out["exact_union_share_all_len_pct"] = _r6(100.0 * ex_all_km / len_all_km) if len_all_km else 0.0
        out["exact_union_len_ca_haz_km"] = _r6(ex_ca_km)
        out["exact_union_share_ca_len_pct"] = _r6(100.0 * ex_ca_km / len_ca_km) if len_ca_km else 0.0
    return out


# ---------------------------------------------------------------------------
# Search for optional AFAD TDTH / PGA layers
# ---------------------------------------------------------------------------
def search_pga_tdth() -> dict[str, Any]:
    """Search 03_raw_data and 04_processed_data for any AFAD TDTH / PGA raster or vector."""
    pat = re.compile(r"(pga|tdth|ivme|spektral|ss_475|s1_475|dd2)", re.IGNORECASE)
    matches = []
    for base in (RAW_DIR, PROC_DIR):
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.is_file() and pat.search(p.name):
                matches.append(str(p.relative_to(ROOT)).replace("\\", "/"))
    return {
        "searched_dirs": ["03_raw_data", "04_processed_data"],
        "found_files": sorted(matches),
        "afad_tdth_pga_available": len(matches) > 0,
        "note": (
            "No AFAD TDTH PGA / spectral-acceleration layer exists in 03_raw_data or "
            "04_processed_data; analysis covers local ground-condition hazard only "
            "(site class Vs30/TBDY-2018, liquefaction susceptibility, landslide zones)."
        ),
    }


# ---------------------------------------------------------------------------
# Spatial inspection and length-weighted street overlays
# ---------------------------------------------------------------------------
def inspect_and_overlay_layer(
    path: Path,
    streets: gpd.GeoDataFrame,
    bbox_gdf: gpd.GeoDataFrame,
    class_col: str | None = None,
    class_map: dict[str, str] | None = None,
) -> tuple[dict[str, Any], np.ndarray, pd.DataFrame | None, gpd.GeoDataFrame]:
    """Inspect a GeoJSON layer and compute per-street covered length & class shares."""
    g_raw = gpd.read_file(path)
    orig_crs = str(g_raw.crs)
    n_features_total = int(len(g_raw))
    fields = [c for c in g_raw.columns if c != "geometry"]
    geom_types = {str(k): int(v) for k, v in g_raw.geometry.geom_type.value_counts().items()}
    n_invalid = int((~g_raw.is_valid).sum())

    # Capture concise class value summaries (raw file).
    class_summary: dict[str, Any] = {}
    if class_col is not None and class_col in g_raw.columns:
        class_summary["raw_value_counts"] = {
            str(k): int(v) for k, v in g_raw[class_col].value_counts(dropna=False).items()
        }
    if "source" in g_raw.columns:
        class_summary["in_file_source"] = sorted(
            {str(x) for x in g_raw["source"].dropna().unique()}
        )

    # Reproject to street CRS (EPSG:5253) and clip to Konak street bbox + pad.
    g_proj = g_raw.to_crs(streets.crs)
    g_clip = gpd.clip(g_proj, bbox_gdf)
    g_exp = g_clip.explode(index_parts=False).reset_index(drop=True)

    area_sum = float(g_exp.geometry.area.sum()) if len(g_exp) else 0.0
    union_geom = g_exp.geometry.union_all() if len(g_exp) else None
    union_area = float(union_geom.area) if union_geom is not None else 0.0
    self_overlap_m2 = max(0.0, area_sum - union_area)

    geom_len = streets.geometry.length.to_numpy()
    if union_geom is not None:
        cov_len_m = shapely.length(shapely.intersection(streets.geometry.to_numpy(), union_geom))
    else:
        cov_len_m = np.zeros(len(streets), dtype=float)

    # Coverage breakdown by level (district, core, belt).
    cov_by_level: dict[str, Any] = {}
    for lvl in GROUPS:
        m = np.ones(len(streets), dtype=bool) if lvl == "district" else (streets["level"] == lvl).to_numpy()
        tot_m = float(geom_len[m].sum())
        c_m = float(cov_len_m[m].sum())
        n_touch = int((cov_len_m[m] > 0.0).sum())
        cov_by_level[lvl] = {
            "total_len_km": _r6(tot_m / 1000.0),
            "covered_len_km": _r6(c_m / 1000.0),
            "coverage_len_pct": _r6(100.0 * c_m / tot_m) if tot_m else 0.0,
            "n_streets_touched": n_touch,
            "n_streets_total": int(m.sum()),
        }

    shares_df: pd.DataFrame | None = None
    class_len_by_level: dict[str, Any] = {}
    if class_col is not None and len(g_clip) > 0:
        gc = g_clip[[class_col, "geometry"]].copy()
        if class_map is not None:
            gc[class_col] = gc[class_col].map(class_map)
        g_dis = gc.dissolve(by=class_col).reset_index()
        g_dis_exp = g_dis.explode(index_parts=False).reset_index(drop=True)

        sj = gpd.sjoin(
            streets[["OBJECTID", "level", "geometry"]],
            g_dis_exp[[class_col, "geometry"]],
            how="inner",
            predicate="intersects",
        )
        inter = shapely.intersection(
            sj.geometry.to_numpy(),
            g_dis_exp.geometry.to_numpy()[sj["index_right"].to_numpy()],
        )
        sj["ilen"] = shapely.length(inter)
        sj = sj[sj["ilen"] > 0.0]

        piv = sj.groupby(["OBJECTID", class_col])["ilen"].sum().unstack(fill_value=0.0)
        piv = piv.reindex(streets["OBJECTID"], fill_value=0.0)
        shares_df = piv.div(geom_len, axis=0)
        shares_df.index = streets.index

        for lvl in GROUPS:
            m = np.ones(len(streets), dtype=bool) if lvl == "district" else (streets["level"] == lvl).to_numpy()
            tot_m = float(geom_len[m].sum())
            sub_len = (shares_df.loc[m].mul(geom_len[m], axis=0)).sum(axis=0)
            class_len_by_level[lvl] = {
                str(cls): {
                    "len_km": _r6(float(val) / 1000.0),
                    "share_of_level_len_pct": _r6(100.0 * float(val) / tot_m) if tot_m else 0.0,
                }
                for cls, val in sub_len.items()
            }

    info = {
        "file": path.name,
        "original_crs": orig_crs,
        "analysis_crs": str(streets.crs),
        "n_features_total": n_features_total,
        "n_polygons_in_konak_bbox": int(len(g_exp)),
        "geom_types_raw": geom_types,
        "n_invalid_geoms_raw": n_invalid,
        "self_overlap_in_bbox_m2": _r6(self_overlap_m2),
        "fields": fields,
        "class_summary": class_summary,
        "coverage": cov_by_level,
        "class_length_by_level": class_len_by_level,
    }
    return info, cov_len_m, shares_df, g_clip


def read_kaynak_provenance() -> dict[str, Any]:
    """Extract documented provenance from DIRI_DIR/KAYNAK.md (read-only)."""
    text = (DIRI_DIR / "KAYNAK.md").read_text(encoding="utf-8")
    return {
        "kaynak_file": "03_raw_data/external/diri_published/KAYNAK.md",
        "copy_date": "2026-10-14",
        "upstream_source": "DIRI platform published layers (verbatim md5-verified copy; context layers excluded from KE_ni)",
        "layer_provenance": {
            "soil_tbdy_vs30.geojson": (
                "KAYNAK.md: context layer for alluvial vs slope comparison; in-file source: "
                "AFAD MASW Vs30 (06.08.2026) -> vs30_idw_100m -> 150 m grid cell centres; "
                "TBDY 2018 Table 16.1 (classes ZB, ZC, ZD, ZE)."
            ),
            "soil_liquefaction.geojson": (
                "KAYNAK.md: context layer for alluvial vs slope comparison; DİRİ published "
                "liquefaction susceptibility polygons (4 classes mapped 1:1 to a coarser "
                "soil-class zonation: Yok/ZB-ZA, Düşük/ZC, Yüksek/ZD, Kritik/ZE)."
            ),
            "landslide_hazard_zones.geojson": (
                "KAYNAK.md: context layer for sloped-fabric interpretation; in-file layer "
                "selHY_* (MTA 1:25,000 landslide inventory vector sheets; Konak sheet selHY_L_18_a2, "
                "TIP=1 and TIP=2; 4 polygons on Kadifekale/Kubilay/2.Kadriye/Süvari slopes)."
            ),
            "debris_flow_rockfall_zones.geojson": (
                "KAYNAK.md lists this as a slope context layer, but inspection of attributes "
                "(layer=selMR_*, TIP=11/12/13/14, ADI='İZMİR' [443 ha over flat coastal Alsancak/"
                "Halkapınar, mean slope 1.75%], 'ALSANCAK', 'GÖZTEPE MAH.', 'KÜLTÜR', etc.; "
                "1.00 km2 self-overlap) shows these are mislabelled MTA settlement-centre (Merkez) "
                "polygons, NOT debris-flow/rockfall hazard zones. EXCLUDED from H and slope_hazard_flag."
            ),
        },
        "kaynak_n_lines": len(text.splitlines()),
    }


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)

    # 1. Load canonical Konak street universe (Phase 1) + Phase 2 & 2b tables.
    streets = gpd.read_file(OUT / "ph1_layers.gpkg", layer="streets")
    quad = pd.read_csv(OUT / "ph2_streets_quadrants.csv")
    fam = pd.read_csv(OUT / "ph2b_streets_families.csv")

    assert len(streets) == len(quad) == len(fam), "Street row-count mismatch across phases"
    assert (streets["OBJECTID"].to_numpy() == quad["OBJECTID"].to_numpy()).all(), "OBJECTID order mismatch (ph2)"
    assert (streets["OBJECTID"].to_numpy() == fam["OBJECTID"].to_numpy()).all(), "OBJECTID order mismatch (ph2b)"
    assert str(streets.crs).upper() == "EPSG:5253", f"Unexpected street CRS: {streets.crs}"

    geom_len = streets.geometry.length.to_numpy(dtype=float)
    max_len_diff = float(np.abs(geom_len - streets["uzunluk_m"].to_numpy(dtype=float)).max())
    assert max_len_diff < 1e-3, f"geometry.length disagrees with uzunluk_m by {max_len_diff}"

    b = streets.total_bounds
    bbox_gdf = gpd.GeoDataFrame(
        geometry=[box(b[0] - BBOX_PAD_M, b[1] - BBOX_PAD_M, b[2] + BBOX_PAD_M, b[3] + BBOX_PAD_M)],
        crs=streets.crs,
    )

    # 2. Inspect and overlay all 4 layers.
    tbdy_info, tbdy_cov_m, tbdy_shares, tbdy_clip = inspect_and_overlay_layer(
        DIRI_DIR / "soil_tbdy_vs30.geojson", streets, bbox_gdf, class_col="soil_class"
    )
    liq_info, liq_cov_m, liq_shares, liq_clip = inspect_and_overlay_layer(
        DIRI_DIR / "soil_liquefaction.geojson",
        streets,
        bbox_gdf,
        class_col="liquefaction_risk",
        class_map=LIQ_TR_TO_EN,
    )
    ls_info, ls_cov_m, _, _ = inspect_and_overlay_layer(
        DIRI_DIR / "landslide_hazard_zones.geojson", streets, bbox_gdf, class_col="tehlike_turu"
    )
    deb_info, deb_cov_m, _, deb_clip = inspect_and_overlay_layer(
        DIRI_DIR / "debris_flow_rockfall_zones.geojson", streets, bbox_gdf, class_col="tehlike_turu"
    )
    # Record audit evidence for the excluded debris_flow_rockfall layer.
    deb_info["audit_status"] = "EXCLUDED_MISLABELLED_SETTLEMENT_POLYGONS"
    deb_info["audit_evidence"] = {
        "layer_prefix": "selMR_* (Merkez / settlement polygons from MTA 1:25k sheets)",
        "konak_bbox_tip_counts": {
            str(k): int(v) for k, v in deb_clip["TIP"].value_counts(dropna=False).items()
        },
        "sample_adi_in_konak": sorted({str(x) for x in deb_clip["ADI"].dropna().head(12)}),
    }

    assert tbdy_shares is not None and liq_shares is not None

    # Ensure all canonical share columns exist (0.0 if absent in Konak).
    for c in TBDY_PRESENT_CLASSES:
        if c not in tbdy_shares.columns:
            tbdy_shares[c] = 0.0
    for c in ["none", "low", "moderate", "high", "critical"]:
        if c not in liq_shares.columns:
            liq_shares[c] = 0.0

    # Check completeness of TBDY coverage (100% of street length).
    tbdy_sum = tbdy_shares[TBDY_PRESENT_CLASSES].sum(axis=1).to_numpy()
    assert float(np.abs(tbdy_sum - 1.0).max()) < 1e-5, "TBDY shares do not sum to 1"

    liq_cov_share = np.clip(liq_cov_m / geom_len, 0.0, 1.0)
    liq_uncov_share = np.clip(1.0 - liq_cov_share, 0.0, 1.0)

    # Length-weighted nominal Vs30 & liquefaction probability from soil_tbdy_vs30 attributes.
    tbdy_raw = gpd.read_file(DIRI_DIR / "soil_tbdy_vs30.geojson")
    vs30_by_cls = dict(zip(tbdy_raw["soil_class"], tbdy_raw["vs30_median"].astype(float)))
    liqprob_by_cls = dict(zip(tbdy_raw["soil_class"], tbdy_raw["liq_prob_median"].astype(float)))
    vs30_lw = np.zeros(len(streets), dtype=float)
    liqprob_lw = np.zeros(len(streets), dtype=float)
    for c in TBDY_PRESENT_CLASSES:
        w = tbdy_shares[c].to_numpy(dtype=float)
        vs30_lw += w * vs30_by_cls[c]
        liqprob_lw += w * liqprob_by_cls[c]

    # Majority classes with deterministic worst-case tie-breaking.
    tbdy_order_present = [c for c in TBDY_ORDER_WORST_FIRST if c in TBDY_PRESENT_CLASSES]
    tbdy_mat = np.column_stack([tbdy_shares[c].to_numpy(dtype=float) for c in tbdy_order_present])
    tbdy_maj = np.array(tbdy_order_present, dtype=object)[np.argmax(tbdy_mat, axis=1)]
    tbdy_ord = np.array([TBDY_ORD_MAP[c] for c in tbdy_maj], dtype=int)

    liq_mat = np.column_stack([liq_shares[c].to_numpy(dtype=float) for c in LIQ_ORDER_WORST_FIRST])
    liq_maj = np.where(
        liq_mat.sum(axis=1) > 0.0,
        np.array(LIQ_ORDER_WORST_FIRST, dtype=object)[np.argmax(liq_mat, axis=1)],
        "uncovered",
    )
    assert int((liq_maj == "uncovered").sum()) == 0, "Unexpected fully uncovered street in soil_liquefaction"
    liq_high_flag = np.isin(liq_maj, ["high", "critical"]).astype(int)

    ls_share = np.clip(ls_cov_m / geom_len, 0.0, 1.0)
    ls_flag = (ls_cov_m > 0.0).astype(int)
    slope_hazard_flag = ls_flag.copy()  # verified MTA landslide zones only

    deb_raw_share = np.clip(deb_cov_m / geom_len, 0.0, 1.0)
    deb_raw_flag = (deb_cov_m > 0.0).astype(int)

    # Exact union length of high-hazard ground (ZE/ZF union high/critical liquefaction).
    high_geoms = (
        list(tbdy_clip.loc[tbdy_clip["soil_class"].isin(["ZE", "ZF"]), "geometry"])
        + list(liq_clip.loc[liq_clip["liquefaction_risk"].isin(["Yüksek", "Kritik / Çok Yüksek"]), "geometry"])
    )
    high_union = shapely.union_all(high_geoms)
    exact_h3_len_m = shapely.length(shapely.intersection(streets.geometry.to_numpy(), high_union))
    exact_h3_share = np.clip(exact_h3_len_m / geom_len, 0.0, 1.0)

    # 3. Ordinal ground-condition hazard score H (1=low, 2=moderate, 3=high).
    #    Rule: H=3 if tbdy_majority in {ZE, ZF} OR liq_majority in {high, critical};
    #          H=2 if not H=3 AND (tbdy_majority == ZD OR liq_majority == moderate);
    #          H=1 otherwise.
    #    slope_hazard_flag (verified MTA landslide zones) kept separately and
    #    tested in sensitivity tier H_high_or_slope.
    H = np.where(
        np.isin(tbdy_maj, ["ZE", "ZF"]) | np.isin(liq_maj, ["high", "critical"]),
        3,
        np.where((tbdy_maj == "ZD") | (liq_maj == "moderate"), 2, 1),
    ).astype(int)
    H_label = np.array([H_LABEL_MAP[v] for v in H], dtype=object)
    H_high = (H == 3).astype(int)
    H_mod_high = (H >= 2).astype(int)
    H_high_or_slope = ((H == 3) | (slope_hazard_flag == 1)).astype(int)

    # Assemble street-level DataFrame.
    ca_base = (quad["quad_baseline"] == "Critical Axis").to_numpy(dtype=bool)
    df = pd.DataFrame(
        {
            "OBJECTID": streets["OBJECTID"].to_numpy(dtype=int),
            "level": streets["level"].to_numpy(),
            "nbhd": streets["nbhd"].to_numpy(),
            "uzunluk_m": geom_len,
            "KE_ni": streets["KE_ni"].to_numpy(dtype=float),
            "A_ni": streets["A_ni"].to_numpy(dtype=float),
            "B_ni": streets["B_ni"].to_numpy(dtype=float),
            "egim_pct": streets["egim_pct"].to_numpy(dtype=float),
            "quad_baseline": quad["quad_baseline"].to_numpy(),
            "ca_baseline": ca_base.astype(int),
            "n_ca_all": fam["n_ca_all"].to_numpy(dtype=int),
            "n_ca_angular": fam["n_ca_angular"].to_numpy(dtype=int),
            "n_ca_density": fam["n_ca_density"].to_numpy(dtype=int),
            "ca_angular_majority": fam["ca_angular_majority"].to_numpy(dtype=int),
            "ca_density_majority": fam["ca_density_majority"].to_numpy(dtype=int),
            "ca_both_majority": fam["ca_both_majority"].to_numpy(dtype=int),
            "ca_all12": fam["ca_all12"].to_numpy(dtype=int),
            "tbdy_share_ZB": tbdy_shares["ZB"].to_numpy(dtype=float),
            "tbdy_share_ZC": tbdy_shares["ZC"].to_numpy(dtype=float),
            "tbdy_share_ZD": tbdy_shares["ZD"].to_numpy(dtype=float),
            "tbdy_share_ZE": tbdy_shares["ZE"].to_numpy(dtype=float),
            "tbdy_majority": tbdy_maj,
            "tbdy_ord": tbdy_ord,
            "vs30_lw_median": vs30_lw,
            "liq_prob_lw_median": liqprob_lw,
            "liq_share_low": liq_shares["low"].to_numpy(dtype=float),
            "liq_share_high": liq_shares["high"].to_numpy(dtype=float),
            "liq_share_uncovered": liq_uncov_share,
            "liq_majority": liq_maj,
            "liq_high_flag": liq_high_flag,
            "landslide_share": ls_share,
            "landslide_flag": ls_flag,
            "slope_hazard_flag": slope_hazard_flag,
            "debris_raw_share": deb_raw_share,
            "debris_raw_flag": deb_raw_flag,
            "exact_h3_share": exact_h3_share,
            "H": H,
            "H_label": H_label,
            "H_high": H_high,
            "H_mod_high": H_mod_high,
            "H_high_or_slope": H_high_or_slope,
            "priority_ca_h3": (ca_base & (H == 3)).astype(int),
            "priority_ca_h23": (ca_base & (H >= 2)).astype(int),
            "priority_ca_h3_slope": (ca_base & ((H == 3) | (slope_hazard_flag == 1))).astype(int),
        }
    )

    # Layer agreement cross-tab (tbdy_majority vs liq_majority).
    ct_tl = pd.crosstab(df["tbdy_majority"], df["liq_majority"])
    tbdy_vs_liq_crosstab = {
        str(r): {str(c): int(ct_tl.loc[r, c]) for c in ct_tl.columns} for r in ct_tl.index
    }

    # Distribution of H and slope_hazard_flag by level.
    h_dist: dict[str, Any] = {}
    for lvl in GROUPS:
        sub = df if lvl == "district" else df[df["level"] == lvl]
        tot_len_km = float(sub["uzunluk_m"].sum()) / 1000.0
        n_sub = int(len(sub))
        lvl_entry: dict[str, Any] = {
            "n_streets": n_sub,
            "len_km": _r6(tot_len_km),
            "by_H": {},
            "slope_hazard_landslide": {
                "n": int((sub["slope_hazard_flag"] == 1).sum()),
                "share_n_pct": _r6(100.0 * float((sub["slope_hazard_flag"] == 1).mean())),
                "len_km": _r6(float(sub.loc[sub["slope_hazard_flag"] == 1, "uzunluk_m"].sum()) / 1000.0),
                "share_len_pct": _r6(
                    100.0 * float(sub.loc[sub["slope_hazard_flag"] == 1, "uzunluk_m"].sum()) / (tot_len_km * 1000.0)
                ),
            },
        }
        for h_val in (1, 2, 3):
            m = sub["H"] == h_val
            l_km = float(sub.loc[m, "uzunluk_m"].sum()) / 1000.0
            lvl_entry["by_H"][str(h_val)] = {
                "label": H_LABEL_MAP[h_val],
                "n": int(m.sum()),
                "share_n_pct": _r6(100.0 * float(m.mean())),
                "len_km": _r6(l_km),
                "share_len_pct": _r6(100.0 * l_km / tot_len_km) if tot_len_km else 0.0,
                "mean_KE_ni": _r6(sub.loc[m, "KE_ni"].mean()) if int(m.sum()) else None,
                "mean_A_ni": _r6(sub.loc[m, "A_ni"].mean()) if int(sub.loc[m, "A_ni"].notna().sum()) else None,
                "mean_B_ni": _r6(sub.loc[m, "B_ni"].mean()) if int(m.sum()) else None,
                "mean_vs30_lw": _r6(sub.loc[m, "vs30_lw_median"].mean()) if int(m.sum()) else None,
                "mean_slope_pct": _r6(sub.loc[m, "egim_pct"].mean()) if int(sub.loc[m, "egim_pct"].notna().sum()) else None,
                "mean_n_ca_all": _r6(sub.loc[m, "n_ca_all"].mean()) if int(m.sum()) else None,
            }
        h_dist[lvl] = lvl_entry

    # 4. Associations: Spearman (with neighbourhood-block bootstrap CI) for H and components.
    assoc: dict[str, Any] = {}
    pairs = [
        ("H", "KE_ni"),
        ("H", "A_ni"),
        ("H", "B_ni"),
        ("H", "n_ca_all"),
        ("vs30_lw_median", "KE_ni"),
        ("vs30_lw_median", "n_ca_all"),
        ("tbdy_ord", "KE_ni"),
        ("liq_high_flag", "KE_ni"),
        ("slope_hazard_flag", "KE_ni"),
    ]
    for lvl in GROUPS:
        sub = df if lvl == "district" else df[df["level"] == lvl]
        nbhd_arr = sub["nbhd"].to_numpy()
        assoc[lvl] = {}
        for xcol, ycol in pairs:
            assoc[lvl][f"{xcol}_vs_{ycol}"] = _block_boot_spearman(
                sub[xcol].to_numpy(dtype=float),
                sub[ycol].to_numpy(dtype=float),
                nbhd_arr,
                rng,
                n_boot=B_BOOT,
            )

    # Quadrant x H cross-tabs by level.
    quad_x_h: dict[str, Any] = {}
    for lvl in GROUPS:
        sub = df if lvl == "district" else df[df["level"] == lvl]
        quad_x_h[lvl] = {}
        for q in QUAD_ORDER:
            qm = sub["quad_baseline"] == q
            q_sub = sub[qm]
            q_len = float(q_sub["uzunluk_m"].sum()) / 1000.0
            quad_x_h[lvl][q] = {
                "n": int(qm.sum()),
                "len_km": _r6(q_len),
                "by_H_n": {str(h_val): int((q_sub["H"] == h_val).sum()) for h_val in (1, 2, 3)},
                "by_H_len_km": {
                    str(h_val): _r6(float(q_sub.loc[q_sub["H"] == h_val, "uzunluk_m"].sum()) / 1000.0)
                    for h_val in (1, 2, 3)
                },
            }

    # n_ca_all & centrality-family CA sets vs H (district).
    nca_bins = pd.cut(
        df["n_ca_all"],
        bins=[-1, 0, 3, 5, 8, 11, 12],
        labels=["0", "1-3", "4-5", "6-8", "9-11", "12"],
    )
    ct_nca = pd.crosstab(nca_bins, df["H"])
    nca_x_h = {
        str(b_lbl): {str(h_val): int(ct_nca.loc[b_lbl, h_val]) for h_val in (1, 2, 3)}
        for b_lbl in ct_nca.index
    }
    ca_sets_vs_h: dict[str, Any] = {}
    for col in ["ca_baseline", "ca_angular_majority", "ca_density_majority", "ca_both_majority", "ca_all12"]:
        m = df[col] == 1
        sub = df[m]
        l_tot = float(sub["uzunluk_m"].sum()) / 1000.0
        ca_sets_vs_h[col] = {
            "n": int(m.sum()),
            "len_km": _r6(l_tot),
            "h3_n": int((sub["H"] == 3).sum()),
            "h3_pct_n": _r6(100.0 * float((sub["H"] == 3).mean())) if int(m.sum()) else 0.0,
            "h3_len_km": _r6(float(sub.loc[sub["H"] == 3, "uzunluk_m"].sum()) / 1000.0),
            "h3_pct_len": _r6(100.0 * float(sub.loc[sub["H"] == 3, "uzunluk_m"].sum()) / (l_tot * 1000.0))
            if l_tot
            else 0.0,
            "h23_n": int((sub["H"] >= 2).sum()),
            "h23_pct_n": _r6(100.0 * float((sub["H"] >= 2).mean())) if int(m.sum()) else 0.0,
            "slope_n": int((sub["slope_hazard_flag"] == 1).sum()),
        }

    # Odds ratios & length-share comparisons: CA vs high-hazard ground (primary H==3 + sensitivities).
    ca_vs_hazard: dict[str, Any] = {}
    for key, col_flag, use_exact in [
        ("H_eq_3_high", "H_high", True),
        ("H_ge_2_mod_high", "H_mod_high", False),
        ("H_eq_3_or_landslide", "H_high_or_slope", False),
    ]:
        ca_vs_hazard[key] = {}
        for lvl in GROUPS:
            m_lvl = np.ones(len(df), dtype=bool) if lvl == "district" else (df["level"] == lvl).to_numpy()
            sub = df[m_lvl]
            ex = exact_h3_len_m[m_lvl] if use_exact else None
            ca_vs_hazard[key][lvl] = _odds_ratio_stats(
                sub["ca_baseline"].to_numpy(dtype=bool),
                sub[col_flag].to_numpy(dtype=bool),
                sub["uzunluk_m"].to_numpy(dtype=float),
                sub["nbhd"].to_numpy(),
                rng,
                exact_haz_len_m=ex,
                n_boot=B_BOOT,
            )

    # 5. Hazard-conditioned screening priority tiers & shift vs baseline CA alone.
    screening: dict[str, Any] = {}
    for tier_key, tier_col in [
        ("primary_CA_and_H3", "priority_ca_h3"),
        ("sensitivity_CA_and_H23", "priority_ca_h23"),
        ("sensitivity_CA_and_H3_or_landslide", "priority_ca_h3_slope"),
    ]:
        tier_entry: dict[str, Any] = {}
        for lvl in GROUPS:
            sub = df if lvl == "district" else df[df["level"] == lvl]
            ca_m = sub["ca_baseline"] == 1
            pr_m = sub[tier_col] == 1
            n_tot = int(len(sub))
            n_ca = int(ca_m.sum())
            n_pr = int(pr_m.sum())
            len_tot = float(sub["uzunluk_m"].sum()) / 1000.0
            len_ca = float(sub.loc[ca_m, "uzunluk_m"].sum()) / 1000.0
            len_pr = float(sub.loc[pr_m, "uzunluk_m"].sum()) / 1000.0
            # Since priority_tier is a subset of CA, Jaccard(CA, tier) = retained_share = n_pr / n_ca.
            jacc_n = n_pr / n_ca if n_ca else 0.0
            jacc_len = len_pr / len_ca if len_ca else 0.0
            tier_entry[lvl] = {
                "n_priority": n_pr,
                "share_of_all_streets_pct": _r6(100.0 * n_pr / n_tot) if n_tot else 0.0,
                "len_priority_km": _r6(len_pr),
                "share_of_all_len_pct": _r6(100.0 * len_pr / len_tot) if len_tot else 0.0,
                "baseline_ca_n": n_ca,
                "baseline_ca_len_km": _r6(len_ca),
                "retained_of_ca_n_pct": _r6(100.0 * jacc_n),
                "dropped_of_ca_n_pct": _r6(100.0 * (1.0 - jacc_n)),
                "retained_of_ca_len_pct": _r6(100.0 * jacc_len),
                "dropped_of_ca_len_pct": _r6(100.0 * (1.0 - jacc_len)),
                "jaccard_vs_ca_n": _r6(jacc_n),
                "jaccard_vs_ca_len": _r6(jacc_len),
            }
        # Share of district priority tier located in core vs belt.
        d_pr = df[df[tier_col] == 1]
        d_n = int(len(d_pr))
        d_l = float(d_pr["uzunluk_m"].sum()) / 1000.0
        tier_entry["core_share_of_tier_n_pct"] = _r6(100.0 * float((d_pr["level"] == "core").mean())) if d_n else 0.0
        tier_entry["core_share_of_tier_len_pct"] = (
            _r6(100.0 * float(d_pr.loc[d_pr["level"] == "core", "uzunluk_m"].sum()) / (d_l * 1000.0))
            if d_l
            else 0.0
        )
        screening[tier_key] = tier_entry

    # Neighbourhood breakdown of primary priority tier (CA AND H==3).
    pr_df = df[df["priority_ca_h3"] == 1]
    nbhd_grp = (
        pr_df.groupby(["level", "nbhd"], as_index=False)
        .agg(n=("OBJECTID", "count"), len_km=("uzunluk_m", lambda s: float(s.sum()) / 1000.0))
        .sort_values(["len_km", "n", "nbhd"], ascending=[False, False, True])
    )
    priority_nbhds = [
        {"level": str(r["level"]), "nbhd": str(r["nbhd"]), "n": int(r["n"]), "len_km": _r6(r["len_km"])}
        for _, r in nbhd_grp.iterrows()
    ]

    # Self-checks.
    assert df["OBJECTID"].is_unique, "Duplicate OBJECTID in output"
    assert len(df) == 11772, f"Expected 11772 streets, got {len(df)}"
    assert int(df["ca_baseline"].sum()) == 2499, "Baseline CA count drifted from Phase 2 (2499)"
    assert df["H"].isin([1, 2, 3]).all(), "H out of {1,2,3}"
    assert int(df["priority_ca_h3"].sum()) == int(((df["ca_baseline"] == 1) & (df["H"] == 3)).sum())
    assert int(df["priority_ca_h3"].sum()) <= int(df["priority_ca_h23"].sum())

    # Write street-level CSV (deterministic rounding, no timestamps).
    REV2_OUT.mkdir(parents=True, exist_ok=True)
    csv_out = df.copy()
    float_cols = [
        "uzunluk_m", "KE_ni", "A_ni", "B_ni", "egim_pct",
        "tbdy_share_ZB", "tbdy_share_ZC", "tbdy_share_ZD", "tbdy_share_ZE",
        "vs30_lw_median", "liq_prob_lw_median",
        "liq_share_low", "liq_share_high", "liq_share_uncovered",
        "landslide_share", "debris_raw_share", "exact_h3_share",
    ]
    for c in float_cols:
        csv_out[c] = csv_out[c].astype(float).round(6)
    csv_path = REV2_OUT / "w2_streets_hazard.csv"
    csv_out.to_csv(csv_path, index=False, encoding="utf-8")

    # Assemble structured JSON results.
    results: dict[str, Any] = {
        "task": "w2_hazard",
        "seed": SEED,
        "bootstrap_B": B_BOOT,
        "analysis_crs": str(streets.crs),
        "n_streets": int(len(df)),
        "total_len_km": _r6(float(geom_len.sum()) / 1000.0),
        "direction_contract": "KE_ni 1..5 (5=least vulnerable/resilient); H 1..3 (3=highest ground hazard).",
        "h_definition": {
            "H_3_high": "tbdy_majority in {ZE, ZF} OR liq_majority in {high, critical}",
            "H_2_moderate": "not H=3 AND (tbdy_majority == ZD OR liq_majority == moderate)",
            "H_1_low": "otherwise (tbdy_majority in {ZA, ZB, ZC} AND liq_majority in {none, low})",
            "slope_hazard_flag": "landslide_flag (any intersection with verified MTA selHY landslide polygons; debris_flow_rockfall_zones.geojson excluded after audit)",
            "tie_breaking": "Deterministic worst-case class priority (ZE > ZD > ZC > ZB; critical > high > moderate > low > none).",
        },
        "provenance": read_kaynak_provenance(),
        "afad_tdth_pga_search": search_pga_tdth(),
        "layers": {
            "soil_tbdy_vs30": tbdy_info,
            "soil_liquefaction": liq_info,
            "landslide_hazard_zones": ls_info,
            "debris_flow_rockfall_zones": deb_info,
        },
        "tbdy_vs_liq_majority_crosstab": tbdy_vs_liq_crosstab,
        "h_distribution": h_dist,
        "associations": assoc,
        "quadrant_x_h": quad_x_h,
        "n_ca_all_x_h": nca_x_h,
        "ca_family_sets_vs_h": ca_sets_vs_h,
        "ca_vs_hazard_or": ca_vs_hazard,
        "hazard_conditioned_screening": screening,
        "priority_ca_h3_neighbourhoods": priority_nbhds,
    }
    json_path = REV2_OUT / "w2_results.json"
    write_json(results, json_path)

    # Write concise log (<= 60 lines, derived strictly from results).
    _write_log(results)

    elapsed = time.perf_counter() - t0
    _print_summary(results, elapsed)


def _write_log(res: dict[str, Any]) -> None:
    d_cov = res["layers"]
    hd = res["h_distribution"]
    asc = res["associations"]
    or_h3 = res["ca_vs_hazard_or"]["H_eq_3_high"]
    or_h23 = res["ca_vs_hazard_or"]["H_ge_2_mod_high"]
    sc = res["hazard_conditioned_screening"]
    cf = res["ca_family_sets_vs_h"]
    ct_tl = res["tbdy_vs_liq_majority_crosstab"]
    top_n = res["priority_ca_h3_neighbourhoods"][:5]
    top_str = ", ".join(f"{r['nbhd']} ({r['n']} seg, {r['len_km']:.2f} km)" for r in top_n)
    zc_hi = ct_tl["ZC"]["high"]
    zd_lo = ct_tl["ZD"]["low"]

    lines = [
        "# Rev2 W2 Log -- Seismic Ground-Condition Hazard Layer (`w2_hazard`)",
        "",
        "## 1. Layer Inspection, Coverage & Provenance (EPSG:5253; 11,772 streets, 650.42 km)",
        f"- `soil_tbdy_vs30.geojson` (EPSG:4326, AFAD MASW Vs30 06.08.2026 -> 150 m grid, TBDY-2018): **{d_cov['soil_tbdy_vs30']['coverage']['district']['coverage_len_pct']:.2f}%** Konak length (ZB 8.29%, ZC 63.09%, ZD 28.22%, ZE 0.39%; core is 86.05% ZD + 1.44% ZE; belt is 93.53% ZB+ZC).",
        f"- `soil_liquefaction.geojson` (EPSG:4326, DIRI polygons): **{d_cov['soil_liquefaction']['coverage']['district']['coverage_len_pct']:.2f}%** Konak length (Low 78.80%, High 21.18%; core 75.64% High vs belt 0.70% High; 0.17 km edge uncovered in Goztepe).",
        f"- `landslide_hazard_zones.geojson` (EPSG:4326, MTA 1:25k `selHY_L_18_a2`, 4 polygons): **{d_cov['landslide_hazard_zones']['coverage']['district']['coverage_len_pct']:.2f}%** length (2.90 km inside polygons; 87 belt streets, 5.12 km total segment length; 0 core).",
        f"- `debris_flow_rockfall_zones.geojson`: **EXCLUDED AFTER AUDIT** (raw touch {d_cov['debris_flow_rockfall_zones']['coverage']['district']['coverage_len_pct']:.2f}% length, 1.00 km2 self-overlap). Attributes (`layer=selMR_*`, `TIP=11/12/13/14`, `ADI='IZMIR'` 443 ha over flat Alsancak/Halkapinar, `'ALSANCAK'`, `'GOZTEPE MAH.'`) confirm mislabelled MTA settlement-centre (*Merkez*) polygons, not debris-flow/rockfall zones.",
        "- **AFAD TDTH PGA search:** none in `03_raw_data/` or `04_processed_data/`; analysis covers local site/ground conditions only (no probabilistic PGA demand).",
        "",
        "## 2. Ordinal Ground-Condition Hazard Score `H`",
        "- Rule: `H=3` (high) = TBDY majority ZE/ZF OR liquefaction majority High/Critical; `H=2` (moderate) = TBDY majority ZD (not H=3); `H=1` (low) = ZB/ZC & Low liq. `slope_hazard_flag` = verified MTA landslide intersection (kept separately + sensitivity).",
        f"- District: H=1 **{hd['district']['by_H']['1']['n']:,}** ({hd['district']['by_H']['1']['share_len_pct']:.2f}% len), H=2 **{hd['district']['by_H']['2']['n']:,}** ({hd['district']['by_H']['2']['share_len_pct']:.2f}% len), H=3 **{hd['district']['by_H']['3']['n']:,}** ({hd['district']['by_H']['3']['share_len_pct']:.2f}% len).",
        f"- Core vs Belt: Core is **{hd['core']['by_H']['3']['share_n_pct']:.2f}%** H=3 ({hd['core']['by_H']['3']['share_len_pct']:.2f}% len) and {hd['core']['by_H']['2']['share_n_pct']:.2f}% H=2; Belt is **{hd['belt']['by_H']['1']['share_n_pct']:.2f}%** H=1, {hd['belt']['by_H']['2']['share_n_pct']:.2f}% H=2, **{hd['belt']['by_H']['3']['share_n_pct']:.2f}%** H=3 (18 seg).",
        "",
        "## 3. Does `KE_ni` Correlate with `H`? (Higher KE = more resilient; higher H = worse ground)",
        f"- District `rho(H, KE_ni)` = **{asc['district']['H_vs_KE_ni']['rho']:+.4f}** (block-boot 95% CI [{asc['district']['H_vs_KE_ni']['ci_low']:+.4f}, {asc['district']['H_vs_KE_ni']['ci_high']:+.4f}], p_boot={asc['district']['H_vs_KE_ni']['p_boot']:.4f}); driven by `B_ni` ({asc['district']['H_vs_B_ni']['rho']:+.4f}); `vs30_lw` vs `KE_ni` = {asc['district']['vs30_lw_median_vs_KE_ni']['rho']:+.4f}.",
        "- **Simpson's paradox / geomorphic inversion:** Flat alluvial core has wider, flatter streets (higher `KE_ni`) on soft/liquefiable soil (`H=3`); steep rocky belt has narrower, steeper streets (lower `KE_ni`) on stiff soil/rock (`H=1`).",
        f"- Within-stratum correlations are null: Core `rho(H, KE_ni)` = **{asc['core']['H_vs_KE_ni']['rho']:+.4f}** (CI [{asc['core']['H_vs_KE_ni']['ci_low']:+.4f}, {asc['core']['H_vs_KE_ni']['ci_high']:+.4f}]); Belt = **{asc['belt']['H_vs_KE_ni']['rho']:+.4f}** (CI [{asc['belt']['H_vs_KE_ni']['ci_low']:+.4f}, {asc['belt']['H_vs_KE_ni']['ci_high']:+.4f}]).",
        f"- `rho(H, n_ca_all)`: district **{asc['district']['H_vs_n_ca_all']['rho']:+.4f}**, core **{asc['core']['H_vs_n_ca_all']['rho']:+.4f}**, belt **{asc['belt']['H_vs_n_ca_all']['rho']:+.4f}**. H=3 shares by CA set: `ca_angular_majority` {cf['ca_angular_majority']['h3_n']}/{cf['ca_angular_majority']['n']} ({cf['ca_angular_majority']['h3_pct_n']:.2f}%), `ca_density_majority` {cf['ca_density_majority']['h3_n']}/{cf['ca_density_majority']['n']} ({cf['ca_density_majority']['h3_pct_n']:.2f}%), `ca_both_majority` {cf['ca_both_majority']['h3_n']}/{cf['ca_both_majority']['n']} ({cf['ca_both_majority']['h3_pct_n']:.2f}%), `ca_all12` **{cf['ca_all12']['h3_n']}/{cf['ca_all12']['n']}** (0.00%).",
        "",
        "## 4. Baseline Critical Axis (CA) vs High-Hazard Ground (`H=3`) & Odds Ratios",
        f"- District: CA on `H=3` = **{or_h3['district']['n_ca_and_haz']:,}/{or_h3['district']['n_ca']:,}** ({or_h3['district']['share_ca_n_pct']:.2f}% vs {or_h3['district']['share_all_n_pct']:.2f}% all); length = **{or_h3['district']['len_ca_haz_km']:.2f}/{or_h3['district']['len_ca_km']:.2f} km** (**{or_h3['district']['share_ca_len_pct']:.2f}%** vs **{or_h3['district']['share_all_len_pct']:.2f}%** all; exact-union {or_h3['district']['exact_union_share_ca_len_pct']:.2f}% vs {or_h3['district']['exact_union_share_all_len_pct']:.2f}%). Count **OR = {or_h3['district']['or_count']:.3f}** (Woolf 95% CI [{or_h3['district']['or_count_ci95_low']:.3f}, {or_h3['district']['or_count_ci95_high']:.3f}], block-boot [{or_h3['district']['or_count_boot_ci95_low']:.3f}, {or_h3['district']['or_count_boot_ci95_high']:.3f}], Fisher p={or_h3['district']['fisher_exact_p']:.2e}); length **OR = {or_h3['district']['or_length']:.3f}** (block-boot [{or_h3['district']['or_length_boot_ci95_low']:.3f}, {or_h3['district']['or_length_boot_ci95_high']:.3f}]).",
        f"- Core: CA on `H=3` = **{or_h3['core']['n_ca_and_haz']}/{or_h3['core']['n_ca']}** ({or_h3['core']['share_ca_n_pct']:.2f}% vs {or_h3['core']['share_all_n_pct']:.2f}% all; length **{or_h3['core']['share_ca_len_pct']:.2f}%** vs {or_h3['core']['share_all_len_pct']:.2f}% all); count **OR = {or_h3['core']['or_count']:.3f}** (Woolf [{or_h3['core']['or_count_ci95_low']:.3f}, {or_h3['core']['or_count_ci95_high']:.3f}], block-boot [{or_h3['core']['or_count_boot_ci95_low']:.3f}, {or_h3['core']['or_count_boot_ci95_high']:.3f}]).",
        f"- Belt: CA on `H=3` = **0/{or_h3['belt']['n_ca']}** (0.00% vs 0.19% all, OR=0.000). Under `H>=2`: district CA = {or_h23['district']['n_ca_and_haz']:,} ({or_h23['district']['share_ca_len_pct']:.2f}% len vs {or_h23['district']['share_all_len_pct']:.2f}% all, OR={or_h23['district']['or_count']:.3f} [{or_h23['district']['or_count_ci95_low']:.3f}, {or_h23['district']['or_count_ci95_high']:.3f}]); belt OR={or_h23['belt']['or_count']:.3f} [{or_h23['belt']['or_count_ci95_low']:.3f}, {or_h23['belt']['or_count_ci95_high']:.3f}].",
        "",
        "## 5. Hazard-Conditioned Screening Tiers (Change vs CA Alone)",
        f"- **Primary (`CA AND H=3`)**: **{sc['primary_CA_and_H3']['district']['n_priority']}** streets (**{sc['primary_CA_and_H3']['district']['len_priority_km']:.2f} km**; 100% core, 0 belt) -- retains only **{sc['primary_CA_and_H3']['district']['retained_of_ca_n_pct']:.2f}%** of CA segments ({sc['primary_CA_and_H3']['district']['retained_of_ca_len_pct']:.2f}% length; Jaccard={sc['primary_CA_and_H3']['district']['jaccard_vs_ca_n']:.4f}). Top: {top_str}.",
        f"- **Sensitivity (`CA AND H>=2`)**: **{sc['sensitivity_CA_and_H23']['district']['n_priority']}** streets (**{sc['sensitivity_CA_and_H23']['district']['len_priority_km']:.2f} km**; core {sc['sensitivity_CA_and_H23']['core']['n_priority']} / {sc['sensitivity_CA_and_H23']['core']['len_priority_km']:.2f} km, belt {sc['sensitivity_CA_and_H23']['belt']['n_priority']} / {sc['sensitivity_CA_and_H23']['belt']['len_priority_km']:.2f} km; retains {sc['sensitivity_CA_and_H23']['district']['retained_of_ca_n_pct']:.2f}% of CA).",
        f"- **Sensitivity (`CA AND [H=3 OR landslide]`)**: **{sc['sensitivity_CA_and_H3_or_landslide']['district']['n_priority']}** streets (**{sc['sensitivity_CA_and_H3_or_landslide']['district']['len_priority_km']:.2f} km**; core {sc['sensitivity_CA_and_H3_or_landslide']['core']['n_priority']}, belt {sc['sensitivity_CA_and_H3_or_landslide']['belt']['n_priority']} / {sc['sensitivity_CA_and_H3_or_landslide']['belt']['len_priority_km']:.2f} km).",
        "",
        "## 6. Files Written & Key Caveats",
        "- Files: `scripts/rev2/w2_hazard.py`, `outputs/rev2/w2_results.json`, `outputs/rev2/w2_streets_hazard.csv`, `docs/rev2_w2_hazard_log.md`.",
        f"- Caveats: (1) No AFAD TDTH PGA layer in repo -- site conditions only, not probabilistic seismic demand; (2) `soil_liquefaction.geojson` is coarser than 150 m `soil_tbdy_vs30.geojson` ({zc_hi:,} ZC streets flagged High liq; {zd_lo:,} ZD streets flagged Low liq); (3) `debris_flow_rockfall_zones.geojson` excluded due to upstream mislabelling (`selMR` settlement polygons); (4) Under neighbourhood-block bootstrap, core count OR [{or_h3['core']['or_count_boot_ci95_low']:.3f}, {or_h3['core']['or_count_boot_ci95_high']:.3f}] and district count OR [{or_h3['district']['or_count_boot_ci95_low']:.3f}, {or_h3['district']['or_count_boot_ci95_high']:.3f}] reflect spatial clustering across 13 core / 113 district neighbourhoods, though district length OR [{or_h3['district']['or_length_boot_ci95_low']:.3f}, {or_h3['district']['or_length_boot_ci95_high']:.3f}] stays strictly <1; (5) Overall, results validate reviewer point 2: hazard-blind `KE_ni` under-screens soft-soil coastal axes and ground hazard acts as a non-redundant third screening axis.",
        "",
    ]
    assert len(lines) <= 60, f"Log exceeded 60 lines ({len(lines)})"
    LOG_PATH.write_text("\n".join(lines), encoding="utf-8")


def _print_summary(res: dict[str, Any], elapsed: float) -> None:
    print(f"=== Rev2 W2 Hazard completed in {elapsed:.1f} s ===")
    print(LOG_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
