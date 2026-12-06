"""Task W3 (rev2) -- Independent emergency-accessibility test of priority lists.

Tests whether two-axis screening (Critical Axis: vulnerable AND central) adds
measurable decision value over (a) a compensatory composite, (b) centrality
alone, (c) vulnerability alone, (d) stability-robust tiers, and (e) random
priority lists, using an emergency-accessibility benchmark that shares NO
inputs with ``KE_ni``.

Destinations (independent of KE_ni):
- Primary:
  - Hospitals from ``03_raw_data/external/osm_hastane_eczane.gpkg``
    (``amenity == 'hospital'``, n=16; pharmacies/clinics/doctors excluded).
  - Fire stations from ``03_raw_data/external/osm_itfaiye_polis.gpkg``
    (``amenity == 'fire_station'``, n=1).
- Secondary:
  - Police stations from ``03_raw_data/external/osm_itfaiye_polis.gpkg``
    (``amenity == 'police'``, n=7; independent of KE_ni).
  - Clean hospitals sensitivity (n=14, excluding 2 clearly mislabeled OSM
    entries: psychology practice and laboratory).
  - Assembly areas from ``03_raw_data/external/afet_isleri_toplanma_20260806``
    (n=74 within 500 m of Konak streets), explicitly flagged ``shared_with_ke=1``
    because assembly-area distance enters C5 of building KE_ni.

Origins:
- Residential-unit-bearing buildings (``C1_nufus > 0``, identical to
  ``nufus_konut = maks_konut_sayisi * 2.20``) from Konak district with Adalet
  excluded (via ``p03_common.load_district()``), aggregated to the nearest node
  of the street graph's largest connected component (LCC).

Graph:
- Reuses ``ph3_benchmark_decision_loss._build_graph`` on
  ``outputs/ph1_layers.gpkg`` (layer ``streets``), length-weighted, undirected,
  largest connected component (8,021 nodes; 11,710 single-edge + 17 parallel
  undirected node pairs).

Scenarios:
- Scenario A (deterministic removal / impact): remove the top-k listed streets
  (k = 100, 250, 500, 5% = 589, 10% = 1,177) and measure population distance
  threshold exceedance, distance increase (reachable-only and 10 km-capped),
  cap-free harmonic efficiency loss, and disconnected population.
- Scenario B (expected loss averted under vulnerability-conditioned failures):
  each street fails with probability ``p_e = p0 * f(pv_e)`` where ``pv_e`` is
  the vulnerability percentile (higher = more vulnerable, i.e., lower ``KE_ni``),
  calibrated so ``mean(p_e) = 0.10`` (expected closures = 10% of streets).
  Primary model: linear ``f(pv) = pv``; sensitivity: quadratic ``f(pv) = pv^2``.
  Monte Carlo M = 200 common-random-number failure realizations; compute
  expected accessibility loss and the share averted when the k listed streets
  are protected (cannot fail), plus paired bootstrap 95% CIs for L1 vs L2 vs L5.

Run with::

    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts/rev2/w3_access.py

Writes ONLY new files:
- ``outputs/rev2/w3_results.json``
- ``outputs/rev2/w3_curves.csv``
"""

from __future__ import annotations

import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# Add P\scripts to sys.path so p03_common and ph3_benchmark_decision_loss import cleanly.
SCRIPT_DIR = Path(__file__).resolve().parent
P_SCRIPTS = SCRIPT_DIR.parent
if str(P_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(P_SCRIPTS))

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import MultiLineString
from shapely.ops import linemerge

import p03_common as common
import ph3_benchmark_decision_loss as ph3

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED = common.SEED  # 20261024
ROOT = common.ROOT
PAPER = common.PAPER
OUT = common.OUT
OUT_REV2 = OUT / "rev2"
EXT = ROOT / "03_raw_data" / "external"

HOSP_GPKG = EXT / "osm_hastane_eczane.gpkg"
FIRE_GPKG = EXT / "osm_itfaiye_polis.gpkg"
ASSEMBLY_SHP = EXT / "afet_isleri_toplanma_20260806" / "AFET TOPLANMA ALANLARI JANDARMA.shp"

# Known non-hospital OSM mislabels in osm_hastane_eczane.gpkg (for sensitivity only).
HOSP_MISLABEL_OSM_IDS = {7710474796, 868433518}

# Evaluation budgets k (100, 250, 500, plus 5% and 10% of 11,772 streets).
FIXED_KS = [100, 250, 500]
PCT_KS = [5, 10]

# Monte Carlo & bootstrap parameters.
N_RAND_A = 200          # random priority list draws in Scenario A
N_MC_B = 200            # failure realizations in Scenario B
N_RAND_B_FULL = 200     # random priority lists evaluated across all M=200 runs (primary dests)
N_BOOT = 2000           # paired bootstrap resamples for CIs
EXPECTED_FAIL_RATE = 0.10
D_CAP_M = 10000.0       # penalty distance cap (m) for unreachable nodes in distance-loss metric
EFF_OFFSET_M = 100.0    # offset (m) in harmonic accessibility efficiency E = sum w_i / (d_i + offset)
N_WORKERS = 6           # worker processes for Scenario B random-list sweep

LIST_ORDER = [
    "L1_twoaxis",
    "L1_prod",
    "L2_composite",
    "L3_centrality",
    "L4_vuln",
    "L5_robust9",
    "L5_tier5_8",
    "L5_tier1_4",
]

PAIRED_PAIRS = [
    ("L1_twoaxis", "L2_composite"),
    ("L1_twoaxis", "L5_robust9"),
    ("L2_composite", "L5_robust9"),
    ("L1_twoaxis", "L1_prod"),
    ("L1_twoaxis", "L3_centrality"),
    ("L1_twoaxis", "L4_vuln"),
    ("L5_robust9", "L3_centrality"),
    ("L5_robust9", "L4_vuln"),
]

SCEN_B_METRICS = [
    "capped10km_loss_m",
    "disc_pop",
    "pop_gt3km_inc_pp",
    "pop_gt2km_inc_pp",
    "eff_loss_pct",
]


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------
def _r6(x: Any) -> float | None:
    if x is None:
        return None
    v = float(x)
    if math.isnan(v) or math.isinf(v):
        return None
    return round(v, 6)


def _round_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _round_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_obj(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return _r6(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# ---------------------------------------------------------------------------
# Graph & spatial snapping
# ---------------------------------------------------------------------------
def build_lcc_graph(street_geoms: np.ndarray) -> dict[str, Any]:
    """Build LCC graph via ph3._build_graph plus fast CSR update structures."""
    g = ph3._build_graph(street_geoms)
    N = g["N"]
    E = g["E"]
    us = g["us"]
    vs = g["vs"]
    is_selfloop = g["is_selfloop"]
    adj_full = g["adj"]

    # Reconstruct exact quantised node coordinates matching ph3._build_graph.
    grid = ph3.NODE_GRID

    def _node_key(coord):
        return (int(round(coord[0] / grid)), int(round(coord[1] / grid)))

    def _endpoints(gi):
        g0 = linemerge(gi) if isinstance(gi, MultiLineString) else gi
        if isinstance(g0, MultiLineString):
            return list(g0.geoms[0].coords)[0], list(g0.geoms[-1].coords)[-1]
        coords = list(g0.coords)
        return coords[0], coords[-1]

    node_ids: dict[tuple[int, int], int] = {}
    lengths = np.empty(E, dtype=np.float64)
    for i, gi in enumerate(street_geoms):
        first, last = _endpoints(gi)
        u = _node_key(first)
        v = _node_key(last)
        node_ids.setdefault(u, len(node_ids))
        node_ids.setdefault(v, len(node_ids))
        lengths[i] = float(gi.length)
        assert node_ids[u] == us[i] and node_ids[v] == vs[i], "Node ID mismatch vs ph3._build_graph"
    assert len(node_ids) == N

    coords_all = np.empty((N, 2), dtype=np.float64)
    for (kx, ky), nid in node_ids.items():
        coords_all[nid, 0] = kx * grid
        coords_all[nid, 1] = ky * grid

    # Largest connected component (matching ph3.part_b).
    n_comp, labels = connected_components(adj_full, directed=False)
    _, counts = np.unique(labels, return_counts=True)
    lcc_label = int(np.argmax(counts))
    in_lcc_node = labels == lcc_label
    subidx = np.where(in_lcc_node)[0]
    N_lcc = len(subidx)

    remap = np.full(N, -1, dtype=np.int64)
    remap[subidx] = np.arange(N_lcc, dtype=np.int64)
    coords_lcc = coords_all[subidx]

    in_lcc_edge = np.zeros(E, dtype=bool)
    pair_edges: dict[tuple[int, int], list[tuple[int, float]]] = defaultdict(list)
    for i in range(E):
        if is_selfloop[i]:
            in_lcc_edge[i] = bool(in_lcc_node[us[i]])
            continue
        ra = int(remap[us[i]])
        rb = int(remap[vs[i]])
        if ra >= 0 and rb >= 0:
            in_lcc_edge[i] = True
            a, b = (ra, rb) if ra < rb else (rb, ra)
            pair_edges[(a, b)].append((i, float(lengths[i])))

    single_a, single_b, single_e, single_w = [], [], [], []
    multi_pairs: list[tuple[int, int, list[tuple[int, float]]]] = []
    for (a, b), lst in pair_edges.items():
        if len(lst) == 1:
            single_a.append(a)
            single_b.append(b)
            single_e.append(lst[0][0])
            single_w.append(lst[0][1])
        else:
            multi_pairs.append((a, b, sorted(lst, key=lambda x: x[1])))

    single_a_arr = np.asarray(single_a, dtype=np.int32)
    single_b_arr = np.asarray(single_b, dtype=np.int32)
    single_e_arr = np.asarray(single_e, dtype=np.int32)
    single_w_arr = np.asarray(single_w, dtype=np.float64)

    rows = np.concatenate([
        single_a_arr, single_b_arr,
        np.asarray([p[0] for p in multi_pairs], dtype=np.int32),
        np.asarray([p[1] for p in multi_pairs], dtype=np.int32),
    ])
    cols = np.concatenate([
        single_b_arr, single_a_arr,
        np.asarray([p[1] for p in multi_pairs], dtype=np.int32),
        np.asarray([p[0] for p in multi_pairs], dtype=np.int32),
    ])
    base_w = np.concatenate([
        single_w_arr, single_w_arr,
        np.asarray([p[2][0][1] for p in multi_pairs], dtype=np.float64),
        np.asarray([p[2][0][1] for p in multi_pairs], dtype=np.float64),
    ])
    A0 = sparse.csr_matrix((base_w, (rows, cols)), shape=(N_lcc, N_lcc))
    A0.sum_duplicates()
    A0.sort_indices()

    flat = {
        (r, int(A0.indices[j])): j
        for r in range(N_lcc)
        for j in range(A0.indptr[r], A0.indptr[r + 1])
    }
    single_ja = np.asarray([flat[(int(a), int(b))] for a, b in zip(single_a_arr, single_b_arr)], dtype=np.int32)
    single_jb = np.asarray([flat[(int(b), int(a))] for a, b in zip(single_a_arr, single_b_arr)], dtype=np.int32)
    multi_slots = [(flat[(a, b)], flat[(b, a)], lst) for a, b, lst in multi_pairs]

    return dict(
        N_total=N,
        E_total=E,
        n_components=int(n_comp),
        N_lcc=N_lcc,
        n_non_lcc_nodes=int(N - N_lcc),
        n_non_lcc_edges=int((~in_lcc_edge).sum()),
        n_selfloops=int(is_selfloop.sum()),
        n_single_pairs=len(single_e_arr),
        n_multi_pairs=len(multi_pairs),
        in_lcc_edge=in_lcc_edge,
        coords_lcc=coords_lcc,
        A0=A0,
        data0=A0.data.copy(),
        single_e=single_e_arr,
        single_ja=single_ja,
        single_jb=single_jb,
        multi_slots=multi_slots,
        pair_edges=pair_edges,
    )


def apply_removed_edges(
    A_work: sparse.csr_matrix,
    data0: np.ndarray,
    single_e: np.ndarray,
    single_ja: np.ndarray,
    single_jb: np.ndarray,
    multi_slots: list[tuple[int, int, list[tuple[int, float]]]],
    removed_mask: np.ndarray,
) -> sparse.csr_matrix:
    """Update A_work.data in place for removed edges (setting removed edges to inf)."""
    d = data0.copy()
    rem_s = removed_mask[single_e]
    d[single_ja[rem_s]] = np.inf
    d[single_jb[rem_s]] = np.inf
    for ja, jb, lst in multi_slots:
        w = np.inf
        for e_idx, ew in lst:
            if not removed_mask[e_idx]:
                w = ew
                break
        d[ja] = w
        d[jb] = w
    A_work.data = d
    return A_work


def verify_inf_csr_equivalence(graph: dict[str, Any]) -> None:
    """Selftest: setting removed CSR weights to np.inf matches rebuilt-CSR Dijkstra."""
    rng = np.random.default_rng(12345)
    removed = rng.random(graph["E_total"]) < 0.15
    A_inf = graph["A0"].copy()
    apply_removed_edges(
        A_inf, graph["data0"], graph["single_e"], graph["single_ja"],
        graph["single_jb"], graph["multi_slots"], removed,
    )
    dests = np.array([10, 500, 1500, 3000], dtype=np.int32)
    d1 = dijkstra(A_inf, directed=False, indices=dests, min_only=True)

    rows, cols, weights = [], [], []
    for (a, b), lst in graph["pair_edges"].items():
        rem_w = [ew for e_idx, ew in lst if not removed[e_idx]]
        if rem_w:
            wm = min(rem_w)
            rows.extend([a, b])
            cols.extend([b, a])
            weights.extend([wm, wm])
    A_reb = sparse.csr_matrix((weights, (rows, cols)), shape=(graph["N_lcc"], graph["N_lcc"]))
    d2 = dijkstra(A_reb, directed=False, indices=dests, min_only=True)

    assert np.array_equal(np.isfinite(d1), np.isfinite(d2)), "Selftest finite mismatch"
    fin = np.isfinite(d1)
    assert np.allclose(d1[fin], d2[fin], atol=1e-12), "Selftest distance mismatch"


# ---------------------------------------------------------------------------
# Origins & Destinations
# ---------------------------------------------------------------------------
def load_origins_and_destinations(
    graph: dict[str, Any],
    streets_gdf: gpd.GeoDataFrame,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Snap residential buildings and emergency facilities to LCC nodes."""
    tree = cKDTree(graph["coords_lcc"])
    N_lcc = graph["N_lcc"]

    # --- Origins: Konak district residential buildings (Adalet excluded) ---
    bina, _, mahalle, _ = common.load_district()
    n_bld_total = int(len(bina))
    # Verify C1_nufus == nufus_konut (residential unit population used for C1).
    assert np.allclose(
        bina["C1_nufus"].fillna(0.0).to_numpy(dtype=float),
        bina["nufus_konut"].fillna(0.0).to_numpy(dtype=float),
    ), "C1_nufus unexpectedly differs from nufus_konut"

    res_bina = bina[bina["C1_nufus"] > 0.0].copy()
    cent = res_bina.geometry.centroid
    b_xy = np.column_stack([cent.x.to_numpy(dtype=float), cent.y.to_numpy(dtype=float)])
    b_dist, b_nid = tree.query(b_xy)
    pops = res_bina["C1_nufus"].to_numpy(dtype=float)
    is_core = (res_bina["level"] == "core").to_numpy()

    node_pop_district = np.bincount(b_nid, weights=pops, minlength=N_lcc).astype(np.float64)
    node_pop_core = np.bincount(b_nid[is_core], weights=pops[is_core], minlength=N_lcc).astype(np.float64)

    origins = {
        "district": {
            "node_pop": node_pop_district,
            "total_pop": float(node_pop_district.sum()),
            "n_pop_nodes": int((node_pop_district > 0).sum()),
        },
        "core": {
            "node_pop": node_pop_core,
            "total_pop": float(node_pop_core.sum()),
            "n_pop_nodes": int((node_pop_core > 0).sum()),
        },
    }

    origin_meta = {
        "population_field": "C1_nufus (identical to nufus_konut = maks_konut_sayisi * 2.20)",
        "n_buildings_district_total": n_bld_total,
        "n_buildings_with_res_pop": int(len(res_bina)),
        "n_buildings_konut_primary": int((res_bina["A1_kategori"] == "konut").sum()),
        "n_buildings_mixed_use_with_res_pop": int((res_bina["A1_kategori"] != "konut").sum()),
        "total_pop_district": float(node_pop_district.sum()),
        "total_pop_core": float(node_pop_core.sum()),
        "total_pop_belt": float(node_pop_district.sum() - node_pop_core.sum()),
        "n_populated_lcc_nodes_district": int((node_pop_district > 0).sum()),
        "n_populated_lcc_nodes_core": int((node_pop_core > 0).sum()),
        "snap_dist_m_median": float(np.median(b_dist)),
        "snap_dist_m_p95": float(np.percentile(b_dist, 95)),
        "snap_dist_m_max": float(b_dist.max()),
    }

    # --- Destinations ---
    he = gpd.read_file(HOSP_GPKG, layer="hastane_eczane")
    if he.crs != streets_gdf.crs:
        he = he.to_crs(streets_gdf.crs)
    ip = gpd.read_file(FIRE_GPKG, layer="itfaiye_polis")
    if ip.crs != streets_gdf.crs:
        ip = ip.to_crs(streets_gdf.crs)

    hosp = he[he["amenity"] == "hospital"].copy()
    hosp_clean = hosp[~hosp["osm_id"].isin(HOSP_MISLABEL_OSM_IDS)].copy()
    fire = ip[ip["amenity"] == "fire_station"].copy()
    police = ip[ip["amenity"] == "police"].copy()

    # Secondary shared-with-C5 assembly areas (polygons within 500 m of Konak streets).
    st_union = streets_gdf.geometry.union_all()
    aa_raw = gpd.read_file(ASSEMBLY_SHP, encoding="cp1254")
    if aa_raw.crs != streets_gdf.crs:
        aa_raw = aa_raw.to_crs(streets_gdf.crs)
    aa_konak = aa_raw[aa_raw.geometry.distance(st_union) <= 500.0].copy()
    aa_cent = aa_konak.geometry.centroid

    def _snap_points(pts_x: np.ndarray, pts_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy = np.column_stack([pts_x, pts_y])
        dists, nids = tree.query(xy)
        return np.unique(nids.astype(np.int32)), dists

    hosp_nodes, hosp_dists = _snap_points(hosp.geometry.x.to_numpy(), hosp.geometry.y.to_numpy())
    hosp_clean_nodes, hosp_clean_dists = _snap_points(
        hosp_clean.geometry.x.to_numpy(), hosp_clean.geometry.y.to_numpy()
    )
    fire_nodes, fire_dists = _snap_points(fire.geometry.x.to_numpy(), fire.geometry.y.to_numpy())
    pol_nodes, pol_dists = _snap_points(police.geometry.x.to_numpy(), police.geometry.y.to_numpy())
    aa_nodes, aa_dists = _snap_points(aa_cent.x.to_numpy(), aa_cent.y.to_numpy())

    destinations = {
        "hospital": {"nodes": hosp_nodes, "shared_with_ke": False, "role": "primary"},
        "fire": {"nodes": fire_nodes, "shared_with_ke": False, "role": "primary"},
        "police": {"nodes": pol_nodes, "shared_with_ke": False, "role": "secondary"},
        "hospital_clean": {"nodes": hosp_clean_nodes, "shared_with_ke": False, "role": "sensitivity"},
        "assembly_shared_C5": {"nodes": aa_nodes, "shared_with_ke": True, "role": "secondary_shared_C5"},
    }

    mah_bounds = [float(x) for x in mahalle.total_bounds]
    he_bounds = [float(x) for x in he.total_bounds]
    ip_bounds = [float(x) for x in ip.total_bounds]

    dest_meta = {
        "edge_effect_3km_buffer_status": (
            "Not available in existing graph or OSM extracts. ph1_layers.gpkg streets "
            "are bounded to Konak district (alan_ici==True, Adalet excluded). "
            "osm_hastane_eczane.gpkg and osm_itfaiye_polis.gpkg were fetched on "
            "Overpass bbox 38.40-38.45N, 27.12-27.18E (central/eastern Konak and the "
            "13-neighbourhood core), excluding western Konak (x < 510,500 m) and any "
            "3 km external buffer (except 1 border police station at 168 m). Core-only "
            "origin metrics are reported alongside district metrics to verify robustness "
            "to this western-Konak POI boundary effect."
        ),
        "konak_mahalle_bounds_epsg5253": mah_bounds,
        "osm_hastane_eczane_bounds_epsg5253": he_bounds,
        "osm_itfaiye_polis_bounds_epsg5253": ip_bounds,
        "hospital": {
            "n_features": int(len(hosp)),
            "n_unique_lcc_nodes": int(len(hosp_nodes)),
            "snap_dist_m_median": float(np.median(hosp_dists)),
            "snap_dist_m_max": float(hosp_dists.max()),
            "shared_with_ke": False,
        },
        "hospital_clean": {
            "n_features": int(len(hosp_clean)),
            "n_unique_lcc_nodes": int(len(hosp_clean_nodes)),
            "excluded_mislabel_osm_ids": sorted(HOSP_MISLABEL_OSM_IDS),
            "snap_dist_m_median": float(np.median(hosp_clean_dists)),
            "snap_dist_m_max": float(hosp_clean_dists.max()),
            "shared_with_ke": False,
        },
        "fire": {
            "n_features": int(len(fire)),
            "n_unique_lcc_nodes": int(len(fire_nodes)),
            "snap_dist_m_max": float(fire_dists.max()),
            "caveat": "Only 1 fire_station node exists in osm_itfaiye_polis.gpkg (node-only Overpass query).",
            "shared_with_ke": False,
        },
        "police": {
            "n_features": int(len(police)),
            "n_unique_lcc_nodes": int(len(pol_nodes)),
            "snap_dist_m_median": float(np.median(pol_dists)),
            "snap_dist_m_max": float(pol_dists.max()),
            "shared_with_ke": False,
        },
        "assembly_shared_C5": {
            "n_features_within_500m": int(len(aa_konak)),
            "n_unique_lcc_nodes": int(len(aa_nodes)),
            "snap_dist_m_median": float(np.median(aa_dists)),
            "snap_dist_m_max": float(aa_dists.max()),
            "shared_with_ke": True,
            "caveat": "Assembly-area distance is C5 in building KE_ni; strictly secondary, excluded from primary test.",
        },
    }

    return origins, destinations, {"origins": origin_meta, "destinations": dest_meta}


# ---------------------------------------------------------------------------
# Accessibility metrics
# ---------------------------------------------------------------------------
def compute_baseline_stats(d0: np.ndarray, node_pop: np.ndarray, total_pop: float) -> dict[str, float]:
    """Baseline intact-graph accessibility statistics."""
    assert np.all(np.isfinite(d0)), "Baseline LCC distances must all be finite"
    eff0 = float(np.sum(node_pop / (d0 + EFF_OFFSET_M)) / total_pop)
    return {
        "pop_weighted_mean_m": float(np.sum(node_pop * d0) / total_pop),
        "pop_weighted_median_m": float(_weighted_quantile(d0, node_pop, 0.5)),
        "max_m": float(d0.max()),
        "pop_share_gt2km_pct": float(100.0 * np.sum(node_pop[d0 > 2000.0]) / total_pop),
        "pop_share_gt3km_pct": float(100.0 * np.sum(node_pop[d0 > 3000.0]) / total_pop),
        "pop_share_gt5km_pct": float(100.0 * np.sum(node_pop[d0 > 5000.0]) / total_pop),
        "harmonic_eff": eff0,
    }


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    mask = weights > 0
    v = values[mask]
    w = weights[mask]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(v[np.searchsorted(cdf, q)])


def eval_disruption_metrics(
    d1: np.ndarray,
    d0: np.ndarray,
    node_pop: np.ndarray,
    total_pop: float,
    base_gt2_pct: float,
    base_gt3_pct: float,
    base_gt5_pct: float,
    eff0: float,
) -> dict[str, float]:
    """Compute full accessibility impact metrics for one disrupted distance vector."""
    fin = np.isfinite(d1)
    unreach = ~fin
    disc_pop = float(np.sum(node_pop[unreach]))
    disc_pct = 100.0 * disc_pop / total_pop

    reach_pop = total_pop - disc_pop
    if reach_pop > 0.0:
        inc_reach = np.maximum(d1[fin] - d0[fin], 0.0)
        mean_inc_reach = float(np.sum(node_pop[fin] * inc_reach) / reach_pop)
    else:
        mean_inc_reach = float("nan")

    # Monotone capped distance loss (unreachable -> D_CAP_M).
    d1_cap = np.where(fin, np.minimum(d1, D_CAP_M), D_CAP_M)
    d0_cap = np.minimum(d0, D_CAP_M)
    capped_loss = float(np.sum(node_pop * np.maximum(d1_cap - d0_cap, 0.0)) / total_pop)

    # Monotone cap-free harmonic efficiency loss (%).
    eff1 = float(np.sum(np.where(fin, node_pop / (d1 + EFF_OFFSET_M), 0.0)) / total_pop)
    eff_loss_pct = max(0.0, 100.0 * (1.0 - eff1 / eff0))

    # Threshold exceedance shares (or unreachable).
    delta_gt0_mask = unreach | (d1 > d0 + 1e-6)
    delta_gt500_mask = unreach | ((d1 - d0) > 500.0)
    gt2_mask = unreach | (d1 > 2000.0)
    gt3_mask = unreach | (d1 > 3000.0)
    gt5_mask = unreach | (d1 > 5000.0)

    gt2_pct = 100.0 * float(np.sum(node_pop[gt2_mask])) / total_pop
    gt3_pct = 100.0 * float(np.sum(node_pop[gt3_mask])) / total_pop
    gt5_pct = 100.0 * float(np.sum(node_pop[gt5_mask])) / total_pop

    return {
        "pop_share_delta_gt0_pct": 100.0 * float(np.sum(node_pop[delta_gt0_mask])) / total_pop,
        "pop_share_delta_gt500m_pct": 100.0 * float(np.sum(node_pop[delta_gt500_mask])) / total_pop,
        "pop_share_gt2km_or_unreach_pct": gt2_pct,
        "delta_gt2km_pp": max(0.0, gt2_pct - base_gt2_pct),
        "pop_share_gt3km_or_unreach_pct": gt3_pct,
        "delta_gt3km_pp": max(0.0, gt3_pct - base_gt3_pct),
        "pop_share_gt5km_or_unreach_pct": gt5_pct,
        "delta_gt5km_pp": max(0.0, gt5_pct - base_gt5_pct),
        "mean_inc_reachable_m": mean_inc_reach,
        "mean_inc_capped10km_m": capped_loss,
        "eff_loss_pct": eff_loss_pct,
        "disconnected_pop": disc_pop,
        "disconnected_pop_pct": disc_pct,
    }


def eval_scen_b_losses_vec(
    d1: np.ndarray,
    d0: np.ndarray,
    node_pop: np.ndarray,
    total_pop: float,
    base_gt2_pct: float,
    base_gt3_pct: float,
    eff0: float,
) -> tuple[float, float, float, float, float]:
    """Fast 5-tuple of monotone Scenario B losses:
    (capped10km_loss_m, disc_pop, pop_gt3km_inc_pp, pop_gt2km_inc_pp, eff_loss_pct).
    """
    fin = np.isfinite(d1)
    unreach = ~fin
    disc_pop = float(np.sum(node_pop[unreach]))

    d1_cap = np.where(fin, np.minimum(d1, D_CAP_M), D_CAP_M)
    d0_cap = np.minimum(d0, D_CAP_M)
    capped_loss = float(np.sum(node_pop * np.maximum(d1_cap - d0_cap, 0.0)) / total_pop)

    gt3_pct = 100.0 * float(np.sum(node_pop[unreach | (d1 > 3000.0)])) / total_pop
    gt2_pct = 100.0 * float(np.sum(node_pop[unreach | (d1 > 2000.0)])) / total_pop
    gt3_inc = max(0.0, gt3_pct - base_gt3_pct)
    gt2_inc = max(0.0, gt2_pct - base_gt2_pct)

    eff1 = float(np.sum(np.where(fin, node_pop / (d1 + EFF_OFFSET_M), 0.0)) / total_pop)
    eff_loss = max(0.0, 100.0 * (1.0 - eff1 / eff0))

    return (capped_loss, disc_pop, gt3_inc, gt2_inc, eff_loss)


# ---------------------------------------------------------------------------
# Priority lists
# ---------------------------------------------------------------------------
def build_priority_lists(
    strs: pd.DataFrame,
    ph2: pd.DataFrame,
    fam: pd.DataFrame,
    graph: dict[str, Any],
    ks: list[int],
    p_lin: np.ndarray,
    p_quad: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Construct L1..L5 priority orderings and compute list diagnostics."""
    ke = strs["KE_ni"].to_numpy(dtype=float)
    nach = strs["nach_800"].to_numpy(dtype=float)
    pv = ph2["pv"].to_numpy(dtype=float)
    pi = ph2["pi"].to_numpy(dtype=float)
    comp = ph2["composite"].to_numpy(dtype=float)
    two = ph2["twoaxis"].to_numpy(dtype=float)
    prod = pv * pi
    ca = (ph2["quad_baseline"] == "Critical Axis").to_numpy()
    nca = fam["n_ca_all"].to_numpy(dtype=int)
    is_core = (strs["level"] == "core").to_numpy()
    in_lcc = graph["in_lcc_edge"]

    # Direction contract self-check.
    rho_ke_pv = float(stats.spearmanr(ke, pv).statistic)
    assert rho_ke_pv < -0.9999, f"Direction contract violated: rho(KE_ni, pv)={rho_ke_pv}"

    def _rank_within(mask: np.ndarray, score: np.ndarray) -> np.ndarray:
        idx = np.where(mask)[0]
        return idx[np.argsort(-score[idx], kind="stable")]

    lists: dict[str, np.ndarray] = {
        # L1: two-axis Critical Axis ranked within CA by baseline Phase 2/3 rule min(pv, pi).
        "L1_twoaxis": _rank_within(ca, two),
        # L1_prod: sensitivity variant ranking within CA by product pv * pi.
        "L1_prod": _rank_within(ca, prod),
        # L2: compensatory composite (pv + pi) / 2 (exact ph2/ph3 definition).
        "L2_composite": np.argsort(-comp, kind="stable"),
        # L3: baseline centrality only (nach_800 descending).
        "L3_centrality": np.argsort(-nach, kind="stable"),
        # L4: vulnerability only (KE_ni ascending; lowest KE_ni = most vulnerable).
        "L4_vuln": np.argsort(ke, kind="stable"),
        # L5: stability-robust CA (n_ca_all >= 9 of 12 measures), ranked as L1.
        "L5_robust9": _rank_within(nca >= 9, two),
        # Stability tiers 5-8 and 1-4, ranked as L1.
        "L5_tier5_8": _rank_within((nca >= 5) & (nca <= 8), two),
        "L5_tier1_4": _rank_within((nca >= 1) & (nca <= 4), two),
    }

    max_k = max(ks)
    for name, order in lists.items():
        assert len(order) >= max_k, f"List {name} has only {len(order)} streets < max_k={max_k}"
        assert len(np.unique(order[:max_k])) == max_k, f"Duplicate streets in {name}"
    assert ke[lists["L4_vuln"][:500]].mean() < ke.mean(), "L4_vuln direction check failed"

    diag: dict[str, Any] = {
        "definitions": {
            "L1_twoaxis": "Critical Axis (KE_ni < median & nach_800 >= median), ranked by baseline Ph2/Ph3 twoaxis = min(pv, pi) desc.",
            "L1_prod": "Critical Axis, ranked by product pv * pi desc (sensitivity variant).",
            "L2_composite": "All streets ranked by Ph2/Ph3 compensatory composite = (pv + pi) / 2 desc.",
            "L3_centrality": "All streets ranked by baseline centrality nach_800 desc.",
            "L4_vuln": "All streets ranked by vulnerability (KE_ni asc; lowest KE_ni = most vulnerable).",
            "L5_robust9": "Stability-robust CA (n_ca_all >= 9 of 12 measures from ph2b), ranked by twoaxis = min(pv, pi) desc.",
            "L5_tier5_8": "Moderate-stability CA tier (5 <= n_ca_all <= 8), ranked by twoaxis = min(pv, pi) desc.",
            "L5_tier1_4": "Low-stability CA tier (1 <= n_ca_all <= 4), ranked by twoaxis = min(pv, pi) desc.",
            "L6_random": "Uniform random subset of k streets from all E=11,772 streets (200 draws).",
        },
        "pool_sizes": {name: int(len(order)) for name, order in lists.items()},
        "by_k": {},
    }

    for k in ks:
        k_entry: dict[str, Any] = {"lists": {}, "jaccard_overlaps": {}}
        for name in LIST_ORDER:
            s = lists[name][:k]
            k_entry["lists"][name] = {
                "mean_KE_ni": float(ke[s].mean()),
                "mean_nach_800": float(nach[s].mean()),
                "mean_pv": float(pv[s].mean()),
                "mean_pi": float(pi[s].mean()),
                "mean_n_ca_all": float(nca[s].mean()),
                "core_share_pct": float(100.0 * is_core[s].mean()),
                "in_baseline_CA_pct": float(100.0 * ca[s].mean()),
                "n_outside_lcc": int((~in_lcc[s]).sum()),
                "mean_p_fail_linear": float(p_lin[s].mean()),
                "mean_p_fail_quadratic": float(p_quad[s].mean()),
            }
        for a, b in PAIRED_PAIRS:
            sa = set(lists[a][:k].tolist())
            sb = set(lists[b][:k].tolist())
            k_entry["jaccard_overlaps"][f"{a}_vs_{b}"] = float(len(sa & sb) / len(sa | sb))
        diag["by_k"][str(k)] = k_entry

    return lists, diag


# ---------------------------------------------------------------------------
# Multiprocessing worker for Scenario B random-list sweep (L6_random)
# ---------------------------------------------------------------------------
_W_STATE: dict[str, Any] = {}


def _worker_init_rand_b(
    data0, indices, indptr, N_lcc, single_e, single_ja, single_jb, multi_slots,
    fail_masks, dest_nodes_map, origins_map, base_d0_map, base_stats_map,
):
    global _W_STATE
    _W_STATE = {
        "A_work": sparse.csr_matrix((data0.copy(), indices, indptr), shape=(N_lcc, N_lcc)),
        "data0": data0,
        "single_e": single_e,
        "single_ja": single_ja,
        "single_jb": single_jb,
        "multi_slots": multi_slots,
        "fail_masks": fail_masks,
        "dest_nodes_map": dest_nodes_map,
        "origins_map": origins_map,
        "base_d0_map": base_d0_map,
        "base_stats_map": base_stats_map,
    }


def _worker_eval_one_random_list(prot_indices: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Evaluate one random protection list across all M=200 MC failure runs.

    Returns dict[scope][dest] -> array of shape (5,) containing mean protected loss
    across the M runs for the 5 Scenario B metrics.
    """
    w = _W_STATE
    A_work = w["A_work"]
    data0 = w["data0"]
    single_e = w["single_e"]
    single_ja = w["single_ja"]
    single_jb = w["single_jb"]
    multi_slots = w["multi_slots"]
    fail_masks = w["fail_masks"]
    dest_nodes_map = w["dest_nodes_map"]
    origins_map = w["origins_map"]
    base_d0_map = w["base_d0_map"]
    base_stats_map = w["base_stats_map"]

    M, E = fail_masks.shape
    prot_mask = np.zeros(E, dtype=bool)
    prot_mask[prot_indices] = True
    not_prot = ~prot_mask

    sums = {
        scope: {dest: np.zeros(5, dtype=np.float64) for dest in dest_nodes_map}
        for scope in origins_map
    }

    for m in range(M):
        rem = fail_masks[m] & not_prot
        apply_removed_edges(A_work, data0, single_e, single_ja, single_jb, multi_slots, rem)
        for dest, dnodes in dest_nodes_map.items():
            d1 = dijkstra(A_work, directed=False, indices=dnodes, min_only=True)
            d0 = base_d0_map[dest]
            for scope, orig in origins_map.items():
                bs = base_stats_map[scope][dest]
                vals = eval_scen_b_losses_vec(
                    d1, d0, orig["node_pop"], orig["total_pop"],
                    bs["pop_share_gt2km_pct"], bs["pop_share_gt3km_pct"], bs["harmonic_eff"],
                )
                sums[scope][dest] += vals

    return {
        scope: {dest: sums[scope][dest] / M for dest in dest_nodes_map}
        for scope in origins_map
    }


# ---------------------------------------------------------------------------
# Bootstrap & paired comparison helpers
# ---------------------------------------------------------------------------
def bootstrap_share_ci(
    averted: np.ndarray,
    unprot: np.ndarray,
    boot_idx: np.ndarray,
) -> tuple[float, float, float]:
    """Point estimate and 95% bootstrap CI for 100 * E[averted] / E[unprot]."""
    mean_u = float(unprot.mean())
    if mean_u <= 1e-12:
        return 0.0, 0.0, 0.0
    pt = 100.0 * float(averted.mean()) / mean_u
    u_b = unprot[boot_idx].mean(axis=1)
    a_b = averted[boot_idx].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sh_b = np.where(u_b > 1e-12, 100.0 * a_b / u_b, 0.0)
    return pt, float(np.percentile(sh_b, 2.5)), float(np.percentile(sh_b, 97.5))


def paired_comparison_stats(
    averted_a: np.ndarray,
    averted_b: np.ndarray,
    unprot: np.ndarray,
    boot_idx: np.ndarray,
) -> dict[str, float]:
    """Paired CRN comparison of List A minus List B across M MC realizations."""
    diff_raw = averted_a - averted_b
    mean_u = float(unprot.mean())
    pt_raw = float(diff_raw.mean())
    pt_pp = 100.0 * pt_raw / mean_u if mean_u > 1e-12 else 0.0

    # Paired bootstrap over the M realizations.
    d_b = diff_raw[boot_idx].mean(axis=1)
    u_b = unprot[boot_idx].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pp_b = np.where(u_b > 1e-12, 100.0 * d_b / u_b, 0.0)

    raw_lo, raw_hi = float(np.percentile(d_b, 2.5)), float(np.percentile(d_b, 97.5))
    pp_lo, pp_hi = float(np.percentile(pp_b, 2.5)), float(np.percentile(pp_b, 97.5))

    # Two-sided bootstrap p-value (percentile method).
    p_pos = float((pp_b >= 0.0).mean())
    p_neg = float((pp_b <= 0.0).mean())
    p_boot = max(2.0 * min(p_pos, p_neg), 1.0 / len(boot_idx))

    # Paired t-test across the M realizations.
    if float(np.std(diff_raw, ddof=1)) > 1e-15:
        _, p_t = stats.ttest_rel(averted_a, averted_b)
        p_t = float(p_t)
    else:
        p_t = 1.0

    win_a = float((diff_raw > 1e-12).mean())
    win_b = float((diff_raw < -1e-12).mean())
    tie = float(1.0 - win_a - win_b)

    return {
        "delta_share_pp": pt_pp,
        "ci_lo_pp": pp_lo,
        "ci_hi_pp": pp_hi,
        "delta_raw": pt_raw,
        "delta_raw_ci_lo": raw_lo,
        "delta_raw_ci_hi": raw_hi,
        "p_boot_two_sided": p_boot,
        "p_paired_t": p_t,
        "win_rate_a": win_a,
        "win_rate_b": win_b,
        "tie_rate": tie,
    }


# ---------------------------------------------------------------------------
# Scenario A
# ---------------------------------------------------------------------------
def run_scenario_a(
    graph: dict[str, Any],
    lists: dict[str, np.ndarray],
    ks: list[int],
    origins: dict[str, Any],
    destinations: dict[str, Any],
    base_d0: dict[str, np.ndarray],
    base_stats: dict[str, dict[str, dict[str, float]]],
    rng: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Scenario A: deterministic edge removal of top-k streets for L1..L5 and 200 random draws."""
    E = graph["E_total"]
    A_work = graph["A0"].copy()
    dest_names = list(destinations.keys())
    scopes = list(origins.keys())

    res_a: dict[str, Any] = {
        sc: {d: {str(k): {"lists": {}, "comparisons": {}} for k in ks} for d in dest_names}
        for sc in scopes
    }
    curve_rows: list[dict[str, Any]] = []

    # 1. Deterministic priority lists.
    for k in ks:
        for lname in LIST_ORDER:
            rem = np.zeros(E, dtype=bool)
            rem[lists[lname][:k]] = True
            apply_removed_edges(
                A_work, graph["data0"], graph["single_e"], graph["single_ja"],
                graph["single_jb"], graph["multi_slots"], rem,
            )
            for dname in dest_names:
                d1 = dijkstra(A_work, directed=False, indices=destinations[dname]["nodes"], min_only=True)
                d0 = base_d0[dname]
                for sc in scopes:
                    bs = base_stats[sc][dname]
                    m = eval_disruption_metrics(
                        d1, d0, origins[sc]["node_pop"], origins[sc]["total_pop"],
                        bs["pop_share_gt2km_pct"], bs["pop_share_gt3km_pct"],
                        bs["pop_share_gt5km_pct"], bs["harmonic_eff"],
                    )
                    res_a[sc][dname][str(k)]["lists"][lname] = m
                    row = {
                        "scenario": "A_removal",
                        "failure_model": "deterministic",
                        "origin_scope": sc,
                        "destination": dname,
                        "shared_with_ke": int(destinations[dname]["shared_with_ke"]),
                        "list_name": lname,
                        "k": k,
                        "k_pct": round(100.0 * k / E, 4),
                    }
                    row.update(m)
                    curve_rows.append(row)

    # 2. Random baseline L6_random (N_RAND_A = 200 draws per k).
    metric_keys = [
        "pop_share_delta_gt0_pct", "pop_share_delta_gt500m_pct",
        "pop_share_gt2km_or_unreach_pct", "delta_gt2km_pp",
        "pop_share_gt3km_or_unreach_pct", "delta_gt3km_pp",
        "pop_share_gt5km_or_unreach_pct", "delta_gt5km_pp",
        "mean_inc_reachable_m", "mean_inc_capped10km_m",
        "eff_loss_pct", "disconnected_pop", "disconnected_pop_pct",
    ]
    for k in ks:
        draws_store = {
            sc: {d: {mk: np.empty(N_RAND_A, dtype=np.float64) for mk in metric_keys} for d in dest_names}
            for sc in scopes
        }
        for r in range(N_RAND_A):
            idx = rng.choice(E, size=k, replace=False)
            rem = np.zeros(E, dtype=bool)
            rem[idx] = True
            apply_removed_edges(
                A_work, graph["data0"], graph["single_e"], graph["single_ja"],
                graph["single_jb"], graph["multi_slots"], rem,
            )
            for dname in dest_names:
                d1 = dijkstra(A_work, directed=False, indices=destinations[dname]["nodes"], min_only=True)
                d0 = base_d0[dname]
                for sc in scopes:
                    bs = base_stats[sc][dname]
                    m = eval_disruption_metrics(
                        d1, d0, origins[sc]["node_pop"], origins[sc]["total_pop"],
                        bs["pop_share_gt2km_pct"], bs["pop_share_gt3km_pct"],
                        bs["pop_share_gt5km_pct"], bs["harmonic_eff"],
                    )
                    for mk in metric_keys:
                        draws_store[sc][dname][mk][r] = m[mk]

        for sc in scopes:
            for dname in dest_names:
                summary: dict[str, Any] = {}
                row = {
                    "scenario": "A_removal",
                    "failure_model": "deterministic",
                    "origin_scope": sc,
                    "destination": dname,
                    "shared_with_ke": int(destinations[dname]["shared_with_ke"]),
                    "list_name": "L6_random",
                    "k": k,
                    "k_pct": round(100.0 * k / E, 4),
                }
                for mk in metric_keys:
                    arr = draws_store[sc][dname][mk]
                    mn = float(np.nanmean(arr))
                    lo = float(np.nanpercentile(arr, 2.5))
                    hi = float(np.nanpercentile(arr, 97.5))
                    sd = float(np.nanstd(arr, ddof=1))
                    summary[mk] = mn
                    summary[f"{mk}_lo95"] = lo
                    summary[f"{mk}_hi95"] = hi
                    summary[f"{mk}_sd"] = sd
                    row[mk] = mn
                    if mk in ("pop_share_delta_gt0_pct", "pop_share_gt3km_or_unreach_pct",
                              "mean_inc_reachable_m", "mean_inc_capped10km_m",
                              "eff_loss_pct", "disconnected_pop", "disconnected_pop_pct"):
                        row[f"{mk}_lo95"] = lo
                        row[f"{mk}_hi95"] = hi
                res_a[sc][dname][str(k)]["lists"]["L6_random"] = summary
                curve_rows.append(row)

                # Direct paired differences and percentile ranks vs random draws.
                comp_dict = res_a[sc][dname][str(k)]["comparisons"]
                ldict = res_a[sc][dname][str(k)]["lists"]
                for a, b in PAIRED_PAIRS:
                    comp_dict[f"{a}_minus_{b}"] = {
                        mk: float(ldict[a][mk] - ldict[b][mk])
                        for mk in ("mean_inc_capped10km_m", "mean_inc_reachable_m",
                                   "disconnected_pop", "pop_share_gt3km_or_unreach_pct",
                                   "eff_loss_pct", "pop_share_delta_gt0_pct")
                    }
                # Percentile of L1/L2/L5 in random distribution for capped distance loss.
                rand_cap = draws_store[sc][dname]["mean_inc_capped10km_m"]
                comp_dict["pct_vs_random_capped10km"] = {
                    lname: float(100.0 * np.mean(rand_cap <= ldict[lname]["mean_inc_capped10km_m"]))
                    for lname in LIST_ORDER
                }

    return res_a, curve_rows


# ---------------------------------------------------------------------------
# Scenario B
# ---------------------------------------------------------------------------
def run_scenario_b_model(
    model_name: str,
    p_fail: np.ndarray,
    graph: dict[str, Any],
    lists: dict[str, np.ndarray],
    ks: list[int],
    origins: dict[str, Any],
    destinations: dict[str, Any],
    dest_names: list[str],
    full_rand_dests: list[str],
    base_d0: dict[str, np.ndarray],
    base_stats: dict[str, dict[str, dict[str, float]]],
    rng: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Scenario B: Monte Carlo vulnerability-conditioned edge failures and protection."""
    E = graph["E_total"]
    A_work = graph["A0"].copy()
    scopes = list(origins.keys())

    # Draw M = N_MC_B common-random-number failure realizations.
    U = rng.random((N_MC_B, E))
    fail_masks = U < p_fail[None, :]
    realized_fail_counts = fail_masks.sum(axis=1)

    # Pre-draw bootstrap indices over the M runs (shared across metrics/lists).
    boot_idx = rng.integers(0, N_MC_B, size=(N_BOOT, N_MC_B))

    # 1. Unprotected baseline across M runs.
    unprot = {
        sc: {d: np.empty((N_MC_B, 5), dtype=np.float64) for d in dest_names}
        for sc in scopes
    }
    for m in range(N_MC_B):
        apply_removed_edges(
            A_work, graph["data0"], graph["single_e"], graph["single_ja"],
            graph["single_jb"], graph["multi_slots"], fail_masks[m],
        )
        for dname in dest_names:
            d1 = dijkstra(A_work, directed=False, indices=destinations[dname]["nodes"], min_only=True)
            d0 = base_d0[dname]
            for sc in scopes:
                bs = base_stats[sc][dname]
                unprot[sc][dname][m] = eval_scen_b_losses_vec(
                    d1, d0, origins[sc]["node_pop"], origins[sc]["total_pop"],
                    bs["pop_share_gt2km_pct"], bs["pop_share_gt3km_pct"], bs["harmonic_eff"],
                )

    # 2. Protected deterministic lists L1..L5 across M runs.
    # prot[k][lname][sc][dname] -> (N_MC_B, 5)
    prot: dict[int, dict[str, dict[str, dict[str, np.ndarray]]]] = {
        k: {
            lname: {sc: {d: np.empty((N_MC_B, 5), dtype=np.float64) for d in dest_names} for sc in scopes}
            for lname in LIST_ORDER
        }
        for k in ks
    }

    for k in ks:
        for lname in LIST_ORDER:
            prot_mask = np.zeros(E, dtype=bool)
            prot_mask[lists[lname][:k]] = True
            not_prot = ~prot_mask
            for m in range(N_MC_B):
                rem = fail_masks[m] & not_prot
                apply_removed_edges(
                    A_work, graph["data0"], graph["single_e"], graph["single_ja"],
                    graph["single_jb"], graph["multi_slots"], rem,
                )
                for dname in dest_names:
                    d1 = dijkstra(A_work, directed=False, indices=destinations[dname]["nodes"], min_only=True)
                    d0 = base_d0[dname]
                    for sc in scopes:
                        bs = base_stats[sc][dname]
                        vals = eval_scen_b_losses_vec(
                            d1, d0, origins[sc]["node_pop"], origins[sc]["total_pop"],
                            bs["pop_share_gt2km_pct"], bs["pop_share_gt3km_pct"], bs["harmonic_eff"],
                        )
                        prot[k][lname][sc][dname][m] = vals
                        # Monotonicity self-check: protecting edges can never increase loss.
                        u_vals = unprot[sc][dname][m]
                        assert np.all(np.asarray(vals) <= u_vals + 1e-7), (
                            f"Monotonicity violation: {model_name} k={k} {lname} {sc} {dname} m={m}"
                        )

    # 3. Random baseline L6_random:
    #    (a) Full nested evaluation: N_RAND_B_FULL=200 random lists x all M=200 runs
    #        for full_rand_dests (primary hospital & fire) via ProcessPoolExecutor.
    #    (b) Paired 1-to-1 evaluation (200 random lists paired with 200 runs) for
    #        all remaining destinations (police, hospital_clean, assembly_shared_C5).
    rand_full_res: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    if full_rand_dests:
        dest_nodes_sub = {d: destinations[d]["nodes"] for d in full_rand_dests}
        base_d0_sub = {d: base_d0[d] for d in full_rand_dests}
        base_stats_sub = {sc: {d: base_stats[sc][d] for d in full_rand_dests} for sc in scopes}

        # Pre-generate all random lists deterministically before launching pool.
        rand_lists_by_k = {
            k: [rng.choice(E, size=k, replace=False).astype(np.int32) for _ in range(N_RAND_B_FULL)]
            for k in ks
        }
        with ProcessPoolExecutor(
            max_workers=N_WORKERS,
            initializer=_worker_init_rand_b,
            initargs=(
                graph["data0"], graph["A0"].indices, graph["A0"].indptr, graph["N_lcc"],
                graph["single_e"], graph["single_ja"], graph["single_jb"], graph["multi_slots"],
                fail_masks, dest_nodes_sub, origins, base_d0_sub, base_stats_sub,
            ),
        ) as ex:
            for k in ks:
                per_r = list(ex.map(_worker_eval_one_random_list, rand_lists_by_k[k], chunksize=4))
                rand_full_res[k] = {
                    sc: {
                        d: np.vstack([res_r[sc][d] for res_r in per_r])  # (N_RAND_B_FULL, 5)
                        for d in full_rand_dests
                    }
                    for sc in scopes
                }

    other_dests = [d for d in dest_names if d not in full_rand_dests]
    rand_paired_res: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    if other_dests:
        for k in ks:
            rand_paired_res[k] = {
                sc: {d: np.empty((N_MC_B, 5), dtype=np.float64) for d in other_dests}
                for sc in scopes
            }
            for m in range(N_MC_B):
                idx = rng.choice(E, size=k, replace=False)
                prot_mask = np.zeros(E, dtype=bool)
                prot_mask[idx] = True
                rem = fail_masks[m] & (~prot_mask)
                apply_removed_edges(
                    A_work, graph["data0"], graph["single_e"], graph["single_ja"],
                    graph["single_jb"], graph["multi_slots"], rem,
                )
                for dname in other_dests:
                    d1 = dijkstra(A_work, directed=False, indices=destinations[dname]["nodes"], min_only=True)
                    d0 = base_d0[dname]
                    for sc in scopes:
                        bs = base_stats[sc][dname]
                        rand_paired_res[k][sc][dname][m] = eval_scen_b_losses_vec(
                            d1, d0, origins[sc]["node_pop"], origins[sc]["total_pop"],
                            bs["pop_share_gt2km_pct"], bs["pop_share_gt3km_pct"], bs["harmonic_eff"],
                        )

    # 4. Aggregate results, CIs, paired comparisons, and CSV rows.
    model_out: dict[str, Any] = {
        "calibration": {
            "expected_fail_rate_target": EXPECTED_FAIL_RATE,
            "mean_p_fail": float(p_fail.mean()),
            "min_p_fail": float(p_fail.min()),
            "max_p_fail": float(p_fail.max()),
            "n_mc_runs": N_MC_B,
            "realized_closures_mean": float(realized_fail_counts.mean()),
            "realized_closures_pct": float(100.0 * realized_fail_counts.mean() / E),
            "realized_closures_sd": float(realized_fail_counts.std(ddof=1)),
        },
        "scopes": {},
    }
    curve_rows: list[dict[str, Any]] = []

    for sc in scopes:
        model_out["scopes"][sc] = {}
        for dname in dest_names:
            u_mat = unprot[sc][dname]  # (N_MC_B, 5)
            unprot_summary: dict[str, Any] = {}
            for j, mkey in enumerate(SCEN_B_METRICS):
                u_arr = u_mat[:, j]
                u_b = u_arr[boot_idx].mean(axis=1)
                unprot_summary[mkey] = {
                    "mean": float(u_arr.mean()),
                    "sd": float(u_arr.std(ddof=1)),
                    "ci_lo": float(np.percentile(u_b, 2.5)),
                    "ci_hi": float(np.percentile(u_b, 97.5)),
                }

            by_k: dict[str, Any] = {}
            for k in ks:
                lists_k: dict[str, Any] = {}
                # Deterministic lists
                for lname in LIST_ORDER:
                    p_mat = prot[k][lname][sc][dname]
                    a_mat = np.maximum(u_mat - p_mat, 0.0)
                    l_entry: dict[str, Any] = {}
                    row = {
                        "scenario": "B_protection",
                        "failure_model": model_name,
                        "origin_scope": sc,
                        "destination": dname,
                        "shared_with_ke": int(destinations[dname]["shared_with_ke"]),
                        "list_name": lname,
                        "k": k,
                        "k_pct": round(100.0 * k / E, 4),
                    }
                    for j, mkey in enumerate(SCEN_B_METRICS):
                        u_arr = u_mat[:, j]
                        p_arr = p_mat[:, j]
                        a_arr = a_mat[:, j]
                        sh_pt, sh_lo, sh_hi = bootstrap_share_ci(a_arr, u_arr, boot_idx)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            per_run_sh = np.where(u_arr > 1e-12, 100.0 * a_arr / u_arr, 0.0)
                        a_b = a_arr[boot_idx].mean(axis=1)
                        l_entry[mkey] = {
                            "unprotected_mean": float(u_arr.mean()),
                            "protected_mean": float(p_arr.mean()),
                            "averted_mean": float(a_arr.mean()),
                            "averted_ci_lo": float(np.percentile(a_b, 2.5)),
                            "averted_ci_hi": float(np.percentile(a_b, 97.5)),
                            "share_averted_pct": sh_pt,
                            "share_averted_ci_lo": sh_lo,
                            "share_averted_ci_hi": sh_hi,
                            "mean_per_run_share_averted_pct": float(per_run_sh.mean()),
                        }
                        row[f"unprot_{mkey}"] = float(u_arr.mean())
                        row[f"averted_{mkey}"] = float(a_arr.mean())
                        row[f"averted_{mkey}_share_pct"] = sh_pt
                        row[f"averted_{mkey}_share_lo95"] = sh_lo
                        row[f"averted_{mkey}_share_hi95"] = sh_hi
                    lists_k[lname] = l_entry
                    curve_rows.append(row)

                # Random baseline L6_random
                r_entry: dict[str, Any] = {}
                r_row = {
                    "scenario": "B_protection",
                    "failure_model": model_name,
                    "origin_scope": sc,
                    "destination": dname,
                    "shared_with_ke": int(destinations[dname]["shared_with_ke"]),
                    "list_name": "L6_random",
                    "k": k,
                    "k_pct": round(100.0 * k / E, 4),
                }
                if dname in full_rand_dests:
                    # Exact distribution across N_RAND_B_FULL=200 random lists, each averaged over M=200 MC runs.
                    p_rand_means = rand_full_res[k][sc][dname]  # (N_RAND_B_FULL, 5)
                    u_means = u_mat.mean(axis=0)  # (5,)
                    a_rand_means = np.maximum(u_means[None, :] - p_rand_means, 0.0)
                    r_entry["method"] = f"nested_{N_RAND_B_FULL}_random_lists_x_{N_MC_B}_mc_runs"
                    for j, mkey in enumerate(SCEN_B_METRICS):
                        um = float(u_means[j])
                        am_arr = a_rand_means[:, j]
                        sh_arr = 100.0 * am_arr / um if um > 1e-12 else np.zeros_like(am_arr)
                        r_entry[mkey] = {
                            "unprotected_mean": um,
                            "protected_mean": float(p_rand_means[:, j].mean()),
                            "averted_mean": float(am_arr.mean()),
                            "averted_p025": float(np.percentile(am_arr, 2.5)),
                            "averted_p975": float(np.percentile(am_arr, 97.5)),
                            "share_averted_pct": float(sh_arr.mean()),
                            "share_averted_p025": float(np.percentile(sh_arr, 2.5)),
                            "share_averted_p975": float(np.percentile(sh_arr, 97.5)),
                        }
                        r_row[f"unprot_{mkey}"] = um
                        r_row[f"averted_{mkey}"] = float(am_arr.mean())
                        r_row[f"averted_{mkey}_share_pct"] = float(sh_arr.mean())
                        r_row[f"averted_{mkey}_share_lo95"] = float(np.percentile(sh_arr, 2.5))
                        r_row[f"averted_{mkey}_share_hi95"] = float(np.percentile(sh_arr, 97.5))
                else:
                    p_mat_r = rand_paired_res[k][sc][dname]
                    a_mat_r = np.maximum(u_mat - p_mat_r, 0.0)
                    r_entry["method"] = f"paired_1to1_{N_MC_B}_random_lists_x_{N_MC_B}_mc_runs"
                    for j, mkey in enumerate(SCEN_B_METRICS):
                        u_arr = u_mat[:, j]
                        a_arr = a_mat_r[:, j]
                        sh_pt, sh_lo, sh_hi = bootstrap_share_ci(a_arr, u_arr, boot_idx)
                        r_entry[mkey] = {
                            "unprotected_mean": float(u_arr.mean()),
                            "protected_mean": float(p_mat_r[:, j].mean()),
                            "averted_mean": float(a_arr.mean()),
                            "share_averted_pct": sh_pt,
                            "share_averted_ci_lo": sh_lo,
                            "share_averted_ci_hi": sh_hi,
                        }
                        r_row[f"unprot_{mkey}"] = float(u_arr.mean())
                        r_row[f"averted_{mkey}"] = float(a_arr.mean())
                        r_row[f"averted_{mkey}_share_pct"] = sh_pt
                        r_row[f"averted_{mkey}_share_lo95"] = sh_lo
                        r_row[f"averted_{mkey}_share_hi95"] = sh_hi
                lists_k["L6_random"] = r_entry
                curve_rows.append(r_row)

                # Paired CRN comparisons (L1 vs L2, L1 vs L5, L2 vs L5, etc.)
                paired_k: dict[str, Any] = {}
                for la, lb in PAIRED_PAIRS:
                    comp_entry: dict[str, Any] = {}
                    av_a = np.maximum(u_mat - prot[k][la][sc][dname], 0.0)
                    av_b = np.maximum(u_mat - prot[k][lb][sc][dname], 0.0)
                    for j, mkey in enumerate(SCEN_B_METRICS):
                        comp_entry[mkey] = paired_comparison_stats(
                            av_a[:, j], av_b[:, j], u_mat[:, j], boot_idx
                        )
                    paired_k[f"{la}_vs_{lb}"] = comp_entry

                by_k[str(k)] = {"lists": lists_k, "paired_comparisons": paired_k}

            model_out["scopes"][sc][dname] = {
                "shared_with_ke": bool(destinations[dname]["shared_with_ke"]),
                "unprotected_expected_loss": unprot_summary,
                "by_k": by_k,
            }

    return model_out, curve_rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    OUT_REV2.mkdir(parents=True, exist_ok=True)
    print("=== Task W3 (rev2) -- Independent emergency-accessibility test ===")

    # 1. Load canonical Phase 1/2/2b street data and verify exact alignment.
    strs = pd.read_csv(OUT / "ph1_streets.csv")
    ph2 = pd.read_csv(OUT / "ph2_streets_quadrants.csv")
    fam = pd.read_csv(OUT / "ph2b_streets_families.csv")
    gdf_str = gpd.read_file(OUT / "ph1_layers.gpkg", layer="streets")
    gdf_str = gdf_str.set_index("OBJECTID").loc[strs["OBJECTID"]].reset_index()

    assert len(strs) == len(ph2) == len(fam) == len(gdf_str) == 11772
    assert (strs["OBJECTID"].to_numpy() == ph2["OBJECTID"].to_numpy()).all()
    assert (strs["OBJECTID"].to_numpy() == fam["OBJECTID"].to_numpy()).all()
    assert (strs["OBJECTID"].to_numpy() == gdf_str["OBJECTID"].to_numpy()).all()

    E = len(strs)
    ks = sorted(set(FIXED_KS + [int(round(p / 100.0 * E)) for p in PCT_KS]))
    print(f"  Streets: {E:,} | Budgets k: {ks}")

    # 2. Build street graph (LCC) and run CSR selftest.
    graph = build_lcc_graph(gdf_str.geometry.values)
    verify_inf_csr_equivalence(graph)
    print(
        f"  Graph: N={graph['N_total']:,}, LCC={graph['N_lcc']:,} "
        f"(components={graph['n_components']}, non-LCC edges={graph['n_non_lcc_edges']}, "
        f"self-loops={graph['n_selfloops']}, parallel pairs={graph['n_multi_pairs']})"
    )

    # 3. Snap origins & destinations.
    origins, destinations, od_meta = load_origins_and_destinations(graph, gdf_str)
    print(
        f"  Origins: {od_meta['origins']['n_buildings_with_res_pop']:,} res buildings, "
        f"pop={od_meta['origins']['total_pop_district']:,.1f} "
        f"(core={od_meta['origins']['total_pop_core']:,.1f}) on "
        f"{od_meta['origins']['n_populated_lcc_nodes_district']:,} LCC nodes"
    )
    print(
        f"  Destinations: hospital={od_meta['destinations']['hospital']['n_features']}, "
        f"fire={od_meta['destinations']['fire']['n_features']}, "
        f"police={od_meta['destinations']['police']['n_features']}, "
        f"hospital_clean={od_meta['destinations']['hospital_clean']['n_features']}, "
        f"assembly_shared_C5={od_meta['destinations']['assembly_shared_C5']['n_features_within_500m']}"
    )

    # 4. Baseline intact-network distances.
    A0 = graph["A0"]
    base_d0: dict[str, np.ndarray] = {}
    base_stats: dict[str, dict[str, dict[str, float]]] = {sc: {} for sc in origins}
    for dname, dinfo in destinations.items():
        d0 = dijkstra(A0, directed=False, indices=dinfo["nodes"], min_only=True)
        base_d0[dname] = d0
        for sc, orig in origins.items():
            base_stats[sc][dname] = compute_baseline_stats(d0, orig["node_pop"], orig["total_pop"])
        bs_d = base_stats["district"][dname]
        print(
            f"  Baseline [{dname:18s}]: mean={bs_d['pop_weighted_mean_m']:.1f} m, "
            f">2km={bs_d['pop_share_gt2km_pct']:.2f}%, >3km={bs_d['pop_share_gt3km_pct']:.2f}%"
        )

    # 5. Calibrate Scenario B failure probabilities p_e (increasing in vulnerability pv).
    pv = ph2["pv"].to_numpy(dtype=float)  # 1 - KE_ni percentile (higher = more vulnerable)
    p0_lin = EXPECTED_FAIL_RATE / float(pv.mean())
    p_lin = p0_lin * pv
    assert abs(float(p_lin.mean()) - EXPECTED_FAIL_RATE) < 1e-12
    assert float(p_lin.max()) <= 1.0 and float(p_lin.min()) > 0.0

    pv2 = pv ** 2
    p0_quad = EXPECTED_FAIL_RATE / float(pv2.mean())
    p_quad = p0_quad * pv2
    assert abs(float(p_quad.mean()) - EXPECTED_FAIL_RATE) < 1e-12
    assert float(p_quad.max()) <= 1.0 and float(p_quad.min()) > 0.0

    # 6. Build priority lists and diagnostics.
    lists, list_diag = build_priority_lists(strs, ph2, fam, graph, ks, p_lin, p_quad)

    # 7. Deterministic RNG stream.
    rng = np.random.default_rng(SEED)

    # 8. Scenario A (deterministic removal).
    t_a = time.perf_counter()
    print("  Running Scenario A (deterministic removal + 200 random draws) ...")
    res_a, curves_a = run_scenario_a(
        graph, lists, ks, origins, destinations, base_d0, base_stats, rng
    )
    print(f"  Scenario A done in {time.perf_counter() - t_a:.1f} s")

    # 9. Scenario B -- Primary (linear p_e = p0 * pv).
    t_b1 = time.perf_counter()
    print(
        f"  Running Scenario B [linear_pv] (M={N_MC_B} MC runs; "
        f"full {N_RAND_B_FULL}x{N_MC_B} random baseline on hospital & fire) ..."
    )
    res_b_lin, curves_b_lin = run_scenario_b_model(
        model_name="linear_pv",
        p_fail=p_lin,
        graph=graph,
        lists=lists,
        ks=ks,
        origins=origins,
        destinations=destinations,
        dest_names=list(destinations.keys()),
        full_rand_dests=["hospital", "fire"],
        base_d0=base_d0,
        base_stats=base_stats,
        rng=rng,
    )
    print(f"  Scenario B [linear_pv] done in {time.perf_counter() - t_b1:.1f} s")

    # 10. Scenario B -- Sensitivity (quadratic p_e = p0 * pv^2) on primary hospital & fire.
    t_b2 = time.perf_counter()
    print(f"  Running Scenario B [quadratic_pv2] sensitivity (M={N_MC_B} MC runs, hospital & fire) ...")
    res_b_quad, curves_b_quad = run_scenario_b_model(
        model_name="quadratic_pv2",
        p_fail=p_quad,
        graph=graph,
        lists=lists,
        ks=ks,
        origins=origins,
        destinations=destinations,
        dest_names=["hospital", "fire"],
        full_rand_dests=[],
        base_d0=base_d0,
        base_stats=base_stats,
        rng=rng,
    )
    print(f"  Scenario B [quadratic_pv2] done in {time.perf_counter() - t_b2:.1f} s")

    # 11. Write w3_curves.csv (deterministic, no timestamps).
    curves_df = pd.DataFrame(curves_a + curves_b_lin + curves_b_quad)
    float_cols = curves_df.select_dtypes(include=[np.floating]).columns
    for c in float_cols:
        curves_df[c] = curves_df[c].round(6)
    curves_path = OUT_REV2 / "w3_curves.csv"
    curves_df.to_csv(curves_path, index=False, encoding="utf-8")

    # 12. Assemble and write w3_results.json (deterministic, no timestamps).
    results = {
        "metadata": {
            "task": "W3_emergency_accessibility",
            "seed": SEED,
            "k_values": ks,
            "k_pct_of_streets": {str(k): round(100.0 * k / E, 4) for k in ks},
            "n_rand_scenario_a": N_RAND_A,
            "n_mc_scenario_b": N_MC_B,
            "n_rand_scenario_b_primary_nested": N_RAND_B_FULL,
            "n_bootstrap_ci": N_BOOT,
            "expected_fail_rate_scenario_b": EXPECTED_FAIL_RATE,
            "p0_linear_pv": p0_lin,
            "p0_quadratic_pv2": p0_quad,
            "d_cap_m": D_CAP_M,
            "eff_offset_m": EFF_OFFSET_M,
            "direction_contract": "Classes 1..5 with 5=least vulnerable; higher KE_ni=more resilient; pv=rank(-KE_ni)/E higher=more vulnerable.",
            "versions": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": __import__("scipy").__version__,
                "geopandas": gpd.__version__,
            },
        },
        "network_and_data": {
            "graph": {
                "n_streets": E,
                "n_nodes_total": graph["N_total"],
                "n_nodes_lcc": graph["N_lcc"],
                "n_components": graph["n_components"],
                "n_non_lcc_nodes": graph["n_non_lcc_nodes"],
                "n_non_lcc_edges": graph["n_non_lcc_edges"],
                "n_selfloops": graph["n_selfloops"],
                "n_single_edge_pairs": graph["n_single_pairs"],
                "n_parallel_edge_pairs": graph["n_multi_pairs"],
            },
            "origins": od_meta["origins"],
            "destinations": od_meta["destinations"],
            "baseline_accessibility": base_stats,
        },
        "priority_lists": list_diag,
        "scenario_a": res_a,
        "scenario_b": {
            "linear_pv": res_b_lin,
            "quadratic_pv2": res_b_quad,
        },
    }

    results_path = OUT_REV2 / "w3_results.json"
    common.write_json(_round_obj(results), results_path)

    # 13. Console headline summary.
    elapsed = time.perf_counter() - t0
    print(f"\n=== W3 complete in {elapsed:.1f} s ===")
    print(f"  Wrote: {results_path}")
    print(f"  Wrote: {curves_path} ({len(curves_df)} rows)")
    _print_headlines(results, ks)


def _print_headlines(results: dict[str, Any], ks: list[int]) -> None:
    print("\n--- Headline Scenario A (District, Hospital, capped 10 km mean inc [m] & disc pop %) ---")
    for k in [100, 250, 500, 1177]:
        ld = results["scenario_a"]["district"]["hospital"][str(k)]["lists"]
        parts = []
        for ln in ["L1_twoaxis", "L2_composite", "L3_centrality", "L4_vuln", "L5_robust9", "L6_random"]:
            cap = ld[ln]["mean_inc_capped10km_m"]
            dp = ld[ln]["disconnected_pop_pct"]
            parts.append(f"{ln.split('_')[0]}={cap:.1f}m({dp:.2f}%)")
        print(f"  k={k:4d}: " + " | ".join(parts))

    print("\n--- Headline Scenario B [linear_pv] (District, Hospital, % capped-10km loss averted) ---")
    b_h = results["scenario_b"]["linear_pv"]["scopes"]["district"]["hospital"]["by_k"]
    for k in ks:
        ld = b_h[str(k)]["lists"]
        pc = b_h[str(k)]["paired_comparisons"]
        l1 = ld["L1_twoaxis"]["capped10km_loss_m"]["share_averted_pct"]
        l2 = ld["L2_composite"]["capped10km_loss_m"]["share_averted_pct"]
        l3 = ld["L3_centrality"]["capped10km_loss_m"]["share_averted_pct"]
        l4 = ld["L4_vuln"]["capped10km_loss_m"]["share_averted_pct"]
        l5 = ld["L5_robust9"]["capped10km_loss_m"]["share_averted_pct"]
        l6 = ld["L6_random"]["capped10km_loss_m"]["share_averted_pct"]
        l6_lo = ld["L6_random"]["capped10km_loss_m"]["share_averted_p025"]
        l6_hi = ld["L6_random"]["capped10km_loss_m"]["share_averted_p975"]
        c12 = pc["L1_twoaxis_vs_L2_composite"]["capped10km_loss_m"]
        c15 = pc["L1_twoaxis_vs_L5_robust9"]["capped10km_loss_m"]
        print(
            f"  k={k:4d}: L1={l1:5.2f}% L2={l2:5.2f}% L3={l3:5.2f}% L4={l4:5.2f}% "
            f"L5={l5:5.2f}% L6={l6:5.2f}%[{l6_lo:.2f},{l6_hi:.2f}] | "
            f"L1-L2={c12['delta_share_pp']:+.2f}pp[{c12['ci_lo_pp']:+.2f},{c12['ci_hi_pp']:+.2f}] "
            f"L1-L5={c15['delta_share_pp']:+.2f}pp[{c15['ci_lo_pp']:+.2f},{c15['ci_hi_pp']:+.2f}]"
        )

    print("\n--- Headline Scenario B [linear_pv] (District, Fire, % capped-10km loss averted) ---")
    b_f = results["scenario_b"]["linear_pv"]["scopes"]["district"]["fire"]["by_k"]
    for k in ks:
        ld = b_f[str(k)]["lists"]
        pc = b_f[str(k)]["paired_comparisons"]
        l1 = ld["L1_twoaxis"]["capped10km_loss_m"]["share_averted_pct"]
        l2 = ld["L2_composite"]["capped10km_loss_m"]["share_averted_pct"]
        l3 = ld["L3_centrality"]["capped10km_loss_m"]["share_averted_pct"]
        l4 = ld["L4_vuln"]["capped10km_loss_m"]["share_averted_pct"]
        l5 = ld["L5_robust9"]["capped10km_loss_m"]["share_averted_pct"]
        l6 = ld["L6_random"]["capped10km_loss_m"]["share_averted_pct"]
        c12 = pc["L1_twoaxis_vs_L2_composite"]["capped10km_loss_m"]
        c15 = pc["L1_twoaxis_vs_L5_robust9"]["capped10km_loss_m"]
        print(
            f"  k={k:4d}: L1={l1:5.2f}% L2={l2:5.2f}% L3={l3:5.2f}% L4={l4:5.2f}% "
            f"L5={l5:5.2f}% L6={l6:5.2f}% | "
            f"L1-L2={c12['delta_share_pp']:+.2f}pp[{c12['ci_lo_pp']:+.2f},{c12['ci_hi_pp']:+.2f}] "
            f"L1-L5={c15['delta_share_pp']:+.2f}pp[{c15['ci_lo_pp']:+.2f},{c15['ci_hi_pp']:+.2f}]"
        )


if __name__ == "__main__":
    main()
