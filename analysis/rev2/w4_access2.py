"""Task W4 (rev2) -- Robust emergency-accessibility test v2 (fixes to W3).

Fixes three weaknesses of W3 (without modifying w3_access.py):
1. Complete facility set (Konak + 3 km buffer) fetched from OSM Overpass API
   (``nwr``, ``out center``) by ``w4_fetch_facilities.py`` and read from
   ``outputs/rev2/w4_facilities.gpkg``: hospitals (``amenity=hospital`` or
   ``healthcare=hospital``, flagging ``emergency=yes``) and fire stations
   (``amenity=fire_station``), deduplicated (same name within 150 m).
2. Extended road network boundary: merges Konak's 11,772 streets with outside
   roads within a 3 km buffer from ``roads_ibb_enriched.geojson`` (read-only,
   geometry and length only), snapped to Konak endpoints within 1.0 m tolerance.
   Buffer edges can NEVER fail or be listed; only the 11,772 Konak streets are
   listable/failable. Origins remain Konak residents (as in W3). Reports
   baseline distances with and without the extension.
3. Failure probability models independent of KE_ni (Scenario B, M=200 CRN runs,
   each calibrated to 10% expected closures among Konak streets):
   - ``B_ke``  : linear in KE_ni vulnerability percentile ``pv`` (as in W3).
   - ``B_haz`` : ground-condition only from W2 (relative risk 1:2:4 for
                 H=1,2,3, times 2 for ``landslide_flag==1``; shares NO input
                 with KE_ni or centrality).
   - ``B_mix`` : geometric mean ``sqrt(p_ke * p_haz)``, renormalised to 10%.

Priority lists (k = 100, 250, 500, 589, 1177):
- L1_twoaxis      : baseline CA ranked by ``twoaxis = min(pv, pi)`` desc.
- L2_composite    : all streets ranked by ``(pv + pi) / 2`` desc.
- L3_centrality   : all streets ranked by ``nach_800`` desc.
- L4_vuln         : all streets ranked by ``KE_ni`` asc (most vulnerable first).
- L5_robust9      : ``n_ca_all >= 9``, ranked by ``twoaxis`` desc.
- L5_tier5_8      : ``5 <= n_ca_all <= 8``, ranked by ``twoaxis`` desc.
- L6_random       : 200 uniform random subsets of size k from the 11,772 streets.
- L7_haz_ca       : CA ordered by H desc then ``twoaxis`` desc, then non-CA by
                    H desc then ``composite`` desc.
- L8_threeaxis_comp: mean of ``pv``, ``pi``, and hazard percentile ``ph``.
- L9_consensus_ca : two-axis rule using median percentile of the 12 centrality
                    measures instead of ``nach_800``.

Metrics (hospital, fire, combined = mean of hospital & fire, plus emergency=yes
hospital sensitivity):
- capped-10 km distance loss averted, disconnected population, harmonic
  efficiency loss (plus >3 km and >2 km exceedance increments).
- Paired CRN bootstrap 95% CIs (2,000 resamples) for L1-L2, L7-L1, L8-L2,
  L9-L1, L1-L3, L1-L4 (plus L1-L5, L7-L8, L7-L2, L8-L1, L9-L2).

Run with::

    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts/rev2/w4_access2.py

Writes ONLY new files:
- ``outputs/rev2/w4_results.json``
- ``outputs/rev2/w4_curves.csv``
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# Add P\scripts and P\scripts\rev2 to sys.path so p03_common, ph3, w3_access import cleanly.
SCRIPT_DIR = Path(__file__).resolve().parent
P_SCRIPTS = SCRIPT_DIR.parent
for _p in (str(P_SCRIPTS), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
import w3_access as w3

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED = common.SEED  # 20261024
ROOT = common.ROOT
OUT = common.OUT
OUT_REV2 = OUT / "rev2"

ROADS_EXT_GEOJSON = ROOT / "03_raw_data" / "external" / "diri_published" / "roads_ibb_enriched.geojson"
FACILITIES_GPKG = OUT_REV2 / "w4_facilities.gpkg"
FACILITIES_SUMMARY_JSON = OUT_REV2 / "w4_facilities_summary.json"
W2_HAZARD_CSV = OUT_REV2 / "w2_streets_hazard.csv"

BUFFER_M = 3000.0
SNAP_TOL_M = 1.0
KONAK_DUP_MID_TOL_M = 2.0

FIXED_KS = [100, 250, 500]
PCT_KS = [5, 10]

N_RAND_A = 200
N_MC_B = 200
N_RAND_B_FULL = 200
N_BOOT = 2000
EXPECTED_FAIL_RATE = 0.10
D_CAP_M = w3.D_CAP_M
EFF_OFFSET_M = w3.EFF_OFFSET_M
N_WORKERS = 8

LIST_ORDER = [
    "L1_twoaxis",
    "L2_composite",
    "L3_centrality",
    "L4_vuln",
    "L5_robust9",
    "L5_tier5_8",
    "L7_haz_ca",
    "L8_threeaxis_comp",
    "L9_consensus_ca",
]

# Required pairs first, followed by informative cross-comparisons.
PAIRED_PAIRS = [
    ("L1_twoaxis", "L2_composite"),
    ("L7_haz_ca", "L1_twoaxis"),
    ("L8_threeaxis_comp", "L2_composite"),
    ("L9_consensus_ca", "L1_twoaxis"),
    ("L1_twoaxis", "L3_centrality"),
    ("L1_twoaxis", "L4_vuln"),
    ("L1_twoaxis", "L5_robust9"),
    ("L1_twoaxis", "L5_tier5_8"),
    ("L7_haz_ca", "L8_threeaxis_comp"),
    ("L7_haz_ca", "L2_composite"),
    ("L8_threeaxis_comp", "L1_twoaxis"),
    ("L9_consensus_ca", "L2_composite"),
]

SCEN_B_METRICS = list(w3.SCEN_B_METRICS)
HAZ_WEIGHT_MAP = {1: 1.0, 2: 2.0, 3: 4.0}
LANDSLIDE_MULT = 2.0


# ---------------------------------------------------------------------------
# Extended graph construction (Konak + 3 km buffer roads)
# ---------------------------------------------------------------------------
def _endpoints(gi) -> tuple[tuple[float, float], tuple[float, float]]:
    g0 = linemerge(gi) if isinstance(gi, MultiLineString) else gi
    if isinstance(g0, MultiLineString):
        return list(g0.geoms[0].coords)[0], list(g0.geoms[-1].coords)[-1]
    coords = list(g0.coords)
    return coords[0], coords[-1]


def _node_key(coord: tuple[float, float], grid: float = ph3.NODE_GRID) -> tuple[int, int]:
    return (int(round(coord[0] / grid)), int(round(coord[1] / grid)))


def build_extended_lcc_graph(
    gdf_konak: gpd.GeoDataFrame,
    mahalle: gpd.GeoDataFrame,
) -> dict[str, Any]:
    """Build extended street graph: 11,772 Konak streets + outside roads within 3 km.

    Buffer roads are loaded read-only from ``roads_ibb_enriched.geojson`` using
    bbox filtering and geometry/length only, excluding any Konak streets, and
    snapped to Konak street endpoints within ``SNAP_TOL_M = 1.0`` m.
    Buffer edges are permanent (never failable / never listable).
    """
    t0 = time.perf_counter()
    grid = ph3.NODE_GRID
    street_geoms = gdf_konak.geometry.values
    g_k = ph3._build_graph(street_geoms)
    N_k = g_k["N"]
    E_k = g_k["E"]
    us_k = g_k["us"]
    vs_k = g_k["vs"]
    is_selfloop_k = g_k["is_selfloop"]

    # Reconstruct exact Konak node coordinates matching ph3._build_graph.
    k_node_ids: dict[tuple[int, int], int] = {}
    k_lengths = np.empty(E_k, dtype=np.float64)
    k_mids = np.empty((E_k, 2), dtype=np.float64)
    for i, gi in enumerate(street_geoms):
        first, last = _endpoints(gi)
        ku = _node_key(first, grid)
        kv = _node_key(last, grid)
        k_node_ids.setdefault(ku, len(k_node_ids))
        k_node_ids.setdefault(kv, len(k_node_ids))
        assert k_node_ids[ku] == us_k[i] and k_node_ids[kv] == vs_k[i]
        k_lengths[i] = float(gi.length)
        mid = gi.interpolate(0.5, normalized=True)
        k_mids[i, 0] = mid.x
        k_mids[i, 1] = mid.y
    assert len(k_node_ids) == N_k

    k_coords = np.empty((N_k, 2), dtype=np.float64)
    for (kx, ky), nid in k_node_ids.items():
        k_coords[nid, 0] = kx * grid
        k_coords[nid, 1] = ky * grid

    k_node_tree = cKDTree(k_coords)
    k_mid_tree = cKDTree(k_mids)

    # Load external buffer roads (bbox-filtered in WGS84, geometry only).
    konak_poly = mahalle.geometry.union_all()
    buf3_poly = konak_poly.buffer(BUFFER_M)
    buf_wgs84 = gpd.GeoSeries([buf3_poly], crs=mahalle.crs).to_crs(epsg=4326)
    bbox_4326 = tuple(float(v) for v in buf_wgs84.total_bounds)

    roads_raw = gpd.read_file(ROADS_EXT_GEOJSON, bbox=bbox_4326, columns=[])
    n_roads_bbox = int(len(roads_raw))
    roads_proj = roads_raw.to_crs(mahalle.crs)
    roads_buf = roads_proj[roads_proj.geometry.intersects(buf3_poly)].copy()
    n_roads_in_3km = int(len(roads_buf))

    # Exclude Konak streets so only outside-Konak roads enter the buffer layer.
    r_mids = roads_buf.geometry.interpolate(0.5, normalized=True)
    r_mid_xy = np.column_stack([r_mids.x.to_numpy(dtype=float), r_mids.y.to_numpy(dtype=float)])
    dist_to_kmid, _ = k_mid_tree.query(r_mid_xy)
    mid_in_konak = r_mids.within(konak_poly).to_numpy()
    n_matched_konak = int((dist_to_kmid < KONAK_DUP_MID_TOL_M).sum())

    keep_buf = (~mid_in_konak) & (dist_to_kmid >= KONAK_DUP_MID_TOL_M)
    buf_geoms = roads_buf.geometry.values[keep_buf]

    # Merge buffer endpoints to Konak nodes within SNAP_TOL_M = 1.0 m.
    b_node_ids: dict[tuple[int, int], int] = {}
    buf_edges: list[tuple[int, int, float]] = []
    snapped_endpoints = 0
    snapped_konak_nodes: set[int] = set()
    n_boundary_edges = 0
    n_buf_selfloops_skipped = 0

    for gi in buf_geoms:
        w = float(gi.length)
        if w <= 0.0:
            continue
        first, last = _endpoints(gi)
        da, ia = k_node_tree.query([first[0], first[1]])
        db, ib = k_node_tree.query([last[0], last[1]])

        a_snapped = bool(da <= SNAP_TOL_M)
        b_snapped = bool(db <= SNAP_TOL_M)
        if a_snapped:
            u = int(ia)
            snapped_endpoints += 1
            snapped_konak_nodes.add(u)
        else:
            ku = _node_key(first, grid)
            u = b_node_ids.setdefault(ku, N_k + len(b_node_ids))

        if b_snapped:
            v = int(ib)
            snapped_endpoints += 1
            snapped_konak_nodes.add(v)
        else:
            kv = _node_key(last, grid)
            v = b_node_ids.setdefault(kv, N_k + len(b_node_ids))

        if u == v:
            n_buf_selfloops_skipped += 1
            continue
        if a_snapped or b_snapped:
            n_boundary_edges += 1
        buf_edges.append((u, v, w))

    N_ext = N_k + len(b_node_ids)
    coords_all = np.empty((N_ext, 2), dtype=np.float64)
    coords_all[:N_k] = k_coords
    for (kx, ky), nid in b_node_ids.items():
        coords_all[nid, 0] = kx * grid
        coords_all[nid, 1] = ky * grid

    # Full adjacency for connected components.
    rows_cc, cols_cc, w_cc = [], [], []
    for i in range(E_k):
        if is_selfloop_k[i]:
            continue
        u, v = int(us_k[i]), int(vs_k[i])
        w = float(k_lengths[i])
        rows_cc.extend([u, v])
        cols_cc.extend([v, u])
        w_cc.extend([w, w])
    for u, v, w in buf_edges:
        rows_cc.extend([u, v])
        cols_cc.extend([v, u])
        w_cc.extend([w, w])

    adj_full = sparse.csr_matrix((w_cc, (rows_cc, cols_cc)), shape=(N_ext, N_ext))
    n_comp, labels = connected_components(adj_full, directed=False)
    comp_vals, comp_cnts = np.unique(labels, return_counts=True)
    lcc_label = int(comp_vals[np.argmax(comp_cnts)])
    in_lcc_node = labels == lcc_label
    subidx = np.where(in_lcc_node)[0]
    N_lcc = int(len(subidx))

    remap = np.full(N_ext, -1, dtype=np.int64)
    remap[subidx] = np.arange(N_lcc, dtype=np.int64)
    coords_lcc = coords_all[subidx]
    is_konak_lcc_node = subidx < N_k

    # Collect Konak edges (failable) and Buffer edges (permanent) per undirected LCC pair.
    in_lcc_edge = np.zeros(E_k, dtype=bool)
    konak_pair_edges: dict[tuple[int, int], list[tuple[int, float]]] = defaultdict(list)
    for i in range(E_k):
        if is_selfloop_k[i]:
            in_lcc_edge[i] = bool(in_lcc_node[us_k[i]])
            continue
        ra, rb = int(remap[us_k[i]]), int(remap[vs_k[i]])
        if ra >= 0 and rb >= 0:
            in_lcc_edge[i] = True
            a, b = (ra, rb) if ra < rb else (rb, ra)
            konak_pair_edges[(a, b)].append((i, float(k_lengths[i])))

    buf_pair_min_w: dict[tuple[int, int], float] = {}
    n_buf_edges_in_lcc = 0
    for u, v, w in buf_edges:
        ra, rb = int(remap[u]), int(remap[v])
        if ra >= 0 and rb >= 0:
            n_buf_edges_in_lcc += 1
            a, b = (ra, rb) if ra < rb else (rb, ra)
            prev = buf_pair_min_w.get((a, b))
            if prev is None or w < prev:
                buf_pair_min_w[(a, b)] = w

    all_pairs = set(konak_pair_edges.keys()) | set(buf_pair_min_w.keys())

    single_a, single_b, single_e, single_w = [], [], [], []
    # multi_pairs: (a, b, sorted_konak_list, fallback_w) where fallback_w is buf_min_w or np.inf
    multi_pairs: list[tuple[int, int, list[tuple[int, float]], float]] = []
    perm_a, perm_b, perm_w = [], [], []

    for a, b in sorted(all_pairs):
        k_lst = konak_pair_edges.get((a, b))
        b_w = buf_pair_min_w.get((a, b), np.inf)
        if not k_lst:
            # Purely buffer edge pair (never changes).
            perm_a.append(a)
            perm_b.append(b)
            perm_w.append(b_w)
        elif len(k_lst) == 1 and not np.isfinite(b_w):
            # Single Konak edge with no buffer parallel edge.
            single_a.append(a)
            single_b.append(b)
            single_e.append(k_lst[0][0])
            single_w.append(k_lst[0][1])
        else:
            # Multiple Konak edges OR Konak edge(s) parallel to a permanent buffer edge.
            multi_pairs.append((a, b, sorted(k_lst, key=lambda x: x[1]), b_w))

    single_a_arr = np.asarray(single_a, dtype=np.int32)
    single_b_arr = np.asarray(single_b, dtype=np.int32)
    single_e_arr = np.asarray(single_e, dtype=np.int32)
    single_w_arr = np.asarray(single_w, dtype=np.float64)

    perm_a_arr = np.asarray(perm_a, dtype=np.int32)
    perm_b_arr = np.asarray(perm_b, dtype=np.int32)
    perm_w_arr = np.asarray(perm_w, dtype=np.float64)

    multi_a_arr = np.asarray([p[0] for p in multi_pairs], dtype=np.int32)
    multi_b_arr = np.asarray([p[1] for p in multi_pairs], dtype=np.int32)
    multi_w0_arr = np.asarray([min(p[2][0][1], p[3]) for p in multi_pairs], dtype=np.float64)

    rows = np.concatenate([single_a_arr, single_b_arr, multi_a_arr, multi_b_arr, perm_a_arr, perm_b_arr])
    cols = np.concatenate([single_b_arr, single_a_arr, multi_b_arr, multi_a_arr, perm_b_arr, perm_a_arr])
    base_w = np.concatenate([single_w_arr, single_w_arr, multi_w0_arr, multi_w0_arr, perm_w_arr, perm_w_arr])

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
    multi_slots = [(flat[(a, b)], flat[(b, a)], lst, bw) for a, b, lst, bw in multi_pairs]

    return dict(
        E_konak=E_k,
        N_konak_total=N_k,
        N_buf_new_nodes=len(b_node_ids),
        N_total=N_ext,
        N_lcc=N_lcc,
        n_components=int(n_comp),
        n_konak_nodes_in_lcc=int(is_konak_lcc_node.sum()),
        n_konak_non_lcc_edges=int((~in_lcc_edge).sum()),
        n_konak_selfloops=int(is_selfloop_k.sum()),
        n_roads_bbox_loaded=n_roads_bbox,
        n_roads_in_3km_buffer=n_roads_in_3km,
        n_roads_matched_konak=n_matched_konak,
        n_buf_edges_added=len(buf_edges),
        n_buf_edges_in_lcc=n_buf_edges_in_lcc,
        n_buf_selfloops_skipped=n_buf_selfloops_skipped,
        snap_tolerance_m=SNAP_TOL_M,
        n_boundary_endpoints_snapped=snapped_endpoints,
        n_boundary_konak_nodes_connected=len(snapped_konak_nodes),
        n_boundary_buffer_edges=n_boundary_edges,
        n_single_konak_pairs=len(single_e_arr),
        n_multi_konak_or_mixed_pairs=len(multi_pairs),
        n_permanent_buf_pairs=len(perm_a_arr),
        in_lcc_edge=in_lcc_edge,
        coords_lcc=coords_lcc,
        is_konak_lcc_node=is_konak_lcc_node,
        A0=A0,
        data0=A0.data.copy(),
        single_e=single_e_arr,
        single_ja=single_ja,
        single_jb=single_jb,
        multi_slots=multi_slots,
        konak_pair_edges=konak_pair_edges,
        buf_pair_min_w=buf_pair_min_w,
        build_time_s=round(time.perf_counter() - t0, 2),
    )


def apply_removed_edges_ext(
    A_work: sparse.csr_matrix,
    data0: np.ndarray,
    single_e: np.ndarray,
    single_ja: np.ndarray,
    single_jb: np.ndarray,
    multi_slots: list[tuple[int, int, list[tuple[int, float]], float]],
    removed_mask: np.ndarray,
) -> sparse.csr_matrix:
    """Update A_work.data in place for removed Konak edges (buffer edges stay intact)."""
    d = data0.copy()
    rem_s = removed_mask[single_e]
    d[single_ja[rem_s]] = np.inf
    d[single_jb[rem_s]] = np.inf
    for ja, jb, lst, buf_w in multi_slots:
        w = buf_w
        for e_idx, ew in lst:
            if not removed_mask[e_idx]:
                if ew < w:
                    w = ew
                break
        d[ja] = w
        d[jb] = w
    A_work.data = d
    return A_work


def verify_extended_csr_equivalence(graph: dict[str, Any]) -> None:
    """Mandatory selftest: in-place CSR inf-update matches freshly rebuilt CSR matrix."""
    rng = np.random.default_rng(12345)
    removed = rng.random(graph["E_konak"]) < 0.15
    A_inf = graph["A0"].copy()
    apply_removed_edges_ext(
        A_inf, graph["data0"], graph["single_e"], graph["single_ja"],
        graph["single_jb"], graph["multi_slots"], removed,
    )
    dests = np.array([10, 500, 5000, 15000], dtype=np.int32)
    d1 = dijkstra(A_inf, directed=False, indices=dests, min_only=True)

    rows, cols, weights = [], [], []
    all_pairs = set(graph["konak_pair_edges"].keys()) | set(graph["buf_pair_min_w"].keys())
    for a, b in all_pairs:
        cands = []
        bw = graph["buf_pair_min_w"].get((a, b))
        if bw is not None:
            cands.append(bw)
        for e_idx, ew in graph["konak_pair_edges"].get((a, b), []):
            if not removed[e_idx]:
                cands.append(ew)
        if cands:
            wm = min(cands)
            rows.extend([a, b])
            cols.extend([b, a])
            weights.extend([wm, wm])
    A_reb = sparse.csr_matrix((weights, (rows, cols)), shape=(graph["N_lcc"], graph["N_lcc"]))
    d2 = dijkstra(A_reb, directed=False, indices=dests, min_only=True)

    assert np.array_equal(np.isfinite(d1), np.isfinite(d2)), "Extended CSR selftest finite mismatch"
    fin = np.isfinite(d1)
    assert np.allclose(d1[fin], d2[fin], atol=1e-12), "Extended CSR selftest distance mismatch"


# ---------------------------------------------------------------------------
# Origins & Destinations
# ---------------------------------------------------------------------------
def snap_origins_and_destinations(
    graph_ext: dict[str, Any],
    graph_konak: dict[str, Any],
    bina: gpd.GeoDataFrame,
    fac_gdf: gpd.GeoDataFrame,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Snap Konak resident origins and W4 facilities onto extended and Konak-only LCCs."""
    # Verify C1_nufus == nufus_konut as in W3.
    assert np.allclose(
        bina["C1_nufus"].fillna(0.0).to_numpy(dtype=float),
        bina["nufus_konut"].fillna(0.0).to_numpy(dtype=float),
    )
    res_bina = bina[bina["C1_nufus"] > 0.0].copy()
    cent = res_bina.geometry.centroid
    b_xy = np.column_stack([cent.x.to_numpy(dtype=float), cent.y.to_numpy(dtype=float)])
    pops = res_bina["C1_nufus"].to_numpy(dtype=float)
    is_core = (res_bina["level"] == "core").to_numpy()

    # Snap Konak buildings to Konak street nodes inside the extended LCC
    # (prevents border buildings from snapping onto un-failable external buffer roads).
    konak_lcc_idx = np.where(graph_ext["is_konak_lcc_node"])[0]
    konak_in_ext_tree = cKDTree(graph_ext["coords_lcc"][konak_lcc_idx])
    b_dist_ext, b_sub_ext = konak_in_ext_tree.query(b_xy)
    b_nid_ext = konak_lcc_idx[b_sub_ext]

    N_ext = graph_ext["N_lcc"]
    pop_ext_dist = np.bincount(b_nid_ext, weights=pops, minlength=N_ext).astype(np.float64)
    pop_ext_core = np.bincount(b_nid_ext[is_core], weights=pops[is_core], minlength=N_ext).astype(np.float64)
    origins_ext = {
        "district": {
            "node_pop": pop_ext_dist,
            "total_pop": float(pop_ext_dist.sum()),
            "n_pop_nodes": int((pop_ext_dist > 0).sum()),
        },
        "core": {
            "node_pop": pop_ext_core,
            "total_pop": float(pop_ext_core.sum()),
            "n_pop_nodes": int((pop_ext_core > 0).sum()),
        },
    }

    # Same origins on Konak-only LCC (for baseline without-extension comparison).
    k_only_tree = cKDTree(graph_konak["coords_lcc"])
    b_dist_k, b_nid_k = k_only_tree.query(b_xy)
    N_k = graph_konak["N_lcc"]
    pop_k_dist = np.bincount(b_nid_k, weights=pops, minlength=N_k).astype(np.float64)
    pop_k_core = np.bincount(b_nid_k[is_core], weights=pops[is_core], minlength=N_k).astype(np.float64)
    origins_konak = {
        "district": {
            "node_pop": pop_k_dist,
            "total_pop": float(pop_k_dist.sum()),
            "n_pop_nodes": int((pop_k_dist > 0).sum()),
        },
        "core": {
            "node_pop": pop_k_core,
            "total_pop": float(pop_k_core.sum()),
            "n_pop_nodes": int((pop_k_core > 0).sum()),
        },
    }

    # Destinations from w4_facilities.gpkg snapped to extended LCC.
    ext_tree = cKDTree(graph_ext["coords_lcc"])

    def _snap_fac(sub: gpd.GeoDataFrame, tree: cKDTree) -> tuple[np.ndarray, np.ndarray]:
        xy = np.column_stack([sub.geometry.x.to_numpy(dtype=float), sub.geometry.y.to_numpy(dtype=float)])
        dists, nids = tree.query(xy)
        return np.unique(nids.astype(np.int32)), dists

    hosp_all = fac_gdf[fac_gdf["facility_type"] == "hospital"].copy()
    hosp_emerg = hosp_all[hosp_all["emergency_yes"] == 1].copy()
    fire_all = fac_gdf[fac_gdf["facility_type"] == "fire_station"].copy()
    hosp_konak_only = hosp_all[hosp_all["in_konak"] == 1].copy()
    fire_konak_only = fire_all[fire_all["in_konak"] == 1].copy()

    h_nodes_ext, h_d_ext = _snap_fac(hosp_all, ext_tree)
    he_nodes_ext, he_d_ext = _snap_fac(hosp_emerg, ext_tree)
    f_nodes_ext, f_d_ext = _snap_fac(fire_all, ext_tree)

    # Konak-only baseline facility sets (for without-extension comparison).
    hk_nodes_k, hk_d_k = _snap_fac(hosp_konak_only, k_only_tree)
    fk_nodes_k, fk_d_k = _snap_fac(fire_konak_only, k_only_tree)
    ha_nodes_k, ha_d_k = _snap_fac(hosp_all, k_only_tree)
    fa_nodes_k, fa_d_k = _snap_fac(fire_all, k_only_tree)

    dests_ext = {
        "hospital": {"nodes": h_nodes_ext, "role": "primary", "n_features": int(len(hosp_all))},
        "fire": {"nodes": f_nodes_ext, "role": "primary", "n_features": int(len(fire_all))},
        "hospital_emergency": {"nodes": he_nodes_ext, "role": "sensitivity", "n_features": int(len(hosp_emerg))},
    }
    dests_konak_baseline = {
        "hospital_konak_only": {"nodes": hk_nodes_k, "n_features": int(len(hosp_konak_only))},
        "fire_konak_only": {"nodes": fk_nodes_k, "n_features": int(len(fire_konak_only))},
        "hospital_all_snapped_to_konak": {"nodes": ha_nodes_k, "n_features": int(len(hosp_all))},
        "fire_all_snapped_to_konak": {"nodes": fa_nodes_k, "n_features": int(len(fire_all))},
    }

    od_meta = {
        "origins": {
            "n_buildings_district_total": int(len(bina)),
            "n_buildings_with_res_pop": int(len(res_bina)),
            "total_pop_district": float(pop_ext_dist.sum()),
            "total_pop_core": float(pop_ext_core.sum()),
            "total_pop_belt": float(pop_ext_dist.sum() - pop_ext_core.sum()),
            "n_populated_nodes_ext": int((pop_ext_dist > 0).sum()),
            "snap_target": "Konak street nodes inside extended LCC (exact parity with W3; never snaps onto buffer roads)",
            "snap_dist_ext_median_m": float(np.median(b_dist_ext)),
            "snap_dist_ext_p95_m": float(np.percentile(b_dist_ext, 95)),
            "snap_dist_ext_max_m": float(b_dist_ext.max()),
            "snap_dist_konak_only_median_m": float(np.median(b_dist_k)),
        },
        "destinations": {
            "hospital": {
                "n_features": int(len(hosp_all)),
                "in_konak": int(len(hosp_konak_only)),
                "in_buffer_3km": int(len(hosp_all) - len(hosp_konak_only)),
                "n_unique_ext_lcc_nodes": int(len(h_nodes_ext)),
                "snap_dist_ext_median_m": float(np.median(h_d_ext)),
                "snap_dist_ext_max_m": float(h_d_ext.max()),
                "snap_dist_konak_only_max_m": float(hk_d_k.max()),
                "snap_dist_all_to_konak_max_m": float(ha_d_k.max()),
            },
            "fire": {
                "n_features": int(len(fire_all)),
                "in_konak": int(len(fire_konak_only)),
                "in_buffer_3km": int(len(fire_all) - len(fire_konak_only)),
                "n_unique_ext_lcc_nodes": int(len(f_nodes_ext)),
                "snap_dist_ext_median_m": float(np.median(f_d_ext)),
                "snap_dist_ext_max_m": float(f_d_ext.max()),
                "snap_dist_konak_only_max_m": float(fk_d_k.max()),
                "snap_dist_all_to_konak_max_m": float(fa_d_k.max()),
            },
            "hospital_emergency": {
                "n_features": int(len(hosp_emerg)),
                "in_konak": int((hosp_emerg["in_konak"] == 1).sum()),
                "in_buffer_3km": int((hosp_emerg["in_konak"] == 0).sum()),
                "n_unique_ext_lcc_nodes": int(len(he_nodes_ext)),
                "snap_dist_ext_median_m": float(np.median(he_d_ext)),
                "snap_dist_ext_max_m": float(he_d_ext.max()),
            },
        },
    }
    return origins_ext, origins_konak, dests_ext, {"konak_baseline_dests": dests_konak_baseline, "meta": od_meta}


# ---------------------------------------------------------------------------
# Priority lists L1..L9
# ---------------------------------------------------------------------------
def build_w4_priority_lists(
    strs: pd.DataFrame,
    ph2: pd.DataFrame,
    fam: pd.DataFrame,
    haz: pd.DataFrame,
    graph_ext: dict[str, Any],
    ks: list[int],
    p_models: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Construct L1..L9 priority orderings and diagnostic summaries."""
    E = len(strs)
    ke = strs["KE_ni"].to_numpy(dtype=float)
    nach = strs["nach_800"].to_numpy(dtype=float)
    pv = ph2["pv"].to_numpy(dtype=float)
    pi = ph2["pi"].to_numpy(dtype=float)
    comp = ph2["composite"].to_numpy(dtype=float)
    two = ph2["twoaxis"].to_numpy(dtype=float)
    ca = (ph2["quad_baseline"] == "Critical Axis").to_numpy()
    nca = fam["n_ca_all"].to_numpy(dtype=int)
    H = haz["H"].to_numpy(dtype=int)
    ls = haz["landslide_flag"].to_numpy(dtype=int)
    is_core = (strs["level"] == "core").to_numpy()
    in_lcc = graph_ext["in_lcc_edge"]

    # Direction contract assertion.
    rho_ke_pv = float(stats.spearmanr(ke, pv).statistic)
    assert rho_ke_pv < -0.9999, f"Direction contract violated: rho(KE_ni, pv)={rho_ke_pv}"

    # Hazard percentile ph (average rank in (0, 1], higher = higher ground hazard H).
    ph = stats.rankdata(H, method="average") / E

    # L7: CA ordered by H desc then twoaxis desc; then non-CA ordered by H desc then composite desc.
    idx_all = np.arange(E, dtype=np.int64)
    ca_idx = idx_all[ca]
    nonca_idx = idx_all[~ca]
    # np.lexsort sorts by last key first; negate primary/secondary for descending, keep idx ascending for stability.
    ca_order = ca_idx[np.lexsort((ca_idx, -two[ca_idx], -H[ca_idx]))]
    nonca_order = nonca_idx[np.lexsort((nonca_idx, -comp[nonca_idx], -H[nonca_idx]))]
    l7_order = np.concatenate([ca_order, nonca_order])

    # L8: three-axis composite = mean(pv, pi, ph) desc.
    score_l8 = (pv + pi + ph) / 3.0
    l8_order = np.argsort(-score_l8, kind="stable")

    # L9: consensus centrality = median percentile across the 12 centrality measures.
    pi_12 = np.column_stack([
        stats.rankdata(strs[c].to_numpy(dtype=float), method="average") / E
        for c in common.IMPORTANCE_COLS
    ])
    pi_cons = np.median(pi_12, axis=1)
    med_ke = float(np.median(ke))
    med_pi_cons = float(np.median(pi_cons))
    ca_cons = (ke < med_ke) & (pi_cons >= med_pi_cons)
    pi_cons_pct = stats.rankdata(pi_cons, method="average") / E
    two_cons = np.minimum(pv, pi_cons_pct)

    def _rank_within(mask: np.ndarray, score: np.ndarray) -> np.ndarray:
        idx = np.where(mask)[0]
        return idx[np.argsort(-score[idx], kind="stable")]

    lists: dict[str, np.ndarray] = {
        "L1_twoaxis": _rank_within(ca, two),
        "L2_composite": np.argsort(-comp, kind="stable"),
        "L3_centrality": np.argsort(-nach, kind="stable"),
        "L4_vuln": np.argsort(ke, kind="stable"),
        "L5_robust9": _rank_within(nca >= 9, two),
        "L5_tier5_8": _rank_within((nca >= 5) & (nca <= 8), two),
        "L7_haz_ca": l7_order,
        "L8_threeaxis_comp": l8_order,
        "L9_consensus_ca": _rank_within(ca_cons, two_cons),
    }

    max_k = max(ks)
    for name, order in lists.items():
        assert len(order) >= max_k, f"List {name} has only {len(order)} < {max_k}"
        assert len(np.unique(order[:max_k])) == max_k, f"Duplicate streets in {name}"
    assert ke[lists["L4_vuln"][:500]].mean() < ke.mean(), "L4 direction check failed"
    assert H[lists["L7_haz_ca"][:232]].min() == 3, "L7 top 232 must all be CA & H=3"

    diag: dict[str, Any] = {
        "definitions": {
            "L1_twoaxis": "Baseline CA (KE_ni < median & nach_800 >= median, n=2,499), ranked by twoaxis = min(pv, pi) desc.",
            "L2_composite": "All streets ranked by compensatory composite = (pv + pi) / 2 desc.",
            "L3_centrality": "All streets ranked by baseline centrality nach_800 desc.",
            "L4_vuln": "All streets ranked by vulnerability KE_ni asc (lowest KE_ni = most vulnerable).",
            "L5_robust9": "Stability-robust CA (n_ca_all >= 9 of 12 measures, n=1,352), ranked by twoaxis desc.",
            "L5_tier5_8": "Moderate-stability CA tier (5 <= n_ca_all <= 8, n=2,585), ranked by twoaxis desc.",
            "L6_random": "Uniform random subset of k streets from all E=11,772 Konak streets (200 draws).",
            "L7_haz_ca": "Hazard-conditioned CA: CA streets ordered by H desc then twoaxis desc; then non-CA by H desc then composite desc.",
            "L8_threeaxis_comp": "Three-axis composite = mean(pv, pi, ph) desc, where ph = rankdata(H, 'average') / E.",
            "L9_consensus_ca": "Consensus-centrality CA: two-axis rule using median percentile of all 12 centrality measures (pi_cons) instead of nach_800; ranked by min(pv, pct(pi_cons)) desc.",
        },
        "pool_sizes": {name: int(len(order)) for name, order in lists.items()},
        "L9_consensus_meta": {
            "n_consensus_ca": int(ca_cons.sum()),
            "overlap_with_baseline_ca": int((ca_cons & ca).sum()),
            "jaccard_with_baseline_ca": float((ca_cons & ca).sum() / (ca_cons | ca).sum()),
            "median_pi_cons": med_pi_cons,
        },
        "ph_unique_values": {str(h): float(ph[H == h][0]) for h in (1, 2, 3)},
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
                "mean_H": float(H[s].mean()),
                "share_H3_pct": float(100.0 * (H[s] == 3).mean()),
                "share_H23_pct": float(100.0 * (H[s] >= 2).mean()),
                "share_landslide_pct": float(100.0 * (ls[s] == 1).mean()),
                "mean_n_ca_all": float(nca[s].mean()),
                "core_share_pct": float(100.0 * is_core[s].mean()),
                "in_baseline_CA_pct": float(100.0 * ca[s].mean()),
                "n_outside_lcc": int((~in_lcc[s]).sum()),
                "mean_p_B_ke": float(p_models["B_ke"][s].mean()),
                "mean_p_B_haz": float(p_models["B_haz"][s].mean()),
                "mean_p_B_mix": float(p_models["B_mix"][s].mean()),
            }
        for a, b in PAIRED_PAIRS:
            sa = set(lists[a][:k].tolist())
            sb = set(lists[b][:k].tolist())
            k_entry["jaccard_overlaps"][f"{a}_vs_{b}"] = float(len(sa & sb) / len(sa | sb))
        diag["by_k"][str(k)] = k_entry

    return lists, diag


# ---------------------------------------------------------------------------
# Multiprocessing worker for Scenario B (both deterministic lists & random lists)
# ---------------------------------------------------------------------------
_W_STATE: dict[str, Any] = {}


def _worker_init_ext(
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


def _worker_eval_det_list(task: tuple[int, str, np.ndarray, list[str]]) -> tuple[int, str, dict[str, dict[str, np.ndarray]]]:
    """Evaluate one deterministic protection list across all M runs, returning full (M, 5) arrays."""
    k, lname, prot_indices, dest_list = task
    w = _W_STATE
    A_work = w["A_work"]
    fail_masks = w["fail_masks"]
    M, E = fail_masks.shape

    prot_mask = np.zeros(E, dtype=bool)
    prot_mask[prot_indices] = True
    not_prot = ~prot_mask

    out = {
        sc: {d: np.empty((M, 5), dtype=np.float64) for d in dest_list}
        for sc in w["origins_map"]
    }
    for m in range(M):
        rem = fail_masks[m] & not_prot
        apply_removed_edges_ext(
            A_work, w["data0"], w["single_e"], w["single_ja"],
            w["single_jb"], w["multi_slots"], rem,
        )
        for d in dest_list:
            d1 = dijkstra(A_work, directed=False, indices=w["dest_nodes_map"][d], min_only=True)
            d0 = w["base_d0_map"][d]
            for sc, orig in w["origins_map"].items():
                bs = w["base_stats_map"][sc][d]
                out[sc][d][m] = w3.eval_scen_b_losses_vec(
                    d1, d0, orig["node_pop"], orig["total_pop"],
                    bs["pop_share_gt2km_pct"], bs["pop_share_gt3km_pct"], bs["harmonic_eff"],
                )
    return k, lname, out


def _worker_eval_rand_list(task: tuple[np.ndarray, list[str]]) -> dict[str, dict[str, np.ndarray]]:
    """Evaluate one random protection list across all M runs, returning mean (5,) per scope/dest."""
    prot_indices, dest_list = task
    w = _W_STATE
    A_work = w["A_work"]
    fail_masks = w["fail_masks"]
    M, E = fail_masks.shape

    prot_mask = np.zeros(E, dtype=bool)
    prot_mask[prot_indices] = True
    not_prot = ~prot_mask

    sums = {
        sc: {d: np.zeros(5, dtype=np.float64) for d in dest_list}
        for sc in w["origins_map"]
    }
    for m in range(M):
        rem = fail_masks[m] & not_prot
        apply_removed_edges_ext(
            A_work, w["data0"], w["single_e"], w["single_ja"],
            w["single_jb"], w["multi_slots"], rem,
        )
        for d in dest_list:
            d1 = dijkstra(A_work, directed=False, indices=w["dest_nodes_map"][d], min_only=True)
            d0 = w["base_d0_map"][d]
            for sc, orig in w["origins_map"].items():
                bs = w["base_stats_map"][sc][d]
                sums[sc][d] += w3.eval_scen_b_losses_vec(
                    d1, d0, orig["node_pop"], orig["total_pop"],
                    bs["pop_share_gt2km_pct"], bs["pop_share_gt3km_pct"], bs["harmonic_eff"],
                )
    return {
        sc: {d: sums[sc][d] / M for d in dest_list}
        for sc in w["origins_map"]
    }


# ---------------------------------------------------------------------------
# Combined-metric (mean of hospital & fire) bootstrap helpers
# ---------------------------------------------------------------------------
def bootstrap_combined_share_ci(
    av_h: np.ndarray,
    u_h: np.ndarray,
    av_f: np.ndarray,
    u_f: np.ndarray,
    boot_idx: np.ndarray,
) -> tuple[float, float, float]:
    """Point estimate and 95% CRN bootstrap CI for 0.5*(share_hosp + share_fire)."""
    mu_h, mu_f = float(u_h.mean()), float(u_f.mean())
    sh_h = 100.0 * float(av_h.mean()) / mu_h if mu_h > 1e-12 else 0.0
    sh_f = 100.0 * float(av_f.mean()) / mu_f if mu_f > 1e-12 else 0.0
    pt = 0.5 * (sh_h + sh_f)

    uh_b = u_h[boot_idx].mean(axis=1)
    uf_b = u_f[boot_idx].mean(axis=1)
    ah_b = av_h[boot_idx].mean(axis=1)
    af_b = av_f[boot_idx].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sh_h_b = np.where(uh_b > 1e-12, 100.0 * ah_b / uh_b, 0.0)
        sh_f_b = np.where(uf_b > 1e-12, 100.0 * af_b / uf_b, 0.0)
    sh_b = 0.5 * (sh_h_b + sh_f_b)
    return pt, float(np.percentile(sh_b, 2.5)), float(np.percentile(sh_b, 97.5))


def paired_combined_comparison_stats(
    av_a_h: np.ndarray,
    av_b_h: np.ndarray,
    u_h: np.ndarray,
    av_a_f: np.ndarray,
    av_b_f: np.ndarray,
    u_f: np.ndarray,
    boot_idx: np.ndarray,
) -> dict[str, float]:
    """Paired CRN bootstrap comparison for List A minus List B on combined = mean(hosp, fire)."""
    dh = av_a_h - av_b_h
    df = av_a_f - av_b_f
    mu_h, mu_f = float(u_h.mean()), float(u_f.mean())
    pt_h = 100.0 * float(dh.mean()) / mu_h if mu_h > 1e-12 else 0.0
    pt_f = 100.0 * float(df.mean()) / mu_f if mu_f > 1e-12 else 0.0
    pt_pp = 0.5 * (pt_h + pt_f)

    dh_b = dh[boot_idx].mean(axis=1)
    df_b = df[boot_idx].mean(axis=1)
    uh_b = u_h[boot_idx].mean(axis=1)
    uf_b = u_f[boot_idx].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pp_h_b = np.where(uh_b > 1e-12, 100.0 * dh_b / uh_b, 0.0)
        pp_f_b = np.where(uf_b > 1e-12, 100.0 * df_b / uf_b, 0.0)
    pp_b = 0.5 * (pp_h_b + pp_f_b)

    pp_lo, pp_hi = float(np.percentile(pp_b, 2.5)), float(np.percentile(pp_b, 97.5))
    p_pos = float((pp_b >= 0.0).mean())
    p_neg = float((pp_b <= 0.0).mean())
    p_boot = max(2.0 * min(p_pos, p_neg), 1.0 / len(boot_idx))

    # Per-run combined share difference (normalized by unprotected expectation).
    per_run_diff = 0.5 * (
        (100.0 * dh / mu_h if mu_h > 1e-12 else 0.0)
        + (100.0 * df / mu_f if mu_f > 1e-12 else 0.0)
    )
    if float(np.std(per_run_diff, ddof=1)) > 1e-15:
        _, p_t = stats.ttest_1samp(per_run_diff, 0.0)
        p_t = float(p_t)
    else:
        p_t = 1.0

    win_a = float((per_run_diff > 1e-12).mean())
    win_b = float((per_run_diff < -1e-12).mean())
    tie = float(1.0 - win_a - win_b)

    raw_diff = 0.5 * (dh + df)
    raw_b = raw_diff[boot_idx].mean(axis=1)

    return {
        "delta_share_pp": pt_pp,
        "ci_lo_pp": pp_lo,
        "ci_hi_pp": pp_hi,
        "delta_raw": float(raw_diff.mean()),
        "delta_raw_ci_lo": float(np.percentile(raw_b, 2.5)),
        "delta_raw_ci_hi": float(np.percentile(raw_b, 97.5)),
        "p_boot_two_sided": p_boot,
        "p_paired_t": p_t,
        "win_rate_a": win_a,
        "win_rate_b": win_b,
        "tie_rate": tie,
    }


# ---------------------------------------------------------------------------
# Scenario A (deterministic removal on extended graph)
# ---------------------------------------------------------------------------
def run_scenario_a_ext(
    graph: dict[str, Any],
    lists: dict[str, np.ndarray],
    ks: list[int],
    origins: dict[str, Any],
    dests: dict[str, Any],
    base_d0: dict[str, np.ndarray],
    base_stats: dict[str, dict[str, dict[str, float]]],
    rng: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Scenario A: deterministic top-k removal on the extended graph (only Konak edges fail)."""
    E = graph["E_konak"]
    A_work = graph["A0"].copy()
    dest_names = ["hospital", "fire", "hospital_emergency"]
    scopes = list(origins.keys())

    res_a: dict[str, Any] = {
        sc: {d: {str(k): {"lists": {}, "comparisons": {}} for k in ks} for d in dest_names}
        for sc in scopes
    }
    curve_rows: list[dict[str, Any]] = []

    for k in ks:
        for lname in LIST_ORDER:
            rem = np.zeros(E, dtype=bool)
            rem[lists[lname][:k]] = True
            apply_removed_edges_ext(
                A_work, graph["data0"], graph["single_e"], graph["single_ja"],
                graph["single_jb"], graph["multi_slots"], rem,
            )
            for dname in dest_names:
                d1 = dijkstra(A_work, directed=False, indices=dests[dname]["nodes"], min_only=True)
                d0 = base_d0[dname]
                for sc in scopes:
                    bs = base_stats[sc][dname]
                    m = w3.eval_disruption_metrics(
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
                        "list_name": lname,
                        "k": k,
                        "k_pct": round(100.0 * k / E, 4),
                    }
                    row.update(m)
                    curve_rows.append(row)

    metric_keys = [
        "pop_share_delta_gt0_pct", "pop_share_delta_gt500m_pct",
        "pop_share_gt2km_or_unreach_pct", "delta_gt2km_pp",
        "pop_share_gt3km_or_unreach_pct", "delta_gt3km_pp",
        "pop_share_gt5km_or_unreach_pct", "delta_gt5km_pp",
        "mean_inc_reachable_m", "mean_inc_capped10km_m",
        "eff_loss_pct", "disconnected_pop", "disconnected_pop_pct",
    ]
    for k in ks:
        draws = {
            sc: {d: {mk: np.empty(N_RAND_A, dtype=np.float64) for mk in metric_keys} for d in dest_names}
            for sc in scopes
        }
        for r in range(N_RAND_A):
            idx = rng.choice(E, size=k, replace=False)
            rem = np.zeros(E, dtype=bool)
            rem[idx] = True
            apply_removed_edges_ext(
                A_work, graph["data0"], graph["single_e"], graph["single_ja"],
                graph["single_jb"], graph["multi_slots"], rem,
            )
            for dname in dest_names:
                d1 = dijkstra(A_work, directed=False, indices=dests[dname]["nodes"], min_only=True)
                d0 = base_d0[dname]
                for sc in scopes:
                    bs = base_stats[sc][dname]
                    m = w3.eval_disruption_metrics(
                        d1, d0, origins[sc]["node_pop"], origins[sc]["total_pop"],
                        bs["pop_share_gt2km_pct"], bs["pop_share_gt3km_pct"],
                        bs["pop_share_gt5km_pct"], bs["harmonic_eff"],
                    )
                    for mk in metric_keys:
                        draws[sc][dname][mk][r] = m[mk]

        for sc in scopes:
            for dname in dest_names:
                summary: dict[str, Any] = {}
                row = {
                    "scenario": "A_removal",
                    "failure_model": "deterministic",
                    "origin_scope": sc,
                    "destination": dname,
                    "list_name": "L6_random",
                    "k": k,
                    "k_pct": round(100.0 * k / E, 4),
                }
                for mk in metric_keys:
                    arr = draws[sc][dname][mk]
                    mn = float(np.nanmean(arr))
                    lo = float(np.nanpercentile(arr, 2.5))
                    hi = float(np.nanpercentile(arr, 97.5))
                    summary[mk] = mn
                    summary[f"{mk}_lo95"] = lo
                    summary[f"{mk}_hi95"] = hi
                    summary[f"{mk}_sd"] = float(np.nanstd(arr, ddof=1))
                    row[mk] = mn
                    if mk in ("mean_inc_capped10km_m", "eff_loss_pct", "disconnected_pop", "disconnected_pop_pct"):
                        row[f"{mk}_lo95"] = lo
                        row[f"{mk}_hi95"] = hi
                res_a[sc][dname][str(k)]["lists"]["L6_random"] = summary
                curve_rows.append(row)

                comp_dict = res_a[sc][dname][str(k)]["comparisons"]
                ldict = res_a[sc][dname][str(k)]["lists"]
                for a, b in PAIRED_PAIRS:
                    comp_dict[f"{a}_minus_{b}"] = {
                        mk: float(ldict[a][mk] - ldict[b][mk])
                        for mk in ("mean_inc_capped10km_m", "disconnected_pop", "eff_loss_pct")
                    }

    return res_a, curve_rows


# ---------------------------------------------------------------------------
# Scenario B (parallelized CRN Monte Carlo for one failure model)
# ---------------------------------------------------------------------------
def run_scenario_b_model_ext(
    model_name: str,
    p_fail: np.ndarray,
    graph: dict[str, Any],
    lists: dict[str, np.ndarray],
    ks: list[int],
    origins: dict[str, Any],
    dests: dict[str, Any],
    base_d0: dict[str, np.ndarray],
    base_stats: dict[str, dict[str, dict[str, float]]],
    rng: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run M=200 CRN Scenario B for one failure model across L1..L9 + L6_random."""
    t0 = time.perf_counter()
    E = graph["E_konak"]
    scopes = list(origins.keys())
    all_dests = ["hospital", "fire", "hospital_emergency"]
    primary_dests = ["hospital", "fire"]

    # Draw M=200 CRN failure realizations (Konak streets only; buffer edges never fail).
    U = rng.random((N_MC_B, E))
    fail_masks = U < p_fail[None, :]
    realized_counts = fail_masks.sum(axis=1)
    boot_idx = rng.integers(0, N_MC_B, size=(N_BOOT, N_MC_B))

    # 1. Unprotected baseline across M runs (fast: 200 x 3 = 600 Dijkstras ~ 3 s).
    A_work = graph["A0"].copy()
    unprot = {
        sc: {d: np.empty((N_MC_B, 5), dtype=np.float64) for d in all_dests}
        for sc in scopes
    }
    for m in range(N_MC_B):
        apply_removed_edges_ext(
            A_work, graph["data0"], graph["single_e"], graph["single_ja"],
            graph["single_jb"], graph["multi_slots"], fail_masks[m],
        )
        for dname in all_dests:
            d1 = dijkstra(A_work, directed=False, indices=dests[dname]["nodes"], min_only=True)
            d0 = base_d0[dname]
            for sc in scopes:
                bs = base_stats[sc][dname]
                unprot[sc][dname][m] = w3.eval_scen_b_losses_vec(
                    d1, d0, origins[sc]["node_pop"], origins[sc]["total_pop"],
                    bs["pop_share_gt2km_pct"], bs["pop_share_gt3km_pct"], bs["harmonic_eff"],
                )

    # Pre-generate all deterministic tasks and random lists before launching worker pool.
    det_tasks = [
        (k, lname, lists[lname][:k].astype(np.int32), all_dests)
        for k in ks
        for lname in LIST_ORDER
    ]
    rand_lists_by_k = {
        k: [(rng.choice(E, size=k, replace=False).astype(np.int32), primary_dests) for _ in range(N_RAND_B_FULL)]
        for k in ks
    }
    # Paired 1-to-1 random draws for sensitivity destination hospital_emergency.
    rand_paired_he_idx = {
        k: [rng.choice(E, size=k, replace=False).astype(np.int32) for _ in range(N_MC_B)]
        for k in ks
    }

    dest_nodes_map = {d: dests[d]["nodes"] for d in all_dests}
    prot: dict[int, dict[str, dict[str, dict[str, np.ndarray]]]] = {k: {} for k in ks}
    rand_full_res: dict[int, dict[str, dict[str, np.ndarray]]] = {}

    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        initializer=_worker_init_ext,
        initargs=(
            graph["data0"], graph["A0"].indices, graph["A0"].indptr, graph["N_lcc"],
            graph["single_e"], graph["single_ja"], graph["single_jb"], graph["multi_slots"],
            fail_masks, dest_nodes_map, origins, base_d0, base_stats,
        ),
    ) as ex:
        # 2. Deterministic lists in parallel.
        t_det = time.perf_counter()
        for k, lname, out_mat in ex.map(_worker_eval_det_list, det_tasks, chunksize=1):
            prot[k][lname] = out_mat
            # Monotonicity self-check: protecting edges can never increase loss.
            for sc in scopes:
                for dname in all_dests:
                    assert np.all(out_mat[sc][dname] <= unprot[sc][dname] + 1e-7), (
                        f"Monotonicity violation: {model_name} k={k} {lname} {sc} {dname}"
                    )
        print(f"    [{model_name}] deterministic lists ({len(det_tasks)} tasks) done in {time.perf_counter() - t_det:.1f} s")

        # 3. Full nested random baseline (200 random lists x 200 MC runs) on primary hospital & fire.
        t_rnd = time.perf_counter()
        for k in ks:
            per_r = list(ex.map(_worker_eval_rand_list, rand_lists_by_k[k], chunksize=4))
            rand_full_res[k] = {
                sc: {
                    d: np.vstack([res_r[sc][d] for res_r in per_r])  # (N_RAND_B_FULL, 5)
                    for d in primary_dests
                }
                for sc in scopes
            }
        print(f"    [{model_name}] nested random baseline ({len(ks)}x{N_RAND_B_FULL}x{N_MC_B}) done in {time.perf_counter() - t_rnd:.1f} s")

    # 3b. Paired 1-to-1 random baseline for hospital_emergency sensitivity.
    rand_paired_he: dict[int, dict[str, np.ndarray]] = {}
    for k in ks:
        rand_paired_he[k] = {sc: np.empty((N_MC_B, 5), dtype=np.float64) for sc in scopes}
        for m in range(N_MC_B):
            prot_mask = np.zeros(E, dtype=bool)
            prot_mask[rand_paired_he_idx[k][m]] = True
            rem = fail_masks[m] & (~prot_mask)
            apply_removed_edges_ext(
                A_work, graph["data0"], graph["single_e"], graph["single_ja"],
                graph["single_jb"], graph["multi_slots"], rem,
            )
            d1 = dijkstra(A_work, directed=False, indices=dests["hospital_emergency"]["nodes"], min_only=True)
            d0 = base_d0["hospital_emergency"]
            for sc in scopes:
                bs = base_stats[sc]["hospital_emergency"]
                rand_paired_he[k][sc][m] = w3.eval_scen_b_losses_vec(
                    d1, d0, origins[sc]["node_pop"], origins[sc]["total_pop"],
                    bs["pop_share_gt2km_pct"], bs["pop_share_gt3km_pct"], bs["harmonic_eff"],
                )

    # 4. Aggregate single-destination and combined (= mean of hospital & fire) metrics.
    model_out: dict[str, Any] = {
        "calibration": {
            "expected_fail_rate_target": EXPECTED_FAIL_RATE,
            "mean_p_fail": float(p_fail.mean()),
            "min_p_fail": float(p_fail.min()),
            "max_p_fail": float(p_fail.max()),
            "n_mc_runs": N_MC_B,
            "realized_closures_mean": float(realized_counts.mean()),
            "realized_closures_pct": float(100.0 * realized_counts.mean() / E),
            "realized_closures_sd": float(realized_counts.std(ddof=1)),
        },
        "scopes": {},
    }
    curve_rows: list[dict[str, Any]] = []

    for sc in scopes:
        model_out["scopes"][sc] = {}

        # --- Single destinations: hospital, fire, hospital_emergency ---
        for dname in all_dests:
            u_mat = unprot[sc][dname]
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
                for lname in LIST_ORDER:
                    p_mat = prot[k][lname][sc][dname]
                    a_mat = np.maximum(u_mat - p_mat, 0.0)
                    l_entry: dict[str, Any] = {}
                    row = {
                        "scenario": "B_protection",
                        "failure_model": model_name,
                        "origin_scope": sc,
                        "destination": dname,
                        "list_name": lname,
                        "k": k,
                        "k_pct": round(100.0 * k / E, 4),
                    }
                    for j, mkey in enumerate(SCEN_B_METRICS):
                        u_arr = u_mat[:, j]
                        p_arr = p_mat[:, j]
                        a_arr = a_mat[:, j]
                        sh_pt, sh_lo, sh_hi = w3.bootstrap_share_ci(a_arr, u_arr, boot_idx)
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
                        }
                        row[f"unprot_{mkey}"] = float(u_arr.mean())
                        row[f"averted_{mkey}"] = float(a_arr.mean())
                        row[f"averted_{mkey}_share_pct"] = sh_pt
                        row[f"averted_{mkey}_share_lo95"] = sh_lo
                        row[f"averted_{mkey}_share_hi95"] = sh_hi
                    lists_k[lname] = l_entry
                    curve_rows.append(row)

                # L6_random
                r_entry: dict[str, Any] = {}
                r_row = {
                    "scenario": "B_protection",
                    "failure_model": model_name,
                    "origin_scope": sc,
                    "destination": dname,
                    "list_name": "L6_random",
                    "k": k,
                    "k_pct": round(100.0 * k / E, 4),
                }
                if dname in primary_dests:
                    p_rand_means = rand_full_res[k][sc][dname]
                    u_means = u_mat.mean(axis=0)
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
                    p_mat_r = rand_paired_he[k][sc]
                    a_mat_r = np.maximum(u_mat - p_mat_r, 0.0)
                    r_entry["method"] = f"paired_1to1_{N_MC_B}_random_lists_x_{N_MC_B}_mc_runs"
                    for j, mkey in enumerate(SCEN_B_METRICS):
                        u_arr = u_mat[:, j]
                        a_arr = a_mat_r[:, j]
                        sh_pt, sh_lo, sh_hi = w3.bootstrap_share_ci(a_arr, u_arr, boot_idx)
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

                # Paired CRN comparisons
                paired_k: dict[str, Any] = {}
                for la, lb in PAIRED_PAIRS:
                    av_a = np.maximum(u_mat - prot[k][la][sc][dname], 0.0)
                    av_b = np.maximum(u_mat - prot[k][lb][sc][dname], 0.0)
                    paired_k[f"{la}_vs_{lb}"] = {
                        mkey: w3.paired_comparison_stats(av_a[:, j], av_b[:, j], u_mat[:, j], boot_idx)
                        for j, mkey in enumerate(SCEN_B_METRICS)
                    }

                by_k[str(k)] = {"lists": lists_k, "paired_comparisons": paired_k}

            model_out["scopes"][sc][dname] = {
                "unprotected_expected_loss": unprot_summary,
                "by_k": by_k,
            }

        # --- Combined destination: exact mean of hospital & fire ---
        uh_mat = unprot[sc]["hospital"]
        uf_mat = unprot[sc]["fire"]
        unprot_comb: dict[str, Any] = {}
        for j, mkey in enumerate(SCEN_B_METRICS):
            c_arr = 0.5 * (uh_mat[:, j] + uf_mat[:, j])
            c_b = c_arr[boot_idx].mean(axis=1)
            unprot_comb[mkey] = {
                "mean": float(c_arr.mean()),
                "sd": float(c_arr.std(ddof=1)),
                "ci_lo": float(np.percentile(c_b, 2.5)),
                "ci_hi": float(np.percentile(c_b, 97.5)),
            }

        by_k_comb: dict[str, Any] = {}
        for k in ks:
            lists_k_c: dict[str, Any] = {}
            for lname in LIST_ORDER:
                ph_mat = prot[k][lname][sc]["hospital"]
                pf_mat = prot[k][lname][sc]["fire"]
                ah_mat = np.maximum(uh_mat - ph_mat, 0.0)
                af_mat = np.maximum(uf_mat - pf_mat, 0.0)
                l_entry_c: dict[str, Any] = {}
                row_c = {
                    "scenario": "B_protection",
                    "failure_model": model_name,
                    "origin_scope": sc,
                    "destination": "combined",
                    "list_name": lname,
                    "k": k,
                    "k_pct": round(100.0 * k / E, 4),
                }
                for j, mkey in enumerate(SCEN_B_METRICS):
                    sh_pt, sh_lo, sh_hi = bootstrap_combined_share_ci(
                        ah_mat[:, j], uh_mat[:, j], af_mat[:, j], uf_mat[:, j], boot_idx
                    )
                    u_c = 0.5 * (uh_mat[:, j] + uf_mat[:, j])
                    p_c = 0.5 * (ph_mat[:, j] + pf_mat[:, j])
                    a_c = 0.5 * (ah_mat[:, j] + af_mat[:, j])
                    a_cb = a_c[boot_idx].mean(axis=1)
                    l_entry_c[mkey] = {
                        "unprotected_mean": float(u_c.mean()),
                        "protected_mean": float(p_c.mean()),
                        "averted_mean": float(a_c.mean()),
                        "averted_ci_lo": float(np.percentile(a_cb, 2.5)),
                        "averted_ci_hi": float(np.percentile(a_cb, 97.5)),
                        "share_averted_pct": sh_pt,
                        "share_averted_ci_lo": sh_lo,
                        "share_averted_ci_hi": sh_hi,
                    }
                    row_c[f"unprot_{mkey}"] = float(u_c.mean())
                    row_c[f"averted_{mkey}"] = float(a_c.mean())
                    row_c[f"averted_{mkey}_share_pct"] = sh_pt
                    row_c[f"averted_{mkey}_share_lo95"] = sh_lo
                    row_c[f"averted_{mkey}_share_hi95"] = sh_hi
                lists_k_c[lname] = l_entry_c
                curve_rows.append(row_c)

            # Combined L6_random from exact paired nested random lists on hospital & fire.
            ph_rand = rand_full_res[k][sc]["hospital"]
            pf_rand = rand_full_res[k][sc]["fire"]
            uh_means = uh_mat.mean(axis=0)
            uf_means = uf_mat.mean(axis=0)
            ah_rand = np.maximum(uh_means[None, :] - ph_rand, 0.0)
            af_rand = np.maximum(uf_means[None, :] - pf_rand, 0.0)
            r_entry_c: dict[str, Any] = {
                "method": f"nested_{N_RAND_B_FULL}_random_lists_x_{N_MC_B}_mc_runs_mean_hosp_fire",
            }
            r_row_c = {
                "scenario": "B_protection",
                "failure_model": model_name,
                "origin_scope": sc,
                "destination": "combined",
                "list_name": "L6_random",
                "k": k,
                "k_pct": round(100.0 * k / E, 4),
            }
            for j, mkey in enumerate(SCEN_B_METRICS):
                sh_h = 100.0 * ah_rand[:, j] / uh_means[j] if uh_means[j] > 1e-12 else 0.0
                sh_f = 100.0 * af_rand[:, j] / uf_means[j] if uf_means[j] > 1e-12 else 0.0
                sh_c = 0.5 * (sh_h + sh_f)
                am_c = 0.5 * (ah_rand[:, j] + af_rand[:, j])
                um_c = 0.5 * float(uh_means[j] + uf_means[j])
                r_entry_c[mkey] = {
                    "unprotected_mean": um_c,
                    "protected_mean": float(0.5 * (ph_rand[:, j].mean() + pf_rand[:, j].mean())),
                    "averted_mean": float(am_c.mean()),
                    "averted_p025": float(np.percentile(am_c, 2.5)),
                    "averted_p975": float(np.percentile(am_c, 97.5)),
                    "share_averted_pct": float(sh_c.mean()),
                    "share_averted_p025": float(np.percentile(sh_c, 2.5)),
                    "share_averted_p975": float(np.percentile(sh_c, 97.5)),
                }
                r_row_c[f"unprot_{mkey}"] = um_c
                r_row_c[f"averted_{mkey}"] = float(am_c.mean())
                r_row_c[f"averted_{mkey}_share_pct"] = float(sh_c.mean())
                r_row_c[f"averted_{mkey}_share_lo95"] = float(np.percentile(sh_c, 2.5))
                r_row_c[f"averted_{mkey}_share_hi95"] = float(np.percentile(sh_c, 97.5))
            lists_k_c["L6_random"] = r_entry_c
            curve_rows.append(r_row_c)

            # Combined paired CRN comparisons.
            paired_k_c: dict[str, Any] = {}
            for la, lb in PAIRED_PAIRS:
                av_a_h = np.maximum(uh_mat - prot[k][la][sc]["hospital"], 0.0)
                av_b_h = np.maximum(uh_mat - prot[k][lb][sc]["hospital"], 0.0)
                av_a_f = np.maximum(uf_mat - prot[k][la][sc]["fire"], 0.0)
                av_b_f = np.maximum(uf_mat - prot[k][lb][sc]["fire"], 0.0)
                paired_k_c[f"{la}_vs_{lb}"] = {
                    mkey: paired_combined_comparison_stats(
                        av_a_h[:, j], av_b_h[:, j], uh_mat[:, j],
                        av_a_f[:, j], av_b_f[:, j], uf_mat[:, j],
                        boot_idx,
                    )
                    for j, mkey in enumerate(SCEN_B_METRICS)
                }

            by_k_comb[str(k)] = {"lists": lists_k_c, "paired_comparisons": paired_k_c}

        model_out["scopes"][sc]["combined"] = {
            "definition": "Equal-weight mean of hospital and fire share-averted (%) / raw losses.",
            "unprotected_expected_loss": unprot_comb,
            "by_k": by_k_comb,
        }

    print(f"  Scenario B [{model_name}] total time: {time.perf_counter() - t0:.1f} s")
    return model_out, curve_rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    OUT_REV2.mkdir(parents=True, exist_ok=True)
    print("=== Task W4 (rev2) -- Robust emergency-accessibility test v2 ===")

    # 1. Load canonical Phase 1/2/2b/W2 street data and verify exact alignment.
    strs = pd.read_csv(OUT / "ph1_streets.csv")
    ph2 = pd.read_csv(OUT / "ph2_streets_quadrants.csv")
    fam = pd.read_csv(OUT / "ph2b_streets_families.csv")
    haz = pd.read_csv(W2_HAZARD_CSV)
    gdf_str = gpd.read_file(OUT / "ph1_layers.gpkg", layer="streets")
    gdf_str = gdf_str.set_index("OBJECTID").loc[strs["OBJECTID"]].reset_index()

    assert len(strs) == len(ph2) == len(fam) == len(haz) == len(gdf_str) == 11772
    assert (strs["OBJECTID"].to_numpy() == ph2["OBJECTID"].to_numpy()).all()
    assert (strs["OBJECTID"].to_numpy() == fam["OBJECTID"].to_numpy()).all()
    assert (strs["OBJECTID"].to_numpy() == haz["OBJECTID"].to_numpy()).all()
    assert (strs["OBJECTID"].to_numpy() == gdf_str["OBJECTID"].to_numpy()).all()

    E = len(strs)
    ks = sorted(set(FIXED_KS + [int(round(p / 100.0 * E)) for p in PCT_KS]))
    print(f"  Streets (Konak failable/listable): {E:,} | Budgets k: {ks}")

    # Load Konak district buildings & mahalle + W4 facilities.
    bina, _, mahalle, _ = common.load_district()
    assert FACILITIES_GPKG.exists(), f"Missing {FACILITIES_GPKG}; run w4_fetch_facilities.py first."
    fac_gdf = gpd.read_file(FACILITIES_GPKG, layer="facilities")
    if fac_gdf.crs != gdf_str.crs:
        fac_gdf = fac_gdf.to_crs(gdf_str.crs)
    fac_summary = json.loads(FACILITIES_SUMMARY_JSON.read_text(encoding="utf-8")) if FACILITIES_SUMMARY_JSON.exists() else {}

    # 2. Build Konak-only LCC (without extension) AND Extended LCC (+3 km buffer).
    graph_konak = w3.build_lcc_graph(gdf_str.geometry.values)
    graph_ext = build_extended_lcc_graph(gdf_str, mahalle)
    verify_extended_csr_equivalence(graph_ext)
    print(
        f"  Konak-only LCC: N={graph_konak['N_lcc']:,} | Extended LCC (+3 km): N={graph_ext['N_lcc']:,} "
        f"(+{graph_ext['N_buf_new_nodes']:,} buffer nodes, +{graph_ext['n_buf_edges_in_lcc']:,} buffer edges in LCC, "
        f"{graph_ext['n_boundary_endpoints_snapped']} endpoints snapped <= {SNAP_TOL_M:.1f} m onto "
        f"{graph_ext['n_boundary_konak_nodes_connected']} Konak nodes, {graph_ext['n_boundary_buffer_edges']} boundary edges)"
    )

    # 3. Snap origins & destinations.
    origins_ext, origins_konak, dests_ext, extra = snap_origins_and_destinations(
        graph_ext, graph_konak, bina, fac_gdf
    )
    od_meta = extra["meta"]
    dests_konak_base = extra["konak_baseline_dests"]
    print(
        f"  Facilities (Konak + 3km): hospital={od_meta['destinations']['hospital']['n_features']} "
        f"(Konak={od_meta['destinations']['hospital']['in_konak']}, buf={od_meta['destinations']['hospital']['in_buffer_3km']}; "
        f"emergency=yes: {od_meta['destinations']['hospital_emergency']['n_features']}), "
        f"fire={od_meta['destinations']['fire']['n_features']} "
        f"(Konak={od_meta['destinations']['fire']['in_konak']}, buf={od_meta['destinations']['fire']['in_buffer_3km']})"
    )

    # 4. Baseline intact-network distances: WITH extension vs WITHOUT extension.
    base_d0_ext: dict[str, np.ndarray] = {}
    base_stats_ext: dict[str, dict[str, dict[str, float]]] = {sc: {} for sc in origins_ext}
    for dname, dinfo in dests_ext.items():
        d0 = dijkstra(graph_ext["A0"], directed=False, indices=dinfo["nodes"], min_only=True)
        base_d0_ext[dname] = d0
        for sc, orig in origins_ext.items():
            base_stats_ext[sc][dname] = w3.compute_baseline_stats(d0, orig["node_pop"], orig["total_pop"])
        bs = base_stats_ext["district"][dname]
        print(
            f"  Baseline WITH ext    [{dname:18s}]: mean={bs['pop_weighted_mean_m']:7.1f} m, "
            f">2km={bs['pop_share_gt2km_pct']:5.2f}%, >3km={bs['pop_share_gt3km_pct']:5.2f}%"
        )

    base_stats_no_ext: dict[str, dict[str, dict[str, float]]] = {sc: {} for sc in origins_konak}
    for dname, dinfo in dests_konak_base.items():
        d0 = dijkstra(graph_konak["A0"], directed=False, indices=dinfo["nodes"], min_only=True)
        for sc, orig in origins_konak.items():
            base_stats_no_ext[sc][dname] = w3.compute_baseline_stats(d0, orig["node_pop"], orig["total_pop"])
        bs = base_stats_no_ext["district"][dname]
        print(
            f"  Baseline WITHOUT ext [{dname:29s}]: mean={bs['pop_weighted_mean_m']:7.1f} m, "
            f">2km={bs['pop_share_gt2km_pct']:5.2f}%, >3km={bs['pop_share_gt3km_pct']:5.2f}%"
        )

    # 5. Calibrate Scenario B failure models (10% expected closures among Konak streets).
    pv = ph2["pv"].to_numpy(dtype=float)
    H = haz["H"].to_numpy(dtype=int)
    ls = haz["landslide_flag"].to_numpy(dtype=int)

    # B_ke: linear in pv (identical to W3).
    c_ke = EXPECTED_FAIL_RATE / float(pv.mean())
    p_ke = c_ke * pv

    # B_haz: ground-condition only (1:2:4 for H=1,2,3; x2 if landslide_flag==1).
    r_haz = np.array([HAZ_WEIGHT_MAP[int(h)] for h in H], dtype=np.float64) * np.where(ls == 1, LANDSLIDE_MULT, 1.0)
    c_haz = EXPECTED_FAIL_RATE / float(r_haz.mean())
    p_haz = c_haz * r_haz

    # B_mix: geometric mean sqrt(p_ke * p_haz), renormalised to mean=0.10.
    r_mix = np.sqrt(p_ke * p_haz)
    c_mix = EXPECTED_FAIL_RATE / float(r_mix.mean())
    p_mix = c_mix * r_mix

    p_models = {"B_ke": p_ke, "B_haz": p_haz, "B_mix": p_mix}
    for mname, pm in p_models.items():
        assert abs(float(pm.mean()) - EXPECTED_FAIL_RATE) < 1e-12, f"{mname} mean calibration error"
        assert float(pm.max()) <= 1.0 and float(pm.min()) > 0.0, f"{mname} out of (0,1]"
        print(f"  Failure model [{mname:5s}]: mean={pm.mean():.6f}, min={pm.min():.6f}, max={pm.max():.6f}")

    # 6. Build priority lists L1..L9 and diagnostics.
    lists, list_diag = build_w4_priority_lists(strs, ph2, fam, haz, graph_ext, ks, p_models)

    # 7. Deterministic RNG stream.
    rng = np.random.default_rng(SEED)

    # 8. Scenario A (deterministic removal on extended graph).
    t_a = time.perf_counter()
    print("  Running Scenario A (deterministic removal + 200 random draws on extended graph) ...")
    res_a, curves_a = run_scenario_a_ext(
        graph_ext, lists, ks, origins_ext, dests_ext, base_d0_ext, base_stats_ext, rng
    )
    print(f"  Scenario A done in {time.perf_counter() - t_a:.1f} s")

    # 9. Scenario B across all three failure models (B_ke, B_haz, B_mix).
    res_b_models: dict[str, Any] = {}
    curves_b_all: list[dict[str, Any]] = []
    for mname in ("B_ke", "B_haz", "B_mix"):
        print(f"  Running Scenario B [{mname}] (M={N_MC_B} CRN runs, {len(LIST_ORDER)} lists + {N_RAND_B_FULL}x{N_MC_B} random) ...")
        res_m, curves_m = run_scenario_b_model_ext(
            model_name=mname,
            p_fail=p_models[mname],
            graph=graph_ext,
            lists=lists,
            ks=ks,
            origins=origins_ext,
            dests=dests_ext,
            base_d0=base_d0_ext,
            base_stats=base_stats_ext,
            rng=rng,
        )
        res_b_models[mname] = res_m
        curves_b_all.extend(curves_m)

    # 10. Write w4_curves.csv (deterministic, no timestamps).
    curves_df = pd.DataFrame(curves_a + curves_b_all)
    for c in curves_df.select_dtypes(include=[np.floating]).columns:
        curves_df[c] = curves_df[c].round(6)
    curves_path = OUT_REV2 / "w4_curves.csv"
    curves_df.to_csv(curves_path, index=False, encoding="utf-8")

    # 11. Assemble and write w4_results.json (deterministic, no timestamps).
    results = {
        "metadata": {
            "task": "W4_emergency_accessibility_v2",
            "seed": SEED,
            "k_values": ks,
            "k_pct_of_streets": {str(k): round(100.0 * k / E, 4) for k in ks},
            "buffer_m": BUFFER_M,
            "snap_tolerance_m": SNAP_TOL_M,
            "n_rand_scenario_a": N_RAND_A,
            "n_mc_scenario_b": N_MC_B,
            "n_rand_scenario_b_primary_nested": N_RAND_B_FULL,
            "n_bootstrap_ci": N_BOOT,
            "expected_fail_rate_scenario_b": EXPECTED_FAIL_RATE,
            "failure_models": {
                "B_ke": {
                    "formula": "p_e = c_ke * pv_e (linear in KE_ni vulnerability percentile, as in W3)",
                    "scale_factor": c_ke,
                    "shares_input_with_ke_ni": True,
                },
                "B_haz": {
                    "formula": "r_e = {1:1, 2:2, 3:4}[H_e] * (2 if landslide_flag_e==1 else 1); p_e = c_haz * r_e",
                    "scale_factor": c_haz,
                    "unique_probs": sorted(float(v) for v in np.unique(np.round(p_haz, 8))),
                    "shares_input_with_ke_ni": False,
                    "shares_input_with_centrality": False,
                },
                "B_mix": {
                    "formula": "r_e = sqrt(p_ke_e * p_haz_e); p_e = c_mix * r_e (geometric mean renormalised to 10%)",
                    "scale_factor": c_mix,
                    "shares_input_with_ke_ni": True,
                },
            },
            "d_cap_m": D_CAP_M,
            "eff_offset_m": EFF_OFFSET_M,
            "direction_contract": "Classes 1..5 with 5=least vulnerable; higher KE_ni=more resilient; pv=rank(-KE_ni)/E higher=more vulnerable; H in {1,2,3} higher=worse ground hazard.",
            "versions": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": __import__("scipy").__version__,
                "geopandas": gpd.__version__,
            },
        },
        "facilities_fetch_summary": fac_summary,
        "network_and_data": {
            "graph_konak_only": {
                "n_streets": graph_konak["E_total"],
                "n_nodes_total": graph_konak["N_total"],
                "n_nodes_lcc": graph_konak["N_lcc"],
                "n_components": graph_konak["n_components"],
            },
            "graph_extended_3km": {
                "n_konak_streets_failable": graph_ext["E_konak"],
                "n_konak_nodes_total": graph_ext["N_konak_total"],
                "n_buf_new_nodes": graph_ext["N_buf_new_nodes"],
                "n_nodes_total": graph_ext["N_total"],
                "n_nodes_lcc": graph_ext["N_lcc"],
                "n_components": graph_ext["n_components"],
                "n_konak_nodes_in_lcc": graph_ext["n_konak_nodes_in_lcc"],
                "n_konak_non_lcc_edges": graph_ext["n_konak_non_lcc_edges"],
                "n_konak_selfloops": graph_ext["n_konak_selfloops"],
                "n_roads_bbox_loaded": graph_ext["n_roads_bbox_loaded"],
                "n_roads_in_3km_buffer": graph_ext["n_roads_in_3km_buffer"],
                "n_roads_matched_konak": graph_ext["n_roads_matched_konak"],
                "n_buf_edges_added": graph_ext["n_buf_edges_added"],
                "n_buf_edges_in_lcc": graph_ext["n_buf_edges_in_lcc"],
                "n_buf_selfloops_skipped": graph_ext["n_buf_selfloops_skipped"],
                "snap_tolerance_m": graph_ext["snap_tolerance_m"],
                "n_boundary_endpoints_snapped": graph_ext["n_boundary_endpoints_snapped"],
                "n_boundary_konak_nodes_connected": graph_ext["n_boundary_konak_nodes_connected"],
                "n_boundary_buffer_edges": graph_ext["n_boundary_buffer_edges"],
                "n_single_konak_pairs": graph_ext["n_single_konak_pairs"],
                "n_multi_konak_or_mixed_pairs": graph_ext["n_multi_konak_or_mixed_pairs"],
                "n_permanent_buf_pairs": graph_ext["n_permanent_buf_pairs"],
            },
            "origins": od_meta["origins"],
            "destinations": od_meta["destinations"],
            "baseline_with_extension": base_stats_ext,
            "baseline_without_extension": base_stats_no_ext,
        },
        "priority_lists": list_diag,
        "scenario_a": res_a,
        "scenario_b": res_b_models,
    }

    results_path = OUT_REV2 / "w4_results.json"
    common.write_json(w3._round_obj(results), results_path)

    elapsed = time.perf_counter() - t0
    print(f"\n=== W4 complete in {elapsed:.1f} s ({elapsed / 60.0:.2f} min) ===")
    print(f"  Wrote: {results_path}")
    print(f"  Wrote: {curves_path} ({len(curves_df)} rows)")
    _print_headlines(results, ks)


def _print_headlines(results: dict[str, Any], ks: list[int]) -> None:
    for mname in ("B_ke", "B_haz", "B_mix"):
        print(f"\n=== Scenario B [{mname}] (District, % capped-10km loss averted) ===")
        for dname in ("hospital", "fire", "combined"):
            print(f"  -- {dname} --")
            bk = results["scenario_b"][mname]["scopes"]["district"][dname]["by_k"]
            for k in ks:
                ld = bk[str(k)]["lists"]
                pc = bk[str(k)]["paired_comparisons"]
                vals = {ln: ld[ln]["capped10km_loss_m"]["share_averted_pct"] for ln in LIST_ORDER}
                winner = max(vals, key=vals.get)
                l6 = ld["L6_random"]["capped10km_loss_m"]["share_averted_pct"]
                c12 = pc["L1_twoaxis_vs_L2_composite"]["capped10km_loss_m"]
                c71 = pc["L7_haz_ca_vs_L1_twoaxis"]["capped10km_loss_m"]
                c82 = pc["L8_threeaxis_comp_vs_L2_composite"]["capped10km_loss_m"]
                c91 = pc["L9_consensus_ca_vs_L1_twoaxis"]["capped10km_loss_m"]
                print(
                    f"    k={k:4d} [win={winner:17s} {vals[winner]:5.2f}%] "
                    f"L1={vals['L1_twoaxis']:5.2f} L2={vals['L2_composite']:5.2f} "
                    f"L4={vals['L4_vuln']:5.2f} L7={vals['L7_haz_ca']:5.2f} "
                    f"L8={vals['L8_threeaxis_comp']:5.2f} L9={vals['L9_consensus_ca']:5.2f} "
                    f"L6={l6:5.2f} | "
                    f"L1-L2={c12['delta_share_pp']:+.2f} "
                    f"L7-L1={c71['delta_share_pp']:+.2f} "
                    f"L8-L2={c82['delta_share_pp']:+.2f} "
                    f"L9-L1={c91['delta_share_pp']:+.2f}"
                )


if __name__ == "__main__":
    main()
