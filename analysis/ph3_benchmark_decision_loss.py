"""Phase 3 -- consequence benchmark, link criticality, decision loss (T03).

Reads the Phase 1/2 outputs and the raw Konak building layer and produces:

Part A  -- street-level blockage proxy (buildings in a 15 m buffer, H/W ratio).
Part B  -- link criticality (lc_dist, lc_cut, bridge) on the street network,
           computed with a shortest-path-tree algorithm, parallelised over a
           fixed sample of 80 origin nodes.
Part C  -- benchmark classification (pHW, pLC, Sb), 2x2 agreement against the
           KE quadrant screen (two variants: ``KE_ni`` and ``KE_ni_no_A3_B1``).
Part D  -- decision loss (RQ5): capture/precision of four ranking strategies
           against the benchmark-critical set, neighbourhood-block bootstrap,
           and composite-vs-two-axis ranking disagreement.

Run with::

    python scripts/ph3_benchmark_decision_loss.py

Determinism: every random component is seeded from ``p03_common.SEED`` and the
written CSVs/JSON contain no timestamps. No input file is modified. The only
files created are those listed under "Deliverables" in the T03 specification.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.stats import rankdata

import p03_common as common
from p03_common import (
    KONAK_GPKG,
    OUT,
    SEED,
    dimension_composite,
    load_weights,
    weighted_mean_available,
    write_json,
)

DOCS = common.DOCS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
INF = 1e12                # very large finite weight used as a stand-in for "removed"
CUT_THRESHOLD = 1e11      # distances >= this are treated as unreachable
BUFFER_M = 15.0           # street buffer radius for the blockage proxy
N_ORIGINS = 80            # |S|, fixed random sample of origin nodes
N_WORKERS = 5             # ProcessPoolExecutor workers
NODE_GRID = 0.5           # node-key quantisation (metres)
B_BOOT = 1000             # neighbourhood-block bootstrap replicates
QS = [5, 10, 20]          # benchmark-critical quantiles (%)
PRIMARY_Q = 10
KS = list(range(25, 501, 25))   # decision-loss budgets
BOOT_KS = [100, 250, 500]        # bootstrap / headline budgets
TOPKS = [250, 500, 1000]         # agreement top-k overlaps
STRATEGIES = ["s1", "s2", "s3", "s4", "s0"]

DIM_A_NO = ["A2", "A4", "A5", "A7"]          # A without A3 (storey count)
DIM_B_NO = ["B2", "B3", "B4", "B5", "B6"]    # B without B1 (carriageway class)

QUAD_CA = "Critical Axis"


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------
def _r6(x):
    """Round a scalar to 6 decimals (or return NaN)."""
    if x is None:
        return float("nan")
    x = float(x)
    if np.isnan(x) or np.isinf(x):
        return float("nan")
    return round(x, 6)


def _pct_rank(x: np.ndarray) -> np.ndarray:
    """Average percentile rank over the non-NaN entries, NaN elsewhere."""
    x = np.asarray(x, dtype=float)
    valid = ~np.isnan(x)
    out = np.full(len(x), np.nan)
    if int(valid.sum()) > 0:
        out[valid] = rankdata(x[valid], method="average") / int(valid.sum())
    return out


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rho on pairwise-complete observations (rankdata + Pearson)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = ~np.isnan(x) & ~np.isnan(y)
    if int(mask.sum()) < 2:
        return float("nan")
    rx = rankdata(x[mask], method="average")
    ry = rankdata(y[mask], method="average")
    return float(np.corrcoef(rx, ry)[0, 1])


def _cohens_kappa_binary(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa for two binary labelings."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    n = len(a)
    if n == 0:
        return float("nan")
    n11 = int((a & b).sum())
    n10 = int((a & ~b).sum())
    n01 = int((~a & b).sum())
    n00 = int((~a & ~b).sum())
    po = (n11 + n00) / n
    pe = ((n11 + n10) * (n11 + n01) + (n01 + n00) * (n10 + n00)) / (n * n)
    if abs(1.0 - pe) < 1e-15:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def _aggregate_to_streets(M: sparse.csr_matrix, bld_a: np.ndarray) -> np.ndarray:
    """Membership-weighted mean of building A_ni per street, ignoring NaN."""
    bld_a = np.asarray(bld_a, dtype=float)
    valid = ~np.isnan(bld_a)
    num = np.asarray(M @ np.where(valid, bld_a, 0.0)).ravel()
    den = np.asarray(M @ valid.astype(float)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)


# ---------------------------------------------------------------------------
# Link criticality -- core (shared by selftest, sequential and parallel paths)
# ---------------------------------------------------------------------------
def _criticality_sequential(adj: sparse.csr_matrix, pair_owner: dict, pair_next: dict,
                            origins, E: int):
    """Tree-based link criticality for a list of origin nodes.

    Returns ``(lc_dist, lc_cut, on_tree)``: raw sums over the supplied origins
    (not divided by |origins|); ``on_tree`` marks owner edges that appeared on at
    least one sampled shortest-path tree.
    """
    N = adj.shape[0]
    flat = {}
    for r in range(N):
        for j in range(adj.indptr[r], adj.indptr[r + 1]):
            flat[(r, int(adj.indices[j]))] = j
    data = adj.data
    lc_dist = np.zeros(E, dtype=float)
    lc_cut = np.zeros(E, dtype=float)
    on_tree = np.zeros(E, dtype=bool)
    for s in origins:
        s = int(s)
        dist, pred = dijkstra(adj, directed=False, indices=s, return_predecessors=True)
        dG = np.asarray(dist, dtype=float)
        for t in range(N):
            p = int(pred[t])
            if p == -9999 or t == s:
                continue
            a, b = (p, t) if p < t else (t, p)
            o = pair_owner.get((a, b), -1)
            if o < 0:
                continue
            wnext = pair_next[(a, b)]
            ja = flat[(a, b)]
            jb = flat[(b, a)]
            oa = data[ja]
            ob = data[jb]
            data[ja] = wnext
            data[jb] = wnext
            dprime = np.asarray(dijkstra(adj, directed=False, indices=s), dtype=float)
            data[ja] = oa
            data[jb] = ob
            reach = dprime < CUT_THRESHOLD
            n_cut = float((~reach).sum())
            inc = float(np.maximum(dprime[reach] - dG[reach], 0.0).sum())
            lc_dist[o] += inc
            lc_cut[o] += n_cut
            on_tree[o] = True
    return lc_dist, lc_cut, on_tree


# --- module-level globals used by the ProcessPoolExecutor workers ----------
_W = None


def _worker_init(adj_data, adj_indices, adj_indptr, N, flat, pair_owner, pair_next, E):
    global _W
    _W = {
        "data": adj_data, "indices": adj_indices, "indptr": adj_indptr, "N": N,
        "flat": flat, "pair_owner": pair_owner, "pair_next": pair_next, "E": E,
    }


def _worker_origin(origin):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra as _dij
    w = _W
    data = w["data"]
    indices = w["indices"]
    indptr = w["indptr"]
    N = w["N"]
    flat = w["flat"]
    po = w["pair_owner"]
    pn = w["pair_next"]
    E = w["E"]
    adj = csr_matrix((data, indices, indptr), shape=(N, N))
    dist, pred = _dij(adj, directed=False, indices=int(origin), return_predecessors=True)
    dG = np.asarray(dist, dtype=float)
    lc_dist = np.zeros(E, dtype=float)
    lc_cut = np.zeros(E, dtype=float)
    on_tree = np.zeros(E, dtype=bool)
    for t in range(N):
        p = int(pred[t])
        if p == -9999 or t == int(origin):
            continue
        a, b = (p, t) if p < t else (t, p)
        o = po.get((a, b), -1)
        if o < 0:
            continue
        wnext = pn[(a, b)]
        ja = flat[(a, b)]
        jb = flat[(b, a)]
        oa = data[ja]
        ob = data[jb]
        data[ja] = wnext
        data[jb] = wnext
        dprime = np.asarray(_dij(adj, directed=False, indices=int(origin)), dtype=float)
        data[ja] = oa
        data[jb] = ob
        reach = dprime < CUT_THRESHOLD
        n_cut = float((~reach).sum())
        inc = float(np.maximum(dprime[reach] - dG[reach], 0.0).sum())
        lc_dist[o] += inc
        lc_cut[o] += n_cut
        on_tree[o] = True
    return lc_dist, lc_cut, on_tree


# ---------------------------------------------------------------------------
# Selftest (mandatory)
# ---------------------------------------------------------------------------
def _heap_dijkstra(adj_list, s, remove_edge=-1):
    """Explicit heap Dijkstra on an adjacency list (independent of scipy)."""
    import heapq
    N = len(adj_list)
    dist = [float("inf")] * N
    dist[s] = 0.0
    pq = [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for (v, w, i) in adj_list[u]:
            if i == remove_edge:
                continue
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return np.array(dist)


def selftest() -> None:
    """Validate the tree-based criticality routine against a naive brute force."""
    rng = np.random.default_rng(12345)
    N = 40
    target_E = 70
    edges = []
    for v in range(1, N):
        u = int(rng.integers(0, v))
        w = float(rng.uniform(0.5, 5.0))
        edges.append((u, v, w))
    existing = {(min(u, v), max(u, v)) for u, v, w in edges}
    while len(edges) < target_E:
        u = int(rng.integers(0, N))
        v = int(rng.integers(0, N))
        if u == v:
            continue
        key = (min(u, v), max(u, v))
        if key in existing:
            continue
        existing.add(key)
        w = float(rng.uniform(0.5, 5.0))
        edges.append((u, v, w))
    E = len(edges)

    adj_list = [[] for _ in range(N)]
    for i, (u, v, w) in enumerate(edges):
        adj_list[u].append((v, w, i))
        adj_list[v].append((u, w, i))

    # Ground-truth distances from every origin.
    D = np.array([_heap_dijkstra(adj_list, s) for s in range(N)])

    # Naive criticality (remove edge, Dijkstra from every node).
    naive_dist = np.zeros(E)
    naive_cut = np.zeros(E)
    for e in range(E):
        for s in range(N):
            De = _heap_dijkstra(adj_list, s, remove_edge=e)
            reach = De < float("inf")
            naive_cut[e] += float((~reach).sum())
            naive_dist[e] += float(np.maximum(De[reach] - D[s][reach], 0.0).sum())

    # Efficient routine (all nodes as origins, one edge per group).
    rows, cols, data = [], [], []
    pair_owner, pair_next = {}, {}
    for i, (u, v, w) in enumerate(edges):
        a, b = (u, v) if u < v else (v, u)
        rows += [a, b]
        cols += [b, a]
        data += [w, w]
        pair_owner[(a, b)] = i
        pair_next[(a, b)] = INF
    adj = sparse.csr_matrix((data, (rows, cols)), shape=(N, N))
    adj.sum_duplicates()
    adj.sort_indices()
    eff_dist, eff_cut, _ = _criticality_sequential(
        adj, pair_owner, pair_next, list(range(N)), E
    )

    assert np.allclose(eff_dist, naive_dist, atol=1e-9), \
        f"selftest lc_dist mismatch: max|diff| = {np.abs(eff_dist - naive_dist).max()}"
    assert np.allclose(eff_cut, naive_cut, atol=1e-9), \
        f"selftest lc_cut mismatch: max|diff| = {np.abs(eff_cut - naive_cut).max()}"
    print("  selftest passed: efficient vs naive agree within 1e-9")


# ---------------------------------------------------------------------------
# Part A -- blockage proxy (street level)
# ---------------------------------------------------------------------------
def part_a(strs: pd.DataFrame, street_geoms):
    """Buildings intersecting a 15 m buffer of each street -> H/W ratio."""
    import geopandas as gpd
    from shapely import STRtree, buffer

    bina = gpd.read_file(KONAK_GPKG, layer="bina")
    bina_geom = bina.geometry.values
    bina_h = bina["yukseklik_m"].to_numpy(dtype=float)

    tree = STRtree(bina_geom)
    buffers = buffer(np.asarray(street_geoms, dtype=object), BUFFER_M)
    idx, bld_idx = tree.query(buffers, predicate="intersects")

    n = len(strs)
    n_bld = np.bincount(idx, minlength=n)
    hsum = np.zeros(n)
    np.add.at(hsum, idx, bina_h[bld_idx])
    hmax = np.full(n, -np.inf)
    np.maximum.at(hmax, idx, bina_h[bld_idx])

    H_mean = np.where(n_bld > 0, hsum / np.where(n_bld > 0, n_bld, 1.0), np.nan)
    H_max = np.where(n_bld > 0, hmax, np.nan)

    W = strs["yol_genislik_m"].to_numpy(dtype=float)
    W_missing = np.isnan(W) | (W == 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        HW = H_mean / W
        HW_max = H_max / W
    # missing W -> NaN (overrides any 0/NaN division result, incl. inf)
    HW = np.where(W_missing, np.nan, HW)
    HW_max = np.where(W_missing, np.nan, HW_max)
    # n_bld == 0 and W present -> HW = 0 (no blockage)
    HW = np.where((n_bld == 0) & (~W_missing), 0.0, HW)

    no_bld_15m = n_bld == 0

    res = {
        "ph3_n_missing_W": int(W_missing.sum()),
        "ph3_n_no_bld15m": int(no_bld_15m.sum()),
    }
    return dict(
        n_bld_15m=n_bld.astype(int),
        H_mean=H_mean,
        H_max=H_max,
        W=W,
        HW=HW,
        HW_max=HW_max,
        no_bld_15m=no_bld_15m,
    ), res


# ---------------------------------------------------------------------------
# Part B -- link criticality
# ---------------------------------------------------------------------------
def _build_graph(street_geoms):
    """Build the undirected street graph and the owner/next maps."""
    from shapely.geometry import MultiLineString
    from shapely.ops import linemerge

    E = len(street_geoms)
    is_selfloop = np.zeros(E, dtype=bool)
    n_still_multipart = 0

    def _node_key(coord):
        return (int(round(coord[0] / NODE_GRID)), int(round(coord[1] / NODE_GRID)))

    def _endpoints(gi):
        nonlocal n_still_multipart
        g0 = linemerge(gi) if isinstance(gi, MultiLineString) else gi
        if isinstance(g0, MultiLineString):
            first = list(g0.geoms[0].coords)[0]
            last = list(g0.geoms[-1].coords)[-1]
            n_still_multipart += 1
        else:
            coords = list(g0.coords)
            first = coords[0]
            last = coords[-1]
        return first, last

    node_ids = {}
    raw = []
    for i, gi in enumerate(street_geoms):
        first, last = _endpoints(gi)
        u = _node_key(first)
        v = _node_key(last)
        node_ids.setdefault(u, len(node_ids))
        node_ids.setdefault(v, len(node_ids))
        raw.append((u, v, float(gi.length)))
    N = len(node_ids)

    us = np.zeros(E, dtype=np.int64)
    vs = np.zeros(E, dtype=np.int64)
    from collections import defaultdict
    groups = defaultdict(list)
    for i, (u, v, w) in enumerate(raw):
        a = node_ids[u]
        b = node_ids[v]
        us[i] = a
        vs[i] = b
        if a == b:
            is_selfloop[i] = True
            continue
        key = (min(a, b), max(a, b))
        groups[key].append((i, w))

    # min-weight symmetric adjacency
    rows, cols, data = [], [], []
    for (a, b), lst in groups.items():
        wmin = min(w for _, w in lst)
        rows += [a, b]
        cols += [b, a]
        data += [wmin, wmin]
    adj = sparse.csr_matrix((data, (rows, cols)), shape=(N, N))
    adj.sum_duplicates()
    adj.sort_indices()

    # owner / next maps
    owner = {}
    nextw = {}
    for (a, b), lst in groups.items():
        srt = sorted(lst, key=lambda x: x[1])
        if len(srt) == 1:
            owner[(a, b)] = srt[0][0]
            nextw[(a, b)] = INF
        else:
            w0 = srt[0][1]
            w1 = srt[1][1]
            if w0 < w1:  # unique minimum
                owner[(a, b)] = srt[0][0]
                nextw[(a, b)] = w1
            else:        # tied minimum: no single removal changes the min
                owner[(a, b)] = -1
                nextw[(a, b)] = w0

    return dict(
        N=N, E=E, adj=adj, owner=owner, nextw=nextw,
        us=us, vs=vs, is_selfloop=is_selfloop, n_still_multipart=n_still_multipart,
    )


def part_b(strs: pd.DataFrame, street_geoms):
    """Compute lc_dist, lc_cut, bridge per street (parallelised)."""
    from concurrent.futures import ProcessPoolExecutor

    g = _build_graph(street_geoms)
    adj = g["adj"]
    N = g["N"]
    E = g["E"]
    us = g["us"]
    vs = g["vs"]
    is_selfloop = g["is_selfloop"]
    owner = g["owner"]
    nextw = g["nextw"]

    n_comp, labels = connected_components(adj, directed=False)
    _, counts = np.unique(labels, return_counts=True)
    lcc_label = int(np.argmax(counts))
    in_lcc_node = labels == lcc_label

    subidx = np.where(in_lcc_node)[0]
    remap = np.full(N, -1, dtype=np.int64)
    remap[subidx] = np.arange(len(subidx))
    A = adj[subidx][:, subidx].tocsr()
    A.sum_duplicates()
    A.sort_indices()
    N_lcc = A.shape[0]

    # group maps in LCC coordinates
    pair_owner = {}
    pair_next = {}
    for (a, b), o in owner.items():
        ra, rb = remap[a], remap[b]
        if ra == -1 or rb == -1:
            continue
        aa, bb = (ra, rb) if ra < rb else (rb, ra)
        pair_owner[(aa, bb)] = o
        pair_next[(aa, bb)] = nextw[(a, b)]

    # flat lookup for the LCC CSR
    flat = {}
    for r in range(N_lcc):
        for j in range(A.indptr[r], A.indptr[r + 1]):
            flat[(r, int(A.indices[j]))] = j

    # per-street LCC membership
    in_lcc = np.zeros(E, dtype=bool)
    for i in range(E):
        if is_selfloop[i]:
            in_lcc[i] = bool(in_lcc_node[us[i]])
        else:
            in_lcc[i] = bool(in_lcc_node[us[i]] and in_lcc_node[vs[i]])

    # sample origins
    rng = np.random.default_rng(SEED)
    S = rng.choice(N_lcc, size=N_ORIGINS, replace=False).tolist()

    # parallel computation
    print(f"  link criticality: {N_ORIGINS} origins x {N_lcc} nodes, {N_WORKERS} workers")
    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        initializer=_worker_init,
        initargs=(A.data, A.indices, A.indptr, N_lcc, flat, pair_owner, pair_next, E),
    ) as ex:
        lc_dist = np.zeros(E)
        lc_cut = np.zeros(E)
        on_tree = np.zeros(E, dtype=bool)
        for i, (d, c, ot) in enumerate(ex.map(_worker_origin, S)):
            lc_dist += d
            lc_cut += c
            on_tree |= ot
            if (i + 1) % 10 == 0:
                print(f"    progress: {i + 1}/{N_ORIGINS} origins")

    lc_dist /= N_ORIGINS
    lc_cut /= N_ORIGINS

    # finalise: self-loop -> 0; outside LCC -> NaN
    lc_dist = np.where(is_selfloop, 0.0, lc_dist)
    lc_cut = np.where(is_selfloop, 0.0, lc_cut)
    lc_dist = np.where(in_lcc, lc_dist, np.nan)
    lc_cut = np.where(in_lcc, lc_cut, np.nan)
    bridge = lc_cut > 0.0

    n_lcc_non_selfloop = int((in_lcc & ~is_selfloop).sum())
    share_not_on_tree = float(1.0 - on_tree.sum() / n_lcc_non_selfloop) \
        if n_lcc_non_selfloop else float("nan")

    res = {
        "ph3_graph_nodes": N,
        "ph3_graph_edges": E,
        "ph3_graph_components": int(n_comp),
        "n_str_outside_lcc": int((~in_lcc).sum()),
        "ph3_n_multipart_geometry": int(g["n_still_multipart"]),
        "ph3_sample_origins": N_ORIGINS,
        "share_edges_not_on_sampled_trees": share_not_on_tree,
        "n_bridges": int(bridge.sum()),
        "share_bridges_pct": float(100.0 * bridge.sum() / n_lcc_non_selfloop)
            if n_lcc_non_selfloop else float("nan"),
    }
    return dict(lc_dist=lc_dist, lc_cut=lc_cut, bridge=bridge), res


# ---------------------------------------------------------------------------
# Part C -- benchmark classification and agreement
# ---------------------------------------------------------------------------
def _compute_variant(strs: pd.DataFrame, bld: pd.DataFrame, M: sparse.csr_matrix) -> dict:
    """Recompute KE without A3 and B1, plus pv/composite/twoaxis/quadrant."""
    ahp, bwm = load_weights()

    bld_a_no = weighted_mean_available(bld, DIM_A_NO, bwm).to_numpy(dtype=float)
    str_a_no = _aggregate_to_streets(M, bld_a_no)
    str_b_no = weighted_mean_available(strs, DIM_B_NO, bwm).to_numpy(dtype=float)
    ke_no = dimension_composite(
        {"A": pd.Series(str_a_no), "B": pd.Series(str_b_no)},
        {"A": ahp["A"], "B": ahp["B"]},
    ).to_numpy(dtype=float)

    nach = strs["nach_800"].to_numpy(dtype=float)
    pv_no = _pct_rank(-ke_no)
    pi = _pct_rank(nach)
    composite_no = (pv_no + pi) / 2.0
    twoaxis_no = np.minimum(pv_no, pi)

    med_ke = float(np.median(ke_no))
    med_nach = float(np.median(nach))
    central = nach >= med_nach
    vuln = ke_no < med_ke
    quad_no = np.select(
        [central & vuln, central & ~vuln, ~central & vuln],
        ["Critical Axis", "Resilient Backbone", "Locally Vulnerable"],
        default="Secondary",
    )
    return dict(
        KE_ni_noA3B1=ke_no, pv_noA3B1=pv_no, composite_noA3B1=composite_no,
        twoaxis_noA3B1=twoaxis_no, quad_noA3B1=quad_no,
    )


def part_c(strs: pd.DataFrame, bld: pd.DataFrame, M: sparse.csr_matrix,
           ab: dict, lc: dict, ph2: pd.DataFrame):
    """Benchmark scores, agreement table, and the no-A3/B1 variant."""
    HW = ab["HW"]
    lc_dist = lc["lc_dist"]
    bridge = lc["bridge"]

    pHW = _pct_rank(HW)
    pLC = _pct_rank(lc_dist)
    pLC = np.where(bridge, 1.0, pLC)  # bridge rule: pLC = 1.0 (a rank rule)
    Sb = np.minimum(pHW, pLC)

    valid = ~np.isnan(HW) & ~np.isnan(lc_dist)
    n_valid = int(valid.sum())

    med_hw = float(np.nanmedian(HW))
    med_lc = float(np.nanmedian(lc_dist))
    bench_critical = (HW >= med_hw) & ((lc_dist >= med_lc) | bridge)

    # baseline columns from ph2
    quad_baseline = ph2["quad_baseline"].to_numpy()
    twoaxis_base = ph2["twoaxis"].to_numpy(dtype=float)
    composite_base = ph2["composite"].to_numpy(dtype=float)
    ke_base = ph2["KE_ni"].to_numpy(dtype=float)
    nach = ph2["nach_800"].to_numpy(dtype=float)

    var_no = _compute_variant(strs, bld, M)

    variants = {
        "ke": dict(
            ke=ke_base, twoaxis=twoaxis_base, composite=composite_base,
            ca_flag=(quad_baseline == QUAD_CA),
        ),
        "nomech": dict(
            ke=var_no["KE_ni_noA3B1"], twoaxis=var_no["twoaxis_noA3B1"],
            composite=var_no["composite_noA3B1"],
            ca_flag=(var_no["quad_noA3B1"] == QUAD_CA),
        ),
    }

    valid_idx = np.where(valid)[0]
    sb_v = Sb[valid_idx]
    order_sb = valid_idx[np.argsort(-sb_v, kind="stable")]

    rows = []
    res = {}
    for vname in ["ke", "nomech"]:
        v = variants[vname]
        ke = v["ke"]
        twoaxis = v["twoaxis"]
        ca_flag = v["ca_flag"]
        mv = valid & ~np.isnan(ke) & ~np.isnan(twoaxis)
        n_mv = int(mv.sum())

        kappa = _cohens_kappa_binary(bench_critical[mv], ca_flag[mv])
        agree = float((bench_critical[mv] == ca_flag[mv]).mean()) if n_mv else float("nan")
        rho_twoaxis_sb = _spearman(twoaxis[mv], Sb[mv])
        rho_ke_hw = _spearman(ke[mv], HW[mv])
        rho_ke_lc = _spearman(ke[mv], lc_dist[mv])

        mv_idx = np.where(mv)[0]
        order_two = mv_idx[np.argsort(-twoaxis[mv_idx], kind="stable")]
        topk = {
            k: len(set(order_two[:k].tolist()) & set(order_sb[:k].tolist())) / k
            for k in TOPKS
        }

        rows.append({
            "variant": "KE_ni" if vname == "ke" else "KE_ni_no_A3_B1",
            "n": n_mv,
            "kappa_critical": kappa,
            "pct_agreement": 100.0 * agree if not np.isnan(agree) else np.nan,
            "rho_twoaxis_Sb": rho_twoaxis_sb,
            "topk250": topk[250],
            "topk500": topk[500],
            "topk1000": topk[1000],
            "rho_KE_HW": rho_ke_hw,
            "rho_KE_lc": rho_ke_lc,
        })
        res[f"bench_{vname}_n"] = n_mv
        res[f"bench_{vname}_kappa"] = kappa
        res[f"bench_{vname}_agreement_pct"] = 100.0 * agree
        res[f"bench_{vname}_rho_twoaxis_Sb"] = rho_twoaxis_sb
        res[f"bench_{vname}_top250"] = topk[250]
        res[f"bench_{vname}_top500"] = topk[500]
        res[f"bench_{vname}_top1000"] = topk[1000]
        res[f"bench_{vname}_rho_KE_HW"] = rho_ke_hw
        res[f"bench_{vname}_rho_KE_lc"] = rho_ke_lc

    agreement = pd.DataFrame(rows)
    return agreement, res, dict(
        pHW=pHW, pLC=pLC, Sb=Sb, bench_critical=bench_critical,
        valid=valid, n_valid=n_valid, variants=variants,
        var_no=var_no, nach=nach, quad_baseline=quad_baseline,
        composite_base=composite_base, twoaxis_base=twoaxis_base,
        ke_base=ke_base,
    )


# ---------------------------------------------------------------------------
# Part D -- decision loss
# ---------------------------------------------------------------------------
def part_d(strs: pd.DataFrame, c: dict):
    """Capture/precision, decision loss, bootstrap, ranking disagreement."""
    valid = c["valid"]
    valid_idx = np.where(valid)[0]
    n_valid = c["n_valid"]
    Sb = c["Sb"]
    sb_v = Sb[valid_idx]
    nach = c["nach"]

    def variant_orders(ke, comp, two):
        ke_v = ke[valid_idx]
        imp_v = nach[valid_idx]
        comp_v = comp[valid_idx]
        two_v = two[valid_idx]
        return {
            "s1": valid_idx[np.argsort(ke_v, kind="stable")],        # ascending KE
            "s2": valid_idx[np.argsort(-imp_v, kind="stable")],      # descending nach
            "s3": valid_idx[np.argsort(-comp_v, kind="stable")],     # descending composite
            "s4": valid_idx[np.argsort(-two_v, kind="stable")],      # descending twoaxis
        }

    ke_orders = variant_orders(c["ke_base"], c["composite_base"], c["twoaxis_base"])
    no_orders = variant_orders(
        c["var_no"]["KE_ni_noA3B1"], c["var_no"]["composite_noA3B1"],
        c["var_no"]["twoaxis_noA3B1"],
    )
    orders_by_variant = {"ke": ke_orders, "nomech": no_orders}

    order_sb = valid_idx[np.argsort(-sb_v, kind="stable")]

    dl_rows = []
    res = {}

    Bq_sets = {}
    for q in QS:
        m = int(round(q / 100.0 * n_valid))
        Bq_sets[q] = set(order_sb[:m].tolist())

    for vname in ["ke", "nomech"]:
        orders = orders_by_variant[vname]
        for q in QS:
            Bq = Bq_sets[q]
            m = len(Bq)
            for k in KS:
                for tag in STRATEGIES:
                    if tag == "s0":
                        cap = k / n_valid
                        prec = m / n_valid
                    else:
                        topk = set(orders[tag][:k].tolist())
                        inter = len(topk & Bq)
                        cap = inter / m
                        prec = inter / k
                    dl_rows.append({
                        "variant": "KE_ni" if vname == "ke" else "KE_ni_no_A3_B1",
                        "q": q, "k": k, "strategy": tag,
                        "capture": cap, "precision": prec,
                    })
                    if vname == "ke" and k in BOOT_KS:
                        res[f"dl_ke_q{q}_k{k}_cap_{tag}"] = cap

    decision_loss = pd.DataFrame(dl_rows)

    # --- point-estimate decision loss (q = 10) -----------------------------
    Bq10 = Bq_sets[PRIMARY_Q]
    m10 = len(Bq10)
    for vname in ["ke", "nomech"]:
        orders = orders_by_variant[vname]
        for k in BOOT_KS:
            top3 = set(orders["s3"][:k].tolist())
            top4 = set(orders["s4"][:k].tolist())
            cap3 = len(top3 & Bq10) / m10
            cap4 = len(top4 & Bq10) / m10
            res[f"dl_{vname}_q10_k{k}_loss"] = cap4 - cap3

    # --- neighbourhood-block bootstrap of decision loss (q = 10) -----------
    nbhd_valid = strs.loc[valid, "nbhd"].to_numpy()
    codes, uniq = pd.factorize(nbhd_valid)
    n_nbhd = len(uniq)
    clusters = [np.where(codes == cc)[0] for cc in range(n_nbhd)]

    scores = {
        "ke": (c["composite_base"][valid_idx], c["twoaxis_base"][valid_idx]),
        "nomech": (c["var_no"]["composite_noA3B1"][valid_idx],
                   c["var_no"]["twoaxis_noA3B1"][valid_idx]),
    }

    rng = np.random.default_rng(SEED)
    losses = {vname: {k: [] for k in BOOT_KS} for vname in ["ke", "nomech"]}
    for b in range(B_BOOT):
        sampled_nb = rng.integers(0, n_nbhd, size=n_nbhd)
        copies = np.concatenate([clusters[cc] for cc in sampled_nb])
        n_b = len(copies)
        m_b = int(round(PRIMARY_Q / 100.0 * n_b))
        if m_b == 0:
            m_b = 1
        sb_c = sb_v[copies]
        order_sb_c = np.argsort(-sb_c, kind="stable")
        bq_copies = copies[order_sb_c[:m_b]]
        bq_counts = np.bincount(bq_copies, minlength=n_valid)
        for vname in ["ke", "nomech"]:
            comp_s, two_s = scores[vname]
            order3 = np.argsort(-comp_s[copies], kind="stable")
            order4 = np.argsort(-two_s[copies], kind="stable")
            for k in BOOT_KS:
                t3 = np.bincount(copies[order3[:k]], minlength=n_valid)
                t4 = np.bincount(copies[order4[:k]], minlength=n_valid)
                cap3 = np.minimum(t3, bq_counts).sum() / m_b
                cap4 = np.minimum(t4, bq_counts).sum() / m_b
                losses[vname][k].append(cap4 - cap3)

    for vname in ["ke", "nomech"]:
        for k in BOOT_KS:
            arr = np.array(losses[vname][k])
            res[f"dl_{vname}_q10_k{k}_loss_lo"] = float(np.percentile(arr, 2.5))
            res[f"dl_{vname}_q10_k{k}_loss_hi"] = float(np.percentile(arr, 97.5))

    # --- ranking disagreement (baseline composite vs two-axis) -------------
    disagreement = []
    for k in BOOT_KS:
        top3 = set(ke_orders["s3"][:k].tolist())
        top4 = set(ke_orders["s4"][:k].tolist())
        jaccard = len(top3 & top4) / len(top3 | top4)
        top3_idx = np.array(sorted(top3))
        not_ca = float((c["quad_baseline"][top3_idx] != QUAD_CA).mean())
        disagreement.append({"k": k, "jaccard_s3_s4": jaccard, "share_not_ca": not_ca})
        res[f"disagree_jaccard_k{k}"] = jaccard
        res[f"disagree_not_ca_k{k}"] = not_ca
    disagreement_df = pd.DataFrame(disagreement)

    return res, decision_loss, disagreement_df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _build_benchmark_csv(strs, ab, lc, c, ph2):
    df = pd.DataFrame({
        "OBJECTID": strs["OBJECTID"].to_numpy(),
        "level": strs["level"].to_numpy(),
        "nbhd": strs["nbhd"].to_numpy(),
        "n_bld_15m": ab["n_bld_15m"],
        "H_mean": ab["H_mean"],
        "H_max": ab["H_max"],
        "W": ab["W"],
        "HW": ab["HW"],
        "HW_max": ab["HW_max"],
        "no_bld_15m": ab["no_bld_15m"],
        "lc_dist": lc["lc_dist"],
        "lc_cut": lc["lc_cut"],
        "bridge": lc["bridge"],
        "pHW": c["pHW"],
        "pLC": c["pLC"],
        "Sb": c["Sb"],
        "bench_critical": c["bench_critical"],
        "KE_ni": ph2["KE_ni"].to_numpy(dtype=float),
        "nach_800": ph2["nach_800"].to_numpy(dtype=float),
        "pv": ph2["pv"].to_numpy(dtype=float),
        "pi": ph2["pi"].to_numpy(dtype=float),
        "composite": ph2["composite"].to_numpy(dtype=float),
        "twoaxis": ph2["twoaxis"].to_numpy(dtype=float),
        "quad_baseline": ph2["quad_baseline"].to_numpy(),
        "KE_ni_noA3B1": c["var_no"]["KE_ni_noA3B1"],
        "pv_noA3B1": c["var_no"]["pv_noA3B1"],
        "composite_noA3B1": c["var_no"]["composite_noA3B1"],
        "twoaxis_noA3B1": c["var_no"]["twoaxis_noA3B1"],
        "quad_noA3B1": c["var_no"]["quad_noA3B1"],
    })
    non_float = {"OBJECTID", "level", "nbhd", "no_bld_15m", "bridge",
                 "bench_critical", "quad_baseline", "quad_noA3B1"}
    for col in df.columns:
        if col not in non_float:
            df[col] = df[col].astype(float).round(6)
    return df


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)

    print("=== Phase 3 -- consequence benchmark, link criticality, decision loss ===")

    # --- mandatory selftest -------------------------------------------------
    selftest()

    # --- load inputs --------------------------------------------------------
    import geopandas as gpd

    strs = pd.read_csv(OUT / "ph1_streets.csv")
    bld = pd.read_csv(OUT / "ph1_buildings.csv")
    ph2 = pd.read_csv(OUT / "ph2_streets_quadrants.csv")
    M = sparse.load_npz(OUT / "ph1_membership.npz")

    gdf = gpd.read_file(OUT / "ph1_layers.gpkg", layer="streets")
    gdf = gdf.set_index("OBJECTID").loc[strs["OBJECTID"]]
    street_geoms = gdf.geometry.values
    assert len(street_geoms) == len(strs)
    assert (gdf.index.to_numpy() == strs["OBJECTID"].to_numpy()).all()

    res: dict = {}
    res["ph3_n_streets"] = len(strs)

    # --- Part A -------------------------------------------------------------
    print("Part A: blockage proxy ...")
    ab, res_a = part_a(strs, street_geoms)
    res.update(res_a)

    # --- Part B -------------------------------------------------------------
    print("Part B: link criticality ...")
    lc, res_b = part_b(strs, street_geoms)
    res.update(res_b)

    # --- Part C -------------------------------------------------------------
    print("Part C: benchmark classification and agreement ...")
    agreement, res_c, c = part_c(strs, bld, M, ab, lc, ph2)
    res.update(res_c)
    res["ph3_n_valid"] = c["n_valid"]

    # --- Part D -------------------------------------------------------------
    print("Part D: decision loss ...")
    res_d, decision_loss, disagreement_df = part_d(strs, c)
    res.update(res_d)

    # --- descriptive scalars ------------------------------------------------
    res["lc_dist_median"] = float(np.nanmedian(lc["lc_dist"]))
    res["lc_dist_p95"] = float(np.nanpercentile(lc["lc_dist"], 95))
    res["HW_median"] = float(np.nanmedian(ab["HW"]))
    res["HW_p05"] = float(np.nanpercentile(ab["HW"], 5))
    res["HW_p95"] = float(np.nanpercentile(ab["HW"], 95))
    res["bootstrap_B"] = B_BOOT
    res["seed"] = SEED
    res["numpy_version"] = np.__version__
    res["pandas_version"] = pd.__version__
    res["scipy_version"] = __import__("scipy").__version__

    # --- write outputs ------------------------------------------------------
    bench_df = _build_benchmark_csv(strs, ab, lc, c, ph2)
    bench_df.to_csv(OUT / "ph3_streets_benchmark.csv", index=False, encoding="utf-8")

    agreement.to_csv(OUT / "tables" / "ph3_benchmark_agreement.csv",
                     index=False, encoding="utf-8")

    decision_loss.to_csv(OUT / "tables" / "ph3_decision_loss.csv",
                         index=False, encoding="utf-8")

    boot_rows = []
    for vname in ["ke", "nomech"]:
        for k in BOOT_KS:
            boot_rows.append({
                "variant": "KE_ni" if vname == "ke" else "KE_ni_no_A3_B1",
                "q": PRIMARY_Q, "k": k,
                "loss_mean": res[f"dl_{vname}_q10_k{k}_loss"],
                "loss_lo": res[f"dl_{vname}_q10_k{k}_loss_lo"],
                "loss_hi": res[f"dl_{vname}_q10_k{k}_loss_hi"],
            })
    pd.DataFrame(boot_rows).to_csv(OUT / "tables" / "ph3_decision_loss_boot.csv",
                                   index=False, encoding="utf-8")

    disagreement_df.to_csv(OUT / "tables" / "ph3_ranking_disagreement.csv",
                           index=False, encoding="utf-8")

    rounded = {k: (_r6(v) if isinstance(v, float) else v) for k, v in res.items()}
    write_json(rounded, OUT / "ph3_results.json")

    # --- self-checks --------------------------------------------------------
    _self_checks(bench_df, decision_loss)

    elapsed = time.perf_counter() - t0

    # --- log ----------------------------------------------------------------
    _write_log(strs, res, elapsed)

    # --- console summary ----------------------------------------------------
    _print_summary(res)


def _self_checks(bench_df, decision_loss):
    assert bench_df["OBJECTID"].is_unique, "duplicate OBJECTID in benchmark CSV"
    assert len(bench_df) == 11772
    ld = bench_df["lc_dist"].to_numpy(dtype=float)
    lcut = bench_df["lc_cut"].to_numpy(dtype=float)
    assert np.all(ld[~np.isnan(ld)] >= 0.0)
    assert np.all(lcut[~np.isnan(lcut)] >= 0.0)
    for vname in ["KE_ni", "KE_ni_no_A3_B1"]:
        for q in QS:
            for tag in ["s1", "s2", "s3", "s4"]:
                sub = decision_loss[(decision_loss["variant"] == vname)
                                    & (decision_loss["q"] == q)
                                    & (decision_loss["strategy"] == tag)].sort_values("k")
                caps = sub["capture"].to_numpy(dtype=float)
                assert np.all(np.diff(caps) >= -1e-12), \
                    f"capture not monotone: {vname} q={q} {tag}"
                assert caps.max() <= 1.0 + 1e-12, "capture > 1"
    print("  self-checks passed")


def _print_summary(res):
    print("-" * 72)
    print(f"  streets            : {res['ph3_n_streets']}")
    print(f"  valid (Part C/D)   : {res['ph3_n_valid']}")
    print(f"  missing W          : {res['ph3_n_missing_W']}")
    print(f"  no buildings 15m   : {res['ph3_n_no_bld15m']}")
    print(f"  graph nodes/edges  : {res['ph3_graph_nodes']} / {res['ph3_graph_edges']}")
    print(f"  components / LCC-out: {res['ph3_graph_components']} / {res['n_str_outside_lcc']}")
    print(f"  bridges            : {res['n_bridges']} ({res['share_bridges_pct']:.3f}%)")
    print(f"  lc_dist median/p95 : {res['lc_dist_median']:.3f} / {res['lc_dist_p95']:.3f} m")
    print(f"  HW median/p05/p95  : {res['HW_median']:.3f} / {res['HW_p05']:.3f} / {res['HW_p95']:.3f}")
    for v in ["ke", "nomech"]:
        print(f"  [{v}] kappa={res[f'bench_{v}_kappa']:.4f} "
              f"agree={res[f'bench_{v}_agreement_pct']:.2f}% "
              f"rho2ax_Sb={res[f'bench_{v}_rho_twoaxis_Sb']:.4f} "
              f"rho_KE_HW={res[f'bench_{v}_rho_KE_HW']:.4f} "
              f"rho_KE_lc={res[f'bench_{v}_rho_KE_lc']:.4f}")
    for k in BOOT_KS:
        print(f"  [q10 k={k}] loss ke={res[f'dl_ke_q10_k{k}_loss']:.4f} "
              f"[{res[f'dl_ke_q10_k{k}_loss_lo']:.4f},{res[f'dl_ke_q10_k{k}_loss_hi']:.4f}] "
              f"| nomech={res[f'dl_nomech_q10_k{k}_loss']:.4f} "
              f"[{res[f'dl_nomech_q10_k{k}_loss_lo']:.4f},{res[f'dl_nomech_q10_k{k}_loss_hi']:.4f}]")
    print("-" * 72)


def _write_log(strs: pd.DataFrame, res: dict, elapsed: float) -> None:
    n_str = len(strs)
    lines = [
        "# Phase 3 log -- consequence benchmark, link criticality, decision loss",
        "",
        "Written by `scripts/ph3_benchmark_decision_loss.py` (T03). Deterministic; no",
        "timestamps in any output. This log records every ambiguity, the chosen reading,",
        "and anything unusual.",
        "",
        "## Ambiguities and choices",
        "",
        "1. **Building set for Part A.** The specification says to use `konak_v4.gpkg:bina`",
        "   (the raw layer, 65,150 buildings) with columns `ID`, `yukseklik_m` and geometry.",
        "   The Adalet buildings are NOT removed in Part A; the analysed streets are already",
        "   Adalet-free and Adalet's buildings lie outside their buffers, so the two sets are",
        "   consistent in practice. Building heights are taken verbatim from `yukseklik_m`",
        "   (0-height rows included).",
        "2. **HW for streets with no buildings.** `n_bld_15m == 0` gives `HW = 0` and",
        "   `no_bld_15m = True` (no blockage). `HW_max` is left NaN there (H_max is undefined);",
        "   only `HW` receives the explicit 0 override, per the literal wording.",
        "3. **Missing W.** `W = yol_genislik_m`, and both NaN and 0 are treated as missing",
        "   (8 streets). Missing W yields NaN HW/HW_max. When both conditions hold, missing W",
        "   takes precedence (NaN), while `no_bld_15m` is still flagged.",
        "4. **Node keys.** `(round(x/0.5), round(y/0.5))` on the first/last coordinate of the",
        "   `linemerge`d geometry (all 11,772 MultiLineStrings merge to a single LineString;",
        "   the multipart fallback never fires: `ph3_n_multipart_geometry = 0`).",
        "5. **Parallel edges.** 18 node pairs carry >1 street. The shortest-path matrix uses the",
        "   minimum weight per pair; a street is the 'owner' of a pair iff it is the unique",
        "   minimum of its group. Removing such a street replaces the pair weight by the second",
        "   smallest (or 1e12 if it is the only one); removing any other street leaves the min",
        "   unchanged and contributes 0 criticality.",
        "6. **Self-loops.** One street has identical quantised endpoints; it is excluded from the",
        "   adjacency and given zero criticality (spec rule), not NaN.",
        "7. **Largest connected component.** Criticality is computed on the LCC only; streets",
        "   outside get NaN (`n_str_outside_lcc`). `share_edges_not_on_sampled_trees` uses the",
        "   LCC non-self-loop streets as its denominator.",
        "8. **Unreachability convention.** Removal sets the CSR entry to 1e12 and any distance",
        "   >= 1e11 is treated as unreachable; the longest finite path (~9e6 m) is far below",
        "   that threshold.",
        "9. **Parallelisation.** Origins are processed with `ProcessPoolExecutor(5)`, the CSR",
        "   arrays and lookup dicts passed once through the initializer; each worker returns",
        "   per-origin arrays that are summed. On Windows the entry point sits under",
        "   `if __name__ == \"__main__\"`.",
        "10. **Bridge rule in Sb.** `pLC = 1.0` for bridges, so `Sb = min(pHW, 1.0) = pHW` for a",
        "    bridge; the bridge rule therefore changes `pLC` and the median-based 2x2",
        "    (`bench_critical`, where bridges count above the lc_dist median) but not `Sb` itself.",
        "11. **|B_q| rounding.** The benchmark-critical set is the top `round(q/100 * n_valid)`",
        "    streets by Sb (descending); ties broken stably by index order.",
        "12. **Bootstrap.** Neighbourhood-block bootstrap resamples the distinct neighbourhoods",
        "    (n = number of distinct neighbourhoods among Part-C-valid streets) with replacement,",
        "    forming a multiset of street copies. Capture is recomputed on that multiset with",
        "    fixed ranks (scores are not re-estimated); `capture = |top_k copies ∩ B_q copies| /",
        "    |B_q|` using multiset (min-count) intersection. Decision loss = capture(S4) -",
        "    capture(S3). B = 1000, one `default_rng(SEED)` stream.",
        "13. **no-A3/B1 variant.** Building A_ni uses A2,A4,A5,A7 and street B_ni uses B2-B6 with",
        "    within-dimension BWM weights renormalised (row-wise over available indicators);",
        "    street A_ni goes through the CSR membership matrix with NaN handling; KE is the AHP",
        "    composite over available A and B. `pv`, the median-based quadrant and `twoaxis` are",
        "    recomputed from it (`quad_noA3B1` uses KE_noA3B1 < its own median AND nach_800 >=",
        "    its own median).",
        "",
        "## Data notes",
        "",
        f"- Streets analysed: {n_str:,}.",
        f"- Valid for Part C/D (HW and lc_dist both defined): {res['ph3_n_valid']:,}.",
        f"- Missing W: {res['ph3_n_missing_W']}; no buildings within 15 m: {res['ph3_n_no_bld15m']}.",
        f"- Graph: {res['ph3_graph_nodes']} nodes, {res['ph3_graph_edges']} edges, "
        f"{res['ph3_graph_components']} components; LCC-out streets: {res['n_str_outside_lcc']}.",
        f"- Bridges: {res['n_bridges']} ({res['share_bridges_pct']:.4f}% of LCC non-self-loop streets).",
        f"- Sampled origins |S| = {res['ph3_sample_origins']}.",
        "",
        "## Self-checks",
        "",
        "- `selftest()` (40-node random graph) passes: efficient vs naive within 1e-9.",
        "- `lc_dist >= 0` and `lc_cut >= 0` everywhere; outside-LCC streets are NaN.",
        "- `ph3_streets_benchmark.csv` has one row per street with unique OBJECTID.",
        "- Capture is nondecreasing in k and never exceeds 1 for every strategy.",
        f"- Elapsed: {elapsed:.1f} s.",
        "",
    ]
    (DOCS / "ph3_log.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
