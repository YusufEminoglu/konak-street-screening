"""Bina morfolojisi, ada/parsel vekili ve yol agi olcutleri (boru hattinin morfoloji modulu).

build_konak.py tarafindan cagrilir. Hesaplar planx_engine (PlanX motorunun saf NumPy kopyasi) uzerine kuruludur.

Bina ve parsel/ada olcutleri: bina boyu/eni/yonelimi, sokak hizali cephe uzunlugu ve derinlik, plan sekli,
ortak duvar orani, zarf (sureklilik), dikeylik, kapanma (H/W), ada GSI/FSI/OSR/L, tesselasyon parsel vekili GAR/FAR.
Ag olcutleri: segment acisal analiz (NAIN/NACH), metrik betweenness/closeness/reach, nufus agirlikli gravity.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from shapely import STRtree

from planx_engine import centrality, graphs, morphology


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]   {msg}", flush=True)


# ----------------------------------------------------------------------------
# Bina bazli sekil / sokak hizali olculer
# ----------------------------------------------------------------------------
def sekil_metrikleri(geoms) -> pd.DataFrame:
    keys = ["bl_uzunluk_m", "bl_genislik_m", "bl_yonelim_deg", "ipq", "dis_bukeylik", "dikdortgenlik",
            "uzama", "kose_sayisi", "fraktal_boyut"]
    out = {k: np.full(len(geoms), np.nan) for k in keys}
    for i, g in enumerate(geoms):
        try:
            pg = max(g.geoms, key=lambda p: p.area) if g.geom_type == "MultiPolygon" else g
            ext = np.asarray(pg.exterior.coords)[:, :2]
            d = morphology.shape_metrics(ext)
            out["bl_uzunluk_m"][i] = d["mrr_length"]
            out["bl_genislik_m"][i] = d["mrr_width"]
            out["bl_yonelim_deg"][i] = d["orientation"]
            out["ipq"][i] = d["ipq"]
            out["dis_bukeylik"][i] = d["convexity"]
            out["dikdortgenlik"][i] = d["rectangularity"]
            out["uzama"][i] = d["elongation"]
            out["fraktal_boyut"][i] = d["fractal_dimension"]
            out["kose_sayisi"][i] = morphology.corner_count(ext)
        except Exception:  # noqa: BLE001
            continue
    return pd.DataFrame(out)


def _merged_lines(rg):
    lm = shapely.line_merge(rg)
    ok = shapely.get_type_id(lm) == 1
    return lm, ok


def sokak_hizali(geoms, cent, rg, yol_genislik, arama_m: float) -> pd.DataFrame:
    """En yakin yol eksenine gore cephe uzunlugu (yol yonunde) ve derinlik (yola dik)."""
    n = len(geoms)
    cols = ["cephe_uzunluk_m", "derinlik_m", "cephe_derinlik_orani", "yol_yonu_deg",
            "yakin_yol_mesafe_m", "yakin_yol_genislik_m"]
    out = {c: np.full(n, np.nan) for c in cols}
    lm, is_ls = _merged_lines(rg)
    tree = STRtree(lm)
    idx, dist = tree.query_nearest(cent, max_distance=arama_m, return_distance=True, all_matches=False)
    bi, ri = idx[0], idx[1]
    # yol teget yonu
    tx = np.zeros(len(bi))
    ty = np.zeros(len(bi))
    ls = is_ls[ri]
    s = np.zeros(len(bi))
    if ls.any():
        s[ls] = shapely.line_locate_point(lm[ri[ls]], cent[bi[ls]])
        L = shapely.length(lm[ri[ls]])
        p0 = shapely.line_interpolate_point(lm[ri[ls]], np.maximum(s[ls] - 5.0, 0.0))
        p1 = shapely.line_interpolate_point(lm[ri[ls]], np.minimum(s[ls] + 5.0, L))
        tx[ls] = shapely.get_x(p1) - shapely.get_x(p0)
        ty[ls] = shapely.get_y(p1) - shapely.get_y(p0)
    for k in np.where(~ls)[0]:  # coklu parcali: bas-son dogrultusu
        c = shapely.get_coordinates(lm[ri[k]])
        tx[k], ty[k] = c[-1, 0] - c[0, 0], c[-1, 1] - c[0, 1]
    nrm = np.hypot(tx, ty)
    nrm[nrm == 0] = 1.0
    tx, ty = tx / nrm, ty / nrm
    # kose koordinatlari
    coords, cidx = shapely.get_coordinates(geoms[bi], return_index=True)
    pt = coords[:, 0] * tx[cidx] + coords[:, 1] * ty[cidx]
    pn = -coords[:, 0] * ty[cidx] + coords[:, 1] * tx[cidx]
    df = pd.DataFrame({"i": cidx, "pt": pt, "pn": pn}).groupby("i").agg(
        t_min=("pt", "min"), t_max=("pt", "max"), n_min=("pn", "min"), n_max=("pn", "max"))
    ceph = (df["t_max"] - df["t_min"]).values
    der = (df["n_max"] - df["n_min"]).values
    out["cephe_uzunluk_m"][bi] = ceph
    out["derinlik_m"][bi] = der
    with np.errstate(divide="ignore", invalid="ignore"):
        out["cephe_derinlik_orani"][bi] = np.where(der > 0, ceph / der, np.nan)
    out["yol_yonu_deg"][bi] = np.degrees(np.arctan2(ty, tx)) % 180.0
    out["yakin_yol_mesafe_m"][bi] = dist
    out["yakin_yol_genislik_m"][bi] = np.asarray(yol_genislik)[ri]
    return pd.DataFrame(out)


def komsuluk_olculeri(geoms, tol: float) -> pd.DataFrame:
    """Ortak duvar orani ve zarf (bitisik bina grubu, 'continuity')."""
    n = len(geoms)
    tree = STRtree(geoms)
    pi, pj = tree.query(geoms, predicate="dwithin", distance=tol)
    m = pi != pj
    pi, pj = pi[m], pj[m]
    bnd = shapely.boundary(geoms)
    buf = shapely.buffer(geoms, tol)
    shared = np.zeros(n)
    if len(pi):
        ln = shapely.length(shapely.intersection(bnd[pi], buf[pj]))
        shared = np.bincount(pi, weights=ln, minlength=n)
    per = shapely.length(bnd)
    ratio = np.clip(np.where(per > 0, shared / per, 0.0), 0.0, 1.0)
    a = csr_matrix((np.ones(len(pi)), (pi, pj)), shape=(n, n))
    ncomp, lab = connected_components(a, directed=False)
    alan = shapely.area(geoms)
    size = np.bincount(lab, minlength=ncomp)
    tot = np.bincount(lab, weights=alan, minlength=ncomp)
    return pd.DataFrame({"ortak_duvar_orani": ratio, "zarf_id": lab, "zarf_bina_n": size[lab], "zarf_alan_m2": tot[lab]})


def ada_olcutleri(geoms, kat_ust, rg, inside, cfg_m: dict):
    """Yol eksenlerinden poligonlanan ada (blok) olcutleri + tesselasyon parsel vekili."""
    n = len(geoms)
    out = pd.DataFrame({"ada_id": np.full(n, -1), "ada_alan_m2": np.nan, "ada_bina_n": np.nan, "ada_gsi": np.nan,
                        "ada_fsi": np.nan, "ada_osr": np.nan, "ada_L": np.nan,
                        "parsel_vekil_alan_m2": np.nan, "parsel_gar": np.nan, "parsel_far": np.nan})
    noded = shapely.union_all(rg)
    polys = shapely.get_parts(shapely.polygonize([noded]))
    polys = polys[shapely.area(polys) <= cfg_m["ada_max_alan_m2"]]
    polys = shapely.buffer(polys, cfg_m["ada_ic_tampon_m"])
    polys = polys[~shapely.is_empty(polys) & (shapely.area(polys) > 50)]
    _log(f"ada poligonu: {len(polys):,}")
    rp = shapely.point_on_surface(geoms)
    tree = STRtree(polys)
    pi, pj = tree.query(rp, predicate="within")
    first = pd.Series(pj).groupby(pi).first()
    out.loc[first.index.values, "ada_id"] = first.values
    has = out["ada_id"].values >= 0
    foot = shapely.area(geoms)
    kat = np.nan_to_num(np.asarray(kat_ust, dtype=float), nan=1.0)
    floor = foot * kat
    d = pd.DataFrame({"ada": out["ada_id"].values[has], "foot": foot[has], "floor": floor[has]})
    g = d.groupby("ada").agg(bina_n=("foot", "size"), foot=("foot", "sum"), floor=("floor", "sum"))
    g["alan"] = shapely.area(polys[g.index.values])
    g["gsi"] = np.clip(g["foot"] / g["alan"], 0, 1)
    g["fsi"] = g["floor"] / g["alan"]
    g["osr"] = (1 - g["gsi"]) / g["fsi"].replace(0, np.nan)
    g["L"] = g["fsi"] / g["gsi"].replace(0, np.nan)
    m = out["ada_id"].map(g["alan"])
    out["ada_alan_m2"] = m
    out["ada_bina_n"] = out["ada_id"].map(g["bina_n"])
    out["ada_gsi"] = out["ada_id"].map(g["gsi"])
    out["ada_fsi"] = out["ada_id"].map(g["fsi"])
    out["ada_osr"] = out["ada_id"].map(g["osr"])
    out["ada_L"] = out["ada_id"].map(g["L"])
    _log(f"adaya atanan bina: %{has.mean()*100:.1f}")

    if cfg_m.get("tesselasyon", False):
        t0 = time.time()
        step = float(cfg_m.get("tesselasyon_ornek_m", 4.0))
        cell_area = np.full(n, np.nan)
        members = pd.Series(np.where(has)[0]).groupby(out["ada_id"].values[has]).apply(list)
        for k, (aid, idxs) in enumerate(members.items()):
            if inside is not None and not inside[idxs].any():
                continue
            poly = polys[aid]
            if len(idxs) == 1:
                cell_area[idxs[0]] = poly.area
                continue
            seg = shapely.segmentize(shapely.boundary(geoms[idxs]), step)
            pts, owner = shapely.get_coordinates(seg, return_index=True)
            u = np.unique(np.round(pts, 2), axis=0, return_index=True)[1]
            pts, owner = pts[u], owner[u]
            if len(pts) < 3:
                continue
            try:
                vor = shapely.voronoi_polygons(shapely.multipoints(pts), extend_to=poly)
                cells = shapely.get_parts(vor)
                ct = STRtree(cells)
                qi, qj = ct.query(shapely.points(pts), predicate="within")
                own = pd.Series(owner[qi]).groupby(qj).first()
                grp = pd.Series(own.index.values).groupby(own.values)
                for o, cj in grp:
                    u_cell = shapely.union_all(cells[cj.values])
                    cell_area[idxs[o]] = shapely.area(shapely.intersection(u_cell, poly))
            except Exception:  # noqa: BLE001
                continue
            if (k + 1) % 1500 == 0:
                _log(f"tesselasyon: {k+1}/{len(members)} ada")
        out["parsel_vekil_alan_m2"] = cell_area
        with np.errstate(divide="ignore", invalid="ignore"):
            out["parsel_gar"] = np.clip(foot / cell_area, 0, 1)
            out["parsel_far"] = floor / cell_area
        _log(f"tesselasyon: {np.isfinite(cell_area).sum():,} bina ({time.time()-t0:.0f} sn)")
    return out, polys, g


# ----------------------------------------------------------------------------
# Yol agi olcutleri
# ----------------------------------------------------------------------------
def _polylines(rg):
    lm = shapely.line_merge(rg)
    polys, owner = [], []
    for i, g in enumerate(lm):
        parts = g.geoms if g.geom_type == "MultiLineString" else [g]
        for p in parts:
            c = np.asarray(p.coords)[:, :2]
            if len(c) >= 2:
                polys.append(c)
                owner.append(i)
    return polys, np.asarray(owner)


def _agg_owner(vals, owner, n, how="mean"):
    s = pd.Series(vals).groupby(owner)
    r = s.mean() if how == "mean" else s.max()
    out = np.full(n, np.nan)
    out[r.index.values] = r.values
    return out


def ag_olcutleri(rg, bina_cent, bina_kitle: dict, cfg_a: dict) -> pd.DataFrame:
    """Segment duzeyi: NAIN/NACH (acisal), metrik betweenness, harmonic closeness, reach, gravity."""
    n = len(rg)
    polys, owner = _polylines(rg)
    out: dict[str, np.ndarray] = {}

    # --- acisal (dual) graf
    t0 = time.time()
    sg = graphs.build_segment_graph(polys, tolerance=0.1)
    radii = [float(r) for r in cfg_a["aci_yaricaplari"]]
    for R in radii:
        nb, _, dep = centrality.brandes_betweenness(sg.indptr, sg.adj_seg, sg.adj_ang, sg.n, w_prune=sg.adj_metric,
                                                    radius=R, collect_depth=True)
        nc, td = dep["node_count"], dep["total_depth"]
        choice = nb / 2.0
        with np.errstate(divide="ignore", invalid="ignore"):
            nain = np.power(nc + 2.0, 1.2) / (td + 2.0)
            nach = np.log10(choice + 1.0) / np.log10(td + 3.0)
        out[f"nain_{R:g}"] = _agg_owner(np.nan_to_num(nain), owner, n)
        out[f"nach_{R:g}"] = _agg_owner(np.nan_to_num(nach), owner, n)
        _log(f"acisal R={R:g}: {time.time()-t0:.0f} sn")
    k = int(cfg_a.get("global_ornek_n", 0))
    if k:
        # toplam aci derinligi: tum segmentlerden tam (scipy, C hizi); choice: kaynak orneginden olceklenmis
        dual = csr_matrix((sg.adj_ang + 1e-9, sg.adj_seg, sg.indptr), shape=(sg.n, sg.n))
        td = np.zeros(sg.n)
        nc = np.zeros(sg.n)
        for st in range(0, sg.n, 256):
            idx = np.arange(st, min(st + 256, sg.n))
            d = dijkstra(dual, directed=True, indices=idx)
            fin = np.isfinite(d)
            td[idx] = np.where(fin, d, 0.0).sum(axis=1)
            nc[idx] = fin.sum(axis=1)
        rng = np.random.default_rng(42)
        src = rng.choice(sg.n, size=min(k, sg.n), replace=False)
        nb, _, _ = centrality.brandes_betweenness(sg.indptr, sg.adj_seg, sg.adj_ang, sg.n, sources=src)
        with np.errstate(divide="ignore", invalid="ignore"):
            nain = np.power(nc + 2.0, 1.2) / (td + 2.0)
            nach = np.log10(nb / 2.0 + 1.0) / np.log10(td + 3.0)
        out["nain_n"] = _agg_owner(np.nan_to_num(nain), owner, n)
        out["nach_n"] = _agg_owner(np.nan_to_num(nach), owner, n)
        _log(f"acisal global (derinlik tam, choice ornek {len(src)}): {time.time()-t0:.0f} sn")

    # --- metrik (primal) graf
    t0 = time.time()
    ng = graphs.build_node_graph(polys, tolerance=0.1)
    N = ng.num_nodes
    nodes_xy = ng.node_xy
    mass_node = {}
    snap = graphs.nearest_nodes(ng, np.asarray(bina_cent))
    for key, w in bina_kitle.items():
        mass_node[key] = np.bincount(snap, weights=np.nan_to_num(np.asarray(w, dtype=float)), minlength=N)
    csr = csr_matrix((ng.edge_len, (ng.edge_from, ng.edge_to)), shape=(N, N))
    seg_len = ng.edge_len
    mradii = [float(r) for r in cfg_a["metrik_yaricaplari"]]
    beta_k = float(cfg_a.get("gravity_beta_katsayi", 3.0))
    for R in mradii:
        beta = beta_k / R
        reach_n = np.zeros(N)
        reach_len = np.zeros(N)
        harm = np.zeros(N)
        reach_mass = {k_: np.zeros(N) for k_ in mass_node}
        grav = {k_: np.zeros(N) for k_ in mass_node}
        # kenar uzunluklari dugum bazinda: dugum komsu kenar yarilarinin toplami
        node_len = np.bincount(ng.edge_from, weights=seg_len / 2, minlength=N) + \
            np.bincount(ng.edge_to, weights=seg_len / 2, minlength=N)
        for st in range(0, N, 256):
            idx = np.arange(st, min(st + 256, N))
            d = dijkstra(csr, directed=False, indices=idx, limit=R)
            fin = np.isfinite(d)
            reach_n[idx] = fin.sum(axis=1) - 1
            reach_len[idx] = (fin * node_len[None, :]).sum(axis=1)
            with np.errstate(divide="ignore"):
                inv = np.where(fin & (d > 0), 1.0 / d, 0.0)
            harm[idx] = inv.sum(axis=1)
            for k_, m_ in mass_node.items():
                reach_mass[k_][idx] = (fin * m_[None, :]).sum(axis=1)
                grav[k_][idx] = (np.where(fin, np.exp(-beta * np.where(fin, d, 0.0)), 0.0) * m_[None, :]).sum(axis=1)
        e_from, e_to = ng.edge_from, ng.edge_to

        def seg_mean(v):  # kenar = iki uc dugum ortalamasi
            return _agg_owner((v[e_from] + v[e_to]) / 2.0, owner, n)

        out[f"reach_dugum_{R:g}"] = seg_mean(reach_n)
        out[f"reach_yol_km_{R:g}"] = seg_mean(reach_len) / 1000.0
        out[f"harmonic_{R:g}"] = seg_mean(harm)
        for k_ in mass_node:
            out[f"reach_{k_}_{R:g}"] = seg_mean(reach_mass[k_])
            out[f"gravity_{k_}_{R:g}"] = seg_mean(grav[k_])
        # kenar betweenness (metrik, yaricapli)
        _, ebc, _ = centrality.brandes_betweenness(ng.indptr, ng.adj_node, ng.adj_cost, N, adj_edge=ng.adj_edge,
                                                   num_edges=ng.num_edges, w_prune=ng.adj_cost, radius=R)
        out[f"betweenness_{R:g}"] = _agg_owner(np.nan_to_num(ebc) / 2.0, owner, n)
        _log(f"metrik R={R:g}: {time.time()-t0:.0f} sn")
    return pd.DataFrame(out)
