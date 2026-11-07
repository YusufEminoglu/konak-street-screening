"""Revision-1 checks requested by the co-author review (K2, K5, K6, K11, M2, M10, O3, O9-O11, O15).

Reads the frozen Phase 1-3 outputs (and, read-only, the district layers) and writes:

- ``outputs/rev1_checks.json``                         every new number
- ``manuscript/src/results/rev1_missingness_audit.csv`` (O9)
- ``manuscript/src/results/rev1_contiguity.csv``        (O11)

Nothing upstream is modified. Random components use ``p03_common.SEED`` and
reproduce the stream conventions of the phase scripts they extend (ph2 Kendall
subsample, ph3 decision-loss bootstrap, ph4 contrast bootstrap).

Run with::

    python scripts/rev1_checks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import kendalltau

import p03_common as common
from p03_common import (DIM_A, DIM_B, KONAK_GPKG, OUT, PAPER, SEED, dimension_composite,
                        fold_name, load_weights, write_json)

import ph2_association_quadrants as ph2m
import ph3_benchmark_decision_loss as ph3m
import ph4_core_belt as ph4m

RESULTS = PAPER / "manuscript" / "src" / "results"
QUAD_ORDER = ["Critical Axis", "Resilient Backbone", "Locally Vulnerable", "Secondary"]


def _r6(x):
    x = float(x)
    return float("nan") if not np.isfinite(x) else round(x, 6)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_frozen():
    strs = pd.read_csv(OUT / "ph1_streets.csv")
    bld = pd.read_csv(OUT / "ph1_buildings.csv")
    M = sparse.load_npz(OUT / "ph1_membership.npz").tocsr()
    q = pd.read_csv(OUT / "ph2_streets_quadrants.csv")
    bench = pd.read_csv(OUT / "ph3_streets_benchmark.csv")
    fam = pd.read_csv(OUT / "ph2b_streets_families.csv")
    for df in (q, bench, fam):
        assert (df["OBJECTID"].to_numpy() == strs["OBJECTID"].to_numpy()).all()
    gdf = gpd.read_file(OUT / "ph1_layers.gpkg", layer="streets")
    gdf = gdf.set_index("OBJECTID").loc[strs["OBJECTID"]]
    return strs, bld, M, q, bench, fam, gdf.geometry.values


# ---------------------------------------------------------------------------
# K2 -- A7 provenance
# ---------------------------------------------------------------------------
def k2_a7_provenance(res):
    bina, _, _, _ = common.load_district()
    raw = gpd.read_file(KONAK_GPKG, layer="bina", columns=["ID", "A7", "A7_kaynak"], ignore_geometry=True)
    out = {}
    for name, df in (("analysed_district", bina), ("analysed_core", bina[bina["level"] == "core"]),
                     ("analysed_belt", bina[bina["level"] == "belt"]), ("full_layer_incl_adalet", raw)):
        src = df["A7_kaynak"].astype(object).where(df["A7"].notna(), "missing")
        vc = src.value_counts()
        n = len(df)
        out[name] = {"n": int(n), **{f"{k}_n": int(v) for k, v in vc.items()},
                     **{f"{k}_pct": _r6(100 * v / n) for k, v in vc.items()}}
        # consistency: A7 present iff a source label is set
        out[name]["A7_present_without_source"] = int((df["A7"].notna() & df["A7_kaynak"].isna()).sum())
    res["K2_a7_provenance"] = out


# ---------------------------------------------------------------------------
# K5 -- decision loss at larger budgets
# ---------------------------------------------------------------------------
def k5_decision_loss(res, strs, bench):
    HW = bench["HW"].to_numpy(float)
    lc = bench["lc_dist"].to_numpy(float)
    valid = ~np.isnan(HW) & ~np.isnan(lc)
    valid_idx = np.where(valid)[0]
    n_valid = int(valid.sum())
    Sb = bench["Sb"].to_numpy(float)
    comp = bench["composite"].to_numpy(float)
    two = bench["twoaxis"].to_numpy(float)
    ke = bench["KE_ni"].to_numpy(float)
    nach = bench["nach_800"].to_numpy(float)
    quad = bench["quad_baseline"].to_numpy()
    n_ca = int((quad == "Critical Axis").sum())

    order_sb = valid_idx[np.argsort(-Sb[valid_idx], kind="stable")]
    m10 = int(round(0.10 * n_valid))
    Bq = set(order_sb[:m10].tolist())
    orders = {
        "s1": valid_idx[np.argsort(ke[valid_idx], kind="stable")],
        "s2": valid_idx[np.argsort(-nach[valid_idx], kind="stable")],
        "s3": valid_idx[np.argsort(-comp[valid_idx], kind="stable")],
        "s4": valid_idx[np.argsort(-two[valid_idx], kind="stable")],
    }
    ks_new = [1000, n_ca]
    ks_all = [100, 250, 500] + ks_new

    point = {}
    for k in ks_all:
        caps = {t: len(set(o[:k].tolist()) & Bq) / m10 for t, o in orders.items()}
        caps["s0"] = k / n_valid
        top3 = set(orders["s3"][:k].tolist())
        top4 = set(orders["s4"][:k].tolist())
        idx3 = np.array(sorted(top3))
        point[k] = {
            "capture": {t: _r6(v) for t, v in caps.items()},
            "loss_s4_minus_s3": caps["s4"] - caps["s3"],
            "jaccard_s3_s4": _r6(len(top3 & top4) / len(top3 | top4)),
            "share_composite_selected_outside_ca": _r6(float((quad[idx3] != "Critical Axis").mean())),
            "n_composite_selected_outside_ca": int((quad[idx3] != "Critical Axis").sum()),
            "share_twoaxis_selected_outside_ca": _r6(float((quad[np.array(sorted(top4))] != "Critical Axis").mean())),
        }

    # Bootstrap: identical stream and procedure as ph3 part_d (B = 1000).
    sb_v = Sb[valid_idx]
    nbhd_valid = strs.loc[valid, "nbhd"].to_numpy()
    codes, uniq = pd.factorize(nbhd_valid)
    n_nbhd = len(uniq)
    clusters = [np.where(codes == cc)[0] for cc in range(n_nbhd)]
    comp_s, two_s = comp[valid_idx], two[valid_idx]
    rng = np.random.default_rng(SEED)
    losses = {k: [] for k in ks_all}
    for _ in range(ph3m.B_BOOT):
        sampled = rng.integers(0, n_nbhd, size=n_nbhd)
        copies = np.concatenate([clusters[cc] for cc in sampled])
        m_b = max(int(round(0.10 * len(copies))), 1)
        bq_counts = np.bincount(copies[np.argsort(-sb_v[copies], kind="stable")[:m_b]], minlength=n_valid)
        o3 = np.argsort(-comp_s[copies], kind="stable")
        o4 = np.argsort(-two_s[copies], kind="stable")
        for k in ks_all:
            t3 = np.bincount(copies[o3[:k]], minlength=n_valid)
            t4 = np.bincount(copies[o4[:k]], minlength=n_valid)
            losses[k].append((np.minimum(t4, bq_counts).sum() - np.minimum(t3, bq_counts).sum()) / m_b)
    for k in ks_all:
        arr = np.asarray(losses[k])
        point[k]["loss_lo"] = _r6(np.percentile(arr, 2.5))
        point[k]["loss_hi"] = _r6(np.percentile(arr, 97.5))
        point[k]["loss_s4_minus_s3"] = _r6(point[k]["loss_s4_minus_s3"])

    # Reproduction of the published ph3 numbers (k <= 500).
    import json
    p3 = json.loads((OUT / "ph3_results.json").read_text(encoding="utf-8"))
    repro = {}
    for k in (100, 250, 500):
        repro[k] = (abs(point[k]["loss_s4_minus_s3"] - p3[f"dl_ke_q10_k{k}_loss"]) < 1e-6
                    and abs(point[k]["loss_lo"] - p3[f"dl_ke_q10_k{k}_loss_lo"]) < 1e-6
                    and abs(point[k]["loss_hi"] - p3[f"dl_ke_q10_k{k}_loss_hi"]) < 1e-6)
    res["K5_decision_loss"] = {
        "definition": "q = 10% benchmark-critical set (top round(0.1*n_valid) by Sb); capture = |top-k ∩ B| / |B|; "
                      "loss = capture(two-axis t=min(pv,pi)) - capture(composite c=0.5(pv+pi)); full index; "
                      "95% neighbourhood-block bootstrap (B=1000, same stream as ph3)",
        "n_valid": n_valid, "benchmark_critical_n": m10, "critical_axis_n": n_ca,
        "reproduces_ph3_k100_250_500": {str(k): bool(v) for k, v in repro.items()},
        "by_k": {str(k): v for k, v in point.items()},
    }


# ---------------------------------------------------------------------------
# K6 -- benchmark cut edges / dead ends
# ---------------------------------------------------------------------------
def k6_dead_ends(res, strs, bench, geoms):
    g = ph3m._build_graph(geoms)
    us, vs, selfloop = g["us"], g["vs"], g["is_selfloop"]
    N = g["N"]
    deg = np.bincount(np.concatenate([us[~selfloop], vs[~selfloop]]), minlength=N)
    bridge = bench["bridge"].astype(bool).to_numpy()
    dead_end_seg = (~selfloop) & ((deg[us] == 1) | (deg[vs] == 1))
    dead_bridge = bridge & dead_end_seg

    HW = bench["HW"].to_numpy(float)
    lc = bench["lc_dist"].to_numpy(float)
    valid = ~np.isnan(HW) & ~np.isnan(lc)
    ca = (bench["quad_baseline"].to_numpy() == "Critical Axis")
    bench_crit = bench["bench_critical"].astype(bool).to_numpy()
    med_hw = float(np.nanmedian(HW))
    med_lc = float(np.nanmedian(lc))
    assert ((HW >= med_hw) & ((lc >= med_lc) | bridge) == bench_crit).all()

    Sb = bench["Sb"].to_numpy(float)
    valid_idx = np.where(valid)[0]
    order_sb = valid_idx[np.argsort(-Sb[valid_idx], kind="stable")]
    top10 = np.zeros(len(bench), bool)
    top10[order_sb[: int(round(0.10 * valid.sum()))]] = True

    def _agree(bc, mask):
        k = ph3m._cohens_kappa_binary(bc[mask], ca[mask])
        return {"n": int(mask.sum()), "kappa": _r6(k), "agreement_pct": _r6(100 * float((bc[mask] == ca[mask]).mean())),
                "benchmark_critical_n": int(bc[mask].sum())}

    base = _agree(bench_crit, valid)
    assert abs(base["kappa"] - _r6(ph3m._cohens_kappa_binary(bench_crit[valid], ca[valid]))) < 1e-9
    bc_a = (HW >= med_hw) & ((lc >= med_lc) | (bridge & ~dead_end_seg))
    var_a = _agree(bc_a, valid)
    var_b = _agree(bench_crit, valid & ~dead_end_seg)
    var_b2 = _agree(bench_crit, valid & ~dead_bridge)

    def _cnt(mask):
        return {"n": int(mask.sum()), "bridges": int((mask & bridge).sum()),
                "dead_end_bridges": int((mask & dead_bridge).sum()),
                "dead_end_bridges_share_pct": _r6(100 * (mask & dead_bridge).sum() / max(mask.sum(), 1))}

    res["K6_cut_edges"] = {
        "definition_dead_end": "segment with an end node of degree 1 in the ph3 street graph (0.5 m node snapping, "
                               "11,772 analysed segments, self-loops excluded from degree)",
        "n_bridges": int(bridge.sum()),
        "n_dead_end_segments": int(dead_end_seg.sum()),
        "n_dead_end_bridges": int(dead_bridge.sum()),
        "share_bridges_dead_end_pct": _r6(100 * dead_bridge.sum() / bridge.sum()),
        "n_dead_end_segments_not_bridge": int((dead_end_seg & ~bridge).sum()),
        "n_bridges_not_dead_end": int((bridge & ~dead_end_seg).sum()),
        "valid_n": int(valid.sum()),
        "dead_end_bridges_valid": int((dead_bridge & valid).sum()),
        "in_median_2x2_benchmark_critical": _cnt(bench_crit & valid),
        "in_top10pct_Sb_set": _cnt(top10),
        "kappa_baseline": base,
        "variant_A_dead_end_cut_edges_not_max_lc": var_a,
        "variant_B_dead_end_segments_excluded": var_b,
        "variant_B2_dead_end_bridges_excluded": var_b2,
        "note": "variant A keeps lc_dist (dead-end bridges have lc_dist = 0, cut-off nodes are not counted) "
                "and drops only the bridge override for dead-end segments; medians unchanged. Variant B drops the "
                "dead-end segments from the comparison, keeping the original medians and bridge rule.",
    }
    return g, deg


# ---------------------------------------------------------------------------
# M10 -- worst-case aggregation of Dimension A
# ---------------------------------------------------------------------------
def m10_worst_case(res, strs, bld, M, q):
    ahp, _ = load_weights()
    a_bld = bld["A_ni"].to_numpy(float)
    a_inf = np.where(np.isnan(a_bld), np.inf, a_bld)
    a_min = np.full(M.shape[0], np.nan)
    a_mean = np.full(M.shape[0], np.nan)
    for r in range(M.shape[0]):
        cols = M.indices[M.indptr[r]:M.indptr[r + 1]]
        if len(cols):
            v = a_inf[cols]
            if np.isfinite(v).any():
                a_min[r] = v.min()
                a_mean[r] = v[np.isfinite(v)].mean()
    b_str = strs["B_ni"].to_numpy(float)
    dims = {"A": ahp["A"], "B": ahp["B"]}
    ke_mean = dimension_composite({"A": pd.Series(a_mean), "B": pd.Series(b_str)}, dims).to_numpy(float)
    ke_min = dimension_composite({"A": pd.Series(a_min), "B": pd.Series(b_str)}, dims).to_numpy(float)
    ke_base = strs["KE_ni"].to_numpy(float)
    rep = float(np.nanmax(np.abs(ke_mean - ke_base)))
    assert rep <= 1e-6, rep

    nach = strs["nach_800"].to_numpy(float)
    rng_sub = np.random.default_rng(SEED)
    sub = np.sort(rng_sub.choice(len(strs), size=ph2m.KENDALL_SUBSAMPLE, replace=False))
    tau_sub = float(kendalltau(ke_base[sub], ke_min[sub]).correlation)
    tau_full = float(kendalltau(ke_base, ke_min).correlation)
    quad_base = q["quad_baseline"].to_numpy()
    quad_wc, _, _ = ph2m._baseline_quadrants(ke_min, nach)
    base_ca = quad_base == "Critical Axis"
    wc_ca = quad_wc == "Critical Axis"
    res["M10_worst_case_A"] = {
        "definition": "street A = minimum building A_ni (most vulnerable, KE direction) among buildings "
                      "intersecting the 30 m buffer; KE = AHP(A,B) composite as baseline",
        "baseline_mean_reproduction_max_abs_diff": rep,
        "kendall_tau_b_subsample4000": _r6(tau_sub),
        "kendall_tau_b_all_streets": _r6(tau_full),
        "top500_overlap": _r6(ph2m._topk_overlap(ke_base, ke_min, 500)),
        "critical_axis_n": int(wc_ca.sum()),
        "critical_axis_retained_share": _r6((wc_ca & base_ca).sum() / base_ca.sum()),
        "kappa_4class_vs_baseline": _r6(ph2m._cohens_kappa(quad_base, quad_wc, QUAD_ORDER)),
        "street_A_mean_baseline": _r6(np.nanmean(a_mean)),
        "street_A_mean_worst_case": _r6(np.nanmean(a_min)),
        "street_KE_median_worst_case": _r6(np.median(ke_min)),
    }


# ---------------------------------------------------------------------------
# O9 -- spatial missingness audit for A7
# ---------------------------------------------------------------------------
def o9_missingness(res, bld):
    miss = bld["A7"].isna().astype(float).to_numpy()
    codes, uniq = pd.factorize(bld["nbhd"].to_numpy())
    lvl_of = bld.groupby(codes)["level"].first().reindex(range(len(uniq))).to_numpy()
    rng = np.random.default_rng(SEED)
    c = ph4m._contrast(miss, codes, lvl_of, "share", rng)
    nb = pd.DataFrame({"nbhd": bld["nbhd"], "level": bld["level"], "miss": miss}).groupby(
        ["level", "nbhd"])["miss"].mean()
    rows = []
    for lvl in ("core", "belt", "district"):
        s = bld if lvl == "district" else bld[bld["level"] == lvl]
        nbm = nb if lvl == "district" else nb.loc[lvl]
        rows.append({"level": lvl, "n_buildings": len(s), "n_A7_missing": int(s["A7"].isna().sum()),
                     "share_missing_pct": round(100 * s["A7"].isna().mean(), 3),
                     "n_neighbourhoods": int(len(nbm)),
                     "nbhd_share_missing_median_pct": round(100 * float(nbm.median()), 3),
                     "nbhd_share_missing_p10_pct": round(100 * float(nbm.quantile(0.10)), 3),
                     "nbhd_share_missing_p90_pct": round(100 * float(nbm.quantile(0.90)), 3),
                     "nbhd_share_missing_min_pct": round(100 * float(nbm.min()), 3),
                     "nbhd_share_missing_max_pct": round(100 * float(nbm.max()), 3)})
    rows.append({"level": "core_minus_belt", "n_buildings": "", "n_A7_missing": "",
                 "share_missing_pct": round(100 * c["diff"], 3),
                 "n_neighbourhoods": "", "nbhd_share_missing_median_pct": "", "nbhd_share_missing_p10_pct": "",
                 "nbhd_share_missing_p90_pct": "", "nbhd_share_missing_min_pct": "", "nbhd_share_missing_max_pct": "",
                 "cliff_delta": round(c["delta"], 4), "delta_lo": round(c["delta_lo"], 4),
                 "delta_hi": round(c["delta_hi"], 4), "p_nbhd_mw": c["p_mw"]})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "rev1_missingness_audit.csv", index=False, encoding="utf-8")
    res["O9_A7_missingness"] = {
        "core_pct": _r6(100 * c["stat_core"]), "belt_pct": _r6(100 * c["stat_belt"]),
        "diff_pct_points": _r6(100 * c["diff"]), "diff_lo": _r6(100 * c["diff_lo"]), "diff_hi": _r6(100 * c["diff_hi"]),
        "cliff_delta": _r6(c["delta"]), "delta_lo": _r6(c["delta_lo"]), "delta_hi": _r6(c["delta_hi"]),
        "p_nbhd_mann_whitney": _r6(c["p_mw"]),
        "method": "ph4 _contrast (share variable; Cliff's delta = difference in proportions; "
                  "neighbourhood-block bootstrap B=2000 within level; MW test on neighbourhood means)",
    }


# ---------------------------------------------------------------------------
# O10 -- B2 variance diagnostics
# ---------------------------------------------------------------------------
def o10_b2(res, strs):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    X = strs[DIM_B].dropna().to_numpy(float)
    Xs = StandardScaler().fit_transform(X)
    p = PCA().fit(Xs)
    L = p.components_.T * np.sqrt(p.explained_variance_)
    k = int((p.explained_variance_ > 1).sum())
    uniq = 1 - (L[:, :k] ** 2).sum(1)
    smc_unique = {}
    for j, c in enumerate(DIM_B):
        o = [i for i in range(len(DIM_B)) if i != j]
        smc_unique[c] = _r6(1 - LinearRegression().fit(Xs[:, o], Xs[:, j]).score(Xs[:, o], Xs[:, j]))
    disc = pd.read_csv(OUT / "tables" / "ph4_indicator_discrimination.csv")
    d = disc[(disc["layer"] == "street") & (disc["indicator"].isin(["B1", "B2"]))]
    res["O10_B2"] = {
        "street_B_pca_n_complete": int(len(X)),
        "street_B_pca_kaiser_components": k,
        "street_B_pca_uniqueness_kaiser": {c: _r6(u) for c, u in zip(DIM_B, uniq)},
        "street_B_unique_variance_1_minus_R2": smc_unique,
        "street_class_variance": {c: _r6(strs[c].var(ddof=0)) for c in DIM_B},
        "street_B2_class_share_pct": {str(int(v)): _r6(100 * s) for v, s in strs["B2"].value_counts(normalize=True).sort_index().items()},
        "spearman_B1_B2": _r6(strs[["B1", "B2"]].corr(method="spearman").iloc[0, 1]),
        "contribution_share_street": {f"{r.indicator}_{r.level}": _r6(r.contribution_share) for r in d.itertuples()},
        "contribution_share_definition": "cov(w_j x_j, B) / var(B), B = within-dimension renormalised BWM mean over "
                                         "complete rows of the level (ph4 _discrimination); shares sum to 1",
    }


# ---------------------------------------------------------------------------
# O11 -- corridor contiguity and segment length
# ---------------------------------------------------------------------------
def o11_contiguity(res, strs, fam, g, geoms):
    us, vs, selfloop = g["us"], g["vs"], g["is_selfloop"]
    N = g["N"]
    rows = []
    sets = {
        "unanimous_12_of_12": fam["ca_all12"].astype(bool).to_numpy(),
        "majority_both_families": fam["ca_both_majority"].astype(bool).to_numpy(),
        "baseline_critical_axis": pd.read_csv(OUT / "ph2_streets_quadrants.csv")["quad_baseline"].eq("Critical Axis").to_numpy(),
    }
    names = strs.merge(gpd.read_file(KONAK_GPKG, layer="yol", columns=["OBJECTID", "yol_adi"], ignore_geometry=True),
                       on="OBJECTID", how="left")["yol_adi"].astype(str).str.upper()
    out = {}
    for name, sel in sets.items():
        idx = np.where(sel & ~selfloop)[0]
        # segment-segment adjacency through shared end nodes (graph nodes, 0.5 m snapping)
        A = sparse.csr_matrix((np.ones(2 * len(idx)), (np.r_[np.arange(len(idx)), np.arange(len(idx))],
                                                     np.r_[us[idx], vs[idx]])), shape=(len(idx), N))
        S = (A @ A.T).tocsr()
        S.setdiag(0)
        S.eliminate_zeros()
        n_comp, lab = connected_components(S, directed=False)
        size = np.bincount(lab)[lab]
        n = int(sel.sum())
        rec = {
            "set": name, "n_segments": n,
            "n_with_selected_neighbour": int((size >= 2).sum()),
            "share_in_component_ge2_pct": round(100 * (size >= 2).mean(), 3),
            "share_in_component_ge3_pct": round(100 * (size >= 3).mean(), 3),
            "n_components": int(n_comp), "largest_component_n": int(size.max()) if len(size) else 0,
            "median_component_size": float(np.median(np.bincount(lab))) if len(lab) else 0,
            "mean_length_m": round(float(strs.loc[sel, "uzunluk_m"].mean()), 2),
            "median_length_m": round(float(strs.loc[sel, "uzunluk_m"].median()), 2),
            "n_core": int((strs.loc[sel, "level"] == "core").sum()),
            "n_on_anafartalar": int(names[sel].str.contains("ANAFARTALAR", na=False).sum()),
        }
        rows.append(rec)
        out[name] = rec
    for lvl in ("district", "core", "belt"):
        s = strs if lvl == "district" else strs[strs["level"] == lvl]
        rows.append({"set": f"all_segments_{lvl}", "n_segments": len(s),
                     "mean_length_m": round(float(s["uzunluk_m"].mean()), 2),
                     "median_length_m": round(float(s["uzunluk_m"].median()), 2)})
        out[f"length_{lvl}"] = {"mean_m": _r6(s["uzunluk_m"].mean()), "median_m": _r6(s["uzunluk_m"].median()),
                                "p25_m": _r6(s["uzunluk_m"].quantile(.25)), "p75_m": _r6(s["uzunluk_m"].quantile(.75))}
    pd.DataFrame(rows).convert_dtypes().to_csv(RESULTS / "rev1_contiguity.csv", index=False, encoding="utf-8")
    ana = names.str.contains("ANAFARTALAR", na=False)
    out["anafartalar_segments_by_level"] = strs.loc[ana, "level"].value_counts().to_dict()
    out["definition"] = ("contiguous = the segment shares an end node (ph3 street graph, 0.5 m snapping) with at "
                         "least one other segment of the same selected set; component = connected set under that "
                         "relation")
    res["O11_contiguity"] = out


# ---------------------------------------------------------------------------
# K11 / O13 -- network provenance (reported from the pipeline code; values checked here)
# ---------------------------------------------------------------------------
def k11_network(res, strs, g):
    imp = common.IMPORTANCE_COLS
    n_comp, lab = connected_components(g["adj"], directed=False)
    res["K11_network_values"] = {
        "n_streets": int(len(strs)),
        "nan_counts": {c: int(strs[c].isna().sum()) for c in imp},
        "zero_counts": {c: int((strs[c] == 0).sum()) for c in imp},
        "analysed_graph_components": int(n_comp),
        "note": "centrality is read from konak_v4.gpkg:yol, computed by 05_code/pipeline/konak/morfoloji.py "
                "(planx_engine) on the municipal KBS YOLORTAHATTI centrelines incl. a 1,000 m buffer",
    }


# ---------------------------------------------------------------------------
# M2 -- core high-vulnerability street share
# ---------------------------------------------------------------------------
def m2_core_share(res):
    import json
    p1 = json.loads((OUT / "ph1_results.json").read_text(encoding="utf-8"))
    hi = p1["str_class_high_core_pct"]
    vh = p1["str_class_very_high_core_pct"]
    res["M2_core_high_share"] = {
        "high_only_pct": _r6(hi), "high_only_n": p1["str_class_high_core_n"],
        "very_high_pct": _r6(vh), "very_high_n": p1["str_class_very_high_core_n"],
        "high_or_very_high_pct": _r6(hi + vh), "n_core": p1["n_str_core"],
        "high_only_1dp": f"{hi:.1f}", "high_or_very_high_1dp": f"{hi + vh:.1f}",
    }


# ---------------------------------------------------------------------------
# O3 -- workplace proxy (registry unit use codes)
# ---------------------------------------------------------------------------
def o3_workplaces(res):
    bina, _, mahalle, _ = common.load_district()
    raw = gpd.read_file(KONAK_GPKG, layer="bina", ignore_geometry=True)
    raw = raw.set_index("ID").loc[bina["ID"]]
    codes_nonres = [c for c in raw.columns if c.startswith("bb_kod_12")]
    work = {"office_1220": "bb_kod_1220", "retail_trade_1230": "bb_kod_1230"}
    area_ha = mahalle.assign(ha=mahalle.geometry.area / 1e4).groupby("level")["ha"].sum()
    out = {}
    tot = {}
    for lvl in ("core", "belt"):
        m = (bina["level"] == lvl).to_numpy()
        r = raw[m]
        nonres = float(r[codes_nonres].to_numpy().sum())
        res_units = float(r[["bb_kod_1110", "bb_kod_11"]].to_numpy().sum())
        pop = float(r["nufus_konut"].fillna(0).sum())
        tot[lvl] = nonres
        out[lvl] = {
            "area_ha": _r6(area_ha[lvl]),
            "nonresidential_units": int(nonres), "residential_units": int(res_units),
            "office_units": int(r[work["office_1220"]].sum()), "retail_trade_units": int(r[work["retail_trade_1230"]].sum()),
            "nonresidential_units_per_ha": _r6(nonres / area_ha[lvl]),
            "nonresidential_share_of_units_pct": _r6(100 * nonres / (nonres + res_units)),
            "resident_population_proxy": int(round(pop)),
            "resident_population_per_ha": _r6(pop / area_ha[lvl]),
            "nonresidential_units_per_1000_residents": _r6(1000 * nonres / pop) if pop else None,
        }
    out["core_share_of_district_nonresidential_units_pct"] = _r6(100 * tot["core"] / (tot["core"] + tot["belt"]))
    out["source"] = ("İBB KBS BAGIMSIZBOLUM unit use codes (KULLANIMTURU 12xx = non-residential) counted per building "
                     "in konak_v4.gpkg:bina; resident population = nufus_konut. No daytime/employment population "
                     "data source exists in the repository.")
    res["O3_workplace_proxy"] = out


# ---------------------------------------------------------------------------
# O15 -- parcel and building depth in Kemeralti
# ---------------------------------------------------------------------------
KEMERALTI = ["konak", "guzelyurt", "kestelli", "mirali", "hursidiye", "akinci", "ali reis", "kemal reis"]


def o15_parcel_depth(res):
    from shapely import STRtree, line_locate_point, line_interpolate_point, get_coordinates
    from shapely.ops import linemerge
    root = common.ROOT
    parc = gpd.read_file(root / "03_raw_data" / "external" / "tapu_parsel_konak" / "konak_parseller.gpkg")
    mah = gpd.read_file(KONAK_GPKG, layer="mahalle")
    mah["nbhd"] = mah["mahalle"].map(fold_name)
    parc = parc.to_crs(mah.crs)
    yol = gpd.read_file(KONAK_GPKG, layer="yol", columns=["OBJECTID"])
    rp = gpd.GeoDataFrame(geometry=parc.geometry.representative_point(), crs=parc.crs)
    j = gpd.sjoin(rp, mah[["nbhd", "geometry"]], predicate="within", how="left")
    j = j[~j.index.duplicated()]
    parc["nbhd"] = j["nbhd"].reindex(parc.index).values
    bina = gpd.read_file(KONAK_GPKG, layer="bina", columns=["ID", "mahalle", "derinlik_m", "cephe_uzunluk_m"],
                         ignore_geometry=True)
    bina["nbhd"] = bina["mahalle"].map(fold_name)

    lines = [linemerge(gg) if gg.geom_type == "MultiLineString" else gg for gg in yol.geometry.values]
    tree = STRtree(lines)

    def depth_frontage(geom):
        c = geom.representative_point()
        i, d = tree.query_nearest(c, return_distance=True, max_distance=60.0)
        if len(i) == 0:
            return np.nan, np.nan
        ln = lines[int(i[0])]
        s = line_locate_point(ln, c)
        p0 = line_interpolate_point(ln, max(s - 2.0, 0.0))
        p1 = line_interpolate_point(ln, min(s + 2.0, ln.length))
        t = np.array([p1.x - p0.x, p1.y - p0.y])
        if np.hypot(*t) == 0:
            return np.nan, np.nan
        t /= np.hypot(*t)
        nrm = np.array([-t[1], t[0]])
        xy = get_coordinates(geom)
        return float(np.ptp(xy @ nrm)), float(np.ptp(xy @ t))

    out = {"neighbourhoods_assumed": KEMERALTI,
           "assumption": "No conservation-area polygon exists in the repository; Kemeralti is approximated by the "
                         "neighbourhoods that hold Anafartalar Caddesi / Havra Sokagi and the bazaar blocks. "
                         "Depth = extent of the parcel (or building) perpendicular to the nearest street (<= 60 m), "
                         "street direction taken +-2 m around the projection of the parcel's representative point."}
    per = {}
    for nb in KEMERALTI + ["__pooled__"]:
        sel = parc["nbhd"].isin(KEMERALTI) if nb == "__pooled__" else parc["nbhd"] == nb
        sub = parc[sel]
        if len(sub) == 0:
            per[nb] = {"n_parcels": 0}
            continue
        df = np.array([depth_frontage(gg) for gg in sub.geometry.values])
        dep = pd.Series(df[:, 0]).dropna()
        fr = pd.Series(df[:, 1]).dropna()
        bsel = bina["nbhd"].isin(KEMERALTI) if nb == "__pooled__" else bina["nbhd"] == nb
        bd = bina.loc[bsel, "derinlik_m"].dropna()
        per[nb] = {
            "n_parcels": int(len(sub)), "n_parcels_with_street_60m": int(len(dep)),
            "parcel_depth_median_m": _r6(dep.median()), "parcel_depth_p25_m": _r6(dep.quantile(.25)),
            "parcel_depth_p75_m": _r6(dep.quantile(.75)),
            "parcel_frontage_median_m": _r6(fr.median()),
            "parcel_area_median_m2": _r6(sub.geometry.area.median()),
            "n_buildings": int(bsel.sum()),
            "building_depth_median_m": _r6(bd.median()) if len(bd) else None,
            "building_depth_p25_m": _r6(bd.quantile(.25)) if len(bd) else None,
            "building_depth_p75_m": _r6(bd.quantile(.75)) if len(bd) else None,
        }
    out["by_neighbourhood"] = per
    res["O15_kemeralti_depth"] = out


def main() -> None:
    res: dict = {"seed": SEED}
    strs, bld, M, q, bench, fam, geoms = load_frozen()
    print("K2 ...")
    k2_a7_provenance(res)
    print("K5 ...")
    k5_decision_loss(res, strs, bench)
    print("K6 ...")
    g, _ = k6_dead_ends(res, strs, bench, geoms)
    print("M10 ...")
    m10_worst_case(res, strs, bld, M, q)
    print("O9 ...")
    o9_missingness(res, bld)
    print("O10 ...")
    o10_b2(res, strs)
    print("O11 ...")
    o11_contiguity(res, strs, fam, g, geoms)
    print("K11 ...")
    k11_network(res, strs, g)
    m2_core_share(res)
    print("O3 ...")
    o3_workplaces(res)
    print("O15 ...")
    o15_parcel_depth(res)
    write_json(res, OUT / "rev1_checks.json")
    print("written", OUT / "rev1_checks.json")


if __name__ == "__main__":
    main()
