"""Task W10 -- Direct access-consequence benchmark lists.

Three lists, fixed before looking at any result; all three are reported:
  D_closure : loss of access when the street alone is closed (no failure model used)
  D_flow    : residents whose shortest intact route to a hospital / fire station uses the street
  D_closure_ground : mean of the D_closure percentile and the ground percentile p_h
They are evaluated on the exact W4/W7 failure draws and metric used for the 25 lists of W9.
Writes only outputs/rev2/w10_results.json and outputs/rev2/w10_lists.csv.
"""
from __future__ import annotations
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent, HERE.parents[1] / "manuscript" / "src"):
    sys.path.insert(0, str(p))
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse.csgraph import dijkstra
import w9_centrality as w9
import p03_common as common
import w3_access as w3
import w4_access2 as w4
import w7_empirical as w7

CAP = float(os.environ.get("W10_CAP", "10000"))  # sensitivity of the distance cap; workers inherit it
w3.D_CAP_M = CAP
DEFAULT = CAP == 10000.0
SUF = "" if DEFAULT else f"_cap{int(CAP)}"
DEST = ["hospital", "fire"]
NEW = ["D_closure", "D_flow", "D_closure_ground"]
REF = ["C_nach_800", "C_nain_400", "G_nach_800", "L1_twoaxis", "L2_composite", "L8_threeaxis_comp"]


def main():
    t0 = time.perf_counter()
    O = common.OUT; R = O / "rev2"
    strs = pd.read_csv(O / "ph1_streets.csv"); ph2 = pd.read_csv(O / "ph2_streets_quadrants.csv")
    fam = pd.read_csv(O / "ph2b_streets_families.csv"); haz = pd.read_csv(w4.W2_HAZARD_CSV)
    dmg = pd.read_csv(w7.W4_DAMAGE_CSV)
    g = gpd.read_file(O / "ph1_layers.gpkg", layer="streets").set_index("OBJECTID").loc[strs["OBJECTID"]].reset_index()
    E = len(strs); oid = strs["OBJECTID"].to_numpy()
    for d in (ph2, fam, haz, dmg, g):
        assert (d["OBJECTID"].to_numpy() == oid).all()
    r4 = json.loads(w9.W4_RESULTS_JSON.read_text(encoding="utf-8"))
    r7 = json.loads(w9.W7_RESULTS_JSON.read_text(encoding="utf-8"))
    ks = sorted(set(w4.FIXED_KS + [int(round(p / 100 * E)) for p in w4.PCT_KS]))
    bina, _, mah, _ = common.load_district()
    fac = gpd.read_file(w4.FACILITIES_GPKG, layer="facilities").to_crs(g.crs)
    G = w4.build_extended_lcc_graph(g, mah)
    w4.verify_extended_csr_equivalence(G)
    org, _, dst, _ = w4.snap_origins_and_destinations(G, w3.build_lcc_graph(g.geometry.values), bina, fac)
    org = {"district": org["district"]}
    pop, tot = org["district"]["node_pop"], org["district"]["total_pop"]
    nodes = {d: dst[d]["nodes"] for d in DEST}
    d0, pred = {}, {}
    for d in DEST:
        d0[d], pred[d], _ = dijkstra(G["A0"], directed=False, indices=nodes[d], min_only=True, return_predecessors=True)
    bs = {"district": {d: w3.compute_baseline_stats(d0[d], pop, tot) for d in DEST}}

    # shortest-path trees -> flow and closure loss
    flow = {d: np.zeros(E) for d in DEST}; clo = {d: np.zeros(E) for d in DEST}; cut = {d: np.zeros(E) for d in DEST}
    work = G["A0"].copy(); n_eval = 0
    for d in DEST:
        acc = pop.astype(float).copy(); D, P = d0[d], pred[d]
        reach = np.flatnonzero(np.isfinite(D))
        for v in reach[np.argsort(-D[reach], kind="stable")]:
            u = P[v]
            if u < 0:
                continue
            acc[u] += acc[v]
            key = (u, v) if (u, v) in G["konak_pair_edges"] else (v, u)
            lst = G["konak_pair_edges"].get(key)
            if not lst:
                continue
            e, wt = min(lst, key=lambda q: q[1])
            if G["buf_pair_min_w"].get(key, np.inf) <= wt:
                continue
            flow[d][e] += acc[v]
            mask = np.zeros(E, bool); mask[e] = True
            w4.apply_removed_edges_ext(work, G["data0"], G["single_e"], G["single_ja"], G["single_jb"], G["multi_slots"], mask)
            d1 = dijkstra(work, directed=False, indices=nodes[d], min_only=True)
            clo[d][e], cut[d][e] = w3.eval_scen_b_losses_vec(d1, D, pop, tot, 0, 0, 1.0)[:2]
            n_eval += 1
    norm = lambda q: 0.5 * sum(q[d] / q[d].sum() for d in DEST)
    sc, sf = norm(clo), norm(flow)
    print("closures evaluated", n_eval, "nonzero", int((sc > 0).sum()), f"{time.perf_counter()-t0:.0f}s", flush=True)

    p_m, fails, boots = w9.build_failure_models_and_crn_draws(ph2, haz, dmg, ks, r4, r7)
    allL, _ = w9.build_w9_priority_lists(strs, ph2, fam, haz, G, ks, p_m)
    ph = stats.rankdata(haz["H"]) / E
    L = {n: allL[n] for n in REF}
    L["D_closure"] = np.lexsort((oid, -sf, -sc))
    L["D_flow"] = np.lexsort((oid, -sf))
    L["D_closure_ground"] = np.lexsort((oid, -sf, -(stats.rankdata(sc) / E + ph)))

    H = haz["H"].to_numpy(); core = (strs["level"] == "core").to_numpy()
    out = {"n_closures": n_eval, "n_nonzero": int((sc > 0).sum()), "ks": ks, "shares": {}, "pairs": {}, "profile": {}}
    out["cap_m"] = CAP
    cutpop = np.maximum(cut["hospital"], cut["fire"])
    out["total_pop"] = float(tot)
    for n in L:
        s = L[n][:500]
        out["profile"][n] = {"H3_n": int((H[s] == 3).sum()), "core_n": int(core[s].sum()),
                             "cutting_n": int((cutpop[s] > 0).sum()), "median_cut_pop": float(np.median(cutpop[s])), "max_cut_pop": float(cutpop[s].max()),
                             **{f"overlap_{m}": len(set(s) & set(L[m][:500])) for m in ("C_nach_800", "C_nain_400", "L1_twoaxis")}}
    old = pd.read_csv(R / "w9_curves.csv")
    for m in w9.MODELS:
        F, B = fails[m], boots[m]
        U = {d: np.empty((len(F), 5)) for d in DEST}
        for i in range(len(F)):
            w4.apply_removed_edges_ext(work, G["data0"], G["single_e"], G["single_ja"], G["single_jb"], G["multi_slots"], F[i])
            for d in DEST:
                b = bs["district"][d]
                U[d][i] = w3.eval_scen_b_losses_vec(dijkstra(work, directed=False, indices=nodes[d], min_only=True), d0[d], pop, tot,
                                                    b["pop_share_gt2km_pct"], b["pop_share_gt3km_pct"], b["harmonic_eff"])
        tasks = [(k, n, L[n][:k].astype(np.int32), DEST) for k in ks for n in L]
        init = (G["data0"], G["A0"].indices, G["A0"].indptr, G["N_lcc"], G["single_e"], G["single_ja"], G["single_jb"],
                G["multi_slots"], F, nodes, org, d0, bs)
        av, EFF = {}, {}
        with ProcessPoolExecutor(8, initializer=w4._worker_init_ext, initargs=init) as ex:
            for k, n, o in ex.map(w4._worker_eval_det_list, tasks):
                EFF[k, n] = {d: o["district"][d][:, 4] for d in DEST}
                av[k, n] = {d: np.maximum(U[d][:, 0] - o["district"][d][:, 0], 0) for d in DEST}
        u = {d: U[d][:, 0] for d in DEST}
        for k in ks:
            for n in L:
                a = av[k, n]
                pt, lo, hi = w4.bootstrap_combined_share_ci(a["hospital"], u["hospital"], a["fire"], u["fire"], B)
                out["shares"].setdefault(str(k), {}).setdefault(n, {})[m] = {
                    "pt": pt, "lo": lo, "hi": hi, **{d: 100 * a[d].mean() / u[d].mean() for d in DEST}}
                ae = {d: np.maximum(U[d][:, 4] - EFF[k, n][d], 0) for d in DEST}
                out["shares"][str(k)][n][m]["eff"] = float(np.mean([100 * ae[d].mean() / U[d][:, 4].mean() for d in DEST]))
                if DEFAULT and n in REF:
                    q = old[(old.failure_model == m) & (old.destination == "combined") & (old.list_name == n) & (old.k == k)]
                    v = float(q["averted_capped10km_loss_m_share_pct"].iloc[0])
                    assert abs(v - pt) < 1e-3, (m, k, n, v, pt)
            for a_, b_ in [(x, y) for x in NEW for y in ("C_nach_800", "C_nain_400", "G_nach_800")]:
                x, y = av[k, a_], av[k, b_]
                r = w4.paired_combined_comparison_stats(x["hospital"], y["hospital"], u["hospital"], x["fire"], y["fire"], u["fire"], B)
                out["pairs"].setdefault(str(k), {}).setdefault(f"{a_}-{b_}", {})[m] = [r["delta_share_pp"], r["ci_lo_pp"], r["ci_hi_pp"]]
        print(m, "done", f"{time.perf_counter()-t0:.0f}s", flush=True)

    if not DEFAULT:
        for k in ("500", "1177"):
            print("k", k); print(pd.DataFrame({n: {m: v[m]["pt"] for m in v} for n, v in out["shares"][k].items()}).T.round(1).to_string())
        print({n: (v["cutting_n"], v["median_cut_pop"]) for n, v in out["profile"].items()})
        (R / f"w10_results{SUF}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        return
    # regret over 25 + 3 lists
    c = pd.concat([pd.read_csv(R / "w4_curves.csv"), pd.read_csv(R / "w7_curves.csv").query("failure_model=='B_emp'"), old])
    c = c[(c.scenario == "B_protection") & (c.origin_scope == "district") & (c.destination == "combined") & c.failure_model.isin(w9.MODELS)]
    c = c.drop_duplicates(["list_name", "failure_model", "k"], keep="last")
    out["regret"] = {}
    for k in ks:
        pv = c[c.k == k].pivot(index="list_name", columns="failure_model", values="averted_capped10km_loss_m_share_pct")[w9.MODELS].drop("L3_centrality")
        for n in NEW:
            pv.loc[n] = [out["shares"][str(k)][n][m]["pt"] for m in w9.MODELS]
        det = pv.drop("L6_random"); assert len(det) == 28, len(det)
        pv["max_regret"] = (det.max() - pv[w9.MODELS]).max(axis=1); pv["mean"] = pv[w9.MODELS].mean(axis=1)
        pv = pv.sort_values("max_regret"); out["regret"][str(k)] = pv.round(4).to_dict("index")
        if k in (500, 1177):
            print("\nk =", k); print(pv.round(2).to_string())
    print(json.dumps(out["profile"], indent=0)); print(json.dumps(out["pairs"]["500"]))
    (R / "w10_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    pd.DataFrame({"OBJECTID": oid, "closure_score": sc, "flow_score": sf,
                  **{f"rank_{n}": np.argsort(np.argsort(L[n])) + 1 if len(L[n]) == E else 0 for n in NEW}}).to_csv(R / "w10_lists.csv", index=False)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
