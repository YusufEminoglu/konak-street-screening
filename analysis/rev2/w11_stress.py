"""Task W11 -- stress tests of the direct access-loss ranking (W10). k=500 streets unless stated.
Tests fixed in advance; every one is written to outputs/rev2/w11_<test>.json.
usage: w11_stress.py prep CACHE | <test> CACHE
"""
import json, pickle, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent, HERE.parents[1] / "manuscript" / "src"):
    sys.path.insert(0, str(p))
import geopandas as gpd, numpy as np, pandas as pd
from scipy import stats
from scipy.sparse.csgraph import dijkstra
import w9_centrality as w9, p03_common as common, w3_access as w3, w4_access2 as w4, w7_empirical as w7

R = common.OUT / "rev2"; M = 100; K = 500; MOD = w9.MODELS


def scan(G, pop, nodes, closure=True):
    """flow and single-closure loss (person-m, 10 km cap) of every street for one destination set"""
    E = G["E_konak"]; tot = pop.sum()
    D, P, _ = dijkstra(G["A0"], directed=False, indices=nodes, min_only=True, return_predecessors=True)
    flow, clo = np.zeros(E), np.zeros(E); acc = pop.astype(float).copy(); work = G["A0"].copy()
    r = np.flatnonzero(np.isfinite(D))
    for v in r[np.argsort(-D[r], kind="stable")]:
        u = P[v]
        if u < 0: continue
        acc[u] += acc[v]
        key = (u, v) if (u, v) in G["konak_pair_edges"] else (v, u)
        lst = G["konak_pair_edges"].get(key)
        if not lst: continue
        e, wt = min(lst, key=lambda q: q[1])
        if G["buf_pair_min_w"].get(key, np.inf) <= wt: continue
        flow[e] += acc[v]
        if closure and acc[v] > 0:
            m = np.zeros(E, bool); m[e] = True
            w4.apply_removed_edges_ext(work, G["data0"], G["single_e"], G["single_ja"], G["single_jb"], G["multi_slots"], m)
            clo[e] = w3.eval_scen_b_losses_vec(dijkstra(work, directed=False, indices=nodes, min_only=True), D, pop, tot, 0, 0, 1.0)[0]
    return flow, clo


def prep_one(a): return scan(*a)


def prep(cache):
    from concurrent.futures import ProcessPoolExecutor
    O = common.OUT
    strs = pd.read_csv(O / "ph1_streets.csv"); ph2 = pd.read_csv(O / "ph2_streets_quadrants.csv")
    fam = pd.read_csv(O / "ph2b_streets_families.csv"); haz = pd.read_csv(w4.W2_HAZARD_CSV); dmg = pd.read_csv(w7.W4_DAMAGE_CSV)
    g = gpd.read_file(O / "ph1_layers.gpkg", layer="streets").set_index("OBJECTID").loc[strs["OBJECTID"]].reset_index()
    r4 = json.loads(w9.W4_RESULTS_JSON.read_text(encoding="utf-8")); r7 = json.loads(w9.W7_RESULTS_JSON.read_text(encoding="utf-8"))
    E = len(strs); ks = sorted(set(w4.FIXED_KS + [int(round(p / 100 * E)) for p in w4.PCT_KS]))
    bina, _, mah, _ = common.load_district(); fac = gpd.read_file(w4.FACILITIES_GPKG, layer="facilities").to_crs(g.crs)
    G = w4.build_extended_lcc_graph(g, mah)
    org, _, dst, _ = w4.snap_origins_and_destinations(G, w3.build_lcc_graph(g.geometry.values), bina, fac)
    p, F, _ = w9.build_failure_models_and_crn_draws(ph2, haz, dmg, ks, r4, r7)
    L, _ = w9.build_w9_priority_lists(strs, ph2, fam, haz, G, ks, p)
    pop = org["district"]["node_pop"]; ones = (pop > 0).astype(float)
    nd = {d: dst[d]["nodes"] for d in ("hospital", "fire", "hospital_emergency")}
    jobs = [(G, pop, nd["hospital"]), (G, pop, nd["fire"]), (G, ones, nd["hospital"]), (G, ones, nd["fire"])]
    with ProcessPoolExecutor(4) as ex: sc = list(ex.map(prep_one, jobs))
    pickle.dump(dict(G=G, pop=pop, nd=nd, p=p, F={m: F[m][:M] for m in MOD}, L=L, sc=sc, oid=strs["OBJECTID"].to_numpy(),
        length=strs["uzunluk_m"].to_numpy(float), nbhd=strs["nbhd"].astype(str).to_numpy(), core=(strs["level"] == "core").to_numpy(),
        pv=ph2["pv"].to_numpy(), H=haz["H"].to_numpy(), ls=haz["landslide_flag"].to_numpy(),
        xy=np.array([[q.x, q.y] for q in g.geometry.centroid])), open(cache, "wb"))
    old = pd.read_csv(R / "w10_lists.csv"); n = 0.5 * sum(sc[i][1] / sc[i][1].sum() for i in (0, 1))
    assert np.allclose(n, old["closure_score"], atol=1e-9); print("prep ok, closure scores match W10")


def main(test, cache):
    c = pickle.load(open(cache, "rb")); G, pop, nd, sc, oid, L0 = c["G"], c["pop"], c["nd"], c["sc"], c["oid"], c["L"]
    E = len(oid); tot = pop.sum(); work = G["A0"].copy()
    nm = lambda a, b: 0.5 * (a / a.sum() + b / b.sum())
    order = lambda s, t=None: np.lexsort((oid, -(t if t is not None else s), -s))
    flow, clo = nm(sc[0][0], sc[1][0]), nm(sc[0][1], sc[1][1])
    rng = np.random.default_rng(20261224)
    base = {"twoaxis": L0["L1_twoaxis"], "nain400": L0["C_nain_400"], "nach800_ground": L0["G_nach_800"],
            "closure": order(clo, flow), "flow": order(flow)}
    base.update({f"rand{i}": rng.permutation(E) for i in range(5)})
    d0c = {}

    def loss(mask, nodes, key):
        if key not in d0c: d0c[key] = dijkstra(G["A0"], directed=False, indices=nodes, min_only=True)
        w4.apply_removed_edges_ext(work, G["data0"], G["single_e"], G["single_ja"], G["single_jb"], G["multi_slots"], mask)
        return w3.eval_scen_b_losses_vec(dijkstra(work, directed=False, indices=nodes, min_only=True), d0c[key], pop, tot, 0, 0, 1.0)[0]

    def ev(lists, F, dests, sets=None):
        out = {}
        U = {d: np.array([loss(f, n, d) for f in F]) for d, n in dests.items()}
        for n, o in lists.items():
            keep = np.ones(E, bool); keep[o if sets else o[:K]] = False
            out[n] = {d: 100 * (1 - np.mean([loss(f & keep, x, d) for f in F]) / U[d].mean()) for d, x in dests.items()}
            out[n]["mean"] = float(np.mean([out[n][d] for d in dests]))
        rr = [out.pop(n)["mean"] for n in list(out) if n.startswith("rand")]
        if rr: out["random"] = {"mean": float(np.mean(rr))}
        return out
    hf = {d: nd[d] for d in ("hospital", "fire")}; res = {}
    if test == "risk":      # does likelihood help once consequence is measured directly?
        rh = np.array([w4.HAZ_WEIGHT_MAP[int(h)] for h in c["H"]]) * np.where(c["ls"] == 1, 2.0, 1.0)
        for m in MOD:
            res[m] = ev({"closure": base["closure"], "closure_x_vuln": order(clo * c["pv"], flow), "closure_x_ground": order(clo * rh, flow),
                         "closure_x_true_p": order(clo * c["p"][m], flow)}, c["F"][m], hf)
    elif test == "transfer":  # list built for one service, judged on the other; list built without population
        T = dict(base); T.update(built_hospital=order(sc[0][1], sc[0][0]), built_fire=order(sc[1][1], sc[1][0]),
                                 no_population=order(nm(sc[2][1], sc[3][1])))
        for m in MOD: res[m] = ev({k: v for k, v in T.items() if not k.startswith("rand")}, c["F"][m], hf)
    elif test == "rate":
        for m in MOD:
            for r in (0.05, 0.20):
                U = np.random.default_rng(1).random((60, E)); q = np.minimum(c["p"][m] * r / 0.1, 1)
                res[f"{m}_{r}"] = ev(base, U < q, hf)
    elif test == "cluster":  # blockages clustered by neighbourhood, same marginal probabilities
        g = np.random.default_rng(2); cod, idx = np.unique(c["nbhd"], return_inverse=True)
        for m in MOD:
            Z = np.sqrt(.4) * g.standard_normal((M, len(cod)))[:, idx] + np.sqrt(.6) * g.standard_normal((M, E))
            res[m] = ev(base, Z < stats.norm.ppf(np.minimum(c["p"][m], .999999)), hf)
    elif test == "length":  # equal kilometres instead of equal number of streets
        B = K * c["length"].mean(); T = dict(base); T["closure_per_m"] = order(clo / c["length"]); T["flow_per_m"] = order(flow / c["length"])
        cut = {n: o[np.cumsum(c["length"][o]) <= B] for n, o in T.items()}
        res["budget_km"] = B / 1000
        res["km_at_500"] = {n: float(c["length"][o[:K]].sum() / 1000) for n, o in T.items()}; res["n_streets"] = {n: len(o) for n, o in cut.items()}
        for m in MOD: res[m] = ev(cut, c["F"][m], hf, sets=True)
    elif test == "nearfac":  # streets within 200 m of a facility never fail and cannot be listed
        fx = G["coords_lcc"][np.concatenate([nd["hospital"], nd["fire"]])]
        near = np.min(np.hypot(c["xy"][:, None, 0] - fx[None, :, 0], c["xy"][:, None, 1] - fx[None, :, 1]), axis=1) < 200
        res["n_near"] = int(near.sum()); res["near_in_closure500"] = int(near[base["closure"][:K]].sum())
        T = {n: o[~near[o]] for n, o in base.items()}
        for m in MOD: res[m] = ev(T, c["F"][m] & ~near, hf)
    elif test == "facility":  # emergency-care hospitals only; one fire station out of service (lists unchanged)
        T = {n: o for n, o in base.items() if n in ("twoaxis", "nain400", "closure", "flow")}
        D = {"hosp_emergency": nd["hospital_emergency"], **{f"fire_minus{i}": np.delete(nd["fire"], i) for i in range(len(nd["fire"]))}}
        for m in ("B_haz", "B_emp"): res[m] = ev(T, c["F"][m][:60], D)
    elif test == "profile":
        o = base["closure"]; cs = np.cumsum(np.sort(clo)[::-1]) / clo.sum(); s = o[:K]
        res = {"share_of_total_closure_loss_top100_500": [float(cs[99]), float(cs[499])], "closure500_core": int(c["core"][s].sum()),
               "pv_mean": float(c["pv"][s].mean()), "pv_above_median_n": int((c["pv"][s] > .5).sum()),
               "rho_closure_vs": {"pv": float(stats.spearmanr(clo, c["pv"])[0]), "flow": float(stats.spearmanr(clo, flow)[0])},
               "top_nbhd": pd.Series(c["nbhd"][s]).value_counts().head(8).to_dict()}
    (R / f"w11_{test}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("==", test)
    for m, v in res.items():
        print(m, {n: ([round(x, 1) for x in q.values()] if isinstance(q, dict) else q) for n, q in v.items()} if isinstance(v, dict) else v)


if __name__ == "__main__":
    prep(sys.argv[2]) if sys.argv[1] == "prep" else main(*sys.argv[1:3])
