"""Task W12 -- follow-up to W11 (designed AFTER seeing that single-closure ranking weakens when blockages are
widespread or clustered). Ranks streets by mean closure loss over six already-damaged networks, whose blockages
are drawn with equal probability for all streets (no index, no ground) and with seeds not used in evaluation.
usage: w12 train CACHE OUT | w12 eval CACHE OUT <base|cluster|rate20>
"""
import json, pickle, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import stats
from scipy.sparse.csgraph import dijkstra
import w11_stress as s
w3, w4, w9 = s.w3, s.w4, s.w9


def scan_dead(a):
    G, pop, nodes, dead = a; E = G["E_konak"]; tot = pop.sum(); work = G["A0"].copy()
    ap = lambda m: w4.apply_removed_edges_ext(work, G["data0"], G["single_e"], G["single_ja"], G["single_jb"], G["multi_slots"], m)
    ap(dead); D, P, _ = dijkstra(work, directed=False, indices=nodes, min_only=True, return_predecessors=True)
    clo = np.zeros(E); acc = pop.astype(float).copy(); r = np.flatnonzero(np.isfinite(D))
    for v in r[np.argsort(-D[r], kind="stable")]:
        u = P[v]
        if u < 0: continue
        acc[u] += acc[v]
        key = (u, v) if (u, v) in G["konak_pair_edges"] else (v, u)
        lst = [q for q in G["konak_pair_edges"].get(key, []) if not dead[q[0]]]
        if not lst or acc[v] <= 0: continue
        e, wt = min(lst, key=lambda q: q[1])
        if G["buf_pair_min_w"].get(key, np.inf) <= wt: continue
        m = dead.copy(); m[e] = True; ap(m)
        d1 = dijkstra(work, directed=False, indices=nodes, min_only=True)
        clo[e] = np.sum(pop * (np.minimum(d1, 10000) - np.minimum(D, 10000))) / tot
    return clo


def clustered(rng, n, p, idx, k):
    Z = np.sqrt(.4) * rng.standard_normal((n, k))[:, idx] + np.sqrt(.6) * rng.standard_normal((n, len(idx)))
    return Z < stats.norm.ppf(np.minimum(p, .999999))


if __name__ == "__main__":
    mode, cache, out = sys.argv[1:4]
    c = pickle.load(open(cache, "rb")); G, pop, nd, sc, oid = c["G"], c["pop"], c["nd"], c["sc"], c["oid"]; E = len(oid)
    cod, idx = np.unique(c["nbhd"], return_inverse=True)
    if mode == "train":
        rng = np.random.default_rng(777)
        dead = [clustered(rng, 1, np.full(E, p), idx, len(cod))[0] for p in (.1, .1, .1, .2, .2, .2)]
        with ProcessPoolExecutor(8) as ex: r = list(ex.map(scan_dead, [(G, pop, nd[d], q) for d in ("hospital", "fire") for q in dead]))
        # a street blocked in a scenario has no estimate there: average over scenarios where it is open
        opn = np.maximum((~np.array(dead)).sum(0), 1)
        np.save(out, np.array([np.sum(r[:6], 0) / opn, np.sum(r[6:], 0) / opn])); print("trained"); sys.exit()
    test = sys.argv[4]; S = np.load(out); nm = lambda a, b: .5 * (a / a.sum() + b / b.sum())
    o = lambda q, t: np.lexsort((oid, -t, -q))
    rh = np.array([w4.HAZ_WEIGHT_MAP[int(h)] for h in c["H"]]) * np.where(c["ls"] == 1, 2.0, 1.0)
    flow, clo, dam = nm(sc[0][0], sc[1][0]), nm(sc[0][1], sc[1][1]), nm(S[0], S[1])
    L = {"twoaxis": c["L"]["L1_twoaxis"], "nain400": c["L"]["C_nain_400"], "nach800_ground": c["L"]["G_nach_800"],
         "closure": o(clo, flow), "closure_x_ground": o(clo * rh, flow), "damaged": o(dam, flow),
         "damaged_x_ground": o(dam * rh, flow), "damaged_x_vuln": o(dam * c["pv"], flow)}
    work = G["A0"].copy(); hf = {d: nd[d] for d in ("hospital", "fire")}
    d0 = {d: dijkstra(G["A0"], directed=False, indices=n, min_only=True) for d, n in hf.items()}

    def loss(m, d):
        w4.apply_removed_edges_ext(work, G["data0"], G["single_e"], G["single_ja"], G["single_jb"], G["multi_slots"], m)
        return w3.eval_scen_b_losses_vec(dijkstra(work, directed=False, indices=hf[d], min_only=True), d0[d], pop, pop.sum(), 0, 0, 1.)[0]
    res = {}
    for i, m in enumerate(w9.MODELS):
        p = c["p"][m]; rng = np.random.default_rng(9000 + i)
        F = c["F"][m] if test == "base" else clustered(rng, 100, p, idx, len(cod)) if test == "cluster" else rng.random((100, E)) < np.minimum(2 * p, 1)
        U = {d: np.array([loss(f, d) for f in F]) for d in hf}; b = rng.integers(0, len(F), (1000, len(F))); A = {}
        for n, q in L.items():
            k = np.ones(E, bool); k[q[:500]] = False
            A[n] = {d: U[d] - np.array([loss(f & k, d) for f in F]) for d in hf}
        sh = lambda a, i_: np.mean([100 * a[d][i_].mean(-1) / U[d][i_].mean(-1) for d in hf], axis=0)
        al = np.arange(len(F)); res[m] = {n: float(sh(a, al)) for n, a in A.items()}
        for x, y in (("damaged_x_ground", "nach800_ground"), ("damaged_x_ground", "closure_x_ground"), ("damaged_x_ground", "damaged"), ("closure_x_ground", "nach800_ground")):
            q = np.percentile(sh(A[x], b) - sh(A[y], b), [2.5, 97.5]); res[m][f"diff:{x}-{y}"] = [float(t) for t in q]
    (s.R / f"w12_{test}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("==", test)
    for n in L: print(f"{n:18s}", [round(res[m][n], 1) for m in res])
    for n in res["B_ke"]:
        if n.startswith("diff"): print(n, [[round(t, 1) for t in res[m][n]] for m in res])
