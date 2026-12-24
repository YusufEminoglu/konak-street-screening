"""Task W13 -- final comparison used in the paper: 13 lists + random, same draws, same metric.
usage: w13_final.py CACHE   (cache from `w11_stress.py prep`)
Settings: base (200 draws, 5 budgets), cluster and rate20 (100 draws, k=500).
"""
import json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.sparse.csgraph import dijkstra
import w11_stress as s, w12_stress_rank as w12
w3, w4, w7, w9, common = s.w3, s.w4, s.w7, s.w9, s.common
HF = ("hospital", "fire"); MOD = w9.MODELS; SH = dict(B_ke="ke", B_haz="haz", B_mix="mix", B_emp="emp"); W = {}


def init(cache, draws):
    c = pickle.load(open(cache, "rb")); G = c["G"]
    W.update(c=c, G=G, draws=np.load(draws), work=G["A0"].copy(),
             d0={d: dijkstra(G["A0"], directed=False, indices=c["nd"][d], min_only=True) for d in HF})


def run(t):
    key, prot = t; c, G = W["c"], W["G"]; F = W["draws"][key]; pop, tot = c["pop"], c["pop"].sum()
    keep = np.ones(G["E_konak"], bool); keep[prot] = False; out = np.empty((len(F), 2, 3))
    for i, f in enumerate(F):
        w4.apply_removed_edges_ext(W["work"], G["data0"], G["single_e"], G["single_ja"], G["single_jb"], G["multi_slots"], f & keep)
        for j, d in enumerate(HF):
            d1, d0 = dijkstra(W["work"], directed=False, indices=c["nd"][d], min_only=True), W["d0"][d]
            for q, cap in enumerate((10000., 3000.)):
                out[i, j, q] = np.sum(pop * (np.minimum(d1, cap) - np.minimum(d0, cap))) / tot
            out[i, j, 2] = np.sum(pop * (1 / (d0 + 100) - 1 / (d1 + 100))) / tot
    return out


if __name__ == "__main__":
    cache = sys.argv[1]; c = pickle.load(open(cache, "rb")); oid = c["oid"]; E = len(oid); O = common.OUT; R = s.R
    ph2 = pd.read_csv(O / "ph2_streets_quadrants.csv"); haz = pd.read_csv(w4.W2_HAZARD_CSV); dmg = pd.read_csv(w7.W4_DAMAGE_CSV)
    ks = [100, 250, 500, 589, 1177]
    p, F, B = w9.build_failure_models_and_crn_draws(ph2, haz, dmg, ks, json.loads(w9.W4_RESULTS_JSON.read_text(encoding="utf-8")), json.loads(w9.W7_RESULTS_JSON.read_text(encoding="utf-8")))
    cod, idx = np.unique(c["nbhd"], return_inverse=True); D = {f"base|{m}": F[m] for m in MOD}
    for i, m in enumerate(MOD):
        rng = np.random.default_rng(9000 + i); D[f"cluster|{m}"] = w12.clustered(rng, 100, p[m], idx, len(cod))
        D[f"rate20|{m}"] = np.random.default_rng(9100 + i).random((100, E)) < np.minimum(2 * p[m], 1)
    draws = cache + ".draws.npz"; np.savez_compressed(draws, **D)
    nm = lambda a, b: .5 * (a / a.sum() + b / b.sum()); o = lambda q, t: np.lexsort((oid, -t, -q)); sc, L0 = c["sc"], c["L"]
    fl, cl = nm(sc[0][0], sc[1][0]), nm(sc[0][1], sc[1][1])
    rw = lambda a: np.array([a[int(h)] for h in c["H"]]) * np.where(c["ls"] == 1, 2., 1.)
    L = dict(twoaxis=L0["L1_twoaxis"], composite=L0["L2_composite"], vuln=o(c["pv"], fl * 0), threeaxis=L0["L8_threeaxis_comp"],
             nach800=L0["C_nach_800"], nain400=L0["C_nain_400"], gnach800=L0["G_nach_800"], gnachn=L0["G_nach_n"], flow=o(fl, fl), closure=o(cl, fl),
             clground=o(cl * rw(w4.HAZ_WEIGHT_MAP), fl), clgmild=o(cl * rw({1: 1, 2: 1.5, 3: 2.25}), fl), clvuln=o(cl * c["pv"], fl))
    rr = np.random.default_rng(4242); L.update({f"r{i}": rr.permutation(E) for i in range(10)})
    T = [(key, L[n][:k], n, k) for key in D for n in L for k in (ks if key.startswith("base") else [500]) if k == 500 or n[1:].isdigit() is False]
    T += [(key, np.array([], int), "none", 0) for key in D]
    with ProcessPoolExecutor(8, initializer=init, initargs=(cache, draws)) as ex: res = list(ex.map(run, [t[:2] for t in T]))
    A = {(t[0], t[2], t[3]): r for t, r in zip(T, res)}; flat, rows = {}, []
    c4 = pd.concat([pd.read_csv(R / "w4_curves.csv"), pd.read_csv(R / "w7_curves.csv").query("failure_model=='B_emp'")]); av = {}
    def share(a, u, b=None):
        a, u = (a[None], u[None]) if b is None else (a[b], u[b]); return (100 * (1 - a.mean(1) / u.mean(1))).mean(1)  # -> (boot, metric)
    for key in D:
        st, m = key.split("|"); u = A[key, "none", 0]; b = B[m] if st == "base" else np.random.default_rng(5).integers(0, 100, (2000, 100)); boots = {}
        for (kk, n, k), a in A.items():
            if kk != key or n == "none": continue
            pt = share(a, u)[0]; bo = share(a, u, b[:1000])[:, 0]; lo, hi = np.percentile(bo, [2.5, 97.5]); boots[n, k] = bo
            rows.append(dict(setting=st, model=m, list=n, k=k, pct=pt[0], lo=lo, hi=hi, cap3_pct=pt[1], eff_pct=pt[2]))
        for x, y in (("clground", "gnach800"), ("clground", "gnachn"), ("clground", "nain400"), ("clground", "twoaxis"), ("clground", "closure"), ("clvuln", "closure"), ("closure", "gnach800"), ("closure", "nain400")):
            q = boots[x, 500] - boots[y, 500]; e = share(A[key, x, 500], u)[0][0] - share(A[key, y, 500], u)[0][0]
            for nme, v in (("", e), ("_lo", np.percentile(q, 2.5)), ("_hi", np.percentile(q, 97.5))): flat[f"{st}_{SH[m]}_{x}_vs_{y}{nme}_pp"] = float(v)
    df = pd.DataFrame(rows); isr = df.list.str.fullmatch(r"r\d"); rnd = df[isr].groupby(["setting", "model", "k"], as_index=False).mean(numeric_only=True); rnd["list"] = "random"
    cr = c4[(c4.scenario == "B_protection") & (c4.origin_scope == "district") & (c4.destination == "combined") & (c4.list_name == "L6_random")]
    ex = [dict(setting="base", model=q.failure_model, list="random", k=q.k, pct=q.averted_capped10km_loss_m_share_pct, lo=q.averted_capped10km_loss_m_share_lo95, hi=q.averted_capped10km_loss_m_share_hi95) for q in cr.itertuples()]
    c3 = rnd[rnd.setting == "base"].set_index("model"); ex = [dict(q, cap3_pct=c3.cap3_pct[q["model"]] if q["k"] == 500 else np.nan, eff_pct=c3.eff_pct[q["model"]] if q["k"] == 500 else np.nan) for q in ex if q["model"] in MOD]
    df = pd.concat([df[~isr], rnd[rnd.setting != "base"], pd.DataFrame(ex)], ignore_index=True)
    # parity with W10
    w10 = json.loads((R / "w10_results.json").read_text())["shares"]
    for n, a in (("closure", "D_closure"), ("nain400", "C_nain_400"), ("twoaxis", "L1_twoaxis")):
        for m in MOD: assert abs(df.query("setting=='base' and model==@m and list==@n and k==500").pct.item() - w10["500"][a][m]["pt"]) < 1e-3
    df.to_csv(R / "w13_curves.csv", index=False)
    for q in df.itertuples():
        t = f"{q.setting}_{SH[q.model]}_k{q.k}_{q.list}"; flat[t + "_pct"] = float(q.pct)
        if q.k == 500 and pd.notna(q.cap3_pct): flat[t + "_cap3_pct"], flat[t + "_eff_pct"] = float(q.cap3_pct), float(q.eff_pct)
    for (st, n, k), g in df.groupby(["setting", "list", "k"]): flat[f"{st}_k{k}_{n}_min_pct"], flat[f"{st}_k{k}_{n}_max_pct"] = float(g.pct.min()), float(g.pct.max())
    pr = {}
    for n in L:
        if n[1:].isdigit(): continue
        q = L[n][:500]; pr[n] = dict(h3_n=int((c["H"][q] == 3).sum()), core_n=int(c["core"][q].sum()), km=float(c["length"][q].sum() / 1000), shared_twoaxis_n=len(set(q) & set(L["twoaxis"][:500])), shared_closure_n=len(set(q) & set(L["closure"][:500])))
        flat.update({f"prof_{n}_{a}": v for a, v in pr[n].items()})
    cs = np.sort(cl)[::-1]; flat["closure_top500_share_pct"] = float(100 * cs[:500].sum() / cs.sum()); flat["closure_zero_n"] = int((cl <= 1e-15).sum())
    flat["rho_closure_pv"] = float(s.stats.spearmanr(cl, c["pv"])[0]); flat["closure_above_median_vuln_n"] = int((c["pv"][L["closure"][:500]] > .5).sum())
    pd.DataFrame({"OBJECTID": oid, **{n: np.where(np.isin(np.arange(E), q[:500]), 1, 0) for n, q in L.items() if not n[1:].isdigit()}}).to_csv(R / "w13_lists500.csv", index=False)
    (R / "r2w13_results.json").write_text(json.dumps(flat, indent=1), encoding="utf-8")
    for st in ("base", "cluster", "rate20"):
        q = df[(df.setting == st) & (df.k == 500)].pivot(index="list", columns="model", values="pct")[MOD]; q.columns.name = st; print(q.round(1).to_string())
    print(df[(df.setting == "base") & (df.k == 500)].groupby("list")[["cap3_pct", "eff_pct"]].agg(["min", "max"]).round(1).to_string())
    print(pd.DataFrame(pr).T.round(1).to_string()); print({a: round(b, 1) for a, b in flat.items() if "clground_vs" in a or "clvuln_vs" in a}); print({a: flat[a] for a in ("closure_top500_share_pct", "closure_zero_n", "rho_closure_pv", "closure_above_median_vuln_n")})
