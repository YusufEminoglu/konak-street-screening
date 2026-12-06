"""Rev2 W4 -- independent validation against observed 2020 earthquake damage.

Outcome data never enter KE_ni: AFAD (Dirençli İzmir / AYDES) post-earthquake
building damage inspections in Konak after the 30 Oct 2020 Samos-İzmir M6.6
event, linked to the Paper-03 building universe through UAVT -> MAKS ID.

Pre-specified comparison (fixed before looking at results):
  scores   pv (vulnerability only), pi (centrality only), composite = mean(pv, pi),
           twoaxis = min(pv, pi), pv_H = mean(pv, Hpct), twoaxis_H = min(pv, pi, Hpct)
           where Hpct = percentile of (H, -Vs30) from W2;
           binary rules CA baseline, CA & H=3, CA & H>=2 (W2).
  outcome  street 30 m buffer (ph1 membership) holds >= 1 building with
           moderate-or-worse damage (MOD+ = Orta, Ağır, Yıkık, Acil Yıkılacak).
  metrics  ROC-AUC, PR-AUC, share of MOD+ buildings captured within the CA
           length budget (111.85 km), lift over random, neighbourhood block
           bootstrap (1,000 reps) for AUC differences vs composite.
Inspection is request-driven, so building-level tests are conditioned on
inspected buildings and the inspection rate is reported per stratum.

Outputs (aggregated only; no building-level rows are written):
  outputs/rev2/w4_results.json, outputs/rev2/w4_streets_damage.csv,
  docs/rev2_w4_damage_log.md
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr

sys.stdout.reconfigure(encoding="utf-8")
T0 = time.time()
SEED = 20261024
RNG = np.random.default_rng(SEED)

PAPER = Path(__file__).resolve().parents[2]
ROOT = PAPER.parents[1]
EXT = ROOT / "03_raw_data" / "ext_afad_ibb_202612"
OUT = PAPER / "outputs"
REV2 = OUT / "rev2"
DOCS = PAPER / "docs"

EVENT_2020 = {"İzmir Depremi", "30.10.2020 İzmir Depremi 6,60", "6,60 İzmir Depremi"}
GRADE = {"Hasarsız": 0, "Az Hasarlı": 1, "Orta Hasarlı": 2, "Ağır Hasarlı": 3,
         "Yıkık": 4, "Acil Yıkılacak": 4}
N_BOOT = 1000


def auc(score, y):
    score = np.asarray(score, float)
    y = np.asarray(y, bool)
    ok = np.isfinite(score)
    score, y = score[ok], y[ok]
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pr_auc(score, y):
    y = np.asarray(y, bool)
    o = np.argsort(-np.asarray(score), kind="mergesort")
    ys = y[o]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float(prec[ys].sum() / max(ys.sum(), 1))


# ---------------------------------------------------------------------------
# 1. Damage records -> buildings
# ---------------------------------------------------------------------------
h = pd.read_csv(EXT / "afad_hasar_tespit_konak.csv")
n_raw = len(h)
h = h[h["aski_baski_deprem_dsc"].isin(EVENT_2020)].copy()
n_event = len(h)
lab = h["kesin_hasar_dsc"].where(h["kesin_hasar_dsc"].isin(GRADE), h["hasar_tanim"])
h["grade"] = lab.map(GRADE)
h["uavt"] = pd.to_numeric(h["maks_yapi_kimlik_no"], errors="coerce")
status_counts = lab.value_counts().to_dict()

m = pd.read_csv(EXT / "maks_yapi_konak.csv", usecols=["ID", "uavt_no"])
m = m.dropna(subset=["uavt_no"]).drop_duplicates("uavt_no")
h = h.merge(m, left_on="uavt", right_on="uavt_no", how="left")

idx = pd.read_csv(OUT / "ph1_membership_index.csv")
bidx = idx[idx.kind == "building"].set_index("id")["row"]
sidx = idx[idx.kind == "street"]
h["brow"] = h["ID"].map(bidx)
linked = h.dropna(subset=["brow"])
n_linked = len(linked)

# One record per building: inspected flag, worst assessed grade (appeals kept as max).
per_b = linked.groupby("brow").agg(grade=("grade", "max"),
                                   any_assessed=("grade", lambda s: s.notna().any()))
NB = int(sparse.load_npz(OUT / "ph1_membership.npz").shape[1])
insp = np.zeros(NB, bool)
insp[per_b.index.astype(int)] = True
assessed = np.zeros(NB, bool)
assessed[per_b.index[per_b.any_assessed].astype(int)] = True
grade = np.full(NB, np.nan)
grade[per_b.index.astype(int)] = per_b["grade"].to_numpy()
mod = np.nan_to_num(grade) >= 2
light = np.nan_to_num(grade) >= 1

# ---------------------------------------------------------------------------
# 2. Buildings: attributes, PGA (ShakeMap 2020) at centroids
# ---------------------------------------------------------------------------
bl = pd.read_csv(OUT / "ph1_buildings.csv", usecols=["ID", "core", "level", "A7", "A_ni", "KE_ni"])
bl["row"] = bl["ID"].map(bidx)
bl = bl.sort_values("row").reset_index(drop=True)
assert (bl["row"].to_numpy() == np.arange(NB)).all()

bg = gpd.read_file(OUT / "ph1_layers.gpkg", layer="buildings")
bg = bg.set_index("ID").loc[bl["ID"]]
cent = gpd.GeoSeries(bg.geometry.centroid, crs=bg.crs).to_crs(4326)
sm = pd.read_csv(EXT / "usgs_shakemap_2020_izmir.csv")
tree = cKDTree(np.c_[sm.LON, sm.LAT])
d, j = tree.query(np.c_[cent.x, cent.y], k=4)
w = 1 / np.maximum(d, 1e-9) ** 2
bl["pga_2020"] = (sm.PGA.to_numpy()[j] * w).sum(1) / w.sum(1)
bl["insp"], bl["assessed"], bl["mod"], bl["light"] = insp, assessed, mod, light

core = bl["level"].eq("core").to_numpy()
b_summary = {}
for name, sel in {"district": np.ones(NB, bool), "core": core, "belt": ~core}.items():
    a = sel & assessed
    b_summary[name] = {
        "buildings": int(sel.sum()),
        "inspected": int((sel & insp).sum()),
        "inspection_rate": float((sel & insp).sum() / sel.sum()),
        "assessed": int(a.sum()),
        "light_plus": int((a & light).sum()),
        "mod_plus": int((a & mod).sum()),
        "mod_rate_among_assessed": float((a & mod).sum() / max(a.sum(), 1)),
        "pga_2020_g_pct_median": float(np.median(bl.loc[sel, "pga_2020"])),
    }

# Building-level discrimination among assessed buildings (lower A_ni = more vulnerable).
a = assessed
bld_tests = {
    "auc_minus_A_ni_mod": auc(-bl.loc[a, "A_ni"], bl.loc[a, "mod"]),
    "auc_minus_KE_ni_mod": auc(-bl.loc[a, "KE_ni"], bl.loc[a, "mod"]),
    "auc_pga_mod": auc(bl.loc[a, "pga_2020"], bl.loc[a, "mod"]),
    "auc_minus_A_ni_light": auc(-bl.loc[a, "A_ni"], bl.loc[a, "light"]),
    "auc_minus_A7_mod_obsA7": auc(-bl.loc[a & bl.A7.notna(), "A7"], bl.loc[a & bl.A7.notna(), "mod"]),
    "n_assessed": int(a.sum()), "n_mod": int((a & mod).sum()),
}
try:
    import statsmodels.api as smx
    X = bl.loc[a, ["A_ni", "pga_2020"]].assign(core=core[a].astype(float))
    X = (X - X.mean()) / X.std()
    fit = smx.Logit(bl.loc[a, "mod"].astype(float), smx.add_constant(X)).fit(disp=0)
    bld_tests["logit_std"] = {k: {"coef": float(fit.params[k]), "p": float(fit.pvalues[k]),
                                  "or": float(np.exp(fit.params[k]))} for k in X.columns}
except Exception as e:  # statsmodels optional
    bld_tests["logit_std"] = f"skipped: {e}"

# ---------------------------------------------------------------------------
# 3. Streets: aggregate damage in 30 m buffers
# ---------------------------------------------------------------------------
M = sparse.load_npz(OUT / "ph1_membership.npz").tocsr().astype(np.int32)
st = pd.DataFrame({"OBJECTID": sidx.sort_values("row")["id"].astype(int).to_numpy()})
st["n_bld"] = np.asarray(M.sum(1)).ravel()
st["n_insp"] = M @ insp.astype(np.int32)
st["n_assessed"] = M @ assessed.astype(np.int32)
st["n_light"] = M @ (assessed & light).astype(np.int32)
st["n_mod"] = M @ (assessed & mod).astype(np.int32)
pga_sum = M @ bl["pga_2020"].to_numpy()
st["pga_2020_mean"] = np.where(st.n_bld > 0, pga_sum / np.maximum(st.n_bld, 1), np.nan)

b3 = pd.read_csv(OUT / "ph3_streets_benchmark.csv",
                 usecols=["OBJECTID", "level", "nbhd", "KE_ni", "pv", "pi", "composite", "twoaxis"])
w2 = pd.read_csv(REV2 / "w2_streets_hazard.csv",
                 usecols=["OBJECTID", "uzunluk_m", "ca_baseline", "H", "vs30_lw_median", "A_ni", "B_ni",
                          "priority_ca_h3", "priority_ca_h23"])
st = st.merge(b3, on="OBJECTID", how="left").merge(w2, on="OBJECTID", how="left")
assert len(st) == M.shape[0] and st["pv"].notna().all()

hkey = st["H"].to_numpy() * 1e4 - st["vs30_lw_median"].fillna(st["vs30_lw_median"].median()).to_numpy()
st["Hpct"] = rankdata(hkey) / len(st)
st["pv_H"] = (st.pv + st.Hpct) / 2
st["twoaxis_H"] = np.minimum(st.twoaxis, st.Hpct)
st["vA"] = -st.A_ni
st["vB"] = -st.B_ni
st["pga"] = st.pga_2020_mean.fillna(st.pga_2020_mean.median())
st["y_mod"] = st.n_mod > 0
st["y_light"] = st.n_light > 0

SCORES = ["pv", "pi", "composite", "twoaxis", "pv_H", "twoaxis_H"]
DIAG = ["vA", "vB", "Hpct", "pga"]  # diagnostics: which part carries the signal
RULES = {"CA_baseline": "ca_baseline", "CA_and_H3": "priority_ca_h3", "CA_and_H23": "priority_ca_h23"}
L = st["uzunluk_m"].to_numpy()
budget = float(L[st.ca_baseline.astype(bool)].sum())
mod_b = assessed & mod
TOT_MOD = int(mod_b.sum())


def captured(sel_mask):
    """Share of MOD+ buildings (unique) inside the selected streets' buffers."""
    cols = np.unique(M[np.flatnonzero(sel_mask)].indices)
    return float(mod_b[cols].sum() / max(TOT_MOD, 1)), int(len(cols))


def top_by_length(score):
    o = np.argsort(-score, kind="mergesort")
    k = int(np.searchsorted(np.cumsum(L[o]), budget)) + 1
    sel = np.zeros(len(score), bool)
    sel[o[:k]] = True
    return sel


def eval_all(mask_rows):
    sub = st[mask_rows]
    res = {}
    for s in SCORES + DIAG:
        res[s] = {"auc_mod": auc(sub[s], sub.y_mod), "auc_light": auc(sub[s], sub.y_light),
                  "prauc_mod": pr_auc(sub[s].to_numpy(), sub.y_mod.to_numpy())}
    return res


strata = {"district": np.ones(len(st), bool), "core": st.level.eq("core").to_numpy(),
          "belt": st.level.eq("belt").to_numpy()}
street_auc = {k: eval_all(v) for k, v in strata.items()}
base_rate = {k: float(st.loc[v, "y_mod"].mean()) for k, v in strata.items()}

capture = {}
rand_share_len = budget / L.sum()
for s in SCORES:
    sel = top_by_length(st[s].to_numpy())
    c, nb = captured(sel)
    capture[s] = {"streets": int(sel.sum()), "km": float(L[sel].sum() / 1000), "mod_captured": c,
                  "buildings_in_buffers": nb, "lift_vs_length_share": c / rand_share_len}
for r, col in RULES.items():
    sel = st[col].astype(bool).to_numpy()
    c, nb = captured(sel)
    capture[r] = {"streets": int(sel.sum()), "km": float(L[sel].sum() / 1000), "mod_captured": c,
                  "buildings_in_buffers": nb, "lift_vs_length_share": c / max(L[sel].sum() / L.sum(), 1e-9)}

# Random length-matched baseline (500 draws).
rand_caps = []
for _ in range(500):
    o = RNG.permutation(len(st))
    k = int(np.searchsorted(np.cumsum(L[o]), budget)) + 1
    sel = np.zeros(len(st), bool)
    sel[o[:k]] = True
    rand_caps.append(captured(sel)[0])
for k in list(capture):
    capture[k].pop("lift_vs_length_share", None)
for k in SCORES:
    capture[k]["ratio_vs_random"] = capture[k]["mod_captured"] / float(np.mean(rand_caps))
    capture[k]["pct_rank_in_random"] = float(np.mean(np.array(rand_caps) < capture[k]["mod_captured"]))
capture["random_length_matched"] = {"mean": float(np.mean(rand_caps)),
                                    "p2.5": float(np.percentile(rand_caps, 2.5)),
                                    "p97.5": float(np.percentile(rand_caps, 97.5))}

# Rate association among streets with >= 3 assessed buildings.
ok = st.n_assessed >= 3
rate = st.loc[ok, "n_mod"] / st.loc[ok, "n_assessed"]
rate_assoc = {s: float(spearmanr(st.loc[ok, s], rate).statistic) for s in SCORES}
rate_assoc["n_streets"] = int(ok.sum())
rate_assoc["pga_2020_mean"] = float(spearmanr(st.loc[ok, "pga_2020_mean"], rate).statistic)

# Exposure control: the outcome scales with how many buildings were assessed in a buffer.
exposure_auc = {c: auc(st[c], st.y_mod) for c in ["n_bld", "n_insp", "n_assessed"]}
qbin = pd.qcut(st.n_assessed.rank(method="first"), 5, labels=False).to_numpy()
strat_auc = {}
for sname in SCORES + DIAG:
    vals, wts = [], []
    for g in range(5):
        r_ = qbin == g
        v = auc(st.loc[r_, sname], st.loc[r_, "y_mod"])
        if np.isfinite(v):
            vals.append(v)
            wts.append(int(st.loc[r_, "y_mod"].sum()))
    strat_auc[sname] = float(np.average(vals, weights=wts)) if vals else float("nan")
ok5 = st.n_assessed >= 5
rate5 = st.loc[ok5, "n_mod"] / st.loc[ok5, "n_assessed"]
rate_assoc5 = {sname: float(spearmanr(st.loc[ok5, sname], rate5, nan_policy="omit").statistic) for sname in SCORES + DIAG}
rate_assoc5["n_streets"] = int(ok5.sum())

# Neighbourhood block bootstrap of AUC differences vs composite (district).
nb_ids = st.nbhd.astype(str).to_numpy()
groups = {g: np.flatnonzero(nb_ids == g) for g in np.unique(nb_ids)}
gkeys = list(groups)
boot = {s: [] for s in SCORES}
for _ in range(N_BOOT):
    pick = RNG.choice(len(gkeys), len(gkeys), replace=True)
    rows = np.concatenate([groups[gkeys[i]] for i in pick])
    y = st.y_mod.to_numpy()[rows]
    for s in SCORES:
        boot[s].append(auc(st[s].to_numpy()[rows], y))
boot = {s: np.array(v) for s, v in boot.items()}
auc_ci = {s: [float(np.nanpercentile(boot[s], 2.5)), float(np.nanpercentile(boot[s], 97.5))] for s in SCORES}
diff_vs_composite = {}
for s in SCORES:
    if s == "composite":
        continue
    dd = boot[s] - boot["composite"]
    diff_vs_composite[s] = {"mean": float(np.nanmean(dd)),
                            "ci": [float(np.nanpercentile(dd, 2.5)), float(np.nanpercentile(dd, 97.5))],
                            "p_le_0": float(np.nanmean(dd <= 0))}

# ---------------------------------------------------------------------------
# 4. A7 coverage gain from MAKS permits + AFAD records (for W1)
# ---------------------------------------------------------------------------
rs = pd.read_csv(EXT / "maks_ruhsat_konak.csv", usecols=["uavt_no", "yapim_yili"])
mm = pd.read_csv(EXT / "maks_yapi_konak.csv", usecols=["ID", "uavt_no"]).dropna()
yr = pd.concat([rs.dropna().rename(columns={"yapim_yili": "yil"}),
                h.dropna(subset=["yapim_yili", "uavt"])[["uavt", "yapim_yili"]]
                .set_axis(["uavt_no", "yil"], axis=1)], ignore_index=True)
ids_new = set(mm.merge(yr, on="uavt_no").ID)
has_obs = bl.A7.notna().to_numpy()  # A7 present (observed or imputed) in ph1
w1 = json.loads((REV2 / "w1_results.json").read_text(encoding="utf-8"))
a7_gain = {"buildings_with_new_year": int(bl.ID.isin(ids_new).sum()),
           "of_which_A7_missing_in_ph1": int((bl.ID.isin(ids_new) & ~has_obs).sum()),
           "share_of_universe": float(bl.ID.isin(ids_new).mean())}

# ---------------------------------------------------------------------------
# 5. Write
# ---------------------------------------------------------------------------
res = {
    "records": {"konak_raw": n_raw, "event_2020": n_event, "linked_to_universe": n_linked,
                "status_counts": {str(k): int(v) for k, v in status_counts.items()}},
    "buildings": b_summary, "building_tests": bld_tests,
    "streets": {"base_rate_y_mod": base_rate, "auc": street_auc, "auc_ci_district": auc_ci,
                "auc_diff_vs_composite_district": diff_vs_composite,
                "capture_at_CA_length_budget": capture, "budget_km": budget / 1000,
                "rate_assoc_spearman": rate_assoc,
                "exposure_auc": exposure_auc, "auc_within_exposure_quintiles": strat_auc,
                "rate_assoc_spearman_min5": rate_assoc5, "total_mod_buildings": TOT_MOD},
    "a7_coverage_gain": a7_gain, "seed": SEED, "n_boot": N_BOOT,
    "runtime_s": round(time.time() - T0, 1),
}
REV2.mkdir(parents=True, exist_ok=True)
(REV2 / "w4_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
st.drop(columns=["Hpct"]).to_csv(REV2 / "w4_streets_damage.csv", index=False)


def f(x):
    return f"{x:.3f}"


lines = ["# Rev2 W4 Log -- Validation against observed 2020 earthquake damage", "",
         "Generated by `scripts/rev2/w4_damage.py` (seed 20261024). Damage data: AFAD (Dirençli İzmir / AYDES)",
         "post-earthquake inspections; building register: ÇŞİDB MAKS via İzmir Büyükşehir Belediyesi; ground motion:",
         "USGS ShakeMap us7000c7y0. Only aggregated results are written; raw rows stay in `03_raw_data/ext_afad_ibb_202612`.", "",
         "## 1. Records",
         f"- Konak records {n_raw}; 2020 event {n_event}; linked to the Paper-03 universe {n_linked}.",
         f"- Status: {res['records']['status_counts']}", "",
         "## 2. Buildings (inspection is request-driven; rates conditioned on assessed buildings)",
         "| Stratum | Buildings | Inspected | Insp. rate | Assessed | Light+ | MOD+ | MOD+ rate | PGA 2020 (%g) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for k, v in b_summary.items():
    lines.append(f"| {k} | {v['buildings']} | {v['inspected']} | {f(v['inspection_rate'])} | {v['assessed']} | "
                 f"{v['light_plus']} | {v['mod_plus']} | {f(v['mod_rate_among_assessed'])} | {v['pga_2020_g_pct_median']:.1f} |")
lines += ["", f"- Building-level AUC (assessed, MOD+): -A_ni {f(bld_tests['auc_minus_A_ni_mod'])}, "
          f"-KE_ni {f(bld_tests['auc_minus_KE_ni_mod'])}, PGA {f(bld_tests['auc_pga_mod'])}, "
          f"-A7 (A7 present) {f(bld_tests['auc_minus_A7_mod_obsA7'])}; light+ -A_ni {f(bld_tests['auc_minus_A_ni_light'])}.",
          f"- Logit (standardised): {bld_tests['logit_std']}", "",
          "## 3. Streets (outcome: >=1 MOD+ building in 30 m buffer)",
          f"- Base rate: {', '.join(f'{k} {f(v)}' for k, v in base_rate.items())}.",
          "| Score | AUC district [95% block CI] | AUC core | AUC belt | PR-AUC district | dAUC vs composite [CI] |",
          "|---|---|---:|---:|---:|---|"]
for s in SCORES:
    dv = diff_vs_composite.get(s)
    dtxt = "--" if dv is None else f"{dv['mean']:+.3f} [{dv['ci'][0]:+.3f}, {dv['ci'][1]:+.3f}]"
    lines.append(f"| {s} | {f(street_auc['district'][s]['auc_mod'])} [{f(auc_ci[s][0])}, {f(auc_ci[s][1])}] | "
                 f"{f(street_auc['core'][s]['auc_mod'])} | {f(street_auc['belt'][s]['auc_mod'])} | "
                 f"{f(street_auc['district'][s]['prauc_mod'])} | {dtxt} |")
lines += ["", "Diagnostics (AUC MOD+, district / core / belt): " + "; ".join(
    f"{d} {f(street_auc['district'][d]['auc_mod'])}/{f(street_auc['core'][d]['auc_mod'])}/{f(street_auc['belt'][d]['auc_mod'])}" for d in DIAG)]
lines += ["", f"### Capture of MOD+ buildings within the CA length budget ({budget/1000:.2f} km); total MOD+ = {TOT_MOD}",
          "| Rule | Streets | km | MOD+ captured | Ratio vs random | Pct of random draws below |", "|---|---:|---:|---:|---:|---:|"]
for k, v in capture.items():
    if k == "random_length_matched":
        continue
    rr = f"{v['ratio_vs_random']:.2f} | {f(v['pct_rank_in_random'])}" if "ratio_vs_random" in v else "-- | --"
    lines.append(f"| {k} | {v['streets']} | {v['km']:.2f} | {f(v['mod_captured'])} | {rr} |")
rc = capture["random_length_matched"]
lines += [f"- Random length-matched: mean {f(rc['mean'])} [{f(rc['p2.5'])}, {f(rc['p97.5'])}].",
          f"- Spearman(score, MOD+ rate) on {rate_assoc['n_streets']} streets with >=3 assessed: "
          + ", ".join(f"{s} {rate_assoc[s]:+.3f}" for s in SCORES) + f", PGA {rate_assoc['pga_2020_mean']:+.3f}.", "",
          "## 3b. Exposure control (read this before section 3)",
          "- AUC of exposure alone: " + ", ".join(f"{k} {f(v)}" for k, v in exposure_auc.items())
          + ". The street outcome is dominated by how many buildings were inspected in the buffer.",
          "- AUC within n_assessed quintiles (weighted by positives): " + ", ".join(f"{k} {f(v)}" for k, v in strat_auc.items()) + ".",
          f"- Spearman(score, MOD+ share) on {rate_assoc5['n_streets']} streets with >=5 assessed: "
          + ", ".join(f"{k} {v:+.3f}" for k, v in rate_assoc5.items() if k != "n_streets") + ".",
          "- Reading: after exposure control the vulnerability axis keeps a weak positive association, ground condition",
          "  adds almost nothing, centrality is negatively associated, and composite / two-axis do not discriminate.", "",
          "## 4. A7 coverage gain available for W1",
          f"- MAKS permits + AFAD records give a construction year for {a7_gain['buildings_with_new_year']} universe buildings "
          f"({100*a7_gain['share_of_universe']:.1f}%); {a7_gain['of_which_A7_missing_in_ph1']} of them have no A7 in ph1.", "",
          f"Runtime {res['runtime_s']} s."]
(DOCS / "rev2_w4_damage_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
