"""Task W7 (rev2) -- Empirical failure model (B_emp), variants, and B_haz sensitivity.

Part 1: Empirically calibrated street failure model from observed 2020 damage
(read-only street-level aggregate table outputs/rev2/w4_streets_damage.csv;
never copies or writes raw building-level records):
  - Street outcome y_mod: >= 1 moderate-or-worse (MOD+) damaged building in 30 m buffer.
  - Primary models (fit on all E = 11,772 Konak streets, unpenalized logistic MLE with
    exposure covariate log(n_assessed + 1), neighbourhood-block bootstrap B = 500):
      * B_emp       : y_mod ~ 1 + pv + Hpct + log(n_assessed + 1)
      * B_emp_noH   : y_mod ~ 1 + pv + log(n_assessed + 1)
      * B_emp_Honly : y_mod ~ 1 + Hpct + log(n_assessed + 1)
    Predicted for every Konak street at common exposure (district median n_assessed = 0),
    then rescaled so mean(p_e) = 0.10.
  - Structural-zero sensitivity (conditioned on n_assessed >= 1, n = 4,662 streets where
    y_mod = 1 is observable; predicted at median assessed exposure n_assessed = 7, rescaled
    to mean(p_e) = 0.10): B_emp_assessed, plus noH and Honly coefficient tables.
  - Link-function sensitivity: complementary log-log (cloglog) on all 11,772 streets.
  - Street-level exposure-controlled AUC (within n_assessed quintiles) neighbourhood-block
    bootstrap 95% CIs (B = 1,000, matching w4_damage.py) for fig_r2_damage.

Part 2: Scenario B (protection) on the extended 3 km Konak street graph (importing
helpers from w4_access2.py without modifying it):
  - Origin scope: district; destinations: hospital, fire, combined (mean of hospital & fire).
  - Same 9 deterministic lists (L1..L9) + L6_random (nested 200 random lists) and budgets
    k = [100, 250, 500, 589, 1177] as W4.
  - Failure models:
      * B_emp          (M = 200 CRN runs, primary empirical model)
      * B_haz_mild     (M = 200 CRN runs, ground-condition 1 : 1.5 : 2.25 for H=1,2,3,
                        x2 if landslide_flag == 1, rescaled to mean = 0.10)
      * B_emp_noH      (M = 100 CRN runs, pv-only empirical variant)
      * B_emp_Honly    (M = 100 CRN runs, Hpct-only empirical variant)
      * B_emp_assessed (M = 100 CRN runs, structural-zero sensitivity on n_assessed >= 1)
  - Paired CRN bootstrap 95% CIs (2,000 resamples) including L1-L2, L8-L2, L3-L1, L8-L3.

Writes ONLY new files:
  - outputs/rev2/w7_results.json
  - outputs/rev2/w7_curves.csv

Run with:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts/rev2/w7_empirical.py
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# Ensure P\scripts and P\scripts\rev2 are on sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
P_SCRIPTS = SCRIPT_DIR.parent
for _p in (str(P_SCRIPTS), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from scipy.sparse.csgraph import dijkstra

import p03_common as common
import w3_access as w3
import w4_access2 as w4

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED = common.SEED  # 20261024
OUT = common.OUT
OUT_REV2 = OUT / "rev2"

W4_DAMAGE_CSV = OUT_REV2 / "w4_streets_damage.csv"
W4_DAMAGE_SNAPSHOT_JSON = OUT_REV2 / "w4damage_results_snapshot.json"
W4_CURVES_CSV = OUT_REV2 / "w4_curves.csv"

N_BOOT_EMP = 500
N_BOOT_AUC = 1000
N_BOOT_CRN = w4.N_BOOT  # 2000
N_RAND_B_FULL = w4.N_RAND_B_FULL  # 200
EXPECTED_FAIL_RATE = w4.EXPECTED_FAIL_RATE  # 0.10
N_WORKERS = 8

HAZ_MILD_WEIGHT_MAP = {1: 1.0, 2: 1.5, 3: 2.25}
LANDSLIDE_MULT = w4.LANDSLIDE_MULT  # 2.0 (same as B_haz)

# Required pairs first (L1-L2, L8-L2, L3-L1, L8-L3), followed by W4 cross-comparisons.
W7_PAIRED_PAIRS = [
    ("L1_twoaxis", "L2_composite"),
    ("L8_threeaxis_comp", "L2_composite"),
    ("L3_centrality", "L1_twoaxis"),
    ("L8_threeaxis_comp", "L3_centrality"),
    ("L7_haz_ca", "L1_twoaxis"),
    ("L9_consensus_ca", "L1_twoaxis"),
    ("L1_twoaxis", "L4_vuln"),
    ("L8_threeaxis_comp", "L1_twoaxis"),
    ("L7_haz_ca", "L8_threeaxis_comp"),
    ("L3_centrality", "L2_composite"),
    ("L8_threeaxis_comp", "L4_vuln"),
]

MODEL_MC_RUNS = {
    "B_emp": 200,
    "B_haz_mild": 200,
    "B_emp_noH": 100,
    "B_emp_Honly": 100,
    "B_emp_assessed": 100,
}

DAMAGE_SCORES = ["pv", "pi", "composite", "twoaxis", "pv_H", "twoaxis_H"]


# ---------------------------------------------------------------------------
# Part 1 helpers: Logistic & Cloglog MLE + neighbourhood-block bootstrap
# ---------------------------------------------------------------------------
def fit_logit_mle(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Unpenalized logistic regression MLE via damped Newton-Raphson (IRLS)."""
    def nll(b: np.ndarray) -> float:
        eta = np.clip(X @ b, -30.0, 30.0)
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))

    b = np.zeros(X.shape[1], dtype=np.float64)
    f_cur = nll(b)
    nit = 0
    for it in range(1, 51):
        nit = it
        eta = np.clip(X @ b, -30.0, 30.0)
        p = special.expit(eta)
        g = X.T @ (p - y)
        g_inf = float(np.max(np.abs(g)))
        if g_inf < 1e-10:
            return b, {"success": True, "neg_log_lik": f_cur, "grad_linf": g_inf, "nit": nit}
        w = np.maximum(p * (1.0 - p), 1e-12)
        H = (X * w[:, None]).T @ X + 1e-12 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        alpha = 1.0
        while alpha > 1e-8:
            b_new = b - alpha * step
            f_new = nll(b_new)
            if f_new <= f_cur + 1e-12:
                b, f_cur = b_new, f_new
                break
            alpha *= 0.5
        if float(np.max(np.abs(alpha * step))) < 1e-12:
            break
    p = special.expit(np.clip(X @ b, -30.0, 30.0))
    g_inf = float(np.max(np.abs(X.T @ (p - y))))
    return b, {"success": g_inf < 1e-6, "neg_log_lik": f_cur, "grad_linf": g_inf, "nit": nit}


def fit_cloglog_mle(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Unpenalized complementary log-log MLE: p = 1 - exp(-exp(X @ b))."""
    def nll(b: np.ndarray) -> float:
        eta = np.clip(X @ b, -20.0, 10.0)
        ex = np.exp(eta)
        p1 = np.maximum(-np.expm1(-ex), 1e-15)
        return float(-np.sum(y * np.log(p1) - (1.0 - y) * ex))

    def grad(b: np.ndarray) -> np.ndarray:
        eta = np.clip(X @ b, -20.0, 10.0)
        ex = np.exp(eta)
        p1 = np.maximum(-np.expm1(-ex), 1e-15)
        d = (1.0 - y) * ex - y * ex * np.exp(-ex) / p1
        return X.T @ d

    b_init = np.zeros(X.shape[1], dtype=np.float64)
    b_init[0] = -4.0
    res = optimize.minimize(
        nll, b_init, jac=grad, method="BFGS",
        options={"gtol": 1e-6, "maxiter": 200},
    )
    g_inf = float(np.max(np.abs(grad(res.x))))
    meta = {
        "success": bool(res.success or g_inf < 1e-5),
        "neg_log_lik": float(res.fun),
        "grad_linf": g_inf,
        "nit": int(res.nit),
    }
    return res.x, meta


def block_bootstrap_glm(
    X_full: np.ndarray,
    y_full: np.ndarray,
    fit_mask: np.ndarray,
    col_names: list[str],
    groups: list[np.ndarray],
    boot_picks: np.ndarray,
    link: str = "logit",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit GLM on fit_mask and compute neighbourhood-block bootstrap 95% CIs."""
    fitter = fit_logit_mle if link == "logit" else fit_cloglog_mle
    b0, fit_meta = fitter(X_full[fit_mask], y_full[fit_mask])
    assert fit_meta["success"], f"GLM ({link}) failed to converge: {fit_meta}"

    B = boot_picks.shape[0]
    p = X_full.shape[1]
    boot_b = np.empty((B, p), dtype=np.float64)
    n_fail = 0
    for i in range(B):
        idx = np.concatenate([groups[j] for j in boot_picks[i]])
        idx = idx[fit_mask[idx]]
        bi, mi = fitter(X_full[idx], y_full[idx])
        if not mi["success"]:
            n_fail += 1
        boot_b[i] = bi

    coefs: dict[str, Any] = {}
    for j, cname in enumerate(col_names):
        arr = boot_b[:, j]
        lo = float(np.percentile(arr, 2.5))
        hi = float(np.percentile(arr, 97.5))
        p_pos = float((arr >= 0.0).mean())
        p_neg = float((arr <= 0.0).mean())
        p_two = max(2.0 * min(p_pos, p_neg), 1.0 / B)
        coefs[cname] = {
            "coef": float(b0[j]),
            "se_boot": float(np.std(arr, ddof=1)),
            "ci_lo": lo,
            "ci_hi": hi,
            "ci_excludes_0": bool((lo > 0.0) or (hi < 0.0)),
            "p_boot_two_sided": p_two,
            "odds_ratio": float(np.exp(b0[j])) if link == "logit" else None,
            "or_ci_lo": float(np.exp(lo)) if link == "logit" else None,
            "or_ci_hi": float(np.exp(hi)) if link == "logit" else None,
        }

    out: dict[str, Any] = {
        "link": link,
        "n_fit": int(fit_mask.sum()),
        "n_events": int(y_full[fit_mask].sum()),
        "event_rate": float(y_full[fit_mask].mean()),
        "n_boot": int(B),
        "n_boot_nonconverged": int(n_fail),
        "fit_diagnostics": fit_meta,
        "coefficients": coefs,
    }

    if "pv" in col_names and "Hpct" in col_names:
        j_pv = col_names.index("pv")
        j_hp = col_names.index("Hpct")
        b_pv, b_hp = float(b0[j_pv]), float(b0[j_hp])
        denom = abs(b_pv) + abs(b_hp)
        rel_w_pv = abs(b_pv) / denom if denom > 0 else float("nan")
        rel_w_hp = abs(b_hp) / denom if denom > 0 else float("nan")

        # Signed share b_pv / (b_pv + b_hp) and absolute relative weight across bootstrap draws.
        abs_den_b = np.abs(boot_b[:, j_pv]) + np.abs(boot_b[:, j_hp])
        rel_w_pv_b = np.where(abs_den_b > 0, np.abs(boot_b[:, j_pv]) / abs_den_b, np.nan)
        diff_b = boot_b[:, j_hp] - boot_b[:, j_pv]

        out["relative_weights"] = {
            "abs_weight_pv": float(rel_w_pv),
            "abs_weight_Hpct": float(rel_w_hp),
            "abs_weight_pv_ci_lo": float(np.nanpercentile(rel_w_pv_b, 2.5)),
            "abs_weight_pv_ci_hi": float(np.nanpercentile(rel_w_pv_b, 97.5)),
            "ratio_pv_over_Hpct": float(b_pv / b_hp) if abs(b_hp) > 1e-12 else None,
            "ratio_Hpct_over_pv": float(b_hp / b_pv) if abs(b_pv) > 1e-12 else None,
            "diff_Hpct_minus_pv": float(b_hp - b_pv),
            "diff_Hpct_minus_pv_ci_lo": float(np.percentile(diff_b, 2.5)),
            "diff_Hpct_minus_pv_ci_hi": float(np.percentile(diff_b, 97.5)),
            "pv_ci_excludes_0": coefs["pv"]["ci_excludes_0"],
            "hpct_ci_excludes_0": coefs["Hpct"]["ci_excludes_0"],
        }

    return b0, out


def predict_calibrated_probs(
    X_pred: np.ndarray,
    beta: np.ndarray,
    target_mean: float = EXPECTED_FAIL_RATE,
    link: str = "logit",
) -> tuple[np.ndarray, dict[str, float]]:
    """Predict street probabilities at common exposure and rescale to target_mean."""
    eta = X_pred @ beta
    if link == "logit":
        p_raw = special.expit(eta)
    else:
        p_raw = -np.expm1(-np.exp(np.clip(eta, -20.0, 10.0)))
    raw_mean = float(p_raw.mean())
    scale = target_mean / raw_mean
    p_cal = p_raw * scale
    assert abs(float(p_cal.mean()) - target_mean) < 1e-12, "Calibration mean mismatch"
    assert float(p_cal.min()) > 0.0 and float(p_cal.max()) <= 1.0, (
        f"Calibrated probability out of (0,1]: [{p_cal.min()}, {p_cal.max()}]"
    )
    meta = {
        "raw_mean": raw_mean,
        "raw_min": float(p_raw.min()),
        "raw_max": float(p_raw.max()),
        "rescale_factor": float(scale),
        "cal_mean": float(p_cal.mean()),
        "cal_min": float(p_cal.min()),
        "cal_max": float(p_cal.max()),
        "cal_sd": float(p_cal.std(ddof=1)),
        "cal_max_over_min": float(p_cal.max() / p_cal.min()),
    }
    return p_cal, meta


# ---------------------------------------------------------------------------
# Exposure-controlled AUC bootstrap CIs (for fig_r2_damage)
# ---------------------------------------------------------------------------
def _auc_fast(score: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(score)
    s, yy = score[ok], y[ok]
    n1 = int(yy.sum())
    n0 = int((~yy).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(s)
    return float((r[yy].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _strat_auc_quintiles(score: np.ndarray, y: np.ndarray, n_assessed: np.ndarray) -> float:
    qbin = pd.qcut(pd.Series(n_assessed).rank(method="first"), 5, labels=False).to_numpy()
    vals, wts = [], []
    for g in range(5):
        m = qbin == g
        v = _auc_fast(score[m], y[m])
        if np.isfinite(v):
            vals.append(v)
            wts.append(int(y[m].sum()))
    return float(np.average(vals, weights=wts)) if vals else float("nan")


def compute_exposure_controlled_auc_cis(
    st_dmg: pd.DataFrame,
    groups: list[np.ndarray],
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute neighbourhood-block bootstrap 95% CIs (B=1,000) for exposure-controlled AUCs."""
    rng = np.random.default_rng(seed + 101)
    n_g = len(groups)
    y_all = st_dmg["y_mod"].to_numpy(dtype=bool)
    na_all = st_dmg["n_assessed"].to_numpy(dtype=float)
    score_vecs = {s: st_dmg[s].to_numpy(dtype=float) for s in DAMAGE_SCORES}

    # Verify exact reproduction against w4damage_results_snapshot.json.
    snap = json.loads(W4_DAMAGE_SNAPSHOT_JSON.read_text(encoding="utf-8"))
    point_raw = {}
    point_exp = {}
    for s in DAMAGE_SCORES:
        r_val = _auc_fast(score_vecs[s], y_all)
        e_val = _strat_auc_quintiles(score_vecs[s], y_all, na_all)
        assert abs(r_val - snap["streets"]["auc"]["district"][s]["auc_mod"]) < 1e-12, f"Raw AUC mismatch for {s}"
        assert abs(e_val - snap["streets"]["auc_within_exposure_quintiles"][s]) < 1e-12, f"Exp AUC mismatch for {s}"
        point_raw[s] = r_val
        point_exp[s] = e_val

    boot_exp = {s: np.empty(N_BOOT_AUC, dtype=np.float64) for s in DAMAGE_SCORES}
    for b in range(N_BOOT_AUC):
        pick = rng.integers(0, n_g, size=n_g)
        rows = np.concatenate([groups[j] for j in pick])
        yb = y_all[rows]
        nab = na_all[rows]
        # Compute quintile bins once per bootstrap replicate.
        qbin = pd.qcut(pd.Series(nab).rank(method="first"), 5, labels=False).to_numpy()
        g_masks = [qbin == g for g in range(5)]
        g_wts = [int(yb[m].sum()) for m in g_masks]
        for s in DAMAGE_SCORES:
            sb = score_vecs[s][rows]
            vals, wts = [], []
            for m, wt in zip(g_masks, g_wts):
                if wt == 0:
                    continue
                v = _auc_fast(sb[m], yb[m])
                if np.isfinite(v):
                    vals.append(v)
                    wts.append(wt)
            boot_exp[s][b] = float(np.average(vals, weights=wts)) if vals else float("nan")

    out: dict[str, Any] = {
        "n_boot": N_BOOT_AUC,
        "method": "neighbourhood_block_bootstrap_within_n_assessed_quintiles",
        "scores": {},
    }
    for s in DAMAGE_SCORES:
        arr = boot_exp[s]
        lo = float(np.nanpercentile(arr, 2.5))
        hi = float(np.nanpercentile(arr, 97.5))
        out["scores"][s] = {
            "raw_auc": point_raw[s],
            "raw_ci_lo": float(snap["streets"]["auc_ci_district"][s][0]),
            "raw_ci_hi": float(snap["streets"]["auc_ci_district"][s][1]),
            "exp_ctrl_auc": point_exp[s],
            "exp_ctrl_ci_lo": lo,
            "exp_ctrl_ci_hi": hi,
            "exp_ctrl_se_boot": float(np.nanstd(arr, ddof=1)),
        }
    return out


# ---------------------------------------------------------------------------
# Part 2: Scenario B runner (district origins; hospital, fire, combined)
# ---------------------------------------------------------------------------
def run_scenario_b_w7_model(
    model_name: str,
    p_fail: np.ndarray,
    n_mc: int,
    graph: dict[str, Any],
    lists: dict[str, np.ndarray],
    ks: list[int],
    origins_dist: dict[str, Any],
    dests_primary: dict[str, Any],
    base_d0: dict[str, np.ndarray],
    base_stats: dict[str, dict[str, dict[str, float]]],
    rng: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run Scenario B CRN Monte Carlo for one W7 failure model (district, hospital/fire/combined)."""
    t0 = time.perf_counter()
    E = graph["E_konak"]
    sc = "district"
    primary_dests = ["hospital", "fire"]

    # Draw n_mc CRN failure realizations (Konak streets only; buffer edges never fail).
    U = rng.random((n_mc, E))
    fail_masks = U < p_fail[None, :]
    realized_counts = fail_masks.sum(axis=1)
    boot_idx = rng.integers(0, n_mc, size=(N_BOOT_CRN, n_mc))

    # 1. Unprotected baseline across n_mc runs.
    A_work = graph["A0"].copy()
    unprot = {d: np.empty((n_mc, 5), dtype=np.float64) for d in primary_dests}
    for m in range(n_mc):
        w4.apply_removed_edges_ext(
            A_work, graph["data0"], graph["single_e"], graph["single_ja"],
            graph["single_jb"], graph["multi_slots"], fail_masks[m],
        )
        for dname in primary_dests:
            d1 = dijkstra(A_work, directed=False, indices=dests_primary[dname]["nodes"], min_only=True)
            d0 = base_d0[dname]
            bs = base_stats[sc][dname]
            unprot[dname][m] = w3.eval_scen_b_losses_vec(
                d1, d0, origins_dist[sc]["node_pop"], origins_dist[sc]["total_pop"],
                bs["pop_share_gt2km_pct"], bs["pop_share_gt3km_pct"], bs["harmonic_eff"],
            )

    # Pre-generate deterministic and random tasks before launching worker pool.
    det_tasks = [
        (k, lname, lists[lname][:k].astype(np.int32), primary_dests)
        for k in ks
        for lname in w4.LIST_ORDER
    ]
    rand_lists_by_k = {
        k: [(rng.choice(E, size=k, replace=False).astype(np.int32), primary_dests) for _ in range(N_RAND_B_FULL)]
        for k in ks
    }
    dest_nodes_map = {d: dests_primary[d]["nodes"] for d in primary_dests}
    prot: dict[int, dict[str, dict[str, dict[str, np.ndarray]]]] = {k: {} for k in ks}
    rand_full_res: dict[int, dict[str, np.ndarray]] = {}

    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        initializer=w4._worker_init_ext,
        initargs=(
            graph["data0"], graph["A0"].indices, graph["A0"].indptr, graph["N_lcc"],
            graph["single_e"], graph["single_ja"], graph["single_jb"], graph["multi_slots"],
            fail_masks, dest_nodes_map, origins_dist, base_d0, base_stats,
        ),
    ) as ex:
        # 2. Deterministic lists in parallel.
        t_det = time.perf_counter()
        for k, lname, out_mat in ex.map(w4._worker_eval_det_list, det_tasks, chunksize=1):
            prot[k][lname] = out_mat
            for dname in primary_dests:
                assert np.all(out_mat[sc][dname] <= unprot[dname] + 1e-7), (
                    f"Monotonicity violation: {model_name} k={k} {lname} {dname}"
                )
        print(f"    [{model_name}] det lists ({len(det_tasks)} tasks, M={n_mc}) done in {time.perf_counter() - t_det:.1f} s", flush=True)

        # 3. Full nested random baseline (200 random lists x n_mc runs).
        t_rnd = time.perf_counter()
        for k in ks:
            per_r = list(ex.map(w4._worker_eval_rand_list, rand_lists_by_k[k], chunksize=4))
            rand_full_res[k] = {
                d: np.vstack([res_r[sc][d] for res_r in per_r])  # (N_RAND_B_FULL, 5)
                for d in primary_dests
            }
        print(f"    [{model_name}] nested random ({len(ks)}x{N_RAND_B_FULL}x{n_mc}) done in {time.perf_counter() - t_rnd:.1f} s", flush=True)

    # 4. Aggregate hospital, fire, and combined (= mean of hospital & fire).
    model_out: dict[str, Any] = {
        "calibration": {
            "expected_fail_rate_target": EXPECTED_FAIL_RATE,
            "mean_p_fail": float(p_fail.mean()),
            "min_p_fail": float(p_fail.min()),
            "max_p_fail": float(p_fail.max()),
            "sd_p_fail": float(p_fail.std(ddof=1)),
            "n_mc_runs": int(n_mc),
            "n_rand_lists_nested": int(N_RAND_B_FULL),
            "realized_closures_mean": float(realized_counts.mean()),
            "realized_closures_pct": float(100.0 * realized_counts.mean() / E),
            "realized_closures_sd": float(realized_counts.std(ddof=1)),
        },
        "scopes": {sc: {}},
    }
    curve_rows: list[dict[str, Any]] = []

    # --- Single destinations: hospital, fire ---
    for dname in primary_dests:
        u_mat = unprot[dname]
        unprot_summary: dict[str, Any] = {}
        for j, mkey in enumerate(w4.SCEN_B_METRICS):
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
            for lname in w4.LIST_ORDER:
                p_mat = prot[k][lname][sc][dname]
                a_mat = np.maximum(u_mat - p_mat, 0.0)
                l_entry: dict[str, Any] = {}
                row: dict[str, Any] = {
                    "scenario": "B_protection",
                    "failure_model": model_name,
                    "origin_scope": sc,
                    "destination": dname,
                    "list_name": lname,
                    "k": k,
                    "k_pct": round(100.0 * k / E, 4),
                }
                for j, mkey in enumerate(w4.SCEN_B_METRICS):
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

            # L6_random (same nested random baseline method as W4)
            p_rand_means = rand_full_res[k][dname]
            u_means = u_mat.mean(axis=0)
            a_rand_means = np.maximum(u_means[None, :] - p_rand_means, 0.0)
            r_entry: dict[str, Any] = {
                "method": f"nested_{N_RAND_B_FULL}_random_lists_x_{n_mc}_mc_runs",
            }
            r_row: dict[str, Any] = {
                "scenario": "B_protection",
                "failure_model": model_name,
                "origin_scope": sc,
                "destination": dname,
                "list_name": "L6_random",
                "k": k,
                "k_pct": round(100.0 * k / E, 4),
            }
            for j, mkey in enumerate(w4.SCEN_B_METRICS):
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
            lists_k["L6_random"] = r_entry
            curve_rows.append(r_row)

            # Paired CRN comparisons
            paired_k: dict[str, Any] = {}
            for la, lb in W7_PAIRED_PAIRS:
                av_a = np.maximum(u_mat - prot[k][la][sc][dname], 0.0)
                av_b = np.maximum(u_mat - prot[k][lb][sc][dname], 0.0)
                paired_k[f"{la}_vs_{lb}"] = {
                    mkey: w3.paired_comparison_stats(av_a[:, j], av_b[:, j], u_mat[:, j], boot_idx)
                    for j, mkey in enumerate(w4.SCEN_B_METRICS)
                }
            by_k[str(k)] = {"lists": lists_k, "paired_comparisons": paired_k}

        model_out["scopes"][sc][dname] = {
            "unprotected_expected_loss": unprot_summary,
            "by_k": by_k,
        }

    # --- Combined destination: exact mean of hospital & fire ---
    uh_mat = unprot["hospital"]
    uf_mat = unprot["fire"]
    unprot_comb: dict[str, Any] = {}
    for j, mkey in enumerate(w4.SCEN_B_METRICS):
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
        for lname in w4.LIST_ORDER:
            ph_mat = prot[k][lname][sc]["hospital"]
            pf_mat = prot[k][lname][sc]["fire"]
            ah_mat = np.maximum(uh_mat - ph_mat, 0.0)
            af_mat = np.maximum(uf_mat - pf_mat, 0.0)
            l_entry_c: dict[str, Any] = {}
            row_c: dict[str, Any] = {
                "scenario": "B_protection",
                "failure_model": model_name,
                "origin_scope": sc,
                "destination": "combined",
                "list_name": lname,
                "k": k,
                "k_pct": round(100.0 * k / E, 4),
            }
            for j, mkey in enumerate(w4.SCEN_B_METRICS):
                sh_pt, sh_lo, sh_hi = w4.bootstrap_combined_share_ci(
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

        # Combined L6_random
        ph_rand = rand_full_res[k]["hospital"]
        pf_rand = rand_full_res[k]["fire"]
        uh_means = uh_mat.mean(axis=0)
        uf_means = uf_mat.mean(axis=0)
        ah_rand = np.maximum(uh_means[None, :] - ph_rand, 0.0)
        af_rand = np.maximum(uf_means[None, :] - pf_rand, 0.0)
        r_entry_c: dict[str, Any] = {
            "method": f"nested_{N_RAND_B_FULL}_random_lists_x_{n_mc}_mc_runs_mean_hosp_fire",
        }
        r_row_c: dict[str, Any] = {
            "scenario": "B_protection",
            "failure_model": model_name,
            "origin_scope": sc,
            "destination": "combined",
            "list_name": "L6_random",
            "k": k,
            "k_pct": round(100.0 * k / E, 4),
        }
        for j, mkey in enumerate(w4.SCEN_B_METRICS):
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

        # Combined paired CRN comparisons
        paired_k_c: dict[str, Any] = {}
        for la, lb in W7_PAIRED_PAIRS:
            av_a_h = np.maximum(uh_mat - prot[k][la][sc]["hospital"], 0.0)
            av_b_h = np.maximum(uh_mat - prot[k][lb][sc]["hospital"], 0.0)
            av_a_f = np.maximum(uf_mat - prot[k][la][sc]["fire"], 0.0)
            av_b_f = np.maximum(uf_mat - prot[k][lb][sc]["fire"], 0.0)
            paired_k_c[f"{la}_vs_{lb}"] = {
                mkey: w4.paired_combined_comparison_stats(
                    av_a_h[:, j], av_b_h[:, j], uh_mat[:, j],
                    av_a_f[:, j], av_b_f[:, j], uf_mat[:, j],
                    boot_idx,
                )
                for j, mkey in enumerate(w4.SCEN_B_METRICS)
            }
        by_k_comb[str(k)] = {"lists": lists_k_c, "paired_comparisons": paired_k_c}

    model_out["scopes"][sc]["combined"] = {
        "definition": "Equal-weight mean of hospital and fire share-averted (%) / raw losses.",
        "unprotected_expected_loss": unprot_comb,
        "by_k": by_k_comb,
    }
    print(f"  Scenario B [{model_name}] complete in {time.perf_counter() - t0:.1f} s", flush=True)
    return model_out, curve_rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    OUT_REV2.mkdir(parents=True, exist_ok=True)
    print("=== Task W7 (rev2) -- Empirical failure model & sensitivity ===", flush=True)

    # 1. Load canonical Phase 1/2/2b/W2/W4 street tables and verify exact alignment.
    strs = pd.read_csv(OUT / "ph1_streets.csv")
    ph2 = pd.read_csv(OUT / "ph2_streets_quadrants.csv")
    fam = pd.read_csv(OUT / "ph2b_streets_families.csv")
    haz = pd.read_csv(w4.W2_HAZARD_CSV)
    st_dmg = pd.read_csv(W4_DAMAGE_CSV)
    gdf_str = gpd.read_file(OUT / "ph1_layers.gpkg", layer="streets")
    gdf_str = gdf_str.set_index("OBJECTID").loc[strs["OBJECTID"]].reset_index()

    E = len(strs)
    assert E == len(ph2) == len(fam) == len(haz) == len(st_dmg) == len(gdf_str) == 11772
    assert (strs["OBJECTID"].to_numpy() == ph2["OBJECTID"].to_numpy()).all()
    assert (strs["OBJECTID"].to_numpy() == fam["OBJECTID"].to_numpy()).all()
    assert (strs["OBJECTID"].to_numpy() == haz["OBJECTID"].to_numpy()).all()
    assert (strs["OBJECTID"].to_numpy() == st_dmg["OBJECTID"].to_numpy()).all()
    assert (strs["OBJECTID"].to_numpy() == gdf_str["OBJECTID"].to_numpy()).all()

    ks = sorted(set(w4.FIXED_KS + [int(round(p / 100.0 * E)) for p in w4.PCT_KS]))

    # Reconstruct Hpct identically to w4_damage.py and assert exact match.
    hkey = (
        st_dmg["H"].to_numpy(dtype=float) * 1e4
        - st_dmg["vs30_lw_median"].fillna(st_dmg["vs30_lw_median"].median()).to_numpy(dtype=float)
    )
    hpct = stats.rankdata(hkey) / E
    assert float(np.max(np.abs(hpct - (2.0 * st_dmg["pv_H"].to_numpy() - st_dmg["pv"].to_numpy())))) < 1e-12

    pv = st_dmg["pv"].to_numpy(dtype=float)
    y_mod = st_dmg["y_mod"].to_numpy(dtype=float)
    n_assessed = st_dmg["n_assessed"].to_numpy(dtype=float)
    log_exp = np.log(n_assessed + 1.0)
    nbhd = st_dmg["nbhd"].astype(str).to_numpy()

    gkeys = np.unique(nbhd)
    groups = [np.flatnonzero(nbhd == g) for g in gkeys]
    n_nbhd = len(gkeys)

    # -----------------------------------------------------------------------
    # Part 1: Empirical street failure models + bootstrap CIs
    # -----------------------------------------------------------------------
    t_p1 = time.perf_counter()
    rng_emp = np.random.default_rng(SEED)
    boot_picks = rng_emp.integers(0, n_nbhd, size=(N_BOOT_EMP, n_nbhd))

    mask_all = np.ones(E, dtype=bool)
    mask_pos = n_assessed >= 1.0
    med_exp_all = float(np.median(n_assessed))          # 0.0
    med_exp_pos = float(np.median(n_assessed[mask_pos]))  # 7.0
    mean_exp_all = float(np.mean(n_assessed))

    X_full = np.column_stack([np.ones(E), pv, hpct, log_exp])
    X_noH = np.column_stack([np.ones(E), pv, log_exp])
    X_Honly = np.column_stack([np.ones(E), hpct, log_exp])

    # Primary fits (ALL 11,772 streets, logistic MLE)
    b_emp, fit_emp = block_bootstrap_glm(
        X_full, y_mod, mask_all, ["intercept", "pv", "Hpct", "log_exp"], groups, boot_picks, link="logit"
    )
    b_noH, fit_noH = block_bootstrap_glm(
        X_noH, y_mod, mask_all, ["intercept", "pv", "log_exp"], groups, boot_picks, link="logit"
    )
    b_Honly, fit_Honly = block_bootstrap_glm(
        X_Honly, y_mod, mask_all, ["intercept", "Hpct", "log_exp"], groups, boot_picks, link="logit"
    )

    # Link-function sensitivity (cloglog on ALL 11,772 streets)
    b_clog, fit_clog = block_bootstrap_glm(
        X_full, y_mod, mask_all, ["intercept", "pv", "Hpct", "log_exp"], groups, boot_picks, link="cloglog"
    )

    # Structural-zero sensitivity (conditioned on n_assessed >= 1, n = 4,662 streets)
    b_emp_pos, fit_emp_pos = block_bootstrap_glm(
        X_full, y_mod, mask_pos, ["intercept", "pv", "Hpct", "log_exp"], groups, boot_picks, link="logit"
    )
    b_noH_pos, fit_noH_pos = block_bootstrap_glm(
        X_noH, y_mod, mask_pos, ["intercept", "pv", "log_exp"], groups, boot_picks, link="logit"
    )
    b_Honly_pos, fit_Honly_pos = block_bootstrap_glm(
        X_Honly, y_mod, mask_pos, ["intercept", "Hpct", "log_exp"], groups, boot_picks, link="logit"
    )

    # Predict p_e at common exposure and rescale to mean 10%.
    X_pred_full_all = np.column_stack([np.ones(E), pv, hpct, np.full(E, np.log(med_exp_all + 1.0))])
    X_pred_noH_all = np.column_stack([np.ones(E), pv, np.full(E, np.log(med_exp_all + 1.0))])
    X_pred_Honly_all = np.column_stack([np.ones(E), hpct, np.full(E, np.log(med_exp_all + 1.0))])
    X_pred_full_posmed = np.column_stack([np.ones(E), pv, hpct, np.full(E, np.log(med_exp_pos + 1.0))])

    p_emp, cal_emp = predict_calibrated_probs(X_pred_full_all, b_emp, EXPECTED_FAIL_RATE, link="logit")
    p_emp_noH, cal_noH = predict_calibrated_probs(X_pred_noH_all, b_noH, EXPECTED_FAIL_RATE, link="logit")
    p_emp_Honly, cal_Honly = predict_calibrated_probs(X_pred_Honly_all, b_Honly, EXPECTED_FAIL_RATE, link="logit")
    p_emp_clog, cal_clog = predict_calibrated_probs(X_pred_full_all, b_clog, EXPECTED_FAIL_RATE, link="cloglog")
    p_emp_at_posmed, _ = predict_calibrated_probs(X_pred_full_posmed, b_emp, EXPECTED_FAIL_RATE, link="logit")
    p_emp_assessed, cal_emp_pos = predict_calibrated_probs(X_pred_full_posmed, b_emp_pos, EXPECTED_FAIL_RATE, link="logit")

    # Also build B_haz_mild (1 : 1.5 : 2.25 for H=1,2,3; x2 landslide, rescaled to 10%).
    H = haz["H"].to_numpy(dtype=int)
    ls = haz["landslide_flag"].to_numpy(dtype=int)
    r_haz_mild = np.array([HAZ_MILD_WEIGHT_MAP[int(h)] for h in H], dtype=np.float64) * np.where(
        ls == 1, LANDSLIDE_MULT, 1.0
    )
    c_haz_mild = EXPECTED_FAIL_RATE / float(r_haz_mild.mean())
    p_haz_mild = c_haz_mild * r_haz_mild
    assert abs(float(p_haz_mild.mean()) - EXPECTED_FAIL_RATE) < 1e-12
    assert float(p_haz_mild.min()) > 0.0 and float(p_haz_mild.max()) <= 1.0

    # Reference W4 failure models (for correlation diagnostics & build_w4_priority_lists).
    p_ke_ref = (EXPECTED_FAIL_RATE / float(pv.mean())) * pv
    r_haz_ref = np.array([w4.HAZ_WEIGHT_MAP[int(h)] for h in H], dtype=np.float64) * np.where(
        ls == 1, LANDSLIDE_MULT, 1.0
    )
    p_haz_ref = (EXPECTED_FAIL_RATE / float(r_haz_ref.mean())) * r_haz_ref
    r_mix_ref = np.sqrt(p_ke_ref * p_haz_ref)
    p_mix_ref = (EXPECTED_FAIL_RATE / float(r_mix_ref.mean())) * r_mix_ref

    print(
        f"  Part 1 GLMs & block-bootstrap (B={N_BOOT_EMP}, {n_nbhd} nbhd) done in {time.perf_counter() - t_p1:.1f} s",
        flush=True,
    )
    rw = fit_emp["relative_weights"]
    print(
        f"    B_emp (ALL, n={E}): pv={fit_emp['coefficients']['pv']['coef']:+.4f} "
        f"[{fit_emp['coefficients']['pv']['ci_lo']:+.4f}, {fit_emp['coefficients']['pv']['ci_hi']:+.4f}], "
        f"Hpct={fit_emp['coefficients']['Hpct']['coef']:+.4f} "
        f"[{fit_emp['coefficients']['Hpct']['ci_lo']:+.4f}, {fit_emp['coefficients']['Hpct']['ci_hi']:+.4f}], "
        f"rel_w_pv={rw['abs_weight_pv']:.3f}",
        flush=True,
    )
    rwp = fit_emp_pos["relative_weights"]
    print(
        f"    B_emp_assessed (n={int(mask_pos.sum())}): pv={fit_emp_pos['coefficients']['pv']['coef']:+.4f} "
        f"[{fit_emp_pos['coefficients']['pv']['ci_lo']:+.4f}, {fit_emp_pos['coefficients']['pv']['ci_hi']:+.4f}], "
        f"Hpct={fit_emp_pos['coefficients']['Hpct']['coef']:+.4f} "
        f"[{fit_emp_pos['coefficients']['Hpct']['ci_lo']:+.4f}, {fit_emp_pos['coefficients']['Hpct']['ci_hi']:+.4f}], "
        f"rel_w_pv={rwp['abs_weight_pv']:.3f}",
        flush=True,
    )

    # Exposure-controlled AUC block-bootstrap CIs (for fig_r2_damage).
    t_auc = time.perf_counter()
    damage_exp_auc_cis = compute_exposure_controlled_auc_cis(st_dmg, groups, seed=SEED)
    print(f"  Exposure-controlled AUC bootstrap CIs (B={N_BOOT_AUC}) done in {time.perf_counter() - t_auc:.1f} s", flush=True)

    # -----------------------------------------------------------------------
    # Part 2: Extended graph, origins, destinations, lists, Scenario B
    # -----------------------------------------------------------------------
    bina, _, mahalle, _ = common.load_district()
    fac_gdf = gpd.read_file(w4.FACILITIES_GPKG, layer="facilities")
    if fac_gdf.crs != gdf_str.crs:
        fac_gdf = fac_gdf.to_crs(gdf_str.crs)

    graph_konak = w3.build_lcc_graph(gdf_str.geometry.values)
    graph_ext = w4.build_extended_lcc_graph(gdf_str, mahalle)
    w4.verify_extended_csr_equivalence(graph_ext)
    origins_ext, _, dests_ext, _ = w4.snap_origins_and_destinations(graph_ext, graph_konak, bina, fac_gdf)

    origins_dist = {"district": origins_ext["district"]}
    dests_primary = {d: dests_ext[d] for d in ("hospital", "fire")}
    base_d0 = {
        d: dijkstra(graph_ext["A0"], directed=False, indices=dests_primary[d]["nodes"], min_only=True)
        for d in ("hospital", "fire")
    }
    base_stats = {
        "district": {
            d: w3.compute_baseline_stats(
                base_d0[d], origins_dist["district"]["node_pop"], origins_dist["district"]["total_pop"]
            )
            for d in ("hospital", "fire")
        }
    }

    lists, _ = w4.build_w4_priority_lists(
        strs, ph2, fam, haz, graph_ext, ks, {"B_ke": p_ke_ref, "B_haz": p_haz_ref, "B_mix": p_mix_ref}
    )

    w7_p_models = {
        "B_emp": p_emp,
        "B_haz_mild": p_haz_mild,
        "B_emp_noH": p_emp_noH,
        "B_emp_Honly": p_emp_Honly,
        "B_emp_assessed": p_emp_assessed,
    }

    # Diagnostic table: mean p_e per list at k=500 across W7 failure models.
    list_p_profiles_k500: dict[str, dict[str, float]] = {}
    for lname in w4.LIST_ORDER:
        s500 = lists[lname][:500]
        list_p_profiles_k500[lname] = {
            f"mean_p_{mname}": float(pm[s500].mean()) for mname, pm in w7_p_models.items()
        }

    # Probability correlations across failure models.
    prob_corrs = {
        "B_emp_vs_B_ke_spearman": float(stats.spearmanr(p_emp, p_ke_ref).statistic),
        "B_emp_vs_B_haz_spearman": float(stats.spearmanr(p_emp, p_haz_ref).statistic),
        "B_emp_vs_B_mix_spearman": float(stats.spearmanr(p_emp, p_mix_ref).statistic),
        "B_emp_vs_B_emp_at_posmed_pearson": float(np.corrcoef(p_emp, p_emp_at_posmed)[0, 1]),
        "B_emp_vs_B_emp_cloglog_pearson": float(np.corrcoef(p_emp, p_emp_clog)[0, 1]),
        "B_emp_vs_B_emp_assessed_spearman": float(stats.spearmanr(p_emp, p_emp_assessed).statistic),
        "B_emp_vs_B_emp_assessed_pearson": float(np.corrcoef(p_emp, p_emp_assessed)[0, 1]),
        "B_emp_assessed_vs_B_mix_spearman": float(stats.spearmanr(p_emp_assessed, p_mix_ref).statistic),
        "B_haz_mild_vs_B_haz_spearman": float(stats.spearmanr(p_haz_mild, p_haz_ref).statistic),
    }

    # Run Scenario B across the 5 W7 failure models with independent deterministic RNG streams.
    res_b_models: dict[str, Any] = {}
    curves_all: list[dict[str, Any]] = []
    for idx_m, mname in enumerate(("B_emp", "B_haz_mild", "B_emp_noH", "B_emp_Honly", "B_emp_assessed")):
        n_mc = MODEL_MC_RUNS[mname]
        rng_m = np.random.default_rng(SEED + 1000 + idx_m * 100)
        print(
            f"  Running Scenario B [{mname}] (M={n_mc} CRN runs, {len(w4.LIST_ORDER)} lists + {N_RAND_B_FULL}x{n_mc} random) ...",
            flush=True,
        )
        res_m, rows_m = run_scenario_b_w7_model(
            model_name=mname,
            p_fail=w7_p_models[mname],
            n_mc=n_mc,
            graph=graph_ext,
            lists=lists,
            ks=ks,
            origins_dist=origins_dist,
            dests_primary=dests_primary,
            base_d0=base_d0,
            base_stats=base_stats,
            rng=rng_m,
        )
        res_b_models[mname] = res_m
        curves_all.extend(rows_m)

    # -----------------------------------------------------------------------
    # Write w7_curves.csv with EXACT SAME columns as w4_curves.csv
    # -----------------------------------------------------------------------
    w4_cols = pd.read_csv(W4_CURVES_CSV, nrows=0).columns.tolist()
    curves_df = pd.DataFrame(curves_all).reindex(columns=w4_cols)
    for c in curves_df.select_dtypes(include=[np.floating]).columns:
        curves_df[c] = curves_df[c].round(6)
    curves_path = OUT_REV2 / "w7_curves.csv"
    curves_df.to_csv(curves_path, index=False, encoding="utf-8")
    assert list(pd.read_csv(curves_path, nrows=0).columns) == w4_cols, "w7_curves.csv column mismatch vs w4_curves.csv"

    # -----------------------------------------------------------------------
    # Assemble and write w7_results.json (deterministic, no wall-clock fields inside data)
    # -----------------------------------------------------------------------
    results = {
        "metadata": {
            "task": "W7_empirical_failure_model_and_sensitivity",
            "seed": SEED,
            "k_values": ks,
            "k_pct_of_streets": {str(k): round(100.0 * k / E, 4) for k in ks},
            "n_streets": E,
            "n_neighbourhoods": n_nbhd,
            "n_boot_empirical_glm": N_BOOT_EMP,
            "n_boot_damage_exp_auc": N_BOOT_AUC,
            "n_boot_crn": N_BOOT_CRN,
            "n_rand_nested": N_RAND_B_FULL,
            "expected_fail_rate": EXPECTED_FAIL_RATE,
            "model_mc_runs": MODEL_MC_RUNS,
            "b_haz_mild_weights": {"1": 1.0, "2": 1.5, "3": 2.25, "landslide_mult": LANDSLIDE_MULT},
            "b_haz_mild_scale_factor": c_haz_mild,
            "b_haz_mild_unique_probs": sorted(float(v) for v in np.unique(np.round(p_haz_mild, 8))),
            "direction_contract": "Classes 1..5 with 5=least vulnerable; higher KE_ni=more resilient; pv=rank(-KE_ni)/E higher=more vulnerable; Hpct higher=worse ground hazard.",
        },
        "empirical_calibration": {
            "exposure_summary": {
                "n_streets_total": E,
                "n_streets_y_mod": int(y_mod.sum()),
                "y_mod_rate_all": float(y_mod.mean()),
                "n_streets_n_assessed_eq_0": int((n_assessed == 0).sum()),
                "n_streets_n_assessed_ge_1": int(mask_pos.sum()),
                "y_mod_rate_assessed_ge_1": float(y_mod[mask_pos].mean()),
                "district_median_n_assessed": med_exp_all,
                "assessed_ge1_median_n_assessed": med_exp_pos,
                "district_mean_n_assessed": mean_exp_all,
            },
            "primary_all_streets_logit": {
                "B_emp": {**fit_emp, "prediction_calibration": cal_emp, "common_exposure_n_assessed": med_exp_all},
                "B_emp_noH": {**fit_noH, "prediction_calibration": cal_noH, "common_exposure_n_assessed": med_exp_all},
                "B_emp_Honly": {**fit_Honly, "prediction_calibration": cal_Honly, "common_exposure_n_assessed": med_exp_all},
            },
            "sensitivity_cloglog_all_streets": {
                "B_emp_cloglog": {**fit_clog, "prediction_calibration": cal_clog, "common_exposure_n_assessed": med_exp_all},
            },
            "sensitivity_assessed_ge1_logit": {
                "B_emp_assessed": {**fit_emp_pos, "prediction_calibration": cal_emp_pos, "common_exposure_n_assessed": med_exp_pos},
                "B_emp_noH_assessed": fit_noH_pos,
                "B_emp_Honly_assessed": fit_Honly_pos,
            },
            "probability_correlations": prob_corrs,
            "list_p_profiles_k500": list_p_profiles_k500,
        },
        "damage_exposure_ctrl_auc_boot": damage_exp_auc_cis,
        "scenario_b": res_b_models,
    }

    results_path = OUT_REV2 / "w7_results.json"
    common.write_json(w3._round_obj(results), results_path)

    elapsed = time.perf_counter() - t0
    print(f"\n=== W7 empirical complete in {elapsed:.1f} s ({elapsed / 60.0:.2f} min) ===", flush=True)
    print(f"  Wrote: {results_path}", flush=True)
    print(f"  Wrote: {curves_path} ({len(curves_df)} rows, {len(curves_df.columns)} cols)", flush=True)

    # Concise headline printout
    for mname in ("B_emp", "B_haz_mild", "B_emp_noH", "B_emp_Honly", "B_emp_assessed"):
        print(f"\n--- Scenario B [{mname}] (District, combined, % capped-10km loss averted) ---")
        bk = results["scenario_b"][mname]["scopes"]["district"]["combined"]["by_k"]
        for k in ks:
            ld = bk[str(k)]["lists"]
            pc = bk[str(k)]["paired_comparisons"]
            vals = {ln: ld[ln]["capped10km_loss_m"]["share_averted_pct"] for ln in w4.LIST_ORDER}
            win = max(vals, key=vals.get)
            l6 = ld["L6_random"]["capped10km_loss_m"]["share_averted_pct"]
            c12 = pc["L1_twoaxis_vs_L2_composite"]["capped10km_loss_m"]
            c82 = pc["L8_threeaxis_comp_vs_L2_composite"]["capped10km_loss_m"]
            c31 = pc["L3_centrality_vs_L1_twoaxis"]["capped10km_loss_m"]
            c83 = pc["L8_threeaxis_comp_vs_L3_centrality"]["capped10km_loss_m"]
            print(
                f"  k={k:4d} [win={win:17s} {vals[win]:5.2f}%] "
                f"L1={vals['L1_twoaxis']:5.2f} L2={vals['L2_composite']:5.2f} "
                f"L3={vals['L3_centrality']:5.2f} L4={vals['L4_vuln']:5.2f} "
                f"L8={vals['L8_threeaxis_comp']:5.2f} L6={l6:5.2f} | "
                f"L1-L2={c12['delta_share_pp']:+.2f} L8-L2={c82['delta_share_pp']:+.2f} "
                f"L3-L1={c31['delta_share_pp']:+.2f} L8-L3={c83['delta_share_pp']:+.2f}"
            )


if __name__ == "__main__":
    main()
