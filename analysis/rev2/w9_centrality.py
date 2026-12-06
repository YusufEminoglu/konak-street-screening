"""Task W9 (rev2) -- Centrality measure comparison and centrality+ground without KE_ni.

Evaluates emergency-accessibility protection (Scenario B) on the exact extended
+3 km Konak street graph, origins, destinations (hospital, fire, combined),
metrics, budgets (k = 100, 250, 500, 589, 1177), and four failure models
(B_ke, B_haz, B_mix, B_emp) from W4 and W7.

Uses M = 200 CRN runs per model (exceeding the M = 100 minimum) by replaying
the exact W4/W7 deterministic RNG streams so that:
  1. Reference lists (L1_twoaxis, L2_composite, L3_centrality = C_nach_800,
     L8_threeaxis_comp) reproduce w4_curves.csv and w7_curves.csv identically
     (verified by assertion).
  2. Cached L6_random nested baselines (N_RAND = 200 x M = 200) from
     w4_curves.csv (B_ke, B_haz, B_mix) and w7_curves.csv (B_emp) sit on the
     exact same CRN failure realizations (unprotected expectations asserted).
  3. Union minimax regret across ALL lists in W4 + W7(B_emp) + W9 compares
     every candidate on the exact same 200 CRN realizations per model.

Priority lists evaluated:
  - C_<m> (12 lists): centrality only for every m in p03_common.IMPORTANCE_COLS,
    top-k descending with ties broken by OBJECTID ascending.
  - G_<m> (5 lists): centrality + ground without KE_ni, ranked by
    (p_i(m) + p_h) / 2 descending (ties broken by OBJECTID ascending) for
    m in {nach_800, nach_n, betweenness_800, harmonic_800, gravity_bina_800},
    where p_i(m) = rankdata(m, 'average') / E and p_h = rankdata(H, 'average') / E.
  - Reference lists: L3_centrality (= C_nach_800), L8_threeaxis_comp,
    L1_twoaxis, L2_composite, and cached L6_random.

Writes ONLY new files:
  - outputs/rev2/w9_curves.csv      (exact 53-column schema of w4_curves.csv)
  - outputs/rev2/w9_results.json    (full structured results)
  - outputs/rev2/r2w9_results.json  (flat macro keys validated by make_macros.py)

Run with:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts/rev2/w9_centrality.py
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# Add P\scripts, P\scripts\rev2, and P\manuscript\src to sys.path.
SCRIPT_DIR = Path(__file__).resolve().parent
P_SCRIPTS = SCRIPT_DIR.parent
PAPER_DIR = P_SCRIPTS.parent
SRC_DIR = PAPER_DIR / "manuscript" / "src"
for _p in (str(P_SCRIPTS), str(SCRIPT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse.csgraph import dijkstra

import make_macros as MM
import p03_common as common
import ph2b_families as ph2b
import w3_access as w3
import w4_access2 as w4
import w7_empirical as w7

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED = common.SEED  # 20261024
OUT = common.OUT
OUT_REV2 = OUT / "rev2"

W4_CURVES_CSV = OUT_REV2 / "w4_curves.csv"
W7_CURVES_CSV = OUT_REV2 / "w7_curves.csv"
W4_RESULTS_JSON = OUT_REV2 / "w4_results.json"
W7_RESULTS_JSON = OUT_REV2 / "w7_results.json"

MODELS = ["B_ke", "B_haz", "B_mix", "B_emp"]
PRIMARY_DESTS = ["hospital", "fire"]
ALL_DESTS = ["hospital", "fire", "combined"]
N_MC = w4.N_MC_B  # 200 (exact W4/W7 CRN parity; exceeds M=100 minimum)
N_RAND_CACHED = w4.N_RAND_B_FULL  # 200 nested
N_BOOT_CRN = w4.N_BOOT  # 2000
EXPECTED_FAIL_RATE = w4.EXPECTED_FAIL_RATE  # 0.10
N_WORKERS = 8

C_MEASURES = list(common.IMPORTANCE_COLS)  # 12 measures
G_MEASURES = [
    "nach_800",
    "nach_n",
    "betweenness_800",
    "harmonic_800",
    "gravity_bina_800",
]
C_LIST_NAMES = [f"C_{m}" for m in C_MEASURES]
G_LIST_NAMES = [f"G_{m}" for m in G_MEASURES]
REF_EXTRA_LISTS = ["L1_twoaxis", "L2_composite", "L8_threeaxis_comp"]

# 20 unique deterministic lists evaluated by workers (L3_centrality == C_nach_800).
EVAL_LIST_ORDER = C_LIST_NAMES + G_LIST_NAMES + REF_EXTRA_LISTS
# Full curve list order emitted in w9_curves.csv (adds L3_centrality alias + L6_random).
CURVE_LIST_ORDER = (
    C_LIST_NAMES
    + G_LIST_NAMES
    + ["L1_twoaxis", "L2_composite", "L3_centrality", "L8_threeaxis_comp", "L6_random"]
)

REGRET_METRICS = {
    "cap": "averted_capped10km_loss_m_share_pct",
    "eff": "averted_eff_loss_pct_share_pct",
    "disc": "averted_disc_pop_share_pct",
}

MEASURE_SHORT = {
    "nach_800": "nach800",
    "nach_400": "nach400",
    "nain_400": "nain400",
    "nain_800": "nain800",
    "nach_n": "nachn",
    "nain_n": "nainn",
    "betweenness_400": "betw400",
    "betweenness_800": "betw800",
    "harmonic_400": "harm400",
    "harmonic_800": "harm800",
    "gravity_bina_800": "grav800",
    "reach_bina_800": "reach800",
}

LIST_SHORT = {
    **{f"C_{m}": f"c_{s}" for m, s in MEASURE_SHORT.items()},
    **{f"G_{m}": f"g_{MEASURE_SHORT[m]}" for m in G_MEASURES},
    "L1_twoaxis": "l1",
    "L2_composite": "l2",
    "L3_centrality": "l3",
    "L4_vuln": "l4",
    "L5_robust9": "l5r",
    "L5_tier5_8": "l5t",
    "L6_random": "l6",
    "L7_haz_ca": "l7",
    "L8_threeaxis_comp": "l8",
    "L9_consensus_ca": "l9",
}

KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _r6(v: float) -> float:
    return round(float(v), 6)


# ---------------------------------------------------------------------------
# Build W9 priority lists (C_<m>, G_<m>, and reference W4 lists)
# ---------------------------------------------------------------------------
def build_w9_priority_lists(
    strs: pd.DataFrame,
    ph2: pd.DataFrame,
    fam: pd.DataFrame,
    haz: pd.DataFrame,
    graph_ext: dict[str, Any],
    ks: list[int],
    p_models: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Construct 12 C_<m>, 5 G_<m>, and reference W4 lists with OBJECTID tie-breaking."""
    E = len(strs)
    oids = strs["OBJECTID"].to_numpy(dtype=np.int64)
    ke = strs["KE_ni"].to_numpy(dtype=float)
    pv = ph2["pv"].to_numpy(dtype=float)
    ca = (ph2["quad_baseline"] == "Critical Axis").to_numpy()
    H = haz["H"].to_numpy(dtype=int)
    ls = haz["landslide_flag"].to_numpy(dtype=int)
    is_core = (strs["level"] == "core").to_numpy()
    in_lcc = graph_ext["in_lcc_edge"]

    # Direction contract assertion.
    rho_ke_pv = float(stats.spearmanr(ke, pv).statistic)
    assert rho_ke_pv < -0.9999, f"Direction contract violated: rho(KE_ni, pv)={rho_ke_pv}"

    # Build W4 reference lists and verify L3_centrality parity.
    w4_lists, _ = w4.build_w4_priority_lists(
        strs, ph2, fam, haz, graph_ext, ks,
        {m: p_models[m] for m in ("B_ke", "B_haz", "B_mix")},
    )

    # Hazard percentile p_h (exact same definition as W4 L8_threeaxis_comp).
    ph = stats.rankdata(H, method="average") / E

    lists: dict[str, np.ndarray] = {}
    pi_by_measure: dict[str, np.ndarray] = {}

    for m in C_MEASURES:
        vals = strs[m].to_numpy(dtype=float)
        assert not np.isnan(vals).any(), f"NaN found in centrality measure {m}"
        pi_m = stats.rankdata(vals, method="average") / E
        pi_by_measure[m] = pi_m
        # Top-k descending by measure, ties broken by OBJECTID ascending.
        lists[f"C_{m}"] = np.lexsort((oids, -vals))

    # Assert exact identity between C_nach_800 and W4 L3_centrality.
    max_k = max(ks)
    assert np.array_equal(lists["C_nach_800"][:max_k], w4_lists["L3_centrality"][:max_k]), (
        "C_nach_800 must match W4 L3_centrality identically"
    )

    for m in G_MEASURES:
        score_g = 0.5 * (pi_by_measure[m] + ph)
        lists[f"G_{m}"] = np.lexsort((oids, -score_g))

    for ref_name in REF_EXTRA_LISTS:
        lists[ref_name] = w4_lists[ref_name]

    for lname, order in lists.items():
        assert len(order) >= max_k, f"List {lname} shorter than {max_k}"
        assert len(np.unique(order[:max_k])) == max_k, f"Duplicate streets in {lname}"

    # Profiles at k=500 and k=1177 for diagnostics.
    profiles: dict[str, dict[str, Any]] = {}
    for k in (500, 1177):
        pk: dict[str, Any] = {}
        for lname in EVAL_LIST_ORDER:
            s = lists[lname][:k]
            entry: dict[str, Any] = {
                "group": (
                    f"C_{ph2b.FAMILY_OF[lname[2:]]}" if lname.startswith("C_")
                    else ("G_ground" if lname.startswith("G_") else "reference")
                ),
                "mean_KE_ni": float(ke[s].mean()),
                "mean_pv": float(pv[s].mean()),
                "mean_H": float(H[s].mean()),
                "share_H3_pct": float(100.0 * (H[s] == 3).mean()),
                "share_H23_pct": float(100.0 * (H[s] >= 2).mean()),
                "share_landslide_pct": float(100.0 * (ls[s] == 1).mean()),
                "core_share_pct": float(100.0 * is_core[s].mean()),
                "in_baseline_CA_pct": float(100.0 * ca[s].mean()),
                "n_outside_lcc": int((~in_lcc[s]).sum()),
                "jaccard_with_C_nach_800": float(
                    len(set(s.tolist()) & set(lists["C_nach_800"][:k].tolist()))
                    / len(set(s.tolist()) | set(lists["C_nach_800"][:k].tolist()))
                ),
                "jaccard_with_L8": float(
                    len(set(s.tolist()) & set(lists["L8_threeaxis_comp"][:k].tolist()))
                    / len(set(s.tolist()) | set(lists["L8_threeaxis_comp"][:k].tolist()))
                ),
            }
            for mname in MODELS:
                entry[f"mean_p_{mname}"] = float(p_models[mname][s].mean())
            pk[lname] = entry
        profiles[str(k)] = pk

    diag = {
        "c_measures_angular": list(ph2b.ANGULAR_FAMILY),
        "c_measures_density": list(ph2b.DENSITY_FAMILY),
        "g_measures": list(G_MEASURES),
        "reference_lists": list(REF_EXTRA_LISTS) + ["L3_centrality (= C_nach_800)", "L6_random (cached)"],
        "c_nach_800_equals_l3_centrality": True,
        "ph_definition": "stats.rankdata(H, method='average') / E (identical to W4 L8_threeaxis_comp)",
        "tie_breaker": "OBJECTID ascending",
        "profiles_by_k": profiles,
    }
    return lists, diag


# ---------------------------------------------------------------------------
# Reconstruct exact failure probabilities and exact W4/W7 CRN fail_masks
# ---------------------------------------------------------------------------
def build_failure_models_and_crn_draws(
    ph2: pd.DataFrame,
    haz: pd.DataFrame,
    st_dmg: pd.DataFrame,
    ks: list[int],
    w4_res: dict[str, Any],
    w7_res: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Reconstruct p_e vectors and exact M=200 CRN fail_masks & boot_idx from W4 and W7."""
    E = len(ph2)
    pv = ph2["pv"].to_numpy(dtype=float)
    H = haz["H"].to_numpy(dtype=int)
    ls = haz["landslide_flag"].to_numpy(dtype=int)

    # W4 failure models
    p_ke = (EXPECTED_FAIL_RATE / float(pv.mean())) * pv
    r_haz = np.array([w4.HAZ_WEIGHT_MAP[int(h)] for h in H], dtype=np.float64) * np.where(
        ls == 1, w4.LANDSLIDE_MULT, 1.0
    )
    p_haz = (EXPECTED_FAIL_RATE / float(r_haz.mean())) * r_haz
    r_mix = np.sqrt(p_ke * p_haz)
    p_mix = (EXPECTED_FAIL_RATE / float(r_mix.mean())) * r_mix

    # W7 empirical failure model B_emp (reusing w7_empirical.fit_logit_mle & predict_calibrated_probs)
    hkey = (
        st_dmg["H"].to_numpy(dtype=float) * 1e4
        - st_dmg["vs30_lw_median"].fillna(st_dmg["vs30_lw_median"].median()).to_numpy(dtype=float)
    )
    hpct = stats.rankdata(hkey) / E
    y_mod = st_dmg["y_mod"].to_numpy(dtype=float)
    n_assessed = st_dmg["n_assessed"].to_numpy(dtype=float)
    X_full = np.column_stack([np.ones(E), pv, hpct, np.log(n_assessed + 1.0)])
    b_emp, fit_meta = w7.fit_logit_mle(X_full, y_mod)
    assert fit_meta["success"], f"B_emp logit fit failed: {fit_meta}"
    med_exp = float(np.median(n_assessed))
    X_pred = np.column_stack([np.ones(E), pv, hpct, np.full(E, np.log(med_exp + 1.0))])
    p_emp, _ = w7.predict_calibrated_probs(X_pred, b_emp, EXPECTED_FAIL_RATE, link="logit")

    p_models = {"B_ke": p_ke, "B_haz": p_haz, "B_mix": p_mix, "B_emp": p_emp}
    for mname, pm in p_models.items():
        assert abs(float(pm.mean()) - EXPECTED_FAIL_RATE) < 1e-12, f"{mname} mean error"
        assert float(pm.min()) > 0.0 and float(pm.max()) <= 1.0, f"{mname} bounds error"

    fail_masks_map: dict[str, np.ndarray] = {}
    boot_idx_map: dict[str, np.ndarray] = {}

    # Replay exact W4 RNG stream for B_ke, B_haz, B_mix.
    rng_w4 = np.random.default_rng(SEED)
    for k in ks:
        for _ in range(w4.N_RAND_A):
            _ = rng_w4.choice(E, size=k, replace=False)

    for mname in ("B_ke", "B_haz", "B_mix"):
        U = rng_w4.random((N_MC, E))
        fm = U < p_models[mname][None, :]
        bidx = rng_w4.integers(0, N_MC, size=(N_BOOT_CRN, N_MC))
        # Advance RNG identically to W4 random-baseline draws before next model.
        for k in ks:
            for _ in range(w4.N_RAND_B_FULL):
                _ = rng_w4.choice(E, size=k, replace=False)
        for k in ks:
            for _ in range(N_MC):
                _ = rng_w4.choice(E, size=k, replace=False)

        rc = fm.sum(axis=1)
        cal_ref = w4_res["scenario_b"][mname]["calibration"]
        assert abs(float(rc.mean()) - float(cal_ref["realized_closures_mean"])) < 1e-6, (
            f"W4 CRN replay mismatch for {mname}: {rc.mean()} vs {cal_ref['realized_closures_mean']}"
        )
        assert abs(float(rc.std(ddof=1)) - float(cal_ref["realized_closures_sd"])) < 1e-5, (
            f"W4 CRN sd mismatch for {mname}: {rc.std(ddof=1)} vs {cal_ref['realized_closures_sd']}"
        )
        fail_masks_map[mname] = fm
        boot_idx_map[mname] = bidx

    # Replay exact W7 RNG stream for B_emp (idx_m = 0 -> SEED + 1000).
    rng_w7 = np.random.default_rng(SEED + 1000)
    U_emp = rng_w7.random((N_MC, E))
    fm_emp = U_emp < p_emp[None, :]
    bidx_emp = rng_w7.integers(0, N_MC, size=(N_BOOT_CRN, N_MC))
    rc_emp = fm_emp.sum(axis=1)
    cal_emp_ref = w7_res["scenario_b"]["B_emp"]["calibration"]
    assert abs(float(rc_emp.mean()) - float(cal_emp_ref["realized_closures_mean"])) < 1e-6, (
        f"W7 B_emp CRN replay mismatch: {rc_emp.mean()} vs {cal_emp_ref['realized_closures_mean']}"
    )
    assert abs(float(rc_emp.std(ddof=1)) - float(cal_emp_ref["realized_closures_sd"])) < 1e-5, (
        f"W7 B_emp CRN sd mismatch: {rc_emp.std(ddof=1)} vs {cal_emp_ref['realized_closures_sd']}"
    )
    fail_masks_map["B_emp"] = fm_emp
    boot_idx_map["B_emp"] = bidx_emp

    return p_models, fail_masks_map, boot_idx_map


# ---------------------------------------------------------------------------
# Run Scenario B for one model across all 20 W9 lists (reusing cached L6_random)
# ---------------------------------------------------------------------------
def build_paired_comparison_list() -> list[tuple[str, str]]:
    """All paired CRN comparisons needed for W9 analysis and headline reporting."""
    pairs: list[tuple[str, str]] = []
    # 1. Every other C_<m> vs C_nach_800
    for m in C_MEASURES:
        if m != "nach_800":
            pairs.append((f"C_{m}", "C_nach_800"))
    # 2. Every G_<m> vs its corresponding C_<m> (includes G_nach_800 vs C_nach_800)
    for m in G_MEASURES:
        pairs.append((f"G_{m}", f"C_{m}"))
    # 3. Every G_<m> vs C_nach_800 (skip G_nach_800 already added)
    for m in G_MEASURES:
        if m != "nach_800":
            pairs.append((f"G_{m}", "C_nach_800"))
    # 4. Every G_<m> vs L8_threeaxis_comp
    for m in G_MEASURES:
        pairs.append((f"G_{m}", "L8_threeaxis_comp"))
    # 5. Every C_<m> vs L8_threeaxis_comp
    for m in C_MEASURES:
        pairs.append((f"C_{m}", "L8_threeaxis_comp"))
    # 6. Pairwise among G_<m> (G_m vs G_nach_800) and reference pairs
    for m in G_MEASURES:
        if m != "nach_800":
            pairs.append((f"G_{m}", "G_nach_800"))
    pairs.extend([
        ("L1_twoaxis", "L2_composite"),
        ("L8_threeaxis_comp", "L2_composite"),
        ("C_nach_800", "L1_twoaxis"),
    ])
    # Deduplicate preserving order
    seen: set[tuple[str, str]] = set()
    uniq: list[tuple[str, str]] = []
    for p in pairs:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def run_scenario_b_w9_model(
    model_name: str,
    p_fail: np.ndarray,
    fail_masks: np.ndarray,
    boot_idx: np.ndarray,
    graph: dict[str, Any],
    lists: dict[str, np.ndarray],
    ks: list[int],
    origins_dist: dict[str, Any],
    dests_primary: dict[str, Any],
    base_d0: dict[str, np.ndarray],
    base_stats: dict[str, dict[str, dict[str, float]]],
    cached_ref_df: pd.DataFrame,
    cached_ref_res: dict[str, Any],
    paired_pairs: list[tuple[str, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[int, dict[str, dict[str, np.ndarray]]], dict[str, np.ndarray]]:
    """Run M=200 CRN Scenario B for one failure model across all 20 W9 lists."""
    t0 = time.perf_counter()
    E = graph["E_konak"]
    sc = "district"
    realized_counts = fail_masks.sum(axis=1)

    # 1. Unprotected baseline across M=200 runs.
    A_work = graph["A0"].copy()
    unprot = {d: np.empty((N_MC, 5), dtype=np.float64) for d in PRIMARY_DESTS}
    for m in range(N_MC):
        w4.apply_removed_edges_ext(
            A_work, graph["data0"], graph["single_e"], graph["single_ja"],
            graph["single_jb"], graph["multi_slots"], fail_masks[m],
        )
        for dname in PRIMARY_DESTS:
            d1 = dijkstra(A_work, directed=False, indices=dests_primary[dname]["nodes"], min_only=True)
            d0 = base_d0[dname]
            bs = base_stats[sc][dname]
            unprot[dname][m] = w3.eval_scen_b_losses_vec(
                d1, d0, origins_dist[sc]["node_pop"], origins_dist[sc]["total_pop"],
                bs["pop_share_gt2km_pct"], bs["pop_share_gt3km_pct"], bs["harmonic_eff"],
            )

    # 2. Evaluate all 20 deterministic lists x 5 budgets in parallel.
    det_tasks = [
        (k, lname, lists[lname][:k].astype(np.int32), PRIMARY_DESTS)
        for k in ks
        for lname in EVAL_LIST_ORDER
    ]
    dest_nodes_map = {d: dests_primary[d]["nodes"] for d in PRIMARY_DESTS}
    prot: dict[int, dict[str, dict[str, np.ndarray]]] = {k: {} for k in ks}

    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        initializer=w4._worker_init_ext,
        initargs=(
            graph["data0"], graph["A0"].indices, graph["A0"].indptr, graph["N_lcc"],
            graph["single_e"], graph["single_ja"], graph["single_jb"], graph["multi_slots"],
            fail_masks, dest_nodes_map, origins_dist, base_d0, base_stats,
        ),
    ) as ex:
        t_det = time.perf_counter()
        for k, lname, out_mat in ex.map(w4._worker_eval_det_list, det_tasks, chunksize=1):
            prot[k][lname] = out_mat[sc]
            for dname in PRIMARY_DESTS:
                assert np.all(out_mat[sc][dname] <= unprot[dname] + 1e-7), (
                    f"Monotonicity violation: {model_name} k={k} {lname} {dname}"
                )
        print(
            f"    [{model_name}] {len(det_tasks)} tasks (20 lists x 5 k, M={N_MC}) done in "
            f"{time.perf_counter() - t_det:.1f} s",
            flush=True,
        )

    # 3. Verify exact parity against cached W4/W7 reference rows & L6_random.
    ref_slice = cached_ref_df[
        (cached_ref_df["scenario"] == "B_protection")
        & (cached_ref_df["failure_model"] == model_name)
        & (cached_ref_df["origin_scope"] == sc)
    ]
    l6_cached_rows: dict[tuple[str, int], dict[str, Any]] = {}
    for dname in ALL_DESTS:
        for k in ks:
            r_l6 = ref_slice[
                (ref_slice["destination"] == dname)
                & (ref_slice["list_name"] == "L6_random")
                & (ref_slice["k"] == k)
            ]
            assert len(r_l6) == 1, f"Missing cached L6_random for {model_name} {dname} k={k}"
            l6_cached_rows[(dname, k)] = r_l6.iloc[0].to_dict()

    # Check unprotected mean parity vs cached L6_random rows.
    for dname in PRIMARY_DESTS:
        u_cap = float(unprot[dname][:, 0].mean())
        c_cap = float(l6_cached_rows[(dname, 500)]["unprot_capped10km_loss_m"])
        assert abs(u_cap - c_cap) < 1e-3, (
            f"Unprotected cap mismatch vs cached {model_name} {dname}: {u_cap} vs {c_cap}"
        )

    # 4. Aggregate single destinations (hospital, fire) and combined.
    model_out: dict[str, Any] = {
        "calibration": {
            "expected_fail_rate_target": EXPECTED_FAIL_RATE,
            "mean_p_fail": float(p_fail.mean()),
            "min_p_fail": float(p_fail.min()),
            "max_p_fail": float(p_fail.max()),
            "sd_p_fail": float(p_fail.std(ddof=1)),
            "n_mc_runs": int(N_MC),
            "n_rand_lists_nested_cached": int(N_RAND_CACHED),
            "crn_source": "exact_w4_replay" if model_name != "B_emp" else "exact_w7_replay",
            "realized_closures_mean": float(realized_counts.mean()),
            "realized_closures_pct": float(100.0 * realized_counts.mean() / E),
            "realized_closures_sd": float(realized_counts.std(ddof=1)),
        },
        "scopes": {sc: {}},
    }
    curve_rows: list[dict[str, Any]] = []

    def _verify_ref_match(dname: str, k: int, lname_w9: str, share_cap: float) -> None:
        alias_map = {
            "C_nach_800": "L3_centrality",
            "L1_twoaxis": "L1_twoaxis",
            "L2_composite": "L2_composite",
            "L8_threeaxis_comp": "L8_threeaxis_comp",
        }
        if lname_w9 not in alias_map:
            return
        ref_lname = alias_map[lname_w9]
        r_ref = ref_slice[
            (ref_slice["destination"] == dname)
            & (ref_slice["list_name"] == ref_lname)
            & (ref_slice["k"] == k)
        ]
        assert len(r_ref) == 1, f"Missing reference row {model_name} {dname} {ref_lname} k={k}"
        ref_val = float(r_ref.iloc[0]["averted_capped10km_loss_m_share_pct"])
        assert abs(share_cap - ref_val) < 1e-4, (
            f"Reference parity failed for {model_name} {dname} k={k} {lname_w9} vs {ref_lname}: "
            f"{share_cap:.6f} vs {ref_val:.6f}"
        )

    # --- Single destinations: hospital, fire ---
    for dname in PRIMARY_DESTS:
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
            for lname in EVAL_LIST_ORDER:
                p_mat = prot[k][lname][dname]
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
                _verify_ref_match(dname, k, lname, l_entry["capped10km_loss_m"]["share_averted_pct"])
                lists_k[lname] = l_entry
                curve_rows.append(row)

                # Also emit L3_centrality reference alias identical to C_nach_800.
                if lname == "C_nach_800":
                    l3_row = dict(row)
                    l3_row["list_name"] = "L3_centrality"
                    curve_rows.append(l3_row)
                    lists_k["L3_centrality"] = l_entry

            # Reused cached L6_random row and JSON summary.
            l6_json = cached_ref_res["scenario_b"][model_name]["scopes"][sc][dname]["by_k"][str(k)]["lists"]["L6_random"]
            lists_k["L6_random"] = l6_json
            curve_rows.append(dict(l6_cached_rows[(dname, k)]))

            # Paired CRN comparisons
            paired_k: dict[str, Any] = {}
            for la, lb in paired_pairs:
                av_a = np.maximum(u_mat - prot[k][la][dname], 0.0)
                av_b = np.maximum(u_mat - prot[k][lb][dname], 0.0)
                paired_k[f"{la}_vs_{lb}"] = {
                    mkey: w3.paired_comparison_stats(av_a[:, j], av_b[:, j], u_mat[:, j], boot_idx)
                    for j, mkey in enumerate(w4.SCEN_B_METRICS)
                }
            by_k[str(k)] = {"lists": lists_k, "paired_comparisons": paired_k}

        model_out["scopes"][sc][dname] = {
            "unprotected_expected_loss": unprot_summary,
            "by_k": by_k,
        }

    # --- Combined destination: exact equal-weight mean of hospital & fire ---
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
        for lname in EVAL_LIST_ORDER:
            ph_mat = prot[k][lname]["hospital"]
            pf_mat = prot[k][lname]["fire"]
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
            _verify_ref_match("combined", k, lname, l_entry_c["capped10km_loss_m"]["share_averted_pct"])
            lists_k_c[lname] = l_entry_c
            curve_rows.append(row_c)

            if lname == "C_nach_800":
                l3_row_c = dict(row_c)
                l3_row_c["list_name"] = "L3_centrality"
                curve_rows.append(l3_row_c)
                lists_k_c["L3_centrality"] = l_entry_c

        # Reused cached L6_random combined row & JSON summary.
        l6_comb_json = cached_ref_res["scenario_b"][model_name]["scopes"][sc]["combined"]["by_k"][str(k)]["lists"]["L6_random"]
        lists_k_c["L6_random"] = l6_comb_json
        curve_rows.append(dict(l6_cached_rows[("combined", k)]))

        # Combined paired CRN comparisons
        paired_k_c: dict[str, Any] = {}
        for la, lb in paired_pairs:
            av_a_h = np.maximum(uh_mat - prot[k][la]["hospital"], 0.0)
            av_b_h = np.maximum(uh_mat - prot[k][lb]["hospital"], 0.0)
            av_a_f = np.maximum(uf_mat - prot[k][la]["fire"], 0.0)
            av_b_f = np.maximum(uf_mat - prot[k][lb]["fire"], 0.0)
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
    print(f"  Scenario B [{model_name}] complete in {time.perf_counter() - t0:.1f} s (all W4/W7 refs verified)", flush=True)
    return model_out, curve_rows, prot, unprot


# ---------------------------------------------------------------------------
# Union minimax regret across ALL lists in W4 + W7(B_emp) + W9
# ---------------------------------------------------------------------------
def compute_union_regret(
    c4: pd.DataFrame,
    c7: pd.DataFrame,
    c9: pd.DataFrame,
) -> dict[str, Any]:
    """Compute minimax regret over the deduplicated union of ALL lists in W4 + W7(B_emp) + W9.

    Deduplication rules:
      - L3_centrality (W4/W7) is identical to C_nach_800 (W9); kept once as
        ``C_nach_800`` (noted with alias ``L3_centrality``).
      - L1_twoaxis, L2_composite, L8_threeaxis_comp, L6_random are verified
        identical across W4/W7 and W9 and kept once.
      - L6_random is reported for reference and excluded from the best-list
        benchmark (matching w6_regret.py and w7_regret.py).
    """
    def _filt(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
        return df[
            (df["scenario"] == "B_protection")
            & (df["origin_scope"] == "district")
            & (df["destination"].isin(ALL_DESTS))
            & (df["failure_model"].isin(models))
        ].copy()

    f4 = _filt(c4, ["B_ke", "B_haz", "B_mix"])
    f7 = _filt(c7, ["B_emp"])
    f9 = _filt(c9, MODELS)

    # Drop L3_centrality alias everywhere so C_nach_800 is the unique canonical name.
    f4 = f4[f4["list_name"] != "L3_centrality"].copy()
    f7 = f7[f7["list_name"] != "L3_centrality"].copy()
    f9 = f9[f9["list_name"] != "L3_centrality"].copy()

    # Keep non-overlapping W4/W7 lists + all W9 lists (after verifying overlap equality).
    w9_names = set(f9["list_name"].unique())
    ref_base = pd.concat([f4, f7], ignore_index=True)

    # Assert exact overlap match on shared list names (L1, L2, L8, L6_random).
    shared = w9_names & set(ref_base["list_name"].unique())
    for ln in sorted(shared):
        m_ref = ref_base[ref_base["list_name"] == ln].set_index(["failure_model", "destination", "k"])
        m_w9 = f9[f9["list_name"] == ln].set_index(["failure_model", "destination", "k"])
        diff = (m_ref["averted_capped10km_loss_m_share_pct"] - m_w9["averted_capped10km_loss_m_share_pct"]).abs().max()
        assert float(diff) < 1e-4, f"Union overlap mismatch for {ln}: max diff={diff}"

    extra_w47 = ref_base[~ref_base["list_name"].isin(w9_names)].copy()
    union_df = pd.concat([f9, extra_w47], ignore_index=True)

    all_lists = sorted(union_df["list_name"].unique().tolist())
    det_lists = [x for x in all_lists if x != "L6_random"]
    assert len(det_lists) == 25, f"Expected 25 unique det lists in union, got {len(det_lists)}: {det_lists}"

    out: dict[str, Any] = {
        "models": list(MODELS),
        "n_unique_det_lists": len(det_lists),
        "det_lists": det_lists,
        "alias_deduplicated": {"C_nach_800": "L3_centrality"},
        "reference_excluded_from_best": "L6_random",
        "by_dest_metric_k": {},
    }

    for dest in ALL_DESTS:
        out["by_dest_metric_k"][dest] = {}
        for mkey, col in REGRET_METRICS.items():
            out["by_dest_metric_k"][dest][mkey] = {}
            sub = union_df[union_df["destination"] == dest]
            for k in sorted(sub["k"].unique()):
                g = sub[sub["k"] == k]
                piv = g.pivot_table(index="list_name", columns="failure_model", values=col)[MODELS]
                cand = piv.loc[det_lists]
                best_per_model = cand.max(axis=0)
                best_list_per_model = cand.idxmax(axis=0)
                reg = best_per_model - piv

                rows_ranked: list[dict[str, Any]] = []
                for ln in piv.index:
                    reg_vals = {m: float(reg.loc[ln, m]) for m in MODELS}
                    sh_vals = {m: float(piv.loc[ln, m]) for m in MODELS}
                    binding = max(MODELS, key=lambda m: reg_vals[m])
                    rows_ranked.append({
                        "list": str(ln),
                        "alias": "L3_centrality" if ln == "C_nach_800" else None,
                        "is_random": bool(ln == "L6_random"),
                        "family": (
                            f"C_{ph2b.FAMILY_OF[ln[2:]]}" if str(ln).startswith("C_")
                            else ("G_ground" if str(ln).startswith("G_") else "W4_W7")
                        ),
                        "shares_pct": sh_vals,
                        "regrets_pp": reg_vals,
                        "max_regret_pp": float(max(reg_vals.values())),
                        "binding_model": binding,
                        "mean_share_pct": float(np.mean(list(sh_vals.values()))),
                    })

                det_ranked = sorted(
                    [r for r in rows_ranked if not r["is_random"]],
                    key=lambda r: (r["max_regret_pp"], -r["mean_share_pct"]),
                )
                for rank_i, r in enumerate(det_ranked, start=1):
                    r["rank"] = rank_i
                l6_row = next(r for r in rows_ranked if r["is_random"])
                l6_row["rank"] = None

                # Best within C_<m> and within G_<m> by max_regret
                c_ranked = [r for r in det_ranked if r["list"].startswith("C_")]
                g_ranked = [r for r in det_ranked if r["list"].startswith("G_")]

                out["by_dest_metric_k"][dest][mkey][str(int(k))] = {
                    "best_per_model": {
                        m: {"list": str(best_list_per_model[m]), "share_pct": float(best_per_model[m])}
                        for m in MODELS
                    },
                    "minimax_winner": det_ranked[0]["list"],
                    "minimax_max_regret_pp": det_ranked[0]["max_regret_pp"],
                    "minimax_runner_up": det_ranked[1]["list"],
                    "minimax_runner_up_max_regret_pp": det_ranked[1]["max_regret_pp"],
                    "best_C_by_minimax": c_ranked[0]["list"],
                    "best_C_minimax_max_regret_pp": c_ranked[0]["max_regret_pp"],
                    "best_G_by_minimax": g_ranked[0]["list"],
                    "best_G_minimax_max_regret_pp": g_ranked[0]["max_regret_pp"],
                    "ranked_det_lists": det_ranked,
                    "L6_random": l6_row,
                }
    return out


# ---------------------------------------------------------------------------
# Family comparison (angular vs density) and G vs C / G vs L8 headlines
# ---------------------------------------------------------------------------
def build_family_and_headline_summaries(
    res_b: dict[str, Any],
    union_regret: dict[str, Any],
    ks: list[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Summarize angular vs density centrality families and headline paired CRN comparisons."""
    family_summary: dict[str, Any] = {}
    headline_pairs: dict[str, Any] = {}

    for k in ks:
        ks_str = str(k)
        reg_k = union_regret["by_dest_metric_k"]["combined"]["cap"][ks_str]
        reg_map = {r["list"]: r for r in reg_k["ranked_det_lists"]}

        # Family summary for combined capped-10km
        fam_k: dict[str, Any] = {"by_model": {}, "by_regret": {}}
        for mname in MODELS:
            ld = res_b[mname]["scopes"]["district"]["combined"]["by_k"][ks_str]["lists"]
            ang_vals = {f"C_{m}": float(ld[f"C_{m}"]["capped10km_loss_m"]["share_averted_pct"]) for m in ph2b.ANGULAR_FAMILY}
            den_vals = {f"C_{m}": float(ld[f"C_{m}"]["capped10km_loss_m"]["share_averted_pct"]) for m in ph2b.DENSITY_FAMILY}
            best_ang = max(ang_vals, key=ang_vals.get)
            best_den = max(den_vals, key=den_vals.get)
            all_c = {**ang_vals, **den_vals}
            best_c = max(all_c, key=all_c.get)
            g_vals = {f"G_{m}": float(ld[f"G_{m}"]["capped10km_loss_m"]["share_averted_pct"]) for m in G_MEASURES}
            best_g = max(g_vals, key=g_vals.get)
            fam_k["by_model"][mname] = {
                "angular_mean_pct": float(np.mean(list(ang_vals.values()))),
                "angular_median_pct": float(np.median(list(ang_vals.values()))),
                "angular_min_pct": float(np.min(list(ang_vals.values()))),
                "angular_max_pct": float(np.max(list(ang_vals.values()))),
                "angular_best_list": best_ang,
                "density_mean_pct": float(np.mean(list(den_vals.values()))),
                "density_median_pct": float(np.median(list(den_vals.values()))),
                "density_min_pct": float(np.min(list(den_vals.values()))),
                "density_max_pct": float(np.max(list(den_vals.values()))),
                "density_best_list": best_den,
                "best_C_overall": best_c,
                "best_C_overall_family": ph2b.FAMILY_OF[best_c[2:]],
                "best_C_overall_pct": all_c[best_c],
                "best_G_overall": best_g,
                "best_G_overall_pct": g_vals[best_g],
                "angular_minus_density_mean_pp": float(
                    np.mean(list(ang_vals.values())) - np.mean(list(den_vals.values()))
                ),
                "angular_minus_density_best_pp": float(ang_vals[best_ang] - den_vals[best_den]),
            }

        ang_mr = [reg_map[f"C_{m}"]["max_regret_pp"] for m in ph2b.ANGULAR_FAMILY]
        den_mr = [reg_map[f"C_{m}"]["max_regret_pp"] for m in ph2b.DENSITY_FAMILY]
        ang_ms = [reg_map[f"C_{m}"]["mean_share_pct"] for m in ph2b.ANGULAR_FAMILY]
        den_ms = [reg_map[f"C_{m}"]["mean_share_pct"] for m in ph2b.DENSITY_FAMILY]
        fam_k["by_regret"] = {
            "angular_mean_max_regret_pp": float(np.mean(ang_mr)),
            "angular_min_max_regret_pp": float(np.min(ang_mr)),
            "angular_max_max_regret_pp": float(np.max(ang_mr)),
            "angular_mean_of_mean_share_pct": float(np.mean(ang_ms)),
            "density_mean_max_regret_pp": float(np.mean(den_mr)),
            "density_min_max_regret_pp": float(np.min(den_mr)),
            "density_max_max_regret_pp": float(np.max(den_mr)),
            "density_mean_of_mean_share_pct": float(np.mean(den_ms)),
        }
        family_summary[ks_str] = fam_k

        # Headline paired CRN comparisons (combined, capped-10km)
        minimax_c_best = reg_k["best_C_by_minimax"]
        minimax_g_best = reg_k["best_G_by_minimax"]
        hp_k: dict[str, Any] = {
            "minimax_best_C": minimax_c_best,
            "minimax_best_G": minimax_g_best,
            "by_model": {},
        }
        for mname in MODELS:
            pc = res_b[mname]["scopes"]["district"]["combined"]["by_k"][ks_str]["paired_comparisons"]
            bm = fam_k["by_model"][mname]
            model_best_c = bm["best_C_overall"]
            model_best_g = bm["best_G_overall"]

            def _get_pair(a: str, b: str) -> dict[str, Any]:
                if a == b:
                    return {
                        "list_a": a, "list_b": b, "identical_lists": True,
                        "delta_share_pp": 0.0, "ci_lo_pp": 0.0, "ci_hi_pp": 0.0,
                        "p_boot_two_sided": 1.0, "win_rate_a": 0.0, "win_rate_b": 0.0, "tie_rate": 1.0,
                    }
                key = f"{a}_vs_{b}"
                if key in pc:
                    return {"list_a": a, "list_b": b, "identical_lists": False, **pc[key]["capped10km_loss_m"]}
                raise KeyError(f"Paired comparison missing: {key}")

            g_vs_c_all = {
                m: _get_pair(f"G_{m}", f"C_{m}") for m in G_MEASURES
            }
            hp_k["by_model"][mname] = {
                "best_C_model_vs_C_nach_800": _get_pair(model_best_c, "C_nach_800"),
                "best_C_minimax_vs_C_nach_800": _get_pair(minimax_c_best, "C_nach_800"),
                "G_nach_800_vs_C_nach_800": _get_pair("G_nach_800", "C_nach_800"),
                "best_G_model_vs_L8": _get_pair(model_best_g, "L8_threeaxis_comp"),
                "best_G_minimax_vs_L8": _get_pair(minimax_g_best, "L8_threeaxis_comp"),
                "G_nach_800_vs_L8": _get_pair("G_nach_800", "L8_threeaxis_comp"),
                "G_vs_C_by_measure": g_vs_c_all,
            }
        headline_pairs[ks_str] = hp_k

    return family_summary, headline_pairs


# ---------------------------------------------------------------------------
# Flat macro JSON builder & make_macros.py validator
# ---------------------------------------------------------------------------
def build_r2w9_macros(
    results: dict[str, Any],
) -> dict[str, int | float]:
    """Build strictly flat snake_case macro dict for r2w9_results.json."""
    meta = results["metadata"]
    res_b = results["scenario_b"]
    reg = results["union_regret"]["by_dest_metric_k"]["combined"]["cap"]
    fam = results["family_summary"]
    hp = results["headline_paired_comparisons"]

    out: dict[str, int | float] = {
        "n_streets": int(meta["n_streets"]),
        "mc_runs_n": int(meta["n_mc_runs"]),
        "n_rand_nested_n": int(meta["n_rand_nested_cached"]),
        "n_boot_crn_n": int(meta["n_boot_crn"]),
        "n_c_lists": int(len(C_LIST_NAMES)),
        "n_g_lists": int(len(G_LIST_NAMES)),
        "n_union_det_lists": int(results["union_regret"]["n_unique_det_lists"]),
    }

    for k in (500, 1177):
        ks = str(k)
        rk = reg[ks]
        out[f"regret_k{k}_minimax_max_regret_pp"] = _r6(rk["minimax_max_regret_pp"])
        out[f"regret_k{k}_runner_up_max_regret_pp"] = _r6(rk["minimax_runner_up_max_regret_pp"])
        out[f"regret_k{k}_best_c_max_regret_pp"] = _r6(rk["best_C_minimax_max_regret_pp"])
        out[f"regret_k{k}_best_g_max_regret_pp"] = _r6(rk["best_G_minimax_max_regret_pp"])

        for r in rk["ranked_det_lists"]:
            ls = LIST_SHORT[r["list"]]
            out[f"regret_k{k}_{ls}_max_regret_pp"] = _r6(r["max_regret_pp"])
            out[f"regret_k{k}_{ls}_mean_share_pct"] = _r6(r["mean_share_pct"])
            out[f"regret_k{k}_{ls}_rank"] = int(r["rank"])
        l6r = rk["L6_random"]
        out[f"regret_k{k}_l6_max_regret_pp"] = _r6(l6r["max_regret_pp"])
        out[f"regret_k{k}_l6_mean_share_pct"] = _r6(l6r["mean_share_pct"])

        # Family regret summaries
        fr = fam[ks]["by_regret"]
        out[f"fam_k{k}_ang_mean_max_regret_pp"] = _r6(fr["angular_mean_max_regret_pp"])
        out[f"fam_k{k}_ang_min_max_regret_pp"] = _r6(fr["angular_min_max_regret_pp"])
        out[f"fam_k{k}_den_mean_max_regret_pp"] = _r6(fr["density_mean_max_regret_pp"])
        out[f"fam_k{k}_den_min_max_regret_pp"] = _r6(fr["density_min_max_regret_pp"])
        out[f"fam_k{k}_ang_mean_share_pct"] = _r6(fr["angular_mean_of_mean_share_pct"])
        out[f"fam_k{k}_den_mean_share_pct"] = _r6(fr["density_mean_of_mean_share_pct"])

        for mname in MODELS:
            mk = mname.lower()
            ld = res_b[mname]["scopes"]["district"]["combined"]["by_k"][ks]["lists"]
            # Share averted (%) for all W9 lists + key reference lists
            for lname in EVAL_LIST_ORDER + ["L6_random"]:
                ls = LIST_SHORT[lname]
                out[f"{mk}_comb_k{k}_{ls}_cap_pct"] = _r6(ld[lname]["capped10km_loss_m"]["share_averted_pct"])
                if lname in (
                    "C_nach_800", "C_nach_n", "C_betweenness_800", "C_harmonic_800", "C_gravity_bina_800",
                    "G_nach_800", "G_nach_n", "G_betweenness_800", "G_harmonic_800", "G_gravity_bina_800",
                    "L8_threeaxis_comp", "L6_random",
                ):
                    out[f"{mk}_comb_k{k}_{ls}_eff_pct"] = _r6(ld[lname]["eff_loss_pct"]["share_averted_pct"])
                    out[f"{mk}_comb_k{k}_{ls}_disc_pct"] = _r6(ld[lname]["disc_pop"]["share_averted_pct"])

            # Family per-model summaries
            fm = fam[ks]["by_model"][mname]
            out[f"{mk}_comb_k{k}_ang_mean_cap_pct"] = _r6(fm["angular_mean_pct"])
            out[f"{mk}_comb_k{k}_ang_best_cap_pct"] = _r6(fm["angular_max_pct"])
            out[f"{mk}_comb_k{k}_den_mean_cap_pct"] = _r6(fm["density_mean_pct"])
            out[f"{mk}_comb_k{k}_den_best_cap_pct"] = _r6(fm["density_max_pct"])
            out[f"{mk}_comb_k{k}_c_best_cap_pct"] = _r6(fm["best_C_overall_pct"])
            out[f"{mk}_comb_k{k}_g_best_cap_pct"] = _r6(fm["best_G_overall_pct"])

            # Headline paired CRN comparisons
            hpm = hp[ks]["by_model"][mname]
            pair_map = [
                ("best_c_model_vs_cnach800", hpm["best_C_model_vs_C_nach_800"]),
                ("best_c_minimax_vs_cnach800", hpm["best_C_minimax_vs_C_nach_800"]),
                ("gnach800_vs_cnach800", hpm["G_nach_800_vs_C_nach_800"]),
                ("best_g_model_vs_l8", hpm["best_G_model_vs_L8"]),
                ("best_g_minimax_vs_l8", hpm["best_G_minimax_vs_L8"]),
                ("gnach800_vs_l8", hpm["G_nach_800_vs_L8"]),
            ]
            for m_g in G_MEASURES:
                ms_g = MEASURE_SHORT[m_g]
                if m_g != "nach_800":
                    pair_map.append((f"g_{ms_g}_vs_c_{ms_g}", hpm["G_vs_C_by_measure"][m_g]))
            for pslug, pdict in pair_map:
                out[f"{mk}_comb_k{k}_{pslug}_delta_pp"] = _r6(pdict["delta_share_pp"])
                out[f"{mk}_comb_k{k}_{pslug}_ci_lo_pp"] = _r6(pdict["ci_lo_pp"])
                out[f"{mk}_comb_k{k}_{pslug}_ci_hi_pp"] = _r6(pdict["ci_hi_pp"])
                out[f"{mk}_comb_k{k}_{pslug}_p_boot"] = _r6(pdict["p_boot_two_sided"])

    return out


def validate_macros(prefix: str, data: dict[str, int | float]) -> dict[str, Any]:
    """Validate every flat macro key using make_macros.fmt_float / fmt_int."""
    n_int, n_float = 0, 0
    for k, v in data.items():
        if not isinstance(k, str) or not KEY_RE.match(k):
            raise ValueError(f"[{prefix}] Invalid macro key: {k!r}")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"[{prefix}] Non-numeric value for {k}: {type(v).__name__}")
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            raise ValueError(f"[{prefix}] Non-finite float for {k}: {v}")
        if k.endswith("_pct") and not (0.0 <= float(v) <= 100.0001):
            raise ValueError(f"[{prefix}] _pct key out of [0,100]: {k}={v}")
        if k.endswith("_share") and not (0.0 <= float(v) <= 1.0001):
            raise ValueError(f"[{prefix}] _share key out of [0,1]: {k}={v}")

        if isinstance(v, int):
            n_int += 1
            s = MM.fmt_int(v) if abs(v) >= 1000 and not re.search(r"seed|year|date|bootstrap_B|mc_M", k) else str(v)
        else:
            n_float += 1
            s = MM.fmt_float(k, v)
        assert isinstance(s, str) and len(s) > 0, f"Empty format for {k}"

    return {"prefix": prefix, "n_keys": len(data), "n_int": n_int, "n_float": n_float}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    OUT_REV2.mkdir(parents=True, exist_ok=True)
    print("=== Task W9 (rev2) -- Centrality measure comparison & centrality+ground ===", flush=True)

    # 1. Load canonical Phase 1/2/2b/W2/W4 street tables & cached W4/W7 outputs.
    strs = pd.read_csv(OUT / "ph1_streets.csv")
    ph2 = pd.read_csv(OUT / "ph2_streets_quadrants.csv")
    fam = pd.read_csv(OUT / "ph2b_streets_families.csv")
    haz = pd.read_csv(w4.W2_HAZARD_CSV)
    st_dmg = pd.read_csv(w7.W4_DAMAGE_CSV)
    gdf_str = gpd.read_file(OUT / "ph1_layers.gpkg", layer="streets")
    gdf_str = gdf_str.set_index("OBJECTID").loc[strs["OBJECTID"]].reset_index()

    E = len(strs)
    assert E == len(ph2) == len(fam) == len(haz) == len(st_dmg) == len(gdf_str) == 11772
    assert (strs["OBJECTID"].to_numpy() == ph2["OBJECTID"].to_numpy()).all()
    assert (strs["OBJECTID"].to_numpy() == fam["OBJECTID"].to_numpy()).all()
    assert (strs["OBJECTID"].to_numpy() == haz["OBJECTID"].to_numpy()).all()
    assert (strs["OBJECTID"].to_numpy() == st_dmg["OBJECTID"].to_numpy()).all()
    assert (strs["OBJECTID"].to_numpy() == gdf_str["OBJECTID"].to_numpy()).all()

    c4 = pd.read_csv(W4_CURVES_CSV)
    c7 = pd.read_csv(W7_CURVES_CSV)
    w4_cols = c4.columns.tolist()
    assert len(w4_cols) == 53 and c7.columns.tolist() == w4_cols
    w4_res = json.loads(W4_RESULTS_JSON.read_text(encoding="utf-8"))
    w7_res = json.loads(W7_RESULTS_JSON.read_text(encoding="utf-8"))

    ks = sorted(set(w4.FIXED_KS + [int(round(p / 100.0 * E)) for p in w4.PCT_KS]))
    print(f"  Streets: {E:,} | Budgets k: {ks} | Models: {MODELS} | M={N_MC} CRN runs (exact W4/W7 replay)", flush=True)

    # 2. Build extended +3 km graph, origins, destinations, intact baselines (reusing W4 helpers).
    bina, _, mahalle, _ = common.load_district()
    fac_gdf = gpd.read_file(w4.FACILITIES_GPKG, layer="facilities")
    if fac_gdf.crs != gdf_str.crs:
        fac_gdf = fac_gdf.to_crs(gdf_str.crs)

    graph_konak = w3.build_lcc_graph(gdf_str.geometry.values)
    graph_ext = w4.build_extended_lcc_graph(gdf_str, mahalle)
    w4.verify_extended_csr_equivalence(graph_ext)
    origins_ext, _, dests_ext, _ = w4.snap_origins_and_destinations(graph_ext, graph_konak, bina, fac_gdf)

    origins_dist = {"district": origins_ext["district"]}
    dests_primary = {d: dests_ext[d] for d in PRIMARY_DESTS}
    base_d0 = {
        d: dijkstra(graph_ext["A0"], directed=False, indices=dests_primary[d]["nodes"], min_only=True)
        for d in PRIMARY_DESTS
    }
    base_stats = {
        "district": {
            d: w3.compute_baseline_stats(
                base_d0[d], origins_dist["district"]["node_pop"], origins_dist["district"]["total_pop"]
            )
            for d in PRIMARY_DESTS
        }
    }

    # 3. Reconstruct exact failure probabilities and exact M=200 CRN fail_masks & boot_idx.
    p_models, fail_masks_map, boot_idx_map = build_failure_models_and_crn_draws(
        ph2, haz, st_dmg, ks, w4_res, w7_res
    )
    print("  Verified exact CRN fail_masks replay against W4 (B_ke, B_haz, B_mix) and W7 (B_emp).", flush=True)

    # 4. Build W9 priority lists (12 C_<m>, 5 G_<m>, + L1, L2, L8).
    lists, list_diag = build_w9_priority_lists(strs, ph2, fam, haz, graph_ext, ks, p_models)
    paired_pairs = build_paired_comparison_list()
    print(f"  Built {len(EVAL_LIST_ORDER)} unique det lists (12 C_<m>, 5 G_<m>, 3 refs; L3 == C_nach_800) & {len(paired_pairs)} paired CRN comparisons.", flush=True)

    # 5. Run Scenario B across all 4 models.
    res_b_models: dict[str, Any] = {}
    curves_all: list[dict[str, Any]] = []
    for mname in MODELS:
        ref_df = c4 if mname != "B_emp" else c7
        ref_res = w4_res if mname != "B_emp" else w7_res
        res_m, rows_m, _, _ = run_scenario_b_w9_model(
            model_name=mname,
            p_fail=p_models[mname],
            fail_masks=fail_masks_map[mname],
            boot_idx=boot_idx_map[mname],
            graph=graph_ext,
            lists=lists,
            ks=ks,
            origins_dist=origins_dist,
            dests_primary=dests_primary,
            base_d0=base_d0,
            base_stats=base_stats,
            cached_ref_df=ref_df,
            cached_ref_res=ref_res,
            paired_pairs=paired_pairs,
        )
        res_b_models[mname] = res_m
        curves_all.extend(rows_m)

    # 6. Write w9_curves.csv with EXACT 53-column schema of w4_curves.csv.
    curves_df = pd.DataFrame(curves_all).reindex(columns=w4_cols)
    for c in curves_df.select_dtypes(include=[np.floating]).columns:
        curves_df[c] = curves_df[c].round(6)
    curves_path = OUT_REV2 / "w9_curves.csv"
    curves_df.to_csv(curves_path, index=False, encoding="utf-8")
    assert pd.read_csv(curves_path, nrows=0).columns.tolist() == w4_cols, "w9_curves.csv schema mismatch"
    print(f"  Wrote {curves_path} ({len(curves_df)} rows, {len(curves_df.columns)} cols)", flush=True)

    # 7. Union minimax regret across ALL lists in W4 + W7(B_emp) + W9.
    union_regret = compute_union_regret(c4, c7, curves_df)
    family_summary, headline_pairs = build_family_and_headline_summaries(res_b_models, union_regret, ks)

    # 8. Assemble and write w9_results.json (deterministic, no wall-clock fields).
    results: dict[str, Any] = {
        "metadata": {
            "task": "W9_centrality_measures_and_centrality_plus_ground",
            "seed": SEED,
            "n_streets": E,
            "k_values": ks,
            "k_pct_of_streets": {str(k): round(100.0 * k / E, 4) for k in ks},
            "models": MODELS,
            "n_mc_runs": int(N_MC),
            "n_mc_note": (
                "M=200 CRN runs per model (exceeding the M=100 minimum) replaying exact W4/W7 "
                "fail_masks and boot_idx for zero-noise parity with W4/W7 lists and cached L6_random."
            ),
            "n_rand_nested_cached": int(N_RAND_CACHED),
            "n_boot_crn": int(N_BOOT_CRN),
            "expected_fail_rate": EXPECTED_FAIL_RATE,
            "direction_contract": (
                "Classes 1..5 with 5=least vulnerable; higher KE_ni=more resilient; "
                "pv=rank(-KE_ni)/E higher=more vulnerable; p_i(m)=rank(m)/E higher=more central; "
                "p_h=rank(H)/E higher=worse ground hazard."
            ),
        },
        "priority_lists": list_diag,
        "scenario_b": res_b_models,
        "union_regret": union_regret,
        "family_summary": family_summary,
        "headline_paired_comparisons": headline_pairs,
    }

    results_path = OUT_REV2 / "w9_results.json"
    common.write_json(w3._round_obj(results), results_path)
    print(f"  Wrote {results_path}", flush=True)

    # 9. Build, validate with make_macros.py, and write r2w9_results.json.
    r2w9 = build_r2w9_macros(results)
    val_summary = validate_macros("r2w9", r2w9)
    r2w9_path = OUT_REV2 / "r2w9_results.json"
    common.write_json(r2w9, r2w9_path)
    print(
        f"  Validated & wrote {r2w9_path}: {val_summary['n_keys']} keys "
        f"({val_summary['n_int']} int, {val_summary['n_float']} float)",
        flush=True,
    )

    elapsed = time.perf_counter() - t0
    print(f"\n=== Task W9 complete in {elapsed:.1f} s ({elapsed / 60.0:.2f} min) ===", flush=True)
    _print_summary(results)


def _print_summary(results: dict[str, Any]) -> None:
    for k in (500, 1177):
        ks = str(k)
        rk = results["union_regret"]["by_dest_metric_k"]["combined"]["cap"][ks]
        print(f"\n================ k = {k} (Combined, Capped-10km, Union of 25 det lists) ================")
        print("  Best per model:", {m: f"{v['list']} ({v['share_pct']:.2f}%)" for m, v in rk["best_per_model"].items()})
        print(f"  {'Rank':>4s}  {'List':20s}  {'Family':10s}  {'B_ke':>6s}  {'B_haz':>6s}  {'B_mix':>6s}  {'B_emp':>6s}  {'MaxReg':>7s}  {'Bind':6s}  {'Mean':>6s}")
        for r in rk["ranked_det_lists"]:
            s = r["shares_pct"]
            print(
                f"  {r['rank']:4d}  {r['list']:20s}  {r['family']:10s}  "
                f"{s['B_ke']:6.2f}  {s['B_haz']:6.2f}  {s['B_mix']:6.2f}  {s['B_emp']:6.2f}  "
                f"{r['max_regret_pp']:7.2f}  {r['binding_model']:6s}  {r['mean_share_pct']:6.2f}"
            )
        l6 = rk["L6_random"]
        s6 = l6["shares_pct"]
        print(
            f"  {'ref':>4s}  {'L6_random':20s}  {'random':10s}  "
            f"{s6['B_ke']:6.2f}  {s6['B_haz']:6.2f}  {s6['B_mix']:6.2f}  {s6['B_emp']:6.2f}  "
            f"{l6['max_regret_pp']:7.2f}  {l6['binding_model']:6s}  {l6['mean_share_pct']:6.2f}"
        )

        # Family summary
        fk = results["family_summary"][ks]
        fr = fk["by_regret"]
        print(
            f"  Families (C_<m>): Angular mean_max_regret={fr['angular_mean_max_regret_pp']:.2f} pp "
            f"(min {fr['angular_min_max_regret_pp']:.2f}), mean_share={fr['angular_mean_of_mean_share_pct']:.2f}% | "
            f"Density mean_max_regret={fr['density_mean_max_regret_pp']:.2f} pp "
            f"(min {fr['density_min_max_regret_pp']:.2f}), mean_share={fr['density_mean_of_mean_share_pct']:.2f}%"
        )

        # Headline paired CRN CIs
        hp = results["headline_paired_comparisons"][ks]
        print(f"  Headline paired CRN 95% CIs (pp) [minimax best C={hp['minimax_best_C']}, best G={hp['minimax_best_G']}]:")
        for mname in MODELS:
            hm = hp["by_model"][mname]
            c_m = hm["best_C_model_vs_C_nach_800"]
            c_x = hm["best_C_minimax_vs_C_nach_800"]
            gn = hm["G_nach_800_vs_C_nach_800"]
            g_m = hm["best_G_model_vs_L8"]
            g_x = hm["best_G_minimax_vs_L8"]
            print(
                f"    {mname:5s}: bestC({c_m['list_a']})-C_nach800 = {c_m['delta_share_pp']:+.2f} [{c_m['ci_lo_pp']:+.2f}, {c_m['ci_hi_pp']:+.2f}] | "
                f"mmC({c_x['list_a']})-C_nach800 = {c_x['delta_share_pp']:+.2f} [{c_x['ci_lo_pp']:+.2f}, {c_x['ci_hi_pp']:+.2f}] | "
                f"G_nach800-C_nach800 = {gn['delta_share_pp']:+.2f} [{gn['ci_lo_pp']:+.2f}, {gn['ci_hi_pp']:+.2f}] | "
                f"bestG({g_m['list_a']})-L8 = {g_m['delta_share_pp']:+.2f} [{g_m['ci_lo_pp']:+.2f}, {g_m['ci_hi_pp']:+.2f}] | "
                f"mmG({g_x['list_a']})-L8 = {g_x['delta_share_pp']:+.2f} [{g_x['ci_lo_pp']:+.2f}, {g_x['ci_hi_pp']:+.2f}]"
            )


if __name__ == "__main__":
    main()
