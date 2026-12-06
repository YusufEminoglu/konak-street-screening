"""Rev2 Task W1 -- Indicator reliability, provenance, and KE_ni sensitivity.

Addresses Reviewer Point 1 for Paper 03 (Konak District, Izmir):
1. Verifies how B1 (road width) and B2 (sidewalk width) are constructed from
   config.yaml / build_konak.py and quantifies their street-level dependence.
2. Audits A7 (construction period) provenance across the Konak analysis universe
   (district, core, belt; Adalet excluded) and compiles a complete provenance
   table across all 14 KE_ni indicators (measured / derived / assumed / imputed
   / missing).
3. Rebuilds street-level KE_ni using the exact Phase 1 operator (BWM within
   dimensions, AHP over A/B, row-wise renormalised over available indicators,
   30 m street-to-building membership matrix from outputs/ph1_membership.npz)
   for variants V0..V7 (plus supplementary full-unobserved A7 bounds).
4. Quantifies street-level rank correlation, KE class changes (fixed
   KE_CLASS_BREAKS and Phase 2 median/tercile/quartile quantile rules), and
   Critical Axis (CA) set agreement (Jaccard, binary & 4-class Cohen's kappa,
   retention) under baseline centrality (nach_800, district medians) and across
   all 12 centrality measures.
5. Compares indicator-induced CA instability directly against the
   centrality-induced instability from Phase 2 / Phase 2b (and weight-induced
   instability from Phase 2).

Run with::

    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts/rev2/w1_reliability.py

Outputs (all new files only; no existing files modified):
- outputs/rev2/w1_results.json
- outputs/rev2/w1_streets.csv
- docs/rev2_w1_reliability_log.md

Direction contract: indicator classes are 1..5 with 5 = least vulnerable;
higher KE_ni = more resilient. Vulnerable = KE_ni < district median (strict);
central = importance >= district median.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

# Add P/scripts to sys.path so p03_common can be imported cleanly.
SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from scipy.stats import kendalltau, rankdata, spearmanr

import p03_common as common
from p03_common import (
    DIM_A,
    DIM_B,
    DIM_C,
    DOCS,
    IMPORTANCE_COLS,
    KE_CLASS_BREAKS,
    KE_CLASS_LABELS,
    OUT,
    ROOT,
    SEED,
    dimension_composite,
    ke_class,
    load_district,
    load_weights,
    weighted_mean_available,
    write_json,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PRIMARY_MEASURE = "nach_800"
QUAD_ORDER = ["Critical Axis", "Resilient Backbone", "Locally Vulnerable", "Secondary"]
ANGULAR_FAMILY = ["nach_800", "nach_400", "nach_n", "nain_400", "nain_800", "nain_n"]
DENSITY_FAMILY = [
    "betweenness_400", "betweenness_800", "harmonic_400", "harmonic_800",
    "gravity_bina_800", "reach_bina_800",
]
CONFIG_YAML = ROOT / "05_code" / "pipeline" / "konak" / "config.yaml"
REV2_OUT = OUT / "rev2"

VARIANT_SPECS = [
    ("V0", "Baseline (14 KE_ni indicators; reproduces Phase 1)"),
    ("V1", "Drop B2 (remove assumed sidewalk width)"),
    ("V2", "Drop B1 (keep B2)"),
    ("V3", "Observed A7 only (MAKS real + DASK parcel; ada_mod set to NaN)"),
    ("V4", "Drop A7 completely"),
    ("V5", "Reliability-restricted (V1 + V3: drop B2 and use observed A7 only)"),
    ("V6", "Imputed A7 lower bound (ada_mod set to class 1; missing kept NaN)"),
    ("V7", "Imputed A7 upper bound (ada_mod set to class 5; missing kept NaN)"),
]
SUPP_BOUND_SPECS = [
    ("V6_all_unobs", "All unobserved A7 lower bound (ada_mod + missing set to class 1)"),
    ("V7_all_unobs", "All unobserved A7 upper bound (ada_mod + missing set to class 5)"),
]


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------
def _r6(x: float) -> float:
    return round(float(x), 6)


def _pct(num: int | float, den: int | float) -> float:
    return _r6(100.0 * float(num) / float(den)) if den else 0.0


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    return float(np.corrcoef(rx, ry)[0, 1])


def _cohens_kappa_binary(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa between two boolean vectors (matches ph2b_families.py)."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    n = len(a)
    if n == 0:
        return float("nan")
    n11 = int((a & b).sum())
    n00 = int((~a & ~b).sum())
    n10 = int((a & ~b).sum())
    n01 = int((~a & b).sum())
    po = (n11 + n00) / n
    pe = ((n11 + n10) * (n11 + n01) + (n01 + n00) * (n10 + n00)) / (n * n)
    if abs(1.0 - pe) < 1e-15:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def _cohens_kappa_multiclass(a: np.ndarray, b: np.ndarray, classes: list[str]) -> float:
    """Cohen's kappa over a fixed set of class labels (matches ph2)."""
    n = len(a)
    if n == 0:
        return float("nan")
    idx = {c: i for i, c in enumerate(classes)}
    ai = np.array([idx[x] for x in a])
    bi = np.array([idx[x] for x in b])
    cm = np.zeros((len(classes), len(classes)), dtype=float)
    np.add.at(cm, (ai, bi), 1.0)
    po = np.trace(cm) / n
    row = cm.sum(axis=1) / n
    col = cm.sum(axis=0) / n
    pe = float((row * col).sum())
    if abs(1.0 - pe) < 1e-15:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def _quadrants(ke: np.ndarray, imp: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Phase 2 baseline 2x2 rule: vulnerable = KE < median (strict), central = imp >= median."""
    med_ke = float(np.median(ke))
    med_imp = float(np.median(imp))
    vuln = ke < med_ke
    central = imp >= med_imp
    labels = np.select(
        [central & vuln, central & ~vuln, ~central & vuln],
        ["Critical Axis", "Resilient Backbone", "Locally Vulnerable"],
        default="Secondary",
    )
    return labels, med_ke, med_imp


def _aggregate_a_to_streets(M: sparse.csr_matrix, bld_a: np.ndarray) -> np.ndarray:
    """Exact Phase 1 street A_ni: mean of non-NaN building A_ni inside 30 m buffer."""
    bld_a = np.asarray(bld_a, dtype=float)
    valid = ~np.isnan(bld_a)
    num = np.asarray(M @ np.where(valid, bld_a, 0.0)).ravel()
    den = np.asarray(M @ valid.astype(float)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)


def _pairwise_ordering_stats(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Exact concordant / discordant / tied pair counts from the contingency table."""
    ct = pd.crosstab(pd.Series(x), pd.Series(y)).sort_index(axis=0).sort_index(axis=1)
    arr = ct.to_numpy(dtype=np.int64)
    r, c = arr.shape
    concordant = 0
    discordant = 0
    for i in range(r):
        for j in range(c):
            nij = int(arr[i, j])
            if nij == 0:
                continue
            if i + 1 < r and j + 1 < c:
                concordant += nij * int(arr[i + 1:, j + 1:].sum())
            if i + 1 < r and j > 0:
                discordant += nij * int(arr[i + 1:, :j].sum())
    n = int(arr.sum())
    total_pairs = n * (n - 1) // 2
    row_sums = arr.sum(axis=1)
    col_sums = arr.sum(axis=0)
    ties_x_only = int(sum(rs * (rs - 1) // 2 for rs in row_sums))
    ties_y_only = int(sum(cs * (cs - 1) // 2 for cs in col_sums))
    ties_both = int(sum(int(v) * (int(v) - 1) // 2 for v in arr.ravel()))
    ties_x_not_y = ties_x_only - ties_both
    ties_y_not_x = ties_y_only - ties_both
    assert concordant + discordant + ties_both + ties_x_not_y + ties_y_not_x == total_pairs
    gamma = (concordant - discordant) / (concordant + discordant) if (concordant + discordant) else float("nan")
    return {
        "total_pairs": int(total_pairs),
        "concordant_pairs": int(concordant),
        "discordant_pairs": int(discordant),
        "ties_both_pairs": int(ties_both),
        "ties_b1_only_pairs": int(ties_x_not_y),
        "ties_b2_only_pairs": int(ties_y_not_x),
        "goodman_kruskal_gamma": _r6(gamma),
        "share_non_tied_concordant_pct": _pct(concordant, concordant + discordant),
        "share_all_pairs_non_discordant_pct": _pct(total_pairs - discordant, total_pairs),
        "share_all_pairs_strictly_same_or_both_tied_pct": _pct(concordant + ties_both, total_pairs),
    }


# ---------------------------------------------------------------------------
# Section 1 -- B1 / B2 dependence audit
# ---------------------------------------------------------------------------
def audit_b1_b2(yol: pd.DataFrame, cfg: dict[str, Any], bwm: dict[str, float], ahp: dict[str, float]) -> dict[str, Any]:
    """Verify B1/B2 derivation from config.yaml and quantify street-level dependence."""
    b1_cfg = cfg["gostergeler"]["B1"]
    b2_cfg = cfg["gostergeler"]["B2"]
    lane_w = float(b1_cfg["serit_genisligi_m"])
    sidewalk_ratio = float(b1_cfg["kaldirim_orani"])

    # Verify the exact formula from build_konak.py: yol_genislik_m = serit_eff * 3.5 * 1.25,
    # kaldirim_m = serit_eff * 3.5 * 0.25 = 0.20 * yol_genislik_m.
    serit_raw = pd.to_numeric(yol["serit"], errors="coerce")
    serit_eff = serit_raw.fillna(pd.to_numeric(yol["diri_lanes"], errors="coerce")).fillna(1.0)
    expected_carriage = serit_eff * lane_w
    expected_kaldirim = expected_carriage * sidewalk_ratio
    expected_width = expected_carriage + expected_kaldirim

    max_diff_width = float((yol["yol_genislik_m"] - expected_width).abs().max())
    max_diff_kaldirim = float((yol["kaldirim_m"] - expected_kaldirim).abs().max())
    expected_ratio = sidewalk_ratio / (1.0 + sidewalk_ratio)  # 0.25 / 1.25 = 0.20
    pos_mask = yol["yol_genislik_m"] > 0
    max_diff_ratio = float(
        (yol.loc[pos_mask, "kaldirim_m"] / yol.loc[pos_mask, "yol_genislik_m"] - expected_ratio).abs().max()
    )
    assert max_diff_width < 1e-12, f"width formula mismatch: {max_diff_width}"
    assert max_diff_kaldirim < 1e-12, f"kaldirim formula mismatch: {max_diff_kaldirim}"
    assert max_diff_ratio < 1e-12, f"ratio mismatch: {max_diff_ratio}"

    # Verify discrete B1 and B2 thresholds match stored values identically.
    b1_check = np.clip(np.digitize(expected_width.to_numpy(), b1_cfg["esik"]) + 1, 1, 5).astype(float)
    b2_check = np.where(
        expected_kaldirim.to_numpy() <= 0.0,
        float(b2_cfg["yok_sinif"]),
        np.digitize(expected_kaldirim.to_numpy(), b2_cfg["esik"]) + 2,
    ).astype(float)
    assert (b1_check == yol["B1"].to_numpy()).all(), "B1 threshold verification failed"
    assert (b2_check == yol["B2"].to_numpy()).all(), "B2 threshold verification failed"

    b1 = yol["B1"].to_numpy(dtype=float)
    b2 = yol["B2"].to_numpy(dtype=float)
    w_cont = yol["yol_genislik_m"].to_numpy(dtype=float)
    k_cont = yol["kaldirim_m"].to_numpy(dtype=float)
    n = len(yol)

    rho_cont, _ = spearmanr(w_cont, k_cont)
    r_cont = float(np.corrcoef(w_cont, k_cont)[0, 1])
    rho_cls, p_cls = spearmanr(b1, b2)
    tau_cls, _ = kendalltau(b1, b2)

    # Cross-tabulation B1 x B2
    ct = pd.crosstab(yol["B1"].astype(int), yol["B2"].astype(int))
    crosstab_dict = {
        str(int(r_idx)): {str(int(c_idx)): int(ct.loc[r_idx, c_idx]) for c_idx in ct.columns}
        for r_idx in ct.index
    }

    # Exact lane-to-class mapping table
    lane_map_df = pd.DataFrame({
        "serit_eff": serit_eff.astype(int),
        "yol_genislik_m": yol["yol_genislik_m"].astype(float),
        "kaldirim_m": yol["kaldirim_m"].astype(float),
        "B1": yol["B1"].astype(int),
        "B2": yol["B2"].astype(int),
    })
    lane_summary = []
    for (s_val, w_val, k_val, b1_v, b2_v), grp in lane_map_df.groupby(
        ["serit_eff", "yol_genislik_m", "kaldirim_m", "B1", "B2"], sort=True
    ):
        lane_summary.append({
            "effective_lanes": int(s_val),
            "yol_genislik_m": _r6(w_val),
            "kaldirim_m": _r6(k_val),
            "B1": int(b1_v),
            "B2": int(b2_v),
            "n_streets": int(len(grp)),
            "share_pct": _pct(len(grp), n),
        })

    # BWM weight share in B and effective AHP*BWM share in street KE_ni
    sum_bwm_b = sum(bwm[c] for c in DIM_B)
    w_b1_in_b = bwm["B1"] / sum_bwm_b
    w_b2_in_b = bwm["B2"] / sum_bwm_b
    ahp_b_str = ahp["B"] / (ahp["A"] + ahp["B"])

    # Core vs belt B1/B2 correlation
    by_level = {}
    for lvl in ("district", "core", "belt"):
        mask = np.ones(n, dtype=bool) if lvl == "district" else (yol["level"] == lvl).to_numpy()
        b1_l, b2_l = b1[mask], b2[mask]
        by_level[lvl] = {
            "n_streets": int(mask.sum()),
            "spearman_b1_b2": _r6(float(spearmanr(b1_l, b2_l).statistic)),
            "kendall_taub_b1_b2": _r6(float(kendalltau(b1_l, b2_l).statistic)),
            "share_exact_class_equal_pct": _pct(int((b1_l == b2_l).sum()), int(mask.sum())),
            "share_b2_equals_2_pct": _pct(int((b2_l == 2.0).sum()), int(mask.sum())),
            "share_serit_imputed_pct": _pct(int(yol.loc[mask, "serit_imputed"].sum()), int(mask.sum())),
        }

    ordering = _pairwise_ordering_stats(b1.astype(int), b2.astype(int))

    return {
        "formula_verification": {
            "serit_genisligi_m": lane_w,
            "kaldirim_orani": sidewalk_ratio,
            "kaldirim_to_total_width_ratio": _r6(expected_ratio),
            "b1_thresholds_m": b1_cfg["esik"],
            "b2_thresholds_m": b2_cfg["esik"],
            "b2_zero_class": int(b2_cfg["yok_sinif"]),
            "b1_config_durum": str(b1_cfg["durum"]),
            "b2_config_durum": str(b2_cfg["durum"]),
            "max_abs_diff_yol_genislik_m": max_diff_width,
            "max_abs_diff_kaldirim_m": max_diff_kaldirim,
            "max_abs_diff_ratio": max_diff_ratio,
            "exact_class_reproduction": True,
        },
        "continuous_dependence": {
            "spearman_rho": _r6(float(rho_cont)),
            "pearson_r": _r6(r_cont),
        },
        "class_dependence_district": {
            "n_streets": int(n),
            "spearman_rho": _r6(float(rho_cls)),
            "spearman_p": float(p_cls),
            "kendall_taub": _r6(float(tau_cls)),
            "n_exact_class_equal": int((b1 == b2).sum()),
            "share_exact_class_equal_pct": _pct(int((b1 == b2).sum()), n),
            "n_b2_eq_b1_plus_1": int((b2 == b1 + 1).sum()),
            "share_b2_eq_b1_plus_1_pct": _pct(int((b2 == b1 + 1).sum()), n),
            "n_b2_eq_b1_minus_1": int((b2 == b1 - 1).sum()),
            "share_b2_eq_b1_minus_1_pct": _pct(int((b2 == b1 - 1).sum()), n),
            "share_abs_diff_le_1_pct": _pct(int((np.abs(b1 - b2) <= 1).sum()), n),
            "b2_class_counts": {str(int(k)): int(v) for k, v in yol["B2"].value_counts().sort_index().items()},
            "b1_class_counts": {str(int(k)): int(v) for k, v in yol["B1"].value_counts().sort_index().items()},
            "share_b2_constant_class2_pct": _pct(int((b2 == 2.0).sum()), n),
        },
        "pairwise_ordering_district": ordering,
        "crosstab_b1_rows_b2_cols": crosstab_dict,
        "lane_to_class_mapping": lane_summary,
        "weight_shares": {
            "b1_share_in_dim_B_pct": _r6(100.0 * w_b1_in_b),
            "b2_share_in_dim_B_pct": _r6(100.0 * w_b2_in_b),
            "b1_plus_b2_share_in_dim_B_pct": _r6(100.0 * (w_b1_in_b + w_b2_in_b)),
            "ahp_dim_B_share_in_street_KE_pct": _r6(100.0 * ahp_b_str),
            "b1_effective_share_in_street_KE_pct": _r6(100.0 * ahp_b_str * w_b1_in_b),
            "b2_effective_share_in_street_KE_pct": _r6(100.0 * ahp_b_str * w_b2_in_b),
            "b1_plus_b2_effective_share_in_street_KE_pct": _r6(100.0 * ahp_b_str * (w_b1_in_b + w_b2_in_b)),
        },
        "by_level": by_level,
    }


# ---------------------------------------------------------------------------
# Section 2 -- A7 provenance and 14-indicator provenance table
# ---------------------------------------------------------------------------
def audit_provenance(
    bina: pd.DataFrame,
    yol: pd.DataFrame,
    M: sparse.csr_matrix,
    cfg: dict[str, Any],
    bwm: dict[str, float],
) -> dict[str, Any]:
    """Audit A7 provenance (district/core/belt + street buffer exposure) and all 14 indicators."""
    # --- A7 detailed provenance ---
    a7_sources = ["maks", "dask", "ada_mod", "maks_tahmin", "yok"]
    a7_labels = {
        "maks": "MAKS real construction year (official record)",
        "dask": "DASK parcel insurance policy mode (directly observed)",
        "ada_mod": "Block (ada) mode of known neighbours (min 2 known; imputed)",
        "maks_tahmin": "MAKS estimated regulation period (disabled in config)",
        "yok": "Missing (NaN in A7; row-renormalised out in V0)",
    }

    a7_by_level: dict[str, Any] = {}
    for lvl in ("district", "core", "belt"):
        sub = bina if lvl == "district" else bina[bina["level"] == lvl]
        n = len(sub)
        vc = sub["A7_kaynak"].value_counts()
        breakdown = {}
        for src in a7_sources:
            cnt = int(vc.get(src, 0))
            breakdown[src] = {
                "label": a7_labels[src],
                "n": cnt,
                "share_pct": _pct(cnt, n),
            }
        n_obs = int(vc.get("maks", 0) + vc.get("dask", 0))
        n_imp = int(vc.get("ada_mod", 0) + vc.get("maks_tahmin", 0))
        n_miss = int(vc.get("yok", 0))
        assert n_obs + n_imp + n_miss == n
        assert int(sub["A7_gercek"].sum()) == n_obs
        a7_by_level[lvl] = {
            "n_buildings": int(n),
            "directly_observed_n": n_obs,
            "directly_observed_share_pct": _pct(n_obs, n),
            "imputed_n": n_imp,
            "imputed_share_pct": _pct(n_imp, n),
            "missing_n": n_miss,
            "missing_share_pct": _pct(n_miss, n),
            "non_observed_total_n": n_imp + n_miss,
            "non_observed_total_share_pct": _pct(n_imp + n_miss, n),
            "sources": breakdown,
        }

    # Additional A7 checks: overlap of MAKS and DASK; class distribution by source
    n_maks_with_dask = int(((bina["A7_kaynak"] == "maks") & bina["dask_insa"].notna()).sum())
    a7_class_by_source = {}
    for src in ("maks", "dask", "ada_mod"):
        sub_s = bina[bina["A7_kaynak"] == src]["A7"].astype(int)
        a7_class_by_source[src] = {
            "n": int(len(sub_s)),
            "mean_class": _r6(float(sub_s.mean())),
            "class_counts": {str(k): int((sub_s == k).sum()) for k in range(1, 6)},
        }

    # Street-level exposure to A7 provenance via 30 m buffer matrix M
    is_obs = bina["A7_gercek"].to_numpy(dtype=float)
    is_imp = (bina["A7_kaynak"] == "ada_mod").to_numpy(dtype=float)
    is_miss = (bina["A7_kaynak"] == "yok").to_numpy(dtype=float)
    n_bld_buf = np.asarray(M @ np.ones(len(bina))).ravel()
    n_obs_buf = np.asarray(M @ is_obs).ravel()
    n_imp_buf = np.asarray(M @ is_imp).ravel()
    n_miss_buf = np.asarray(M @ is_miss).ravel()
    has_bld = n_bld_buf > 0
    obs_share_str = np.where(has_bld, n_obs_buf / np.where(has_bld, n_bld_buf, 1.0), np.nan)
    imp_share_str = np.where(has_bld, n_imp_buf / np.where(has_bld, n_bld_buf, 1.0), np.nan)
    miss_share_str = np.where(has_bld, n_miss_buf / np.where(has_bld, n_bld_buf, 1.0), np.nan)

    a7_street_exposure = {}
    for lvl in ("district", "core", "belt"):
        lmask = np.ones(len(yol), dtype=bool) if lvl == "district" else (yol["level"] == lvl).to_numpy()
        hb = lmask & has_bld
        n_hb = int(hb.sum())
        a7_street_exposure[lvl] = {
            "n_streets_total": int(lmask.sum()),
            "n_streets_with_buildings_30m": n_hb,
            "n_streets_zero_observed_a7_in_30m": int((hb & (n_obs_buf == 0)).sum()),
            "share_streets_zero_observed_a7_pct": _pct(int((hb & (n_obs_buf == 0)).sum()), n_hb),
            "median_buffer_share_observed_a7_pct": _r6(100.0 * float(np.nanmedian(obs_share_str[hb]))),
            "mean_buffer_share_observed_a7_pct": _r6(100.0 * float(np.nanmean(obs_share_str[hb]))),
            "median_buffer_share_imputed_a7_pct": _r6(100.0 * float(np.nanmedian(imp_share_str[hb]))),
            "median_buffer_share_missing_a7_pct": _r6(100.0 * float(np.nanmedian(miss_share_str[hb]))),
        }

    # --- Complete 14-indicator provenance table ---
    # Exact definitions grounded in config.yaml and build_konak.py.
    n_b = len(bina)
    n_s = len(yol)
    dim_cols = {"A": DIM_A, "B": DIM_B, "C": DIM_C}
    dim_sums = {d: sum(bwm[c] for c in cols) for d, cols in dim_cols.items()}

    # Compute exact counts per indicator
    n_a3_zero = int((bina["kat_ust"] <= 0).sum())
    n_a5_fallback = int((bina["cekme_m"] == 8.0).sum())  # verified == d_road_m isna (13)
    n_a7_obs = int(bina["A7_gercek"].sum())
    n_a7_imp = int((bina["A7_kaynak"] == "ada_mod").sum())
    n_a7_miss = int(bina["A7"].isna().sum())

    n_b1_imp = int(yol["serit_imputed"].sum())
    n_b1_kbs = n_s - n_b1_imp
    n_b1_zero_lane = int((pd.to_numeric(yol["serit"], errors="coerce") == 0).sum())
    n_b3_miss = int(yol["B3"].isna().sum())
    n_b5_miss = int(yol["B5"].isna().sum())
    n_b6_bos = int((yol["diri_pavement"] == "Boş").sum())
    n_b6_miss = int(yol["B6"].isna().sum())
    n_b6_meas = n_s - n_b6_bos - n_b6_miss

    n_c5_imp = int(bina["toplanma_ag_m"].isna().sum())  # filled with oklid * 1.3
    n_c6_unreach = int(bina["toplanma_ag_m"].isna().sum())  # forced class 1 because network unreachable
    n_c6_beyond1500 = int((bina["toplanma_ag_m"] > 1500.0).sum())

    g_cfg = cfg["gostergeler"]
    s_cfg = cfg["siniflar"]

    def _row(
        ind: str,
        dim: str,
        layer: str,
        n_total: int,
        config_durum: str,
        primary_status: str,
        n_measured: int,
        n_derived: int,
        n_assumed: int,
        n_imputed: int,
        n_missing: int,
        source_summary: str,
        reliability_note: str,
    ) -> dict[str, Any]:
        assert n_measured + n_derived + n_assumed + n_imputed + n_missing == n_total, f"Sum mismatch for {ind}"
        return {
            "indicator": ind,
            "dimension": dim,
            "layer": layer,
            "n_units": int(n_total),
            "config_durum": config_durum,
            "primary_status": primary_status,
            "bwm_weight": _r6(bwm[ind]),
            "bwm_weight_dim_norm_pct": _r6(100.0 * bwm[ind] / dim_sums[dim]),
            "measured_n": int(n_measured),
            "measured_pct": _pct(n_measured, n_total),
            "derived_n": int(n_derived),
            "derived_pct": _pct(n_derived, n_total),
            "assumed_n": int(n_assumed),
            "assumed_pct": _pct(n_assumed, n_total),
            "imputed_n": int(n_imputed),
            "imputed_pct": _pct(n_imputed, n_total),
            "missing_n": int(n_missing),
            "missing_pct": _pct(n_missing, n_total),
            "source_summary": source_summary,
            "reliability_note": reliability_note,
        }

    ind_table = [
        _row(
            "A2", "A", "building", n_b, str(g_cfg["A2"]["durum"]), "derived",
            0, n_b, 0, 0, 0,
            "KBS building footprints aggregated to 100 m regular grid (taks_grid)",
            "Grid proxy for parcel building coverage (TAKS); depends on 100 m cell origin rather than cadastral parcels.",
        ),
        _row(
            "A3", "A", "building", n_b, str(g_cfg["A3"]["durum"]), "measured",
            n_b, 0, 0, 0, 0,
            "KBS YAPI above-ground storey count (kat_ust = ZEMINUSTUKATSAYISI)",
            f"Directly recorded storey count; {n_a3_zero} buildings have kat_ust=0 (basement-only, mapped to class 5). "
            "Note: the 3.0 m/storey height assumption in config.yaml affects yukseklik_m (H/W benchmark), not A3 classes.",
        ),
        _row(
            "A4", "A", "building", n_b, "hardcoded_pipeline", "derived",
            0, n_b, 0, 0, 0,
            "KBS building footprints: neighbours within 5 m and touching within 0.5 m",
            "Geometric proximity proxy for attached/detached order; produces classes 1-4 only (class 5 never assigned).",
        ),
        _row(
            "A5", "A", "building", n_b, str(g_cfg["A5"]["durum"]), "derived",
            0, n_b - n_a5_fallback, n_a5_fallback, 0, 0,
            "Centroid-to-road-centerline distance minus 0.5 * yol_genislik_m (max 200 m)",
            f"Geometric proxy that inherits the B1 assumed lane/sidewalk width (4.375 m/lane); "
            f"{n_a5_fallback} buildings with no road within 200 m receive fallback 8.0 m (class 5).",
        ),
        _row(
            "A7", "A", "building", n_b, "kademeli_maks_dask_ada_mod", "imputed_and_missing_majority",
            n_a7_obs, 0, 0, n_a7_imp, n_a7_miss,
            "Hierarchy: MAKS real year (4.04%) -> DASK parcel mode (18.93%) -> block/ada mode (46.25%) -> NaN (30.78%)",
            "Only 22.97% directly observed (MAKS real + DASK parcel); 46.25% spatially imputed via block mode (>=2 known); "
            "30.78% missing (renormalised out in V0). MAKS estimate (maks_tahmin) is disabled in konak_v4.",
        ),
        _row(
            "B1", "B", "street", n_s, str(g_cfg["B1"]["durum"]), "derived_with_assumed_width",
            0, n_b1_kbs, 0, n_b1_imp, 0,
            "KBS lane count (89.41%) + DIRI lane fill (10.59%), converted via serit * 3.5 m * 1.25",
            f"No direct road-width measurement: lane count converted via fixed 3.5 m/lane plus 25% sidewalk factor; "
            f"{n_b1_imp} segments ({_pct(n_b1_imp, n_s):.2f}%) have imputed lanes from DIRI; {n_b1_zero_lane} have serit=0 (0 m -> class 1).",
        ),
        _row(
            "B2", "B", "street", n_s, str(g_cfg["B2"]["durum"]), "assumed",
            0, 0, n_s, 0, 0,
            "Assumed constant ratio: kaldirim_m = 0.25 * (serit_eff * 3.5 m) = 0.20 * yol_genislik_m",
            "100% synthetic proxy (config durum: varsayim) derived from B1 lane count; 96.43% of streets fall in class 2. "
            "Also inherits the 10.59% DIRI lane imputation.",
        ),
        _row(
            "B3", "B", "street", n_s, str(s_cfg["b3_yoltip_sinif"]["durum"]), "measured",
            n_s - n_b3_miss, 0, 0, 0, n_b3_miss,
            "KBS road type attribute (yoltip: BULVAR/CADDE/MEYDAN/SOKAK)",
            f"Recorded municipal road type ({_pct(n_b3_miss, n_s):.2f}% missing); ordinal class mapping marked 'taslak' (draft) in config.",
        ),
        _row(
            "B4", "B", "street", n_s, str(g_cfg["B4"]["durum"]), "measured",
            n_s, 0, 0, 0, 0,
            "Geometric length of KBS road centerline segment (uzunluk_m)",
            "Directly measured from municipal road centerline geometry; 0% missing.",
        ),
        _row(
            "B5", "B", "street", n_s, str(g_cfg["B5"]["durum"]), "derived",
            0, n_s - n_b5_miss, 0, 0, n_b5_miss,
            "Net segment slope |Z_start - Z_end| / L from 5 m DEM (diri_slope_pct_net)",
            f"Derived from 5 m DEM endpoints; {n_b5_miss} segments ({_pct(n_b5_miss, n_s):.2f}%) missing (outside DEM or nodata).",
        ),
        _row(
            "B6", "B", "street", n_s, str(s_cfg["b6_kaplama_sinif"]["durum"]), "measured_with_blank_assumed_1",
            n_b6_meas, 0, n_b6_bos, 0, n_b6_miss,
            "KBS/DIRI pavement material (diri_pavement: Asfalt/Parke/Beton/Stabilize; 'Bos' -> class 1)",
            f"Draft ('taslak') class mapping; {n_b6_bos} blank/'Bos' segments ({_pct(n_b6_bos, n_s):.2f}%) are coded as class 1 "
            f"(most vulnerable) rather than missing; {n_b6_miss} segments (2 NaN, 2 Toprak) are NaN.",
        ),
        _row(
            "C1", "C", "building", n_b, str(g_cfg["C1"]["durum"]), "derived",
            0, n_b, 0, 0, 0,
            "MAKS dwelling count (maks_konut_sayisi) * uniform 2.20 persons/household",
            "Derived using a uniform district household size assumption (2.20); 10,097 non-residential/zero-dwelling buildings get 0 population (class 5). Not used in street KE_ni.",
        ),
        _row(
            "C5", "C", "building", n_b, str(g_cfg["C5"]["durum"]), "derived",
            0, n_b - n_c5_imp, 0, n_c5_imp, 0,
            "Network shortest-path distance to Afet Isleri assembly areas (toplanma_ag_m)",
            f"Derived via road-network Dijkstra; {n_c5_imp} disconnected buildings ({_pct(n_c5_imp, n_b):.2f}%) imputed as Euclidean * 1.3. Not used in street KE_ni.",
        ),
        _row(
            "C6", "C", "building", n_b, str(g_cfg["C6"]["durum"]), "derived",
            0, n_b - n_c6_unreach, n_c6_unreach, 0, 0,
            "Assigned assembly-area usable m2 / served catchment population within 1,500 m network radius",
            f"Derived from C1 population and 1,500 m network catchment; {n_c6_beyond1500} buildings >1,500 m receive class 1 by rule; "
            f"{n_c6_unreach} network-disconnected buildings ({_pct(n_c6_unreach, n_b):.2f}%) default to class 1. Not used in street KE_ni.",
        ),
    ]

    # Weight-weighted provenance summary for street KE_ni (11 indicators: 5 in A + 6 in B)
    # Note: street KE_ni uses A and B only; C is building-only.
    return {
        "a7_by_level": a7_by_level,
        "a7_n_maks_also_with_dask": n_maks_with_dask,
        "a7_class_distribution_by_source": a7_class_by_source,
        "a7_street_30m_exposure": a7_street_exposure,
        "indicators_14": ind_table,
    }


# ---------------------------------------------------------------------------
# Section 3 -- Rebuild KE_ni for V0..V7 (+ supplementary full-unobserved bounds)
# ---------------------------------------------------------------------------
def compute_variant_ke(
    bina: pd.DataFrame,
    yol: pd.DataFrame,
    M: sparse.csr_matrix,
    ahp: dict[str, float],
    bwm: dict[str, float],
    cols_a: list[str],
    cols_b: list[str],
    a7_override: pd.Series | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute street (A_ni, B_ni, KE_ni) with exact Phase 1 operator."""
    if a7_override is not None:
        b_df = bina[cols_a].copy()
        if "A7" in cols_a:
            b_df["A7"] = a7_override.to_numpy(dtype=float)
    else:
        b_df = bina

    bld_a = weighted_mean_available(b_df, cols_a, bwm).to_numpy(dtype=float)
    str_a = _aggregate_a_to_streets(M, bld_a)
    str_b = weighted_mean_available(yol, cols_b, bwm).to_numpy(dtype=float)
    str_ke = dimension_composite(
        {"A": pd.Series(str_a, index=yol.index), "B": pd.Series(str_b, index=yol.index)},
        ahp,
    ).to_numpy(dtype=float)
    return str_a, str_b, str_ke


def build_all_variants(
    bina: pd.DataFrame,
    yol: pd.DataFrame,
    M: sparse.csr_matrix,
    ahp: dict[str, float],
    bwm: dict[str, float],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Compute V0..V7 and supplementary full-unobserved bounds; assert V0 reproduces Phase 1."""
    a7_raw = bina["A7"].astype(float)
    is_obs = bina["A7_gercek"].to_numpy(dtype=bool)
    is_ada = (bina["A7_kaynak"] == "ada_mod").to_numpy(dtype=bool)

    a7_obs_only = a7_raw.where(is_obs, np.nan)
    a7_imp_low = a7_raw.where(~is_ada, 1.0)     # ada_mod -> 1; yok stays NaN
    a7_imp_high = a7_raw.where(~is_ada, 5.0)    # ada_mod -> 5; yok stays NaN
    a7_unobs_low = a7_raw.where(is_obs, 1.0)    # ada_mod + yok -> 1
    a7_unobs_high = a7_raw.where(is_obs, 5.0)   # ada_mod + yok -> 5

    configs: dict[str, tuple[list[str], list[str], pd.Series | None]] = {
        "V0": (DIM_A, DIM_B, None),
        "V1": (DIM_A, [c for c in DIM_B if c != "B2"], None),
        "V2": (DIM_A, [c for c in DIM_B if c != "B1"], None),
        "V3": (DIM_A, DIM_B, a7_obs_only),
        "V4": ([c for c in DIM_A if c != "A7"], DIM_B, None),
        "V5": (DIM_A, [c for c in DIM_B if c != "B2"], a7_obs_only),
        "V6": (DIM_A, DIM_B, a7_imp_low),
        "V7": (DIM_A, DIM_B, a7_imp_high),
        "V6_all_unobs": (DIM_A, DIM_B, a7_unobs_low),
        "V7_all_unobs": (DIM_A, DIM_B, a7_unobs_high),
    }

    variants: dict[str, dict[str, np.ndarray]] = {}
    for name, (ca, cb, a7_ov) in configs.items():
        sa, sb, ske = compute_variant_ke(bina, yol, M, ahp, bwm, ca, cb, a7_ov)
        assert not np.isnan(ske).any(), f"{name} street KE_ni contains NaN"
        assert (ske >= 1.0 - 1e-9).all() and (ske <= 5.0 + 1e-9).all(), f"{name} street KE_ni out of [1,5]"
        variants[name] = {"A_ni": sa, "B_ni": sb, "KE_ni": ske}

    # --- Strict reproduction check against Phase 1 outputs ---
    ph1_gpkg = gpd.read_file(OUT / "ph1_layers.gpkg", layer="streets")
    ph1_gpkg = ph1_gpkg.sort_values("OBJECTID").reset_index(drop=True)
    assert (ph1_gpkg["OBJECTID"].to_numpy() == yol["OBJECTID"].to_numpy()).all()
    max_diff_gpkg = float(np.abs(variants["V0"]["KE_ni"] - ph1_gpkg["KE_ni"].to_numpy(dtype=float)).max())
    assert max_diff_gpkg < 1e-9, f"V0 reproduction failed against ph1_layers.gpkg: {max_diff_gpkg}"

    ph1_csv = pd.read_csv(OUT / "ph1_streets.csv")
    assert (ph1_csv["OBJECTID"].to_numpy() == yol["OBJECTID"].to_numpy()).all()
    max_diff_csv = float(np.abs(variants["V0"]["KE_ni"] - ph1_csv["KE_ni"].to_numpy(dtype=float)).max())
    assert max_diff_csv <= 1e-6, f"V0 reproduction failed against ph1_streets.csv: {max_diff_csv}"

    repro = {
        "max_abs_diff_vs_ph1_gpkg": max_diff_gpkg,
        "max_abs_diff_vs_ph1_csv_6dp": max_diff_csv,
        "assert_lt_1e9_passed": bool(max_diff_gpkg < 1e-9),
    }
    return variants, repro


# ---------------------------------------------------------------------------
# Section 4 -- Street-level comparison of each variant vs V0
# ---------------------------------------------------------------------------
def _quantile_class(x: np.ndarray, q: int) -> np.ndarray:
    """Assign 0..q-1 quantile bins using exact Phase 2 / quantile cutoffs."""
    if q == 2:
        # Exact Phase 2 rule: vulnerable (0) = KE < median (strict), resilient (1) = KE >= median
        med = float(np.median(x))
        return np.where(x < med, 0, 1)
    if q == 3:
        # Exact Phase 2 tercile cuts: <= q1/3 (0), middle (1), >= q2/3 (2)
        lo, hi = np.quantile(x, [1.0 / 3.0, 2.0 / 3.0])
        return np.where(x <= lo, 0, np.where(x >= hi, 2, 1))
    if q == 4:
        q25, q50, q75 = np.quantile(x, [0.25, 0.50, 0.75])
        return np.where(x <= q25, 0, np.where(x < q50, 1, np.where(x < q75, 2, 3)))
    raise ValueError(f"Unsupported q={q}")


def evaluate_variants(
    yol: pd.DataFrame,
    variants: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate each variant vs V0 at street level across all metrics and 12 measures."""
    n = len(yol)
    ke0 = variants["V0"]["KE_ni"]
    cls0_fixed = ke_class(pd.Series(ke0)).to_numpy()
    cls0_med = _quantile_class(ke0, 2)
    cls0_terc = _quantile_class(ke0, 3)
    cls0_quart = _quantile_class(ke0, 4)

    # Precompute centrality >= district median flags for all 12 measures
    imp_central: dict[str, np.ndarray] = {}
    imp_vals: dict[str, np.ndarray] = {}
    for m in IMPORTANCE_COLS:
        arr = yol[m].to_numpy(dtype=float)
        imp_vals[m] = arr
        imp_central[m] = arr >= float(np.median(arr))

    # Baseline (V0) quadrants and CA flags for all 12 measures
    quad0_base, med_ke0, med_nach0 = _quadrants(ke0, imp_vals[PRIMARY_MEASURE])
    ca0_by_m: dict[str, np.ndarray] = {}
    quad0_by_m: dict[str, np.ndarray] = {}
    for m in IMPORTANCE_COLS:
        qm, _, _ = _quadrants(ke0, imp_vals[m])
        quad0_by_m[m] = qm
        ca0_by_m[m] = qm == "Critical Axis"

    # Consistency assert with Phase 2 baseline CA count (2499)
    ph2 = json.loads((OUT / "ph2_results.json").read_text(encoding="utf-8"))
    assert int(ca0_by_m[PRIMARY_MEASURE].sum()) == int(ph2["quad_district_ca_n"]), \
        f"V0 baseline CA count {int(ca0_by_m[PRIMARY_MEASURE].sum())} != ph2 {ph2['quad_district_ca_n']}"

    level_arr = yol["level"].to_numpy()
    desc_map = dict(VARIANT_SPECS + SUPP_BOUND_SPECS)

    variant_results: dict[str, Any] = {}
    ca_flags_base: dict[str, np.ndarray] = {}

    for vname, vdata in variants.items():
        kev = vdata["KE_ni"]
        rho = _spearman(ke0, kev)
        diff = kev - ke0

        # Class changes: legacy KE_CLASS_BREAKS and Phase 2 quantile rules
        clsv_fixed = ke_class(pd.Series(kev)).to_numpy()
        clsv_med = _quantile_class(kev, 2)
        clsv_terc = _quantile_class(kev, 3)
        clsv_quart = _quantile_class(kev, 4)
        # Also fixed-threshold median rule (KE_v < median(KE_V0)) to separate level shift from rank reordering
        clsv_fixed_med0 = np.where(kev < med_ke0, 0, 1)

        n_chg_fixed = int((clsv_fixed != cls0_fixed).sum())
        n_chg_med = int((clsv_med != cls0_med).sum())
        n_chg_terc = int((clsv_terc != cls0_terc).sum())
        n_chg_quart = int((clsv_quart != cls0_quart).sum())
        n_chg_fixed_med0 = int((clsv_fixed_med0 != cls0_med).sum())

        # Baseline centrality (nach_800) quadrants & CA agreement
        quadv_base, med_kev, _ = _quadrants(kev, imp_vals[PRIMARY_MEASURE])
        cav_base = quadv_base == "Critical Axis"
        ca_flags_base[vname] = cav_base

        ca0_b = ca0_by_m[PRIMARY_MEASURE]
        inter_b = int((ca0_b & cav_base).sum())
        union_b = int((ca0_b | cav_base).sum())
        jacc_b = inter_b / union_b if union_b else 0.0
        ret_b = inter_b / int(ca0_b.sum()) if ca0_b.sum() else 0.0
        kap_bin_b = _cohens_kappa_binary(ca0_b, cav_base)
        kap_4c_b = _cohens_kappa_multiclass(quad0_base, quadv_base, QUAD_ORDER)

        # Core / belt CA agreement under baseline nach_800 (district medians)
        by_level_ca = {}
        for lvl in ("core", "belt"):
            lm = level_arr == lvl
            c0_l = ca0_b[lm]
            cv_l = cav_base[lm]
            inter_l = int((c0_l & cv_l).sum())
            union_l = int((c0_l | cv_l).sum())
            by_level_ca[lvl] = {
                "n_streets": int(lm.sum()),
                "ca_v0_n": int(c0_l.sum()),
                "ca_var_n": int(cv_l.sum()),
                "jaccard": _r6(inter_l / union_l if union_l else 0.0),
                "retained": _r6(inter_l / int(c0_l.sum()) if c0_l.sum() else 0.0),
                "kappa_binary": _r6(_cohens_kappa_binary(c0_l, cv_l)),
                "spearman_ke": _r6(_spearman(ke0[lm], kev[lm])),
            }

        # All 12 centrality measures
        per_measure = {}
        rets_12, jaccs_12, kbin_12, k4c_12 = [], [], [], []
        for m in IMPORTANCE_COLS:
            qm_v, _, _ = _quadrants(kev, imp_vals[m])
            cam_v = qm_v == "Critical Axis"
            cam_0 = ca0_by_m[m]
            inter_m = int((cam_0 & cam_v).sum())
            union_m = int((cam_0 | cam_v).sum())
            j_m = inter_m / union_m if union_m else 0.0
            r_m = inter_m / int(cam_0.sum()) if cam_0.sum() else 0.0
            kb_m = _cohens_kappa_binary(cam_0, cam_v)
            k4_m = _cohens_kappa_multiclass(quad0_by_m[m], qm_v, QUAD_ORDER)
            rets_12.append(r_m)
            jaccs_12.append(j_m)
            kbin_12.append(kb_m)
            k4c_12.append(k4_m)
            per_measure[m] = {
                "ca_v0_n": int(cam_0.sum()),
                "ca_var_n": int(cam_v.sum()),
                "jaccard": _r6(j_m),
                "retained": _r6(r_m),
                "kappa_binary": _r6(kb_m),
                "kappa_4class": _r6(k4_m),
            }

        # Fixed KE_CLASS_BREAKS class distribution
        vc_fixed = pd.Series(clsv_fixed).value_counts()
        cls_dist = {k: {"n": int(vc_fixed.get(k, 0)), "share_pct": _pct(int(vc_fixed.get(k, 0)), n)} for k in KE_CLASS_LABELS}

        variant_results[vname] = {
            "description": desc_map[vname],
            "ke_summary": {
                "min": _r6(float(np.min(kev))),
                "p25": _r6(float(np.quantile(kev, 0.25))),
                "median": _r6(med_kev),
                "mean": _r6(float(np.mean(kev))),
                "p75": _r6(float(np.quantile(kev, 0.75))),
                "max": _r6(float(np.max(kev))),
                "sd": _r6(float(np.std(kev, ddof=0))),
                "mean_diff_vs_V0": _r6(float(np.mean(diff))),
                "mae_vs_V0": _r6(float(np.mean(np.abs(diff)))),
                "max_abs_diff_vs_V0": _r6(float(np.max(np.abs(diff)))),
            },
            "ke_class_distribution_fixed": cls_dist,
            "vs_V0": {
                "spearman_rho": _r6(rho),
                "n_change_ke_class_fixed": n_chg_fixed,
                "share_change_ke_class_fixed_pct": _pct(n_chg_fixed, n),
                "n_change_median_split": n_chg_med,
                "share_change_median_split_pct": _pct(n_chg_med, n),
                "n_change_median_fixed_V0_cut": n_chg_fixed_med0,
                "share_change_median_fixed_V0_cut_pct": _pct(n_chg_fixed_med0, n),
                "n_change_tercile": n_chg_terc,
                "share_change_tercile_pct": _pct(n_chg_terc, n),
                "n_change_quartile": n_chg_quart,
                "share_change_quartile_pct": _pct(n_chg_quart, n),
            },
            "ca_baseline_nach800": {
                "ca_n": int(cav_base.sum()),
                "ca_share_pct": _pct(int(cav_base.sum()), n),
                "intersection_with_V0_n": inter_b,
                "union_with_V0_n": union_b,
                "jaccard": _r6(jacc_b),
                "retained": _r6(ret_b),
                "kappa_binary": _r6(kap_bin_b),
                "kappa_4class": _r6(kap_4c_b),
                "by_level": by_level_ca,
            },
            "ca_all12_summary": {
                "retained_median": _r6(float(np.median(rets_12))),
                "retained_min": _r6(float(np.min(rets_12))),
                "retained_max": _r6(float(np.max(rets_12))),
                "jaccard_median": _r6(float(np.median(jaccs_12))),
                "jaccard_min": _r6(float(np.min(jaccs_12))),
                "jaccard_max": _r6(float(np.max(jaccs_12))),
                "kappa_binary_median": _r6(float(np.median(kbin_12))),
                "kappa_binary_min": _r6(float(np.min(kbin_12))),
                "kappa_binary_max": _r6(float(np.max(kbin_12))),
                "kappa_4class_median": _r6(float(np.median(k4c_12))),
                "kappa_4class_min": _r6(float(np.min(k4c_12))),
                "kappa_4class_max": _r6(float(np.max(k4c_12))),
            },
            "ca_all12_per_measure": per_measure,
        }

    return variant_results, ca_flags_base


# ---------------------------------------------------------------------------
# Section 5 -- Comparison against centrality-induced (and weight-induced) instability
# ---------------------------------------------------------------------------
def compare_instability(
    yol: pd.DataFrame,
    ke0: np.ndarray,
    variant_results: dict[str, Any],
    ca_flags_base: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compare indicator-induced CA instability to ph2/ph2b centrality and weight instability."""
    ph2 = json.loads((OUT / "ph2_results.json").read_text(encoding="utf-8"))
    ph2b = json.loads((OUT / "ph2b_results.json").read_text(encoding="utf-8"))
    ph2_stab = pd.read_csv(OUT / "tables" / "ph2_quadrant_stability.csv")
    ph2b_fam = pd.read_csv(OUT / "ph2b_streets_families.csv")
    assert (ph2b_fam["OBJECTID"].to_numpy() == yol["OBJECTID"].to_numpy()).all()

    n = len(yol)
    ca0 = ca_flags_base["V0"]

    # Centrality-induced instability (11 alt measures vs nach_800, holding KE_ni=V0 fixed)
    alt_measures = [m for m in IMPORTANCE_COLS if m != PRIMARY_MEASURE]
    stab_m = ph2_stab[ph2_stab["scheme"].isin(alt_measures)].copy()
    # Compute binary CA kappa for the 11 alt centrality measures vs baseline nach_800
    ke0_vuln = ke0 < float(np.median(ke0))
    cent_kbin = []
    for m in alt_measures:
        imp = yol[m].to_numpy(dtype=float)
        ca_m = ke0_vuln & (imp >= float(np.median(imp)))
        cent_kbin.append(_cohens_kappa_binary(ca0, ca_m))

    # Threshold-induced instability from ph2 (tercile, p60, p75)
    stab_thr = ph2_stab[ph2_stab["scheme"].isin(["tercile", "p60", "p75"])]

    # Consensus CA counts across indicator variants (holding centrality = nach_800)
    def _consensus_stats(names: list[str]) -> dict[str, Any]:
        mat = np.column_stack([ca_flags_base[k].astype(int) for k in names])
        cnt = mat.sum(axis=1)
        k_len = len(names)
        n_any = int((cnt >= 1).sum())
        n_all = int((cnt == k_len).sum())
        n_maj = int((cnt >= (k_len + 1) // 2).sum())
        return {
            "variants": names,
            "n_variants": k_len,
            "n_ever_ca": n_any,
            "share_ever_ca_pct": _pct(n_any, n),
            "n_always_ca": n_all,
            "share_always_ca_pct": _pct(n_all, n),
            "always_over_ever_ratio": _r6(n_all / n_any if n_any else 0.0),
            "always_share_of_V0_ca_pct": _pct(n_all, int(ca0.sum())),
            "n_majority_ca": n_maj,
            "count_distribution": {str(i): int((cnt == i).sum()) for i in range(k_len + 1)},
        }

    cons_v0_v5 = _consensus_stats(["V0", "V1", "V2", "V3", "V4", "V5"])
    cons_v0_v7 = _consensus_stats(["V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7"])

    # Centrality consensus (from ph2b_streets_families.csv)
    n_ca_all = ph2b_fam["n_ca_all"].to_numpy(dtype=int)
    n_ever_cent = int((n_ca_all >= 1).sum())
    n_all12_cent = int((n_ca_all == 12).sum())

    # Indicator instability summaries (V1..V5 structural/observational vs V6..V7 bounds)
    ind_struct = ["V1", "V2", "V3", "V4", "V5"]
    ind_bounds = ["V6", "V7"]
    ind_all = ind_struct + ind_bounds

    def _agg_vs_v0(names: list[str]) -> dict[str, Any]:
        j = [variant_results[k]["ca_baseline_nach800"]["jaccard"] for k in names]
        r = [variant_results[k]["ca_baseline_nach800"]["retained"] for k in names]
        kb = [variant_results[k]["ca_baseline_nach800"]["kappa_binary"] for k in names]
        k4 = [variant_results[k]["ca_baseline_nach800"]["kappa_4class"] for k in names]
        return {
            "variants": names,
            "jaccard_min": _r6(min(j)), "jaccard_median": _r6(float(np.median(j))), "jaccard_max": _r6(max(j)),
            "retained_min": _r6(min(r)), "retained_median": _r6(float(np.median(r))), "retained_max": _r6(max(r)),
            "kappa_binary_min": _r6(min(kb)), "kappa_binary_median": _r6(float(np.median(kb))), "kappa_binary_max": _r6(max(kb)),
            "kappa_4class_min": _r6(min(k4)), "kappa_4class_median": _r6(float(np.median(k4))), "kappa_4class_max": _r6(max(k4)),
        }

    # Weight scenarios from ph2_results.json (for context)
    wt_names = ["equal_weights", "bwm_only_dim_equal", "ahp_only_indicator_equal", "critic", "legacy_null_as_1", "experts_cr_lt_010"]
    wt_ret = [float(ph2[f"wt_{w}_ca_retained"]) for w in wt_names]

    return {
        "indicator_structural_V1_to_V5_vs_V0": _agg_vs_v0(ind_struct),
        "indicator_imputation_bounds_V6_V7_vs_V0": _agg_vs_v0(ind_bounds),
        "indicator_all_V1_to_V7_vs_V0": _agg_vs_v0(ind_all),
        "centrality_11_alt_measures_vs_nach800": {
            "n_measures": len(alt_measures),
            "jaccard_min": _r6(float(stab_m["jaccard_critical_axis"].min())),
            "jaccard_median": _r6(float(stab_m["jaccard_critical_axis"].median())),
            "jaccard_max": _r6(float(stab_m["jaccard_critical_axis"].max())),
            "retained_min": _r6(float(stab_m["share_of_baseline_critical_axis_retained"].min())),
            "retained_median": _r6(float(stab_m["share_of_baseline_critical_axis_retained"].median())),
            "retained_max": _r6(float(stab_m["share_of_baseline_critical_axis_retained"].max())),
            "kappa_binary_min": _r6(min(cent_kbin)),
            "kappa_binary_median": _r6(float(np.median(cent_kbin))),
            "kappa_binary_max": _r6(max(cent_kbin)),
            "kappa_4class_min": _r6(float(stab_m["cohen_kappa_4class"].min())),
            "kappa_4class_median": _r6(float(stab_m["cohen_kappa_4class"].median())),
            "kappa_4class_max": _r6(float(stab_m["cohen_kappa_4class"].max())),
        },
        "centrality_family_split_ph2b": {
            "ca_baseline_n": int(ph2b["ca_baseline_n"]),
            "ca_angular_majority_n": int(ph2b["ca_angular_majority_n"]),
            "ca_density_majority_n": int(ph2b["ca_density_majority_n"]),
            "ca_both_majority_n": int(ph2b["ca_both_majority_n"]),
            "ca_all12_n": int(ph2b["ca_all12_n"]),
            "ca_union_majority_n": int(ph2b["ca_union_majority_n"]),
            "ca_jaccard_families": float(ph2b["ca_jaccard_families"]),
            "ca_kappa_families": float(ph2b["ca_kappa_families"]),
            "n_ever_ca_across_12": n_ever_cent,
            "share_ever_ca_across_12_pct": _pct(n_ever_cent, n),
            "n_all12_ca": n_all12_cent,
            "share_all12_ca_pct": _pct(n_all12_cent, n),
            "all12_over_ever_ratio": _r6(n_all12_cent / n_ever_cent if n_ever_cent else 0.0),
            "all12_share_of_V0_ca_pct": _pct(n_all12_cent, int(ca0.sum())),
        },
        "threshold_schemes_ph2_vs_median": {
            "schemes": ["tercile", "p60", "p75"],
            "jaccard_min": _r6(float(stab_thr["jaccard_critical_axis"].min())),
            "jaccard_max": _r6(float(stab_thr["jaccard_critical_axis"].max())),
            "retained_min": _r6(float(stab_thr["share_of_baseline_critical_axis_retained"].min())),
            "retained_max": _r6(float(stab_thr["share_of_baseline_critical_axis_retained"].max())),
        },
        "weight_scenarios_ph2_context": {
            "scenarios": wt_names,
            "retained_min": _r6(min(wt_ret)),
            "retained_median": _r6(float(np.median(wt_ret))),
            "retained_max": _r6(max(wt_ret)),
        },
        "indicator_consensus_V0_to_V5": cons_v0_v5,
        "indicator_consensus_V0_to_V7": cons_v0_v7,
    }


def add_ph2b_consensus_retention(
    variants: dict[str, dict[str, np.ndarray]],
    yol: pd.DataFrame,
) -> dict[str, Any]:
    """Check how much of ph2b's ca_both_majority (1005) and ca_all12 (201) survives each KE variant."""
    ph2b_fam = pd.read_csv(OUT / "ph2b_streets_families.csv")
    assert (ph2b_fam["OBJECTID"].to_numpy() == yol["OBJECTID"].to_numpy()).all()
    both_maj = ph2b_fam["ca_both_majority"].to_numpy(dtype=bool)
    all12 = ph2b_fam["ca_all12"].to_numpy(dtype=bool)
    n_both = int(both_maj.sum())
    n_all12 = int(all12.sum())

    # Centrality criteria for both_maj and all12 do not depend on KE; a street stays in
    # ca_both_majority (or ca_all12) under variant v iff it satisfies the centrality criterion
    # AND KE_v < median(KE_v).
    imp_central_ang = np.column_stack([
        yol[m].to_numpy(dtype=float) >= float(np.median(yol[m].to_numpy(dtype=float)))
        for m in ANGULAR_FAMILY
    ]).sum(axis=1) >= 4
    imp_central_den = np.column_stack([
        yol[m].to_numpy(dtype=float) >= float(np.median(yol[m].to_numpy(dtype=float)))
        for m in DENSITY_FAMILY
    ]).sum(axis=1) >= 4
    cent_both = imp_central_ang & imp_central_den
    cent_all12 = np.column_stack([
        yol[m].to_numpy(dtype=float) >= float(np.median(yol[m].to_numpy(dtype=float)))
        for m in IMPORTANCE_COLS
    ]).all(axis=1)

    # Assert exact reproduction of ph2b sets on V0
    vuln0 = variants["V0"]["KE_ni"] < float(np.median(variants["V0"]["KE_ni"]))
    assert (both_maj == (vuln0 & cent_both)).all()
    assert (all12 == (vuln0 & cent_all12)).all()

    out = {}
    for vname, vdata in variants.items():
        kev = vdata["KE_ni"]
        vuln_v = kev < float(np.median(kev))
        bm_v = vuln_v & cent_both
        a12_v = vuln_v & cent_all12
        inter_bm = int((both_maj & bm_v).sum())
        union_bm = int((both_maj | bm_v).sum())
        inter_a12 = int((all12 & a12_v).sum())
        union_a12 = int((all12 | a12_v).sum())
        out[vname] = {
            "ca_both_majority_n": int(bm_v.sum()),
            "ca_both_majority_retained": _r6(inter_bm / n_both),
            "ca_both_majority_jaccard": _r6(inter_bm / union_bm if union_bm else 0.0),
            "ca_all12_n": int(a12_v.sum()),
            "ca_all12_retained": _r6(inter_a12 / n_all12),
            "ca_all12_jaccard": _r6(inter_a12 / union_a12 if union_a12 else 0.0),
        }
    return out


# ---------------------------------------------------------------------------
# Write log
# ---------------------------------------------------------------------------
def write_log(res: dict[str, Any], elapsed: float) -> None:
    b12 = res["b1_b2_dependence"]
    prov = res["provenance"]
    v_res = res["variants"]
    cmp = res["instability_comparison"]
    ph2b_ret = res["ph2b_consensus_under_variants"]

    a7_d = prov["a7_by_level"]["district"]
    a7_c = prov["a7_by_level"]["core"]
    a7_b = prov["a7_by_level"]["belt"]
    a7_s = prov["a7_street_30m_exposure"]["district"]

    lines = [
        "# Rev2 W1 Log -- Indicator Reliability, Provenance, and KE_ni Sensitivity",
        "",
        "Generated by `scripts/rev2/w1_reliability.py` (fixed seed `20261024`, deterministic).",
        "Outputs: `outputs/rev2/w1_results.json`, `outputs/rev2/w1_streets.csv`, `docs/rev2_w1_reliability_log.md`.",
        "No existing project files were modified. Direction contract respected throughout (class 5 = least vulnerable; higher KE_ni = more resilient).",
        "",
        "## Key Numbers",
        "",
        "### 1. B1 / B2 functional dependence (streets, n = 11,772)",
        f"- Verified exact pipeline formula: `kaldirim_m = 0.25 * (serit_eff * 3.5 m) = 0.20 * yol_genislik_m` (max abs diff = `{b12['formula_verification']['max_abs_diff_kaldirim_m']:.2e}`).",
        f"- Continuous proxy dependence: Spearman rho = `{b12['continuous_dependence']['spearman_rho']:.6f}`, Pearson r = `{b12['continuous_dependence']['pearson_r']:.6f}`.",
        f"- Discrete class dependence (B1 vs B2): Spearman rho = `{b12['class_dependence_district']['spearman_rho']:.6f}`, Kendall tau-b = `{b12['class_dependence_district']['kendall_taub']:.6f}`, Goodman-Kruskal gamma = `{b12['pairwise_ordering_district']['goodman_kruskal_gamma']:.6f}` (0 discordant street pairs out of {b12['pairwise_ordering_district']['total_pairs']:,}).",
        f"- B2 is nearly constant: `{b12['class_dependence_district']['share_b2_constant_class2_pct']:.2f}%` of streets fall in class 2 (`B1 == B2` on `{b12['class_dependence_district']['share_exact_class_equal_pct']:.2f}%` of streets; `|B1 - B2| <= 1` on `100.00%`).",
        f"- Weight share: B1 = `{b12['weight_shares']['b1_share_in_dim_B_pct']:.2f}%` and B2 = `{b12['weight_shares']['b2_share_in_dim_B_pct']:.2f}%` of Dimension B (`{b12['weight_shares']['b1_plus_b2_share_in_dim_B_pct']:.2f}%` combined; `{b12['weight_shares']['b1_plus_b2_effective_share_in_street_KE_pct']:.2f}%` of street KE_ni).",
        "",
        "### 2. A7 provenance (Konak universe excluding Adalet; n = 63,335 buildings)",
        f"- District: directly observed = `{a7_d['directly_observed_share_pct']:.2f}%` (MAKS real `{a7_d['sources']['maks']['share_pct']:.2f}%` + DASK parcel `{a7_d['sources']['dask']['share_pct']:.2f}%`), block/ada mode imputed = `{a7_d['sources']['ada_mod']['share_pct']:.2f}%`, MAKS estimate = `0.00%` (disabled), missing = `{a7_d['sources']['yok']['share_pct']:.2f}%`.",
        f"- Core (n = {a7_c['n_buildings']:,}) vs Belt (n = {a7_b['n_buildings']:,}): directly observed `{a7_c['directly_observed_share_pct']:.2f}%` vs `{a7_b['directly_observed_share_pct']:.2f}%`; imputed `{a7_c['imputed_share_pct']:.2f}%` vs `{a7_b['imputed_share_pct']:.2f}%`; missing `{a7_c['missing_share_pct']:.2f}%` vs `{a7_b['missing_share_pct']:.2f}%`.",
        f"- Street 30 m buffers (with >=1 building, n = {a7_s['n_streets_with_buildings_30m']:,}): `{a7_s['share_streets_zero_observed_a7_pct']:.2f}%` ({a7_s['n_streets_zero_observed_a7_in_30m']:,} streets) contain zero buildings with directly observed A7; median observed A7 share per buffer = `{a7_s['median_buffer_share_observed_a7_pct']:.2f}%`.",
        "- Other notable provenance findings across the 14 indicators: B2 is 100% assumed (`durum: varsayim`); B1 derives width from lanes via 3.5 m/lane x 1.25 with 10.59% DIRI-imputed lanes; B6 maps 10.58% blank/`Boş` records to class 1; A5 inherits the B1 width assumption; A3 is directly measured `kat_ust` (the 3.0 m/storey assumption applies only to `yukseklik_m`/H/W, not A3).",
        "",
        "### 3-4. KE_ni variants vs V0 (reproduction max |diff| = "
        f"`{res['v0_reproduction']['max_abs_diff_vs_ph1_gpkg']:.2e}` < 1e-9)",
        "",
        "| Variant | Spearman rho | Chg fixed KE cls (%) | Chg median (%) | CA n (nach_800) | CA Jaccard | CA kappa (bin) | Quad kappa (4c) | CA retained | All-12 ret median [min, max] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for vname, _ in VARIANT_SPECS + SUPP_BOUND_SPECS:
        vr = v_res[vname]
        v0 = vr["vs_V0"]
        cb = vr["ca_baseline_nach800"]
        a12 = vr["ca_all12_summary"]
        lines.append(
            f"| {vname} | {v0['spearman_rho']:.4f} | {v0['share_change_ke_class_fixed_pct']:.2f} | "
            f"{v0['share_change_median_split_pct']:.2f} | {cb['ca_n']} | {cb['jaccard']:.4f} | "
            f"{cb['kappa_binary']:.4f} | {cb['kappa_4class']:.4f} | {cb['retained']:.4f} | "
            f"{a12['retained_median']:.4f} [{a12['retained_min']:.4f}, {a12['retained_max']:.4f}] |"
        )

    ind_s = cmp["indicator_structural_V1_to_V5_vs_V0"]
    ind_b = cmp["indicator_imputation_bounds_V6_V7_vs_V0"]
    cent_m = cmp["centrality_11_alt_measures_vs_nach800"]
    cent_f = cmp["centrality_family_split_ph2b"]
    c_v5 = cmp["indicator_consensus_V0_to_V5"]
    c_v7 = cmp["indicator_consensus_V0_to_V7"]

    v1_rho = v_res["V1"]["vs_V0"]["spearman_rho"]
    v5_med_chg = v_res["V5"]["vs_V0"]["share_change_median_split_pct"]
    v5_jacc = v_res["V5"]["ca_baseline_nach800"]["jaccard"]
    v5_ret = v_res["V5"]["ca_baseline_nach800"]["retained"]
    v6_ret = v_res["V6"]["ca_baseline_nach800"]["retained"]
    v7_ret = v_res["V7"]["ca_baseline_nach800"]["retained"]
    v6_fix = v_res["V6"]["vs_V0"]["share_change_ke_class_fixed_pct"]
    v7_fix = v_res["V7"]["vs_V0"]["share_change_ke_class_fixed_pct"]
    v6u_ret = v_res["V6_all_unobs"]["ca_baseline_nach800"]["retained"]
    v7u_ret = v_res["V7_all_unobs"]["ca_baseline_nach800"]["retained"]

    lines += [
        "",
        "### 5. Indicator-induced vs centrality-induced instability",
        f"- Structural/observational indicator variants (V1-V5 vs V0, `nach_800`): CA Jaccard `{ind_s['jaccard_min']:.4f}-{ind_s['jaccard_max']:.4f}` (median `{ind_s['jaccard_median']:.4f}`), retained `{ind_s['retained_min']:.4f}-{ind_s['retained_max']:.4f}` (median `{ind_s['retained_median']:.4f}`), binary kappa `{ind_s['kappa_binary_min']:.4f}-{ind_s['kappa_binary_max']:.4f}`.",
        f"- Extreme A7 imputation bounds (V6/V7: `ada_mod` set to 1 or 5): CA Jaccard `{ind_b['jaccard_min']:.4f}-{ind_b['jaccard_max']:.4f}`, retained `{ind_b['retained_min']:.4f}-{ind_b['retained_max']:.4f}`, binary kappa `{ind_b['kappa_binary_min']:.4f}-{ind_b['kappa_binary_max']:.4f}`. (Full unobserved bounds `V6_all_unobs`/`V7_all_unobs`: Jaccard `{v_res['V6_all_unobs']['ca_baseline_nach800']['jaccard']:.4f}` / `{v_res['V7_all_unobs']['ca_baseline_nach800']['jaccard']:.4f}`, retained `{v6u_ret:.4f}` / `{v7u_ret:.4f}`.)",
        f"- Centrality choice (11 alt measures vs `nach_800`, KE fixed at V0): CA Jaccard `{cent_m['jaccard_min']:.4f}-{cent_m['jaccard_max']:.4f}` (median `{cent_m['jaccard_median']:.4f}`), retained `{cent_m['retained_min']:.4f}-{cent_m['retained_max']:.4f}` (median `{cent_m['retained_median']:.4f}`), binary kappa `{cent_m['kappa_binary_min']:.4f}-{cent_m['kappa_binary_max']:.4f}`; angular vs density family majority Jaccard = `{cent_f['ca_jaccard_families']:.4f}`, kappa = `{cent_f['ca_kappa_families']:.4f}`.",
        f"- Consensus attrition: across V0-V5 (`nach_800`), `{c_v5['n_always_ca']:,}` of `{c_v5['n_ever_ca']:,}` ever-CA streets (`{c_v5['always_over_ever_ratio']:.3f}`, `{c_v5['always_share_of_V0_ca_pct']:.1f}%` of V0 CA) stay CA in all 6 variants; across V0-V7, `{c_v7['n_always_ca']:,}` of `{c_v7['n_ever_ca']:,}` (`{c_v7['always_over_ever_ratio']:.3f}`). By contrast, across the 12 centrality measures (`ph2b`), only `{cent_f['n_all12_ca']}` of `{cent_f['n_ever_ca_across_12']:,}` ever-CA streets (`{cent_f['all12_over_ever_ratio']:.3f}`, `{cent_f['all12_share_of_V0_ca_pct']:.1f}%` of V0 CA) stay CA in all 12.",
        f"- Under reliability-restricted V5, `{ph2b_ret['V5']['ca_both_majority_retained']*100:.2f}%` of `ph2b`'s `ca_both_majority` ({ph2b_ret['V5']['ca_both_majority_n']} vs 1,005) and `{ph2b_ret['V5']['ca_all12_retained']*100:.2f}%` of `ca_all12` ({ph2b_ret['V5']['ca_all12_n']} vs 201) are retained.",
        "",
        "## Caveats and Honest Assessment",
        f"- Reviewer Point 1 is empirically substantiated: B2 is 100% synthetic from B1's lane assumption ({b12['class_dependence_district']['share_b2_constant_class2_pct']:.2f}% class 2) and A7 is directly observed for only {a7_d['directly_observed_share_pct']:.2f}% of buildings ({a7_d['imputed_share_pct']:.2f}% block-mode imputed, {a7_d['missing_share_pct']:.2f}% missing). Dropping B2 alone (V1) barely alters street rankings (rho = {v1_rho:.4f}) precisely because B2 is nearly constant, whereas restricting A7 to observed records and dropping B2 (V5) changes median-split vulnerability on {v5_med_chg:.2f}% of streets (CA Jaccard = {v5_jacc:.4f}, retention = {v5_ret:.4f}).",
        f"- Under fixed `KE_CLASS_BREAKS`, setting `ada_mod`-imputed A7 to class 1 (V6) or class 5 (V7) shifts {v6_fix:.2f}% and {v7_fix:.2f}% of streets across fixed class boundaries due to mean level shifts. Under median-recentered CA screening (`nach_800`), V6 and V7 retain {v6_ret:.4f} and {v7_ret:.4f} of baseline CA (and full-unobserved bounds `V6_all_unobs`/`V7_all_unobs` retain {v6u_ret:.4f} and {v7u_ret:.4f}).",
        f"- Indicator-induced CA instability across V1-V5 (Jaccard {ind_s['jaccard_min']:.4f}-{ind_s['jaccard_max']:.4f}, median {ind_s['jaccard_median']:.4f}; retention {ind_s['retained_min']:.4f}-{ind_s['retained_max']:.4f}) is substantially smaller than centrality-induced instability (11 alt measures vs `nach_800`: Jaccard {cent_m['jaccard_min']:.4f}-{cent_m['jaccard_max']:.4f}, median {cent_m['jaccard_median']:.4f}; angular vs density majority Jaccard = {cent_f['ca_jaccard_families']:.4f}) and similar in scale to weighting sensitivity (ph2 retention {cmp['weight_scenarios_ph2_context']['retained_min']:.4f}-{cmp['weight_scenarios_ph2_context']['retained_max']:.4f}).",
        "- Remaining data caveats: B1 itself is lane-derived (not width-measured) and A5 inherits that assumed width; B6 codes 10.58% blank pavement records as class 1; A7 observed coverage is higher in the core (32.32%) than in the belt (21.48%), creating uneven spatial precision.",
        f"- Runtime: {elapsed:.1f} s.",
        "",
    ]

    (DOCS / "rev2_w1_reliability_log.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    np.random.seed(SEED)

    cfg = yaml.safe_load(CONFIG_YAML.read_text(encoding="utf-8"))
    ahp, bwm = load_weights()

    bina, yol, _, counts = load_district()
    bina = bina.sort_values("ID").reset_index(drop=True)
    yol = yol.sort_values("OBJECTID").reset_index(drop=True)

    # Load and verify Phase 1 30 m street-to-building membership matrix
    M = sparse.load_npz(OUT / "ph1_membership.npz").tocsr()
    idx = pd.read_csv(OUT / "ph1_membership_index.csv")
    str_idx = idx[idx["kind"] == "street"].reset_index(drop=True)
    bld_idx = idx[idx["kind"] == "building"].reset_index(drop=True)
    assert len(str_idx) == len(yol) and len(bld_idx) == len(bina)
    assert (str_idx["id"].astype("int64").to_numpy() == yol["OBJECTID"].to_numpy()).all()
    assert (bld_idx["id"].astype(str).to_numpy() == bina["ID"].astype(str).to_numpy()).all()
    assert (str_idx["row"].to_numpy() == np.arange(len(yol))).all()
    assert (bld_idx["row"].to_numpy() == np.arange(len(bina))).all()

    # 1. B1/B2 dependence
    b12 = audit_b1_b2(yol, cfg, bwm, ahp)

    # 2. A7 provenance & 14-indicator provenance table
    prov = audit_provenance(bina, yol, M, cfg, bwm)

    # 3. Rebuild KE_ni for V0..V7 (+ supplementary full-unobserved bounds)
    variants, repro = build_all_variants(bina, yol, M, ahp, bwm)

    # 4. Street-level comparisons vs V0
    variant_results, ca_flags_base = evaluate_variants(yol, variants)

    # 5. Compare indicator-induced vs centrality-induced instability
    instab = compare_instability(yol, variants["V0"]["KE_ni"], variant_results, ca_flags_base)
    ph2b_ret = add_ph2b_consensus_retention(variants, yol)

    # --- Write street-level CSV (OBJECTID + variant KE_ni + CA flags) ---
    REV2_OUT.mkdir(parents=True, exist_ok=True)
    ph2b_fam = pd.read_csv(OUT / "ph2b_streets_families.csv")
    str_df = pd.DataFrame({
        "OBJECTID": yol["OBJECTID"].to_numpy(dtype=np.int64),
        "level": yol["level"].to_numpy(),
        "nbhd": yol["nbhd"].to_numpy(),
    })
    for vname, _ in VARIANT_SPECS + SUPP_BOUND_SPECS:
        str_df[f"KE_ni_{vname}"] = np.round(variants[vname]["KE_ni"], 6)
    for vname, _ in VARIANT_SPECS + SUPP_BOUND_SPECS:
        str_df[f"CA_nach800_{vname}"] = ca_flags_base[vname].astype(int)
    str_df["n_ca_variants_V0_V5"] = sum(ca_flags_base[k].astype(int) for k in ["V0", "V1", "V2", "V3", "V4", "V5"])
    str_df["n_ca_variants_V0_V7"] = sum(ca_flags_base[k].astype(int) for k in ["V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7"])
    str_df["n_ca_all_ph2b"] = ph2b_fam["n_ca_all"].to_numpy(dtype=int)
    str_df.to_csv(REV2_OUT / "w1_streets.csv", index=False, encoding="utf-8")

    # --- Write JSON results (no timestamps -> byte-deterministic) ---
    results: dict[str, Any] = {
        "task": "w1_reliability",
        "seed": SEED,
        "universe": {
            "n_buildings_district": int(len(bina)),
            "n_buildings_core": int((bina["level"] == "core").sum()),
            "n_buildings_belt": int((bina["level"] == "belt").sum()),
            "n_streets_district": int(len(yol)),
            "n_streets_core": int((yol["level"] == "core").sum()),
            "n_streets_belt": int((yol["level"] == "belt").sum()),
            "adalet_excluded_buildings": int(counts["n_adalet_bld_excluded"]),
            "adalet_excluded_streets": int(counts["n_adalet_str_excluded"]),
        },
        "baseline_quadrant_rule": {
            "primary_centrality": PRIMARY_MEASURE,
            "vulnerability_rule": "KE_ni < district_median(KE_ni) (strict)",
            "centrality_rule": "measure >= district_median(measure)",
            "ke_class_breaks": KE_CLASS_BREAKS,
            "ke_class_labels": KE_CLASS_LABELS,
        },
        "v0_reproduction": repro,
        "b1_b2_dependence": b12,
        "provenance": prov,
        "variants": variant_results,
        "instability_comparison": instab,
        "ph2b_consensus_under_variants": ph2b_ret,
    }
    write_json(results, REV2_OUT / "w1_results.json")

    elapsed = time.perf_counter() - t0
    write_log(results, elapsed)

    # --- Console summary ---
    print("=== Rev2 W1 -- Indicator Reliability & Provenance ===")
    print(f"V0 reproduction max|diff| vs ph1_layers.gpkg = {repro['max_abs_diff_vs_ph1_gpkg']:.3e}")
    print(f"B1/B2: continuous rho={b12['continuous_dependence']['spearman_rho']}, "
          f"class rho={b12['class_dependence_district']['spearman_rho']}, "
          f"gamma={b12['pairwise_ordering_district']['goodman_kruskal_gamma']}, "
          f"discordant={b12['pairwise_ordering_district']['discordant_pairs']}, "
          f"B2==2 share={b12['class_dependence_district']['share_b2_constant_class2_pct']}%")
    a7d = prov["a7_by_level"]["district"]
    print(f"A7 (district): obs={a7d['directly_observed_share_pct']}% "
          f"(maks={a7d['sources']['maks']['share_pct']}%, dask={a7d['sources']['dask']['share_pct']}%), "
          f"ada_mod={a7d['imputed_share_pct']}%, missing={a7d['missing_share_pct']}%")
    for vname, _ in VARIANT_SPECS + SUPP_BOUND_SPECS:
        vr = variant_results[vname]
        print(
            f"  {vname:12s}: rho={vr['vs_V0']['spearman_rho']:.4f}  "
            f"chg_fix={vr['vs_V0']['share_change_ke_class_fixed_pct']:5.2f}%  "
            f"chg_med={vr['vs_V0']['share_change_median_split_pct']:5.2f}%  "
            f"CA_n={vr['ca_baseline_nach800']['ca_n']:4d}  "
            f"J={vr['ca_baseline_nach800']['jaccard']:.4f}  "
            f"k_bin={vr['ca_baseline_nach800']['kappa_binary']:.4f}  "
            f"ret={vr['ca_baseline_nach800']['retained']:.4f}  "
            f"all12_ret={vr['ca_all12_summary']['retained_median']:.4f}"
            f"[{vr['ca_all12_summary']['retained_min']:.4f},{vr['ca_all12_summary']['retained_max']:.4f}]"
        )
    print(f"Elapsed: {elapsed:.1f} s")


if __name__ == "__main__":
    main()
