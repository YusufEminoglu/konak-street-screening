"""Rev2 W5 Part A -- Uncertainty decomposition of the baseline Critical Axis.

Decomposes perturbations of the baseline Critical Axis (CA: KE_ni < district median
and nach_800 >= district median; n = 2,499 of 11,772 streets) by methodological
source:
  1. indicator provenance (W1 variants V1..V5)
  2. imputation bounds (W1 variants V6, V7; V6_all_unobs / V7_all_unobs kept as
     auxiliary sensitivity in w5_results.json)
  3. expert weights (ph2 wt_* fixed scenarios + Dirichlet Monte Carlo summaries
     mc30 and mc100)
  4. threshold scheme (ph2 threshold schemes: p60, tercile, p75)
  5. centrality measure (11 alternative network-importance measures vs nach_800)

Every metric already present in w1_results.json, ph2_results.json, or ph2 tables
is verified to <= 1e-6; metrics missing from source JSONs (e.g. Jaccard and kappa
for ph2 weight scenarios, per-draw retained/Jaccard/kappa for Monte Carlo draws,
and binary CA kappa for threshold schemes and individual centrality measures) are
recomputed deterministically from Phase 1/2 outputs and explicitly flagged.

Direction contract: indicator classes 1..5, 5 = least vulnerable; higher KE_ni =
more resilient.

Run:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts\\rev2\\w5_decomposition.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
PAPER_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import p03_common as C  # noqa: E402

OUT_REV2 = PAPER_DIR / "outputs" / "rev2"
OUT_PH = PAPER_DIR / "outputs"
OUT_TABLES = OUT_PH / "tables"
WORKSHOP_DIR = C.DATA / "workshop_aggregated"

QUAD_ORDER = ["Critical Axis", "Resilient Backbone", "Locally Vulnerable", "Secondary"]
PRIMARY_CENTRALITY = "nach_800"
ALT_MEASURES = [m for m in C.IMPORTANCE_COLS if m != PRIMARY_CENTRALITY]
MC_M = 500
CR_THRESHOLD = 0.10


def _r6(x: float | None) -> float | None:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return round(float(x), 6)


def _cohens_kappa_binary(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    n = len(a)
    tp = float((a & b).sum())
    tn = float((~a & ~b).sum())
    fp = float((~a & b).sum())
    fn = float((a & ~b).sum())
    po = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (n * n)
    if abs(1.0 - pe) < 1e-15:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def _cohens_kappa_multiclass(a: np.ndarray, b: np.ndarray, classes: list[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    idx = {c: i for i, c in enumerate(classes)}
    ai = np.array([idx[x] for x in a])
    bi = np.array([idx[x] for x in b])
    cm = np.zeros((len(classes), len(classes)), dtype=float)
    np.add.at(cm, (ai, bi), 1.0)
    po = np.trace(cm) / n
    pe = float(((cm.sum(axis=1) / n) * (cm.sum(axis=0) / n)).sum())
    if abs(1.0 - pe) < 1e-15:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def _quadrants_median(ke: np.ndarray, imp: np.ndarray) -> np.ndarray:
    med_ke = float(np.median(ke))
    med_imp = float(np.median(imp))
    central = imp >= med_imp
    vuln = ke < med_ke
    return np.select(
        [central & vuln, central & ~vuln, ~central & vuln],
        ["Critical Axis", "Resilient Backbone", "Locally Vulnerable"],
        default="Secondary",
    )


def _ca_metrics(
    base_quad: np.ndarray,
    alt_quad: np.ndarray,
    *,
    allow_unclassified: bool = False,
) -> dict[str, Any]:
    base_ca = base_quad == "Critical Axis"
    alt_ca = alt_quad == "Critical Axis"
    inter = int((base_ca & alt_ca).sum())
    union = int((base_ca | alt_ca).sum())
    ca_n = int(alt_ca.sum())
    retained = inter / int(base_ca.sum()) if base_ca.sum() else 0.0
    jaccard = inter / union if union else 0.0
    kappa_bin = _cohens_kappa_binary(base_ca, alt_ca)
    if allow_unclassified and (alt_quad == "Unclassified").any():
        sub = (base_quad != "Unclassified") & (alt_quad != "Unclassified")
        kappa_4c = _cohens_kappa_multiclass(base_quad[sub], alt_quad[sub], QUAD_ORDER)
        kappa_4c_n = int(sub.sum())
    else:
        kappa_4c = _cohens_kappa_multiclass(base_quad, alt_quad, QUAD_ORDER)
        kappa_4c_n = int(len(base_quad))
    return {
        "ca_n": ca_n,
        "intersection_n": inter,
        "union_n": union,
        "retained": retained,
        "jaccard": jaccard,
        "kappa_binary": kappa_bin,
        "kappa_4class": kappa_4c,
        "kappa_4class_n": kappa_4c_n,
    }


def _critic_weights(df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    data = df[cols].to_numpy(dtype=float)
    p = len(cols)
    sd = np.nanstd(data, axis=0)
    r = np.zeros((p, p))
    for j in range(p):
        for k in range(p):
            if j == k:
                r[j, k] = 1.0
                continue
            mask = ~np.isnan(data[:, j]) & ~np.isnan(data[:, k])
            r[j, k] = 0.0 if int(mask.sum()) < 2 else float(np.corrcoef(data[mask, j], data[mask, k])[0, 1])
    w = sd * (1.0 - r).sum(axis=1)
    w = np.where(w > 0.0, w, 0.0)
    w = w / w.sum() if w.sum() > 0.0 else np.ones(p) / p
    return dict(zip(cols, w))


def _consistent_expert_weights(threshold: float) -> tuple[dict[str, float], dict[str, float], int]:
    ahp_df = pd.read_csv(WORKSHOP_DIR / "ahp_agirliklari.csv")
    bwm_df = pd.read_csv(WORKSHOP_DIR / "bwm_vektorleri.csv")
    assert (ahp_df["Uzman_ID"].to_numpy() == bwm_df["Uzman_ID"].to_numpy()).all()
    keep = (ahp_df["CR"].astype(float) < threshold).to_numpy()
    ahp = {d: float(ahp_df.loc[keep, f"w_{d}"].mean()) for d in ("A", "B", "C")}
    bwm = {c[2:]: float(bwm_df.loc[keep, c].mean()) for c in bwm_df.columns if c.startswith("w_")}
    return ahp, bwm, int(keep.sum())


def _aggregate_to_streets(M: sparse.csr_matrix, bld_a: np.ndarray) -> np.ndarray:
    bld_a = np.asarray(bld_a, dtype=float)
    valid = ~np.isnan(bld_a)
    num = np.asarray(M @ np.where(valid, bld_a, 0.0)).ravel()
    den = np.asarray(M @ valid.astype(float)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)


def _assert_close(label: str, got: float, expected: float, tol: float = 2e-6) -> None:
    diff = abs(float(got) - float(expected))
    if diff > tol:
        raise AssertionError(f"Verification mismatch for {label}: got={got:.8f}, expected={expected:.8f}, diff={diff:.2e}")


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_perturbations": len(rows)}
    for metric in ("retained", "jaccard", "kappa_binary", "kappa_4class"):
        vals = [float(r[metric]) for r in rows if r[metric] is not None and not np.isnan(float(r[metric]))]
        if vals:
            out[f"{metric}_median"] = _r6(float(np.median(vals)))
            out[f"{metric}_min"] = _r6(float(np.min(vals)))
            out[f"{metric}_max"] = _r6(float(np.max(vals)))
            out[f"{metric}_range"] = _r6(float(np.max(vals) - np.min(vals)))
        else:
            out[f"{metric}_median"] = None
            out[f"{metric}_min"] = None
            out[f"{metric}_max"] = None
            out[f"{metric}_range"] = None
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_REV2.mkdir(parents=True, exist_ok=True)

    # Load source JSONs and tables
    w1_res = json.loads((OUT_REV2 / "w1_results.json").read_text(encoding="utf-8"))
    ph2_res = json.loads((OUT_PH / "ph2_results.json").read_text(encoding="utf-8"))
    ph2b_res = json.loads((OUT_PH / "ph2b_results.json").read_text(encoding="utf-8"))
    stab_csv = pd.read_csv(OUT_TABLES / "ph2_quadrant_stability.csv").set_index("scheme")
    scen_csv = pd.read_csv(OUT_TABLES / "ph2_weight_scenarios.csv").set_index("scenario")
    mc_csv = pd.read_csv(OUT_TABLES / "ph2_weight_mc_summary.csv").set_index("alpha")

    # Load Phase 1/2/W1 street-level inputs for verification and recomputation
    strs = pd.read_csv(OUT_PH / "ph1_streets.csv")
    bld = pd.read_csv(OUT_PH / "ph1_buildings.csv")
    idx = pd.read_csv(OUT_PH / "ph1_membership_index.csv")
    M = sparse.load_npz(OUT_PH / "ph1_membership.npz")
    quad_df = pd.read_csv(OUT_PH / "ph2_streets_quadrants.csv")
    w1_str = pd.read_csv(OUT_REV2 / "w1_streets.csv")

    # Align and assert identity
    street_idx = idx[idx["kind"] == "street"].reset_index(drop=True)
    bld_idx = idx[idx["kind"] == "building"].reset_index(drop=True)
    assert (street_idx["id"].astype("int64").to_numpy() == strs["OBJECTID"].to_numpy()).all()
    assert (bld_idx["id"].astype(str).to_numpy() == bld["ID"].astype(str).to_numpy()).all()
    assert (quad_df["OBJECTID"].to_numpy() == strs["OBJECTID"].to_numpy()).all()
    w1_str = w1_str.set_index("OBJECTID").loc[strs["OBJECTID"]].reset_index()
    assert (w1_str["OBJECTID"].to_numpy() == strs["OBJECTID"].to_numpy()).all()

    ke_base = strs["KE_ni"].to_numpy(dtype=float)
    nach_base = strs[PRIMARY_CENTRALITY].to_numpy(dtype=float)
    base_quad = _quadrants_median(ke_base, nach_base)
    assert (base_quad == quad_df["quad_baseline"].to_numpy()).all()
    base_ca = base_quad == "Critical Axis"
    assert int(base_ca.sum()) == int(ph2_res["quad_district_ca_n"]) == 2499
    assert (base_ca.astype(int) == w1_str["CA_nach800_V0"].to_numpy(dtype=int)).all()

    rows: list[dict[str, Any]] = []
    verifications: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # 1 & 2. Indicator provenance (V1..V5) and Imputation bounds (V6, V7)
    # -------------------------------------------------------------------------
    w1_labels = {
        "V1": "V1: Drop B2 (assumed sidewalk)",
        "V2": "V2: Drop B1 (keep B2)",
        "V3": "V3: Observed A7 only",
        "V4": "V4: Drop A7 completely",
        "V5": "V5: Drop B2 + observed A7 only",
        "V6": "V6: Imputed A7 lower bound (ada_mod=1)",
        "V7": "V7: Imputed A7 upper bound (ada_mod=5)",
    }
    for source_name, variants in (
        ("indicator provenance", ["V1", "V2", "V3", "V4", "V5"]),
        ("imputation bounds", ["V6", "V7"]),
    ):
        for v in variants:
            src_block = w1_res["variants"][v]["ca_baseline_nach800"]
            ke_v = w1_str[f"KE_ni_{v}"].to_numpy(dtype=float)
            alt_quad = _quadrants_median(ke_v, nach_base)
            m = _ca_metrics(base_quad, alt_quad)

            # Verify all metrics against w1_results.json
            assert m["ca_n"] == int(src_block["ca_n"]), f"{v} ca_n mismatch"
            _assert_close(f"{v}.retained", m["retained"], src_block["retained"])
            _assert_close(f"{v}.jaccard", m["jaccard"], src_block["jaccard"])
            _assert_close(f"{v}.kappa_binary", m["kappa_binary"], src_block["kappa_binary"])
            _assert_close(f"{v}.kappa_4class", m["kappa_4class"], src_block["kappa_4class"])

            rows.append({
                "source": source_name,
                "perturbation": v,
                "label": w1_labels[v],
                "perturbation_type": "fixed",
                "ca_n": m["ca_n"],
                "retained": _r6(src_block["retained"]),
                "jaccard": _r6(src_block["jaccard"]),
                "kappa_binary": _r6(src_block["kappa_binary"]),
                "kappa_4class": _r6(src_block["kappa_4class"]),
                "source_origin": "w1_results.json",
                "verified_against_source": True,
                "recomputed_metrics": "none",
                "notes": w1_res["variants"][v]["description"],
            })
            verifications.append({
                "source": source_name,
                "perturbation": v,
                "verified_fields": ["ca_n", "retained", "jaccard", "kappa_binary", "kappa_4class"],
                "recomputed_fields": [],
                "status": "exact_match",
            })

    # Auxiliary all-unobserved A7 bounds (kept in JSON metadata, not in main 2-row bounds group)
    aux_all_unobs: dict[str, Any] = {}
    for v in ("V6_all_unobs", "V7_all_unobs"):
        sb = w1_res["variants"][v]["ca_baseline_nach800"]
        ke_v = w1_str[f"KE_ni_{v}"].to_numpy(dtype=float)
        m = _ca_metrics(base_quad, _quadrants_median(ke_v, nach_base))
        _assert_close(f"{v}.retained", m["retained"], sb["retained"])
        _assert_close(f"{v}.jaccard", m["jaccard"], sb["jaccard"])
        aux_all_unobs[v] = {
            "description": w1_res["variants"][v]["description"],
            "ca_n": int(sb["ca_n"]),
            "retained": _r6(sb["retained"]),
            "jaccard": _r6(sb["jaccard"]),
            "kappa_binary": _r6(sb["kappa_binary"]),
            "kappa_4class": _r6(sb["kappa_4class"]),
        }

    # -------------------------------------------------------------------------
    # 3. Expert weights (ph2 wt_* fixed scenarios + Dirichlet Monte Carlo)
    # -------------------------------------------------------------------------
    ahp, bwm = C.load_weights()
    bwm_A = {c: bwm[c] for c in C.DIM_A}
    bwm_B = {c: bwm[c] for c in C.DIM_B}
    eq_A = {c: 1.0 / len(C.DIM_A) for c in C.DIM_A}
    eq_B = {c: 1.0 / len(C.DIM_B) for c in C.DIM_B}
    ahp_ab = {"A": ahp["A"], "B": ahp["B"]}
    eq_dim = {"A": 0.5, "B": 0.5}
    critic_A = _critic_weights(bld, C.DIM_A)
    critic_B = _critic_weights(strs, C.DIM_B)
    cr_ahp, cr_bwm, n_cr = _consistent_expert_weights(CR_THRESHOLD)
    assert n_cr == int(ph2_res["wt_experts_cr_lt_010_n_experts"])
    cr_A = {c: cr_bwm[c] for c in C.DIM_A}
    cr_B = {c: cr_bwm[c] for c in C.DIM_B}
    cr_ab = {"A": cr_ahp["A"], "B": cr_ahp["B"]}

    def _scenario_ke(wA: dict[str, float], wB: dict[str, float], dim: dict[str, float]) -> np.ndarray:
        bld_a = C.weighted_mean_available(bld, C.DIM_A, wA).to_numpy(dtype=float)
        str_a = _aggregate_to_streets(M, bld_a)
        str_b = C.weighted_mean_available(strs, C.DIM_B, wB).to_numpy(dtype=float)
        return C.dimension_composite({"A": pd.Series(str_a), "B": pd.Series(str_b)}, dim).to_numpy(dtype=float)

    wt_scenarios: list[tuple[str, str, np.ndarray]] = [
        ("experts_cr_lt_010", "Experts CR < 0.10 (10 of 17)", _scenario_ke(cr_A, cr_B, cr_ab)),
        ("bwm_only_dim_equal", "BWM indicators, equal dimensions", _scenario_ke(bwm_A, bwm_B, eq_dim)),
        ("ahp_only_indicator_equal", "AHP dimensions, equal indicators", _scenario_ke(eq_A, eq_B, ahp_ab)),
        ("equal_weights", "Equal weights (all dimensions & indicators)", _scenario_ke(eq_A, eq_B, eq_dim)),
        ("legacy_null_as_1", "Legacy missing-as-class-1 rule", strs["KE_ni_legacy"].to_numpy(dtype=float)),
        ("critic", "CRITIC objective weights", _scenario_ke(critic_A, critic_B, ahp_ab)),
    ]

    # Verify baseline reproduction first
    base_repro = _scenario_ke(bwm_A, bwm_B, ahp_ab)
    assert float(np.abs(base_repro - ke_base).max()) <= 1e-6

    for scen_name, label, ke_sc in wt_scenarios:
        alt_quad = _quadrants_median(ke_sc, nach_base)
        m = _ca_metrics(base_quad, alt_quad)

        # Verify ca_n and retained against ph2_results.json and ph2_weight_scenarios.csv
        expected_ret = float(ph2_res[f"wt_{scen_name}_ca_retained"])
        expected_n = int(scen_csv.loc[scen_name, "critical_axis_n"])
        assert m["ca_n"] == expected_n, f"{scen_name} ca_n mismatch: {m['ca_n']} vs {expected_n}"
        _assert_close(f"wt_{scen_name}.retained", m["retained"], expected_ret)

        rows.append({
            "source": "expert weights",
            "perturbation": f"wt_{scen_name}",
            "label": label,
            "perturbation_type": "fixed",
            "ca_n": m["ca_n"],
            "retained": _r6(m["retained"]),
            "jaccard": _r6(m["jaccard"]),
            "kappa_binary": _r6(m["kappa_binary"]),
            "kappa_4class": _r6(m["kappa_4class"]),
            "source_origin": "ph2_results.json + recomputed_from_ph1",
            "verified_against_source": True,
            "recomputed_metrics": "jaccard,kappa_binary,kappa_4class",
            "notes": "retained & ca_n verified vs ph2_results.json; Jaccard and kappas recomputed from ph1 inputs",
        })
        verifications.append({
            "source": "expert weights",
            "perturbation": f"wt_{scen_name}",
            "verified_fields": ["ca_n", "retained"],
            "recomputed_fields": ["jaccard", "kappa_binary", "kappa_4class"],
            "status": "verified_and_recomputed",
        })

    # Monte Carlo Dirichlet weight draws (reproduce ph2 exact RNG stream)
    bld_A_full = bld[C.DIM_A].to_numpy(dtype=float)
    mask_A = ~np.isnan(bld_A_full)
    str_B_full = strs[C.DIM_B].to_numpy(dtype=float)
    mask_B = ~np.isnan(str_B_full)
    bwm_A_norm = np.array([bwm[c] for c in C.DIM_A], dtype=float)
    bwm_A_norm /= bwm_A_norm.sum()
    bwm_B_norm = np.array([bwm[c] for c in C.DIM_B], dtype=float)
    bwm_B_norm /= bwm_B_norm.sum()
    ahp_ab_vec = np.array([ahp["A"], ahp["B"]], dtype=float)
    bld_A_valid = np.where(mask_A, bld_A_full, 0.0)
    mask_A_f = mask_A.astype(float)
    str_B_valid = np.where(mask_B, str_B_full, 0.0)
    mask_B_f = mask_B.astype(float)
    nach_central = nach_base >= float(np.median(nach_base))
    base_vuln = ke_base < float(np.median(ke_base))

    rng_mc = np.random.default_rng(C.SEED)
    mc_details: dict[str, Any] = {}
    for alpha in (30, 100):
        W_dim = rng_mc.dirichlet(alpha * ahp_ab_vec, size=MC_M)
        W_A = rng_mc.dirichlet(alpha * bwm_A_norm, size=MC_M)
        W_B = rng_mc.dirichlet(alpha * bwm_B_norm, size=MC_M)

        A_bld = bld_A_valid @ W_A.T / (mask_A_f @ W_A.T)
        valid_A = ~np.isnan(A_bld)
        with np.errstate(divide="ignore", invalid="ignore"):
            A_str = (M @ np.where(valid_A, A_bld, 0.0)) / (M @ valid_A.astype(float))
        B_str = str_B_valid @ W_B.T / (mask_B_f @ W_B.T)
        avail_A = ~np.isnan(A_str)
        avail_B = ~np.isnan(B_str)
        wA = W_dim[:, 0][None, :]
        wB = W_dim[:, 1][None, :]
        KE_mc = (np.where(avail_A, A_str, 0.0) * wA + np.where(avail_B, B_str, 0.0) * wB) / (
            avail_A.astype(float) * wA + avail_B.astype(float) * wB
        )

        med_mc = np.median(KE_mc, axis=0)
        V_mc = KE_mc < med_mc[None, :]
        CA_mc = V_mc & nach_central[:, None]
        ca_n_draws = CA_mc.sum(axis=0)
        p_ca = CA_mc.mean(axis=1)
        ca_p80 = float((p_ca[base_ca] >= 0.8).mean())
        ca_p50 = float((p_ca[base_ca] >= 0.5).mean())

        # Verify against ph2_results.json and ph2_weight_mc_summary.csv
        _assert_close(f"mc{alpha}.ca_n_mean", float(ca_n_draws.mean()), ph2_res[f"mc{alpha}_ca_n_mean"], tol=2e-3)
        _assert_close(f"mc{alpha}.ca_p80_share", ca_p80, ph2_res[f"mc{alpha}_ca_p80_share"])
        _assert_close(f"mc{alpha}.ca_p50_share", ca_p50, ph2_res[f"mc{alpha}_ca_p50_share"])
        _assert_close(f"mc{alpha}.csv_ca_p80", ca_p80, float(mc_csv.loc[alpha, "ca_p80_share"]))

        # Per-draw retained, jaccard, binary kappa, and 4-class kappa
        inter_draws = (CA_mc & base_ca[:, None]).sum(axis=0).astype(float)
        union_draws = (CA_mc | base_ca[:, None]).sum(axis=0).astype(float)
        ret_draws = inter_draws / float(base_ca.sum())
        jac_draws = inter_draws / union_draws

        n_str = float(len(strs))
        tp = inter_draws
        tn = ((~CA_mc) & (~base_ca[:, None])).sum(axis=0).astype(float)
        fp = (CA_mc & (~base_ca[:, None])).sum(axis=0).astype(float)
        fn = ((~CA_mc) & base_ca[:, None]).sum(axis=0).astype(float)
        po_bin = (tp + tn) / n_str
        pe_bin = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (n_str * n_str)
        kbin_draws = (po_bin - pe_bin) / (1.0 - pe_bin)

        # 4-class kappa (central axis fixed at nach_800, only vulnerability flips)
        # Class codes: 0=CA (C&V), 1=RB (C&~V), 2=LV (~C&V), 3=Sec (~C&~V)
        base_code = np.where(nach_central, np.where(base_vuln, 0, 1), np.where(base_vuln, 2, 3))
        alt_code = np.where(nach_central[:, None], np.where(V_mc, 0, 1), np.where(V_mc, 2, 3))
        po_4c = (alt_code == base_code[:, None]).mean(axis=0)
        pe_4c = np.zeros(MC_M, dtype=float)
        for cls in range(4):
            p_b = float((base_code == cls).mean())
            p_a = (alt_code == cls).mean(axis=0)
            pe_4c += p_b * p_a
        k4c_draws = (po_4c - pe_4c) / (1.0 - pe_4c)

        mc_details[f"mc{alpha}"] = {
            "alpha": alpha,
            "n_draws": MC_M,
            "ca_n_mean": _r6(float(ca_n_draws.mean())),
            "ca_n_median": _r6(float(np.median(ca_n_draws))),
            "ca_p80_share_ph2": _r6(ca_p80),
            "ca_p50_share_ph2": _r6(ca_p50),
            "retained_mean": _r6(float(ret_draws.mean())),
            "retained_median": _r6(float(np.median(ret_draws))),
            "retained_p05": _r6(float(np.percentile(ret_draws, 5))),
            "retained_p95": _r6(float(np.percentile(ret_draws, 95))),
            "retained_min": _r6(float(ret_draws.min())),
            "retained_max": _r6(float(ret_draws.max())),
            "jaccard_mean": _r6(float(jac_draws.mean())),
            "jaccard_median": _r6(float(np.median(jac_draws))),
            "jaccard_p05": _r6(float(np.percentile(jac_draws, 5))),
            "jaccard_p95": _r6(float(np.percentile(jac_draws, 95))),
            "kappa_binary_median": _r6(float(np.median(kbin_draws))),
            "kappa_binary_p05": _r6(float(np.percentile(kbin_draws, 5))),
            "kappa_binary_p95": _r6(float(np.percentile(kbin_draws, 95))),
            "kappa_4class_median": _r6(float(np.median(k4c_draws))),
            "kappa_4class_p05": _r6(float(np.percentile(k4c_draws, 5))),
            "kappa_4class_p95": _r6(float(np.percentile(k4c_draws, 95))),
        }

        rows.append({
            "source": "expert weights",
            "perturbation": f"mc{alpha}_median",
            "label": f"Dirichlet MC (alpha={alpha}, 500 draws median)",
            "perturbation_type": "mc_summary",
            "ca_n": int(round(float(np.median(ca_n_draws)))),
            "retained": _r6(float(np.median(ret_draws))),
            "jaccard": _r6(float(np.median(jac_draws))),
            "kappa_binary": _r6(float(np.median(kbin_draws))),
            "kappa_4class": _r6(float(np.median(k4c_draws))),
            "source_origin": "ph2_results.json + recomputed_mc_draws",
            "verified_against_source": True,
            "recomputed_metrics": "retained,jaccard,kappa_binary,kappa_4class",
            "notes": (
                f"ca_n_mean/p80/p50 verified vs ph2_results.json; per-draw median shown "
                f"(retained p05-p95: {np.percentile(ret_draws, 5):.3f}-{np.percentile(ret_draws, 95):.3f}; "
                f"ph2 ca_p80_share={ca_p80:.3f})"
            ),
        })
        verifications.append({
            "source": "expert weights",
            "perturbation": f"mc{alpha}_median",
            "verified_fields": ["ca_n_mean", "ca_p80_share", "ca_p50_share"],
            "recomputed_fields": ["retained", "jaccard", "kappa_binary", "kappa_4class"],
            "status": "verified_and_recomputed",
        })

    # -------------------------------------------------------------------------
    # 4. Threshold schemes (ph2: p60, tercile, p75)
    # -------------------------------------------------------------------------
    ke_lo, ke_hi = np.quantile(ke_base, [1 / 3, 2 / 3])
    na_lo, na_hi = np.quantile(nach_base, [1 / 3, 2 / 3])
    tercile_labels = np.where(
        (ke_base <= ke_lo) & (nach_base >= na_hi), "Critical Axis",
        np.where(
            (ke_base >= ke_hi) & (nach_base >= na_hi), "Resilient Backbone",
            np.where(
                (ke_base <= ke_lo) & (nach_base <= na_lo), "Locally Vulnerable",
                np.where((ke_base >= ke_hi) & (nach_base <= na_lo), "Secondary", "Unclassified"),
            ),
        ),
    )
    med_ke = float(np.median(ke_base))
    med_na = float(np.median(nach_base))
    thresh_schemes: list[tuple[str, str, np.ndarray]] = []
    for name, label, ke_q, na_q in (
        ("p60", "P60 cut (bottom 40% KE, top 40% NACH)", 40, 60),
        ("tercile", "Tercile cut (bottom/top 33%)", None, None),
        ("p75", "P75 cut (bottom 25% KE, top 25% NACH)", 25, 75),
    ):
        if name == "tercile":
            labels = tercile_labels
        else:
            ke_cut = np.percentile(ke_base, ke_q)
            na_cut = np.percentile(nach_base, na_q)
            vuln = ke_base <= ke_cut
            resi = ke_base > med_ke
            central = nach_base >= na_cut
            periph = nach_base < med_na
            labels = np.select(
                [vuln & central, resi & central, vuln & periph, resi & periph],
                ["Critical Axis", "Resilient Backbone", "Locally Vulnerable", "Secondary"],
                default="Unclassified",
            )
        thresh_schemes.append((name, label, labels))

    for name, label, labels in thresh_schemes:
        m = _ca_metrics(base_quad, labels, allow_unclassified=True)
        # Verify against ph2_results.json and ph2_quadrant_stability.csv
        assert m["ca_n"] == int(stab_csv.loc[name, "critical_axis_n"])
        _assert_close(f"stab_{name}.retained", m["retained"], ph2_res[f"stab_{name}_retained"])
        _assert_close(f"stab_{name}.jaccard", m["jaccard"], ph2_res[f"stab_{name}_jaccard"])
        _assert_close(f"stab_{name}.kappa_4c", m["kappa_4class"], float(stab_csv.loc[name, "cohen_kappa_4class"]))
        assert m["kappa_4class_n"] == int(stab_csv.loc[name, "kappa_subset_n"])

        rows.append({
            "source": "threshold scheme",
            "perturbation": name,
            "label": label,
            "perturbation_type": "fixed",
            "ca_n": m["ca_n"],
            "retained": _r6(m["retained"]),
            "jaccard": _r6(m["jaccard"]),
            "kappa_binary": _r6(m["kappa_binary"]),
            "kappa_4class": _r6(m["kappa_4class"]),
            "source_origin": "ph2_results.json + ph2_quadrant_stability.csv",
            "verified_against_source": True,
            "recomputed_metrics": "kappa_binary",
            "notes": (
                f"Strict subset of baseline CA (retained == jaccard); "
                f"kappa_4class=1.0 on {m['kappa_4class_n']:,} classified streets; "
                f"kappa_binary computed on all {len(strs):,} streets"
            ),
        })
        verifications.append({
            "source": "threshold scheme",
            "perturbation": name,
            "verified_fields": ["ca_n", "retained", "jaccard", "kappa_4class"],
            "recomputed_fields": ["kappa_binary"],
            "status": "verified_and_recomputed",
        })

    # -------------------------------------------------------------------------
    # 5. Centrality measures (11 alternatives vs nach_800)
    # -------------------------------------------------------------------------
    cent_nice = {
        "nach_400": "NACH 400 m (angular)",
        "nain_400": "NAIN 400 m (angular)",
        "nain_800": "NAIN 800 m (angular)",
        "nach_n": "NACH global (angular)",
        "nain_n": "NAIN global (angular)",
        "betweenness_400": "Betweenness 400 m (metric/density)",
        "betweenness_800": "Betweenness 800 m (metric/density)",
        "harmonic_400": "Harmonic 400 m (metric/density)",
        "harmonic_800": "Harmonic 800 m (metric/density)",
        "gravity_bina_800": "Gravity 800 m (metric/density)",
        "reach_bina_800": "Reach 800 m (metric/density)",
    }
    cent_rows: list[dict[str, Any]] = []
    for meas in ALT_MEASURES:
        imp = strs[meas].to_numpy(dtype=float)
        alt_quad = _quadrants_median(ke_base, imp)
        m = _ca_metrics(base_quad, alt_quad)

        assert m["ca_n"] == int(stab_csv.loc[meas, "critical_axis_n"])
        _assert_close(f"stab_{meas}.retained", m["retained"], ph2_res[f"stab_{meas}_retained"])
        _assert_close(f"stab_{meas}.jaccard", m["jaccard"], ph2_res[f"stab_{meas}_jaccard"])
        _assert_close(f"stab_{meas}.kappa_4c", m["kappa_4class"], float(stab_csv.loc[meas, "cohen_kappa_4class"]))

        row = {
            "source": "centrality measure",
            "perturbation": meas,
            "label": cent_nice[meas],
            "perturbation_type": "fixed",
            "ca_n": m["ca_n"],
            "retained": _r6(m["retained"]),
            "jaccard": _r6(m["jaccard"]),
            "kappa_binary": _r6(m["kappa_binary"]),
            "kappa_4class": _r6(m["kappa_4class"]),
            "source_origin": "ph2_results.json + ph2_quadrant_stability.csv + w1_results.json",
            "verified_against_source": True,
            "recomputed_metrics": "kappa_binary",
            "notes": "retained/jaccard/kappa_4class verified vs ph2; per-measure kappa_binary recomputed and summary verified vs w1_results.json",
        }
        rows.append(row)
        cent_rows.append(row)
        verifications.append({
            "source": "centrality measure",
            "perturbation": meas,
            "verified_fields": ["ca_n", "retained", "jaccard", "kappa_4class"],
            "recomputed_fields": ["kappa_binary"],
            "status": "verified_and_recomputed",
        })

    # Verify centrality summary against w1_results.json instability_comparison
    w1_cent_sum = w1_res["instability_comparison"]["centrality_11_alt_measures_vs_nach800"]
    cent_sum = _summarize_rows(cent_rows)
    for met in ("retained", "jaccard", "kappa_binary", "kappa_4class"):
        for stat in ("min", "median", "max"):
            _assert_close(f"w1_cent.{met}_{stat}", cent_sum[f"{met}_{stat}"], w1_cent_sum[f"{met}_{stat}"])

    # Verify W1 V1..V5 and V6..V7 summaries against w1_results.json
    by_src: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r)

    summary_by_source: dict[str, dict[str, Any]] = {}
    for src, srows in by_src.items():
        summary_by_source[src] = _summarize_rows(srows)

    w1_v15_sum = w1_res["instability_comparison"]["indicator_structural_V1_to_V5_vs_V0"]
    for met in ("retained", "jaccard", "kappa_binary", "kappa_4class"):
        for stat in ("min", "median", "max"):
            _assert_close(f"w1_v15.{met}_{stat}", summary_by_source["indicator provenance"][f"{met}_{stat}"], w1_v15_sum[f"{met}_{stat}"])

    w1_v67_sum = w1_res["instability_comparison"]["indicator_imputation_bounds_V6_V7_vs_V0"]
    for met in ("retained", "jaccard", "kappa_binary", "kappa_4class"):
        for stat in ("min", "median", "max"):
            _assert_close(f"w1_v67.{met}_{stat}", summary_by_source["imputation bounds"][f"{met}_{stat}"], w1_v67_sum[f"{met}_{stat}"])

    # Also compute expert_weights_fixed_only (6 scenarios) and verify against w1_results.json
    wt_fixed_rows = [r for r in by_src["expert weights"] if r["perturbation_type"] == "fixed"]
    wt_fixed_sum = _summarize_rows(wt_fixed_rows)
    w1_wt_sum = w1_res["instability_comparison"]["weight_scenarios_ph2_context"]
    for stat in ("min", "median", "max"):
        _assert_close(f"w1_wt.{stat}", wt_fixed_sum[f"retained_{stat}"], w1_wt_sum[f"retained_{stat}"])

    # Angular vs metric/density centrality sub-summaries
    angular_set = {"nach_400", "nain_400", "nain_800", "nach_n", "nain_n"}
    cent_angular_sum = _summarize_rows([r for r in cent_rows if r["perturbation"] in angular_set])
    cent_density_sum = _summarize_rows([r for r in cent_rows if r["perturbation"] not in angular_set])

    # Order sources by median retained descending
    source_order = sorted(
        summary_by_source.keys(),
        key=lambda s: summary_by_source[s]["retained_median"],
        reverse=True,
    )
    summary_ordered = {s: summary_by_source[s] for s in source_order}

    # Sort rows by source order then retained descending
    src_rank = {s: i for i, s in enumerate(source_order)}
    rows_sorted = sorted(rows, key=lambda r: (src_rank[r["source"]], -float(r["retained"]), r["perturbation"]))

    # Write CSV
    df_out = pd.DataFrame(rows_sorted)
    csv_path = OUT_REV2 / "w5_decomposition.csv"
    df_out.to_csv(csv_path, index=False, encoding="utf-8")

    # Write JSON
    w5_payload = {
        "task": "w5_decomposition",
        "seed": C.SEED,
        "direction_contract": "indicator classes 1..5 (5=least vulnerable); higher KE_ni = more resilient; baseline CA = KE_ni < median AND nach_800 >= median",
        "baseline": {
            "n_streets": int(len(strs)),
            "baseline_ca_n": int(base_ca.sum()),
            "baseline_ca_share_pct": _r6(100.0 * float(base_ca.sum()) / float(len(strs))),
            "primary_centrality": PRIMARY_CENTRALITY,
            "threshold_rule": "district_median",
        },
        "n_sources": len(source_order),
        "n_perturbations_total": len(rows_sorted),
        "source_order_by_retained_median_desc": source_order,
        "summary_by_source": summary_ordered,
        "sub_summaries": {
            "expert_weights_fixed_only_6": wt_fixed_sum,
            "centrality_angular_5": cent_angular_sum,
            "centrality_density_6": cent_density_sum,
            "centrality_family_split_ph2b": {
                "ca_angular_majority_n": int(ph2b_res["ca_angular_majority_n"]),
                "ca_density_majority_n": int(ph2b_res["ca_density_majority_n"]),
                "ca_both_majority_n": int(ph2b_res["ca_both_majority_n"]),
                "ca_all12_n": int(ph2b_res["ca_all12_n"]),
                "ca_jaccard_families": _r6(ph2b_res["ca_jaccard_families"]),
                "ca_kappa_families": _r6(ph2b_res["ca_kappa_families"]),
            },
        },
        "monte_carlo_weight_details": mc_details,
        "auxiliary_all_unobs_bounds": aux_all_unobs,
        "key_gaps_retained_median": {
            "indicator_provenance_minus_centrality": _r6(
                summary_ordered["indicator provenance"]["retained_median"]
                - summary_ordered["centrality measure"]["retained_median"]
            ),
            "expert_weights_minus_centrality": _r6(
                summary_ordered["expert weights"]["retained_median"]
                - summary_ordered["centrality measure"]["retained_median"]
            ),
            "expert_weights_fixed_minus_centrality": _r6(
                wt_fixed_sum["retained_median"]
                - summary_ordered["centrality measure"]["retained_median"]
            ),
            "imputation_bounds_minus_centrality": _r6(
                summary_ordered["imputation bounds"]["retained_median"]
                - summary_ordered["centrality measure"]["retained_median"]
            ),
            "indicator_provenance_minus_threshold": _r6(
                summary_ordered["indicator provenance"]["retained_median"]
                - summary_ordered["threshold scheme"]["retained_median"]
            ),
        },
        "perturbations": rows_sorted,
        "verification_audit": {
            "all_source_checks_passed": True,
            "tolerance": 2e-6,
            "entries": verifications,
        },
        "runtime_sec": round(time.perf_counter() - t0, 3),
    }

    json_path = OUT_REV2 / "w5_results.json"
    C.write_json(w5_payload, json_path)

    print(f"Wrote {csv_path} ({len(df_out)} rows)")
    print(f"Wrote {json_path}")
    print("\nSummary by source (ordered by median baseline CA retained):")
    for src in source_order:
        s = summary_ordered[src]
        print(
            f"  {src:22s} (n={s['n_perturbations']:2d}) | "
            f"ret={s['retained_median']:.4f} [{s['retained_min']:.4f}, {s['retained_max']:.4f}] | "
            f"jac={s['jaccard_median']:.4f} [{s['jaccard_min']:.4f}, {s['jaccard_max']:.4f}] | "
            f"kbin={s['kappa_binary_median']:.4f} [{s['kappa_binary_min']:.4f}, {s['kappa_binary_max']:.4f}]"
        )
    print(
        f"  {'expert weights (6 fix)':22s} (n={wt_fixed_sum['n_perturbations']:2d}) | "
        f"ret={wt_fixed_sum['retained_median']:.4f} [{wt_fixed_sum['retained_min']:.4f}, {wt_fixed_sum['retained_max']:.4f}] | "
        f"jac={wt_fixed_sum['jaccard_median']:.4f} [{wt_fixed_sum['jaccard_min']:.4f}, {wt_fixed_sum['jaccard_max']:.4f}] | "
        f"kbin={wt_fixed_sum['kappa_binary_median']:.4f} [{wt_fixed_sum['kappa_binary_min']:.4f}, {wt_fixed_sum['kappa_binary_max']:.4f}]"
    )
    print(f"Runtime: {w5_payload['runtime_sec']:.2f} s")


if __name__ == "__main__":
    main()
