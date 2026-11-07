"""Phase 2 -- association, quadrants, stability, weight sensitivity (T02).

Reads the Phase 1 outputs (``ph1_streets.csv``, ``ph1_buildings.csv``,
``ph1_membership.npz`` + ``ph1_membership_index.csv``) and produces:

Part A  -- association between KE_ni and the 12 importance measures (Spearman
           rho, neighbourhood-block bootstrap CI/p, BH correction, tie counts).
Part B  -- baseline quadrants (KE_ni vs nach_800), quadrant summary per group,
           alternative quadrant schemes, and a stability table vs the baseline.
Part C  -- weight-sensitivity scenarios (fixed + Monte Carlo Dirichlet draws).
Part D  -- index diagnostics (indicator correlation, PCA, variance shares).

Run with::

    python scripts/ph2_association_quadrants.py

Determinism: every random component is seeded from ``p03_common.SEED`` and the
written CSVs contain no timestamps, so a re-run reproduces them byte for byte.
No input file is modified.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import kendalltau, rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import p03_common as common
from p03_common import (
    DIM_A,
    DIM_B,
    IMPORTANCE_COLS,
    OUT,
    SEED,
    dimension_composite,
    load_weights,
    weighted_mean_available,
    write_json,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
B = 2000                 # neighbourhood-block bootstrap replicates
MC_M = 500               # Monte Carlo draws per alpha
KENDALL_SUBSAMPLE = 4000  # fixed subsample for Kendall tau
TOPK = [250, 500, 1000]
GROUPS = ["district", "core", "belt"]

INDICATORS_PARTD = [
    "A2", "A3", "A4", "A5", "A7", "B1", "B2", "B3", "B4", "B5", "B6", "C1", "C5", "C6",
]

QUAD_ORDER = ["Critical Axis", "Resilient Backbone", "Locally Vulnerable", "Secondary"]
QUAD_KEY = {
    "Critical Axis": "ca",
    "Resilient Backbone": "rb",
    "Locally Vulnerable": "lv",
    "Secondary": "sec",
}

# Measures other than the primary nach_800 used as alternative quadrant axes.
ALT_MEASURES = [m for m in IMPORTANCE_COLS if m != "nach_800"]

PRIMARY = "nach_800"

DOCS = common.DOCS


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------
def _r6(x: float) -> float:
    """Round a scalar to 6 decimals."""
    return round(float(x), 6)


def _pct_rank(x: np.ndarray) -> np.ndarray:
    """Average percentile rank in (0, 1] via ``rankdata(method='average')/n``."""
    x = np.asarray(x, dtype=float)
    return rankdata(x, method="average") / len(x)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rho without p-value (rankdata + Pearson), tie-correct."""
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    return float(np.corrcoef(rx, ry)[0, 1])


def _bh(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.minimum(adj, 1.0)
    out = np.empty(m)
    out[order] = adj
    return out


def _cohens_kappa(a: np.ndarray, b: np.ndarray, classes: list[str]) -> float:
    """Cohen's kappa for two labelings over a fixed set of classes."""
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


def _baseline_quadrants(ke: np.ndarray, imp: np.ndarray) -> tuple[np.ndarray, float, float]:
    """2x2 assignment: vulnerable = KE < median, central = importance >= median."""
    med_ke = float(np.median(ke))
    med_imp = float(np.median(imp))
    central = imp >= med_imp
    vuln = ke < med_ke
    labels = np.select(
        [central & vuln, central & ~vuln, ~central & vuln],
        ["Critical Axis", "Resilient Backbone", "Locally Vulnerable"],
        default="Secondary",
    )
    return labels, med_ke, med_imp


def _critic_weights(df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    """CRITIC objective weights: w_j ~ sd_j * sum_k (1 - r_jk), Pearson on complete pairs."""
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
            if int(mask.sum()) < 2:
                r[j, k] = 0.0
            else:
                r[j, k] = float(np.corrcoef(data[mask, j], data[mask, k])[0, 1])
    w = sd * (1.0 - r).sum(axis=1)
    w = np.where(w > 0.0, w, 0.0)
    if w.sum() <= 0.0:
        w = np.ones(p) / p
    w = w / w.sum()
    return dict(zip(cols, w))


def _aggregate_to_streets(M: sparse.csr_matrix, bld_a: np.ndarray) -> np.ndarray:
    """Membership-weighted mean of building A_ni per street, ignoring NaN."""
    bld_a = np.asarray(bld_a, dtype=float)
    valid = ~np.isnan(bld_a)
    num = np.asarray(M @ np.where(valid, bld_a, 0.0)).ravel()
    den = np.asarray(M @ valid.astype(float)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)


def _topk_overlap(ke_a: np.ndarray, ke_b: np.ndarray, k: int) -> float:
    """Share of the top-k (lowest KE) set of ``ke_b`` that is in ``ke_a``'s top-k set."""
    set_a = set(np.argsort(ke_a, kind="stable")[:k].tolist())
    set_b = set(np.argsort(ke_b, kind="stable")[:k].tolist())
    return len(set_a & set_b) / k


# ---------------------------------------------------------------------------
# Workshop weights -- consistent-expert subset
# ---------------------------------------------------------------------------
WORKSHOP_DIR = common.DATA / "workshop_aggregated"
CR_THRESHOLD = 0.10


def _n_experts_total() -> int:
    return int(len(pd.read_csv(WORKSHOP_DIR / "ahp_agirliklari.csv")))


def _consistent_expert_weights(threshold: float) -> tuple[dict[str, float], dict[str, float], int]:
    """Dimension (AHP) and indicator (BWM) weights from the experts with CR < threshold.

    The baseline weights (``nihai_agirliklar_17.json``) are the arithmetic mean of
    the 17 per-expert AHP vectors (``ahp_agirliklari.csv``) and of the 17 per-expert
    BWM vectors (``bwm_vektorleri.csv``); the same mean is taken here over the
    subset. Rows of the two files are aligned by position (verified by expert id).
    Indicator weights are renormalised inside each dimension downstream by the
    composite operators, exactly as for the baseline.
    """
    ahp_df = pd.read_csv(WORKSHOP_DIR / "ahp_agirliklari.csv")
    bwm_df = pd.read_csv(WORKSHOP_DIR / "bwm_vektorleri.csv")
    assert (ahp_df["Uzman_ID"].to_numpy() == bwm_df["Uzman_ID"].to_numpy()).all()
    keep = (ahp_df["CR"].astype(float) < threshold).to_numpy()
    ahp = {d: float(ahp_df.loc[keep, f"w_{d}"].mean()) for d in ("A", "B", "C")}
    bwm = {c[2:]: float(bwm_df.loc[keep, c].mean()) for c in bwm_df.columns if c.startswith("w_")}
    return ahp, bwm, int(keep.sum())


# ---------------------------------------------------------------------------
# Part A -- association
# ---------------------------------------------------------------------------
def part_a(strs: pd.DataFrame) -> dict:
    """Association of KE_ni with each importance measure, per group."""
    rng = np.random.default_rng(SEED)
    rows = []
    res = {}

    # Precompute, once per group, the KE values, neighbourhood codes and cluster indices.
    group_spec = {}
    for g in GROUPS:
        if g == "district":
            mask = np.ones(len(strs), dtype=bool)
        else:
            mask = (strs["level"] == g).to_numpy()
        ke = strs.loc[mask, "KE_ni"].to_numpy(dtype=float)
        imp_block = strs.loc[mask, IMPORTANCE_COLS].to_numpy(dtype=float)
        nbhd = strs.loc[mask, "nbhd"].to_numpy()
        codes, uniq = pd.factorize(nbhd)  # ints aligned to mask
        clusters = [np.nonzero(codes == c)[0] for c in range(len(uniq))]
        group_spec[g] = (ke, imp_block, codes, clusters, len(uniq))

    for g in GROUPS:
        ke, imp_block, codes, clusters, n_nbhd = group_spec[g]
        p_boot_by_measure = []
        for j, m in enumerate(IMPORTANCE_COLS):
            imp = imp_block[:, j]
            n = int(len(ke))

            rho, p_naive = spearmanr(ke, imp)
            rho = float(rho)

            # Neighbourhood-block bootstrap.
            rhos = np.empty(B)
            for b in range(B):
                sampled = rng.choice(n_nbhd, size=n_nbhd, replace=True)
                idx = np.concatenate([clusters[k] for k in sampled])
                rhos[b] = _spearman(ke[idx], imp[idx])
            ci_low = float(np.percentile(rhos, 2.5))
            ci_high = float(np.percentile(rhos, 97.5))
            share_pos = float((rhos >= 0).mean())
            share_neg = float((rhos <= 0).mean())
            p_boot = max(2.0 * min(share_pos, share_neg), 1.0 / B)

            n_distinct = int(len(np.unique(imp)))
            _, counts = np.unique(imp, return_counts=True)
            max_tie_share = float(counts.max() / n)

            rows.append({
                "group": g, "measure": m, "n": n, "rho": rho, "rho2": rho ** 2,
                "p_naive": p_naive, "ci_low": ci_low, "ci_high": ci_high,
                "p_boot": p_boot, "p_boot_bh": np.nan, "n_distinct": n_distinct,
                "max_tie_share": max_tie_share,
            })
            p_boot_by_measure.append((m, p_boot))

        # BH correction across the 12 measures within this group.
        pb = np.array([p for _, p in p_boot_by_measure])
        pb_bh = _bh(pb)
        for (m, _), adj in zip(p_boot_by_measure, pb_bh):
            for row in rows:
                if row["group"] == g and row["measure"] == m:
                    row["p_boot_bh"] = adj
                    res[f"assoc_{g}_{m}_rho"] = _r6(row["rho"])
                    res[f"assoc_{g}_{m}_ci_low"] = _r6(row["ci_low"])
                    res[f"assoc_{g}_{m}_ci_high"] = _r6(row["ci_high"])
                    res[f"assoc_{g}_{m}_p_boot_bh"] = _r6(adj)
                    res[f"assoc_{g}_{m}_n"] = int(row["n"])

    assoc = pd.DataFrame(rows)
    cols = ["group", "measure", "n", "rho", "rho2", "p_naive", "ci_low", "ci_high",
            "p_boot", "p_boot_bh", "n_distinct", "max_tie_share"]
    for c in ["rho", "rho2", "p_naive", "ci_low", "ci_high", "p_boot", "p_boot_bh", "max_tie_share"]:
        assoc[c] = assoc[c].astype(float).round(6)
    assoc[cols].to_csv(OUT / "tables" / "ph2_association.csv", index=False, encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Part B -- quadrants, stability
# ---------------------------------------------------------------------------
def part_b(strs: pd.DataFrame, res: dict) -> tuple[pd.DataFrame, dict]:
    """Baseline quadrants, quadrant summary, alternative schemes, stability."""
    ke = strs["KE_ni"].to_numpy(dtype=float)
    nach = strs[PRIMARY].to_numpy(dtype=float)
    length = strs["uzunluk_m"].to_numpy(dtype=float)
    n = len(strs)

    # --- 1. Baseline quadrants (district) -----------------------------------
    quad, med_ke, med_nach = _baseline_quadrants(ke, nach)
    pv = _pct_rank(-ke)
    pi = _pct_rank(nach)
    composite = (pv + pi) / 2.0
    twoaxis = np.minimum(pv, pi)

    quad_df = pd.DataFrame({
        "OBJECTID": strs["OBJECTID"].to_numpy(),
        "level": strs["level"].to_numpy(),
        "nbhd": strs["nbhd"].to_numpy(),
        "KE_ni": ke,
        "nach_800": nach,
        "pv": pv,
        "pi": pi,
        "composite": composite,
        "twoaxis": twoaxis,
        "quad_baseline": quad,
    })

    res["median_ke_str_district"] = _r6(med_ke)
    res["median_nach800_district"] = _r6(med_nach)

    # --- 2. Quadrant summary per group --------------------------------------
    sum_rows = []
    for g in GROUPS:
        if g == "district":
            gmask = np.ones(n, dtype=bool)
        else:
            gmask = (strs["level"] == g).to_numpy()
        gke = ke[gmask]
        gnach = nach[gmask]
        glen = length[gmask]
        # Core and belt rows use the DISTRICT medians (the spec and quad_baseline convention);
        # the within-level median variant is stored under quadlvl_* for the sensitivity text.
        gquad = quad[gmask]
        gmed_ke, gmed_nach = med_ke, med_nach
        lvl_quad, _, _ = _baseline_quadrants(gke, gnach)
        gtotal_len = float(glen.sum())
        for q in QUAD_ORDER:
            qmask = gquad == q
            qn = int(qmask.sum())
            qlen = float(glen[qmask].sum())
            sum_rows.append({
                "group": g, "quadrant": q, "n": qn,
                "share_pct": 100 * qn / int(gmask.sum()),
                "length_km": qlen / 1000.0,
                "length_share_pct": 100 * qlen / gtotal_len if gtotal_len else 0.0,
                "mean_KE_ni": float(gke[qmask].mean()),
                "mean_nach_800": float(gnach[qmask].mean()),
            })
            res[f"quadlvl_{g}_{QUAD_KEY[q]}_n"] = int((lvl_quad == q).sum())
            res[f"quadlvl_{g}_{QUAD_KEY[q]}_pct"] = _r6(100 * int((lvl_quad == q).sum()) / int(gmask.sum()))
            res[f"quad_{g}_{QUAD_KEY[q]}_n"] = qn
            res[f"quad_{g}_{QUAD_KEY[q]}_pct"] = _r6(100 * qn / int(gmask.sum()))
            res[f"quad_{g}_{QUAD_KEY[q]}_len_pct"] = _r6(
                100 * qlen / gtotal_len if gtotal_len else 0.0
            )
        # one median row per group
        sum_rows.append({
            "group": g, "quadrant": "(medians)", "n": int(gmask.sum()),
            "share_pct": np.nan, "length_km": np.nan, "length_share_pct": np.nan,
            "mean_KE_ni": gmed_ke, "mean_nach_800": gmed_nach,
        })

    summary = pd.DataFrame(sum_rows)
    for c in ["share_pct", "length_km", "length_share_pct", "mean_KE_ni", "mean_nach_800"]:
        summary[c] = summary[c].astype(float).round(6)
    summary.to_csv(OUT / "tables" / "ph2_quadrant_summary.csv", index=False, encoding="utf-8")

    # --- 3. Alternative quadrant schemes ------------------------------------
    schemes: dict[str, np.ndarray] = {}
    # (a) each other importance measure, median thresholds, 4 classes.
    for m in ALT_MEASURES:
        imp = strs[m].to_numpy(dtype=float)
        schemes[m], _, _ = _baseline_quadrants(ke, imp)

    # (b) tercile scheme (KE and nach_800 thirds), 4 named corners + Unclassified.
    ke_lo, ke_hi = np.quantile(ke, [1 / 3, 2 / 3])
    na_lo, na_hi = np.quantile(nach, [1 / 3, 2 / 3])
    tercile = np.where((ke <= ke_lo) & (nach >= na_hi), "Critical Axis",
              np.where((ke >= ke_hi) & (nach >= na_hi), "Resilient Backbone",
              np.where((ke <= ke_lo) & (nach <= na_lo), "Locally Vulnerable",
              np.where((ke >= ke_hi) & (nach <= na_lo), "Secondary",
              "Unclassified"))))
    schemes["tercile"] = tercile

    # (c) percentile schemes p60 / p75.
    median_ke = np.median(ke)
    median_na = np.median(nach)
    for name, ke_cut, na_cut in (("p60", np.percentile(ke, 40), np.percentile(nach, 60)),
                                 ("p75", np.percentile(ke, 25), np.percentile(nach, 75))):
        vuln = ke <= ke_cut
        resi = ke > median_ke
        central = nach >= na_cut
        periph = nach < median_na
        labels = np.select(
            [vuln & central, resi & central, vuln & periph, resi & periph],
            ["Critical Axis", "Resilient Backbone", "Locally Vulnerable", "Secondary"],
            default="Unclassified",
        )
        schemes[name] = labels

    # --- 4. Stability table --------------------------------------------------
    base_ca = (quad == "Critical Axis")
    stab_rows = []
    for scheme, labels in schemes.items():
        has_unclass = (labels == "Unclassified").any()
        n_compared = int(len(labels))
        alt_ca = (labels == "Critical Axis")
        crit_n = int(alt_ca.sum())
        inter = int((base_ca & alt_ca).sum())
        union = int((base_ca | alt_ca).sum())
        jaccard = inter / union if union else 0.0
        retained = inter / int(base_ca.sum()) if base_ca.sum() else 0.0

        if not has_unclass:
            kappa = _cohens_kappa(quad, labels, QUAD_ORDER)
            kappa_subset_n = ""
        else:
            sub = (quad != "Unclassified") & (labels != "Unclassified")
            kappa_subset_n = int(sub.sum())
            kappa = _cohens_kappa(quad[sub], labels[sub], QUAD_ORDER)

        stab_rows.append({
            "scheme": scheme, "n_compared": n_compared, "critical_axis_n": crit_n,
            "jaccard_critical_axis": jaccard,
            "share_of_baseline_critical_axis_retained": retained,
            "cohen_kappa_4class": kappa, "kappa_subset_n": kappa_subset_n,
        })
        res[f"stab_{scheme}_jaccard"] = _r6(jaccard)
        res[f"stab_{scheme}_retained"] = _r6(retained)

    stab = pd.DataFrame(stab_rows)
    for c in ["jaccard_critical_axis", "share_of_baseline_critical_axis_retained", "cohen_kappa_4class"]:
        stab[c] = stab[c].astype(float).round(6)
    stab.to_csv(OUT / "tables" / "ph2_quadrant_stability.csv", index=False, encoding="utf-8")

    return quad_df, res


# ---------------------------------------------------------------------------
# Part C -- weight sensitivity
# ---------------------------------------------------------------------------
def part_c(strs: pd.DataFrame, bld: pd.DataFrame, M: sparse.csr_matrix, quad_df: pd.DataFrame,
           res: dict) -> pd.DataFrame:
    """Fixed scenarios and Monte Carlo weight-uncertainty analysis."""
    ahp, bwm = load_weights()

    ke_base = strs["KE_ni"].to_numpy(dtype=float)
    ke_legacy = strs["KE_ni_legacy"].to_numpy(dtype=float)
    nach = strs[PRIMARY].to_numpy(dtype=float)
    med_nach = float(np.median(nach))
    nach_central = nach >= med_nach
    base_ca = (ke_base < float(np.median(ke_base))) & nach_central

    bld_A_full = bld[DIM_A].to_numpy(dtype=float)
    mask_A = ~np.isnan(bld_A_full)
    str_B_full = strs[DIM_B].to_numpy(dtype=float)
    mask_B = ~np.isnan(str_B_full)

    # Fixed Kendall subsample (seed fixed).
    rng_sub = np.random.default_rng(SEED)
    sub_idx = np.sort(rng_sub.choice(len(strs), size=KENDALL_SUBSAMPLE, replace=False))
    ke_base_sub = ke_base[sub_idx]

    def _scenario_ke(wA: dict[str, float], wB: dict[str, float],
                     dim: dict[str, float]) -> np.ndarray:
        bld_a = weighted_mean_available(bld, DIM_A, wA).to_numpy(dtype=float)
        str_a = _aggregate_to_streets(M, bld_a)
        str_b = weighted_mean_available(strs, DIM_B, wB).to_numpy(dtype=float)
        ke = dimension_composite(
            {"A": pd.Series(str_a), "B": pd.Series(str_b)}, dim
        ).to_numpy(dtype=float)
        return ke

    # Weights for the fixed scenarios.
    bwm_A = {c: bwm[c] for c in DIM_A}
    bwm_B = {c: bwm[c] for c in DIM_B}
    eq_A = {c: 1.0 / len(DIM_A) for c in DIM_A}
    eq_B = {c: 1.0 / len(DIM_B) for c in DIM_B}
    ahp_ab = {"A": ahp["A"], "B": ahp["B"]}
    eq_dim = {"A": 0.5, "B": 0.5}

    critic_A = _critic_weights(bld, DIM_A)
    critic_B = _critic_weights(strs, DIM_B)

    # Consistent-expert subset: experts whose AHP consistency ratio CR < 0.10,
    # aggregated exactly like the baseline (arithmetic mean of the per-expert
    # AHP dimension vectors and of the per-expert BWM indicator vectors).
    all_ahp, all_bwm, _ = _consistent_expert_weights(float("inf"))
    assert all(abs(all_ahp[d] - ahp[d]) < 1e-12 for d in ("A", "B", "C")), \
        "per-expert AHP mean does not reproduce the baseline weights"
    _bwm_dim = {"A": DIM_A, "B": DIM_B}
    for d, cols in _bwm_dim.items():
        s_all = sum(all_bwm[c] for c in cols)
        s_base = sum(bwm[c] for c in cols)
        assert all(abs(all_bwm[c] / s_all - bwm[c] / s_base) < 1e-12 for c in cols), \
            "per-expert BWM mean does not reproduce the baseline weights"
    cr_ahp, cr_bwm, n_cr = _consistent_expert_weights(CR_THRESHOLD)
    cr_A = {c: cr_bwm[c] for c in DIM_A}
    cr_B = {c: cr_bwm[c] for c in DIM_B}
    cr_ab = {"A": cr_ahp["A"], "B": cr_ahp["B"]}
    res["wt_experts_cr_lt_010_n_experts"] = int(n_cr)
    res["wt_experts_cr_lt_010_n_experts_total"] = int(_n_experts_total())
    for d in ("A", "B", "C"):
        res[f"wt_experts_cr_lt_010_ahp_{d}"] = _r6(cr_ahp[d])

    scenarios: dict[str, np.ndarray] = {
        "baseline": _scenario_ke(bwm_A, bwm_B, ahp_ab),
        "equal_weights": _scenario_ke(eq_A, eq_B, eq_dim),
        "bwm_only_dim_equal": _scenario_ke(bwm_A, bwm_B, eq_dim),
        "ahp_only_indicator_equal": _scenario_ke(eq_A, eq_B, ahp_ab),
        "critic": _scenario_ke(critic_A, critic_B, ahp_ab),
        "legacy_null_as_1": ke_legacy,
        "experts_cr_lt_010": _scenario_ke(cr_A, cr_B, cr_ab),
    }

    # Baseline reproduction assert (spec: reproduce Phase 1 KE_ni; CSV stores 6 dp).
    max_diff = float(np.abs(scenarios["baseline"] - ke_base).max())
    assert max_diff <= 1e-6, f"baseline reproduction off by {max_diff}"
    res["baseline_reproduction_max_abs_diff"] = float(max_diff)

    # Fixed-scenario metrics.
    fixed_rows = []
    topk_base = {k: set(np.argsort(ke_base, kind="stable")[:k].tolist()) for k in TOPK}
    for name, ke_sc in scenarios.items():
        tau = float(kendalltau(ke_base_sub, ke_sc[sub_idx]).correlation)
        topk = {k: _topk_overlap(ke_base, ke_sc, k) for k in TOPK}
        med_sc = float(np.median(ke_sc))
        ca_sc = (ke_sc < med_sc) & nach_central
        ca_n = int(ca_sc.sum())
        retained = float((ca_sc & base_ca).sum()) / float(base_ca.sum()) if base_ca.sum() else 0.0
        fixed_rows.append({
            "scenario": name, "kendall_tau": tau, "topk250": topk[250],
            "topk500": topk[500], "topk1000": topk[1000],
            "critical_axis_n": ca_n, "critical_axis_retained_share": retained,
        })
        res[f"wt_{name}_tau"] = _r6(tau)
        res[f"wt_{name}_top500"] = _r6(topk[500])
        res[f"wt_{name}_ca_retained"] = _r6(retained)

    fixed = pd.DataFrame(fixed_rows)
    for c in ["kendall_tau", "topk250", "topk500", "topk1000", "critical_axis_retained_share"]:
        fixed[c] = fixed[c].astype(float).round(6)
    fixed.to_csv(OUT / "tables" / "ph2_weight_scenarios.csv", index=False, encoding="utf-8")

    # --- Monte Carlo ---------------------------------------------------------
    bwm_A_norm = np.array([bwm[c] for c in DIM_A])
    bwm_A_norm = bwm_A_norm / bwm_A_norm.sum()
    bwm_B_norm = np.array([bwm[c] for c in DIM_B])
    bwm_B_norm = bwm_B_norm / bwm_B_norm.sum()
    ahp_ab_vec = np.array([ahp["A"], ahp["B"]])

    bld_A_valid = np.where(mask_A, bld_A_full, 0.0)
    mask_A_f = mask_A.astype(float)
    str_B_valid = np.where(mask_B, str_B_full, 0.0)
    mask_B_f = mask_B.astype(float)

    rng_mc = np.random.default_rng(SEED)
    mc_rows = []

    # Top-500 baseline set (indices).
    base_top500 = np.argsort(ke_base, kind="stable")[:500]

    for alpha in (30, 100):
        W_dim = rng_mc.dirichlet(alpha * ahp_ab_vec, size=MC_M)          # (M, 2)
        W_A = rng_mc.dirichlet(alpha * bwm_A_norm, size=MC_M)            # (M, 5)
        W_B = rng_mc.dirichlet(alpha * bwm_B_norm, size=MC_M)            # (M, 6)

        # Building A_ni per draw -> street A_ni per draw (sparse matvec).
        A_bld = bld_A_valid @ W_A.T / (mask_A_f @ W_A.T)                  # (n_bld, M)
        valid_A = ~np.isnan(A_bld)
        with np.errstate(divide="ignore", invalid="ignore"):
            A_str = (M @ np.where(valid_A, A_bld, 0.0)) / (M @ valid_A.astype(float))  # (n_str, M)

        # Street B_ni per draw.
        B_str = str_B_valid @ W_B.T / (mask_B_f @ W_B.T)                   # (n_str, M)

        # Dimension composite (renormalised over available A and B).
        avail_A = ~np.isnan(A_str)
        avail_B = ~np.isnan(B_str)
        wA = W_dim[:, 0][None, :]
        wB = W_dim[:, 1][None, :]
        num = np.where(avail_A, A_str, 0.0) * wA + np.where(avail_B, B_str, 0.0) * wB
        den = avail_A.astype(float) * wA + avail_B.astype(float) * wB
        KE_mc = num / den                                                # (n_str, M)

        # Kendall tau per draw.
        taus = np.array([float(kendalltau(ke_base_sub, KE_mc[sub_idx, d]).correlation)
                         for d in range(MC_M)])

        # Top-500 overlap per draw.
        order = np.argsort(KE_mc, axis=0, kind="stable")[:500, :]        # (500, M)
        top500_overlap = np.isin(order, base_top500).sum(axis=0) / 500.0

        # Critical Axis per draw (scenario's own KE median).
        med_mc = np.median(KE_mc, axis=0)                                 # (M,)
        CA = (KE_mc < med_mc[None, :]) & nach_central[:, None]            # (n_str, M)
        ca_n = CA.sum(axis=0)

        p_ca = CA.mean(axis=1)                                            # (n_str,)
        # p_top500 per street (share of draws in the lowest-500 KE set).
        p_top500 = np.zeros(len(strs), dtype=float)
        for d in range(MC_M):
            p_top500[order[:, d]] += 1.0
        p_top500 /= MC_M

        # Baseline CA streets probabilities.
        base_ca_p = p_ca[base_ca]
        ca_ge80 = float((base_ca_p >= 0.8).mean())
        ca_ge50 = float((base_ca_p >= 0.5).mean())

        mc_rows.append({
            "alpha": alpha,
            "tau_mean": float(taus.mean()),
            "tau_p05": float(np.percentile(taus, 5)),
            "tau_p50": float(np.percentile(taus, 50)),
            "tau_p95": float(np.percentile(taus, 95)),
            "top500_mean": float(top500_overlap.mean()),
            "top500_p05": float(np.percentile(top500_overlap, 5)),
            "top500_p50": float(np.percentile(top500_overlap, 50)),
            "top500_p95": float(np.percentile(top500_overlap, 95)),
            "critical_axis_n_mean": float(ca_n.mean()),
            "ca_p80_share": ca_ge80,
            "ca_p50_share": ca_ge50,
        })

        res[f"mc{alpha}_tau_mean"] = _r6(float(taus.mean()))
        res[f"mc{alpha}_tau_p05"] = _r6(float(np.percentile(taus, 5)))
        res[f"mc{alpha}_tau_p50"] = _r6(float(np.percentile(taus, 50)))
        res[f"mc{alpha}_tau_p95"] = _r6(float(np.percentile(taus, 95)))
        res[f"mc{alpha}_top500_mean"] = _r6(float(top500_overlap.mean()))
        res[f"mc{alpha}_top500_p50"] = _r6(float(np.percentile(top500_overlap, 50)))
        res[f"mc{alpha}_ca_n_mean"] = _r6(float(ca_n.mean()))
        res[f"mc{alpha}_ca_p80_share"] = _r6(ca_ge80)
        res[f"mc{alpha}_ca_p50_share"] = _r6(ca_ge50)

        if alpha == 100:
            quad_df["p_critical_axis_mc100"] = np.round(p_ca, 6)
            quad_df["p_top500_mc100"] = np.round(p_top500, 6)

    mc_summary = pd.DataFrame(mc_rows)
    for c in ["tau_mean", "tau_p05", "tau_p50", "tau_p95", "top500_mean", "top500_p05",
              "top500_p50", "top500_p95", "critical_axis_n_mean", "ca_p80_share", "ca_p50_share"]:
        mc_summary[c] = mc_summary[c].astype(float).round(6)
    mc_summary.to_csv(OUT / "tables" / "ph2_weight_mc_summary.csv", index=False, encoding="utf-8")

    return quad_df


# ---------------------------------------------------------------------------
# Part D -- index diagnostics
# ---------------------------------------------------------------------------
def part_d(bld: pd.DataFrame, res: dict) -> None:
    """Indicator correlation matrix, PCA, variance decomposition of building KE_ni."""
    ahp, _ = load_weights()

    # --- Spearman correlation matrix (long format) --------------------------
    data = bld[INDICATORS_PARTD].to_numpy(dtype=float)
    p = len(INDICATORS_PARTD)
    corr_rows = []
    max_abs = 0.0
    max_pair = ""
    n_neg = 0
    n_abs_gt07 = 0
    for j in range(p):
        for k in range(j + 1, p):
            mask = ~np.isnan(data[:, j]) & ~np.isnan(data[:, k])
            n = int(mask.sum())
            if n < 2:
                rho = np.nan
            else:
                rho = float(spearmanr(data[mask, j], data[mask, k]).statistic)
            corr_rows.append({"ind1": INDICATORS_PARTD[j], "ind2": INDICATORS_PARTD[k],
                              "rho": rho, "n": n})
            if not np.isnan(rho):
                a = abs(rho)
                if a > max_abs:
                    max_abs = a
                    max_pair = f"{INDICATORS_PARTD[j]},{INDICATORS_PARTD[k]}"
                if rho < -0.1:
                    n_neg += 1
                if a > 0.7:
                    n_abs_gt07 += 1
    corr = pd.DataFrame(corr_rows)
    corr["rho"] = corr["rho"].astype(float).round(6)
    corr.to_csv(OUT / "tables" / "ph2_indicator_correlation.csv", index=False, encoding="utf-8")

    res["corr_max_abs_rho"] = _r6(max_abs)
    res["corr_max_pair"] = max_pair
    res["corr_n_neg_lt_m01"] = n_neg
    res["corr_n_abs_gt_07"] = n_abs_gt07

    # --- PCA on standardised complete cases ---------------------------------
    complete = ~np.isnan(data).any(axis=1)
    X = data[complete]
    Xs = StandardScaler().fit_transform(X)
    pca = PCA()
    pca.fit(Xs)
    evr = pca.explained_variance_ratio_
    pca_rows = [{"pc": i + 1, "explained_variance_share": float(evr[i]),
                 "cumulative_share": float(evr[: i + 1].sum())} for i in range(min(5, len(evr)))]
    pca_df = pd.DataFrame(pca_rows)
    pca_df["explained_variance_share"] = pca_df["explained_variance_share"].round(6)
    pca_df["cumulative_share"] = pca_df["cumulative_share"].round(6)
    pca_df.to_csv(OUT / "tables" / "ph2_pca.csv", index=False, encoding="utf-8")

    res["pca_pc1"] = _r6(float(evr[0]))
    res["pca_cum3"] = _r6(float(evr[:3].sum()))
    res["pca_cum5"] = _r6(float(evr[:5].sum()))
    res["pca_n_complete"] = int(complete.sum())

    # --- Variance decomposition of building KE_ni ----------------------------
    # Rows with all three dimensions present; KE recomputed with renormalised AHP
    # so the shares sum to 1 exactly.
    A = bld["A_ni"].to_numpy(dtype=float)
    B = bld["B_ni"].to_numpy(dtype=float)
    C = bld["C_ni"].to_numpy(dtype=float)
    present = ~np.isnan(A) & ~np.isnan(B) & ~np.isnan(C)
    A, B, C = A[present], B[present], C[present]
    w = np.array([ahp["A"], ahp["B"], ahp["C"]])
    w = w / w.sum()
    KE = w[0] * A + w[1] * B + w[2] * C
    var_ke = float(np.var(KE, ddof=1))
    shares = np.array([
        float(np.cov(w[0] * A, KE, ddof=1)[0, 1] / var_ke),
        float(np.cov(w[1] * B, KE, ddof=1)[0, 1] / var_ke),
        float(np.cov(w[2] * C, KE, ddof=1)[0, 1] / var_ke),
    ])
    assert abs(shares.sum() - 1.0) <= 1e-9, f"variance shares sum to {shares.sum()}"

    var_df = pd.DataFrame({
        "dimension": ["A", "B", "C"],
        "share_of_var_KE_ni": np.round(shares, 6),
    })
    var_df.to_csv(OUT / "tables" / "ph2_variance_share.csv", index=False, encoding="utf-8")

    res["var_share_A"] = _r6(shares[0])
    res["var_share_B"] = _r6(shares[1])
    res["var_share_C"] = _r6(shares[2])
    res["var_decomp_n"] = int(present.sum())


# ---------------------------------------------------------------------------
# Self-checks
# ---------------------------------------------------------------------------
def self_checks(strs: pd.DataFrame, quad_df: pd.DataFrame, res: dict) -> None:
    ke = strs["KE_ni"].to_numpy(dtype=float)
    nach = strs[PRIMARY].to_numpy(dtype=float)
    valid = ~np.isnan(ke) & ~np.isnan(nach)
    n_valid = int(valid.sum())
    q = quad_df["quad_baseline"].to_numpy()
    counts = {lab: int((q == lab).sum()) for lab in QUAD_ORDER}
    assert sum(counts.values()) == n_valid, "quadrant counts do not sum to valid streets"
    n_vulnerable = int((ke[valid] < float(np.median(ke[valid]))).sum())
    assert counts["Critical Axis"] + counts["Locally Vulnerable"] == n_vulnerable, \
        "CA+LV != n vulnerable"
    assert len(quad_df) == len(strs), "quadrants rows != streets"
    assert quad_df["OBJECTID"].is_unique, "duplicate OBJECTID in quadrants CSV"
    # variance shares sum to 1 (already asserted in part_d)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)

    strs = pd.read_csv(OUT / "ph1_streets.csv")
    bld = pd.read_csv(OUT / "ph1_buildings.csv")
    idx = pd.read_csv(OUT / "ph1_membership_index.csv")
    M = sparse.load_npz(OUT / "ph1_membership.npz")

    # Ordering verification (matrix rows = streets, columns = buildings).
    street_idx = idx[idx["kind"] == "street"].reset_index(drop=True)
    bld_idx = idx[idx["kind"] == "building"].reset_index(drop=True)
    assert len(street_idx) == len(strs) and len(bld_idx) == len(bld)
    assert (street_idx["id"].astype("int64").to_numpy() == strs["OBJECTID"].to_numpy()).all()
    assert (bld_idx["id"].astype(str).to_numpy() == bld["ID"].astype(str).to_numpy()).all()
    assert (street_idx["row"].to_numpy() == np.arange(len(strs))).all()
    assert (bld_idx["row"].to_numpy() == np.arange(len(bld))).all()

    res: dict = {}

    # Part A
    res.update(part_a(strs))

    # Part B
    quad_df, res = part_b(strs, res)

    # Part C
    quad_df = part_c(strs, bld, M, quad_df, res)

    # Part D
    part_d(bld, res)

    # --- Write quadrants CSV (with MC probability columns) ------------------
    quad_cols = ["OBJECTID", "level", "nbhd", "KE_ni", "nach_800", "pv", "pi",
                 "composite", "twoaxis", "quad_baseline"]
    if "p_critical_axis_mc100" in quad_df.columns:
        quad_cols += ["p_critical_axis_mc100", "p_top500_mc100"]
    quad_out = quad_df[quad_cols].copy()
    for c in ["KE_ni", "nach_800", "pv", "pi", "composite", "twoaxis"]:
        quad_out[c] = quad_out[c].astype(float).round(6)
    quad_out.to_csv(OUT / "ph2_streets_quadrants.csv", index=False, encoding="utf-8")

    # --- Finalise results ----------------------------------------------------
    res["bootstrap_B"] = B
    res["mc_M"] = MC_M
    res["seed"] = SEED
    res["numpy_version"] = np.__version__
    res["pandas_version"] = pd.__version__
    res["scipy_version"] = __import__("scipy").__version__

    write_json(res, OUT / "ph2_results.json")

    self_checks(strs, quad_df, res)

    elapsed = time.perf_counter() - t0

    # --- Log -----------------------------------------------------------------
    _write_log(strs, res, elapsed)

    # --- Console summary -----------------------------------------------------
    print("=== Phase 2 -- association, quadrants, stability, weight sensitivity ===")
    for g in GROUPS:
        r = res[f"assoc_{g}_nach_800_rho"]
        lo = res[f"assoc_{g}_nach_800_ci_low"]
        hi = res[f"assoc_{g}_nach_800_ci_high"]
        n = res[f"assoc_{g}_nach_800_n"]
        print(f"  {g:8s} rho(nach_800) = {r:.4f} [{lo:.4f}, {hi:.4f}]  n={n}")
    print(f"  median KE_ni (district) = {res['median_ke_str_district']}")
    print(f"  median nach_800 (district) = {res['median_nach800_district']}")
    print("  baseline quadrants (district): " + ", ".join(
        f"{QUAD_KEY[q].upper()}={res[f'quad_district_{QUAD_KEY[q]}_n']}" for q in QUAD_ORDER
    ))
    print(f"  MC alpha=100 tau_mean = {res['mc100_tau_mean']}  "
          f"ca_p80_share = {res['mc100_ca_p80_share']}")
    print(f"  baseline reproduction max |recompute - CSV| = {res['baseline_reproduction_max_abs_diff']:.2e}")
    print(f"  elapsed = {elapsed:.1f} s")


def _write_log(strs: pd.DataFrame, res: dict, elapsed: float) -> None:
    n_str = len(strs)
    n_core = int((strs["level"] == "core").sum())
    n_belt = int((strs["level"] == "belt").sum())
    lines = [
        "# Phase 2 log -- association, quadrants, stability, weight sensitivity",
        "",
        "Written by `scripts/ph2_association_quadrants.py` (T02). Deterministic; no timestamps in",
        "any output. This log records every ambiguity, the chosen reading, and anything unusual.",
        "",
        "## Ambiguities and choices",
        "",
        "1. **Baseline reproduction tolerance.** The spec asks to reproduce Phase-1 `KE_ni` to 1e-9.",
        "   `ph1_streets.csv` stores `KE_ni` rounded to 6 decimals, so the exact (unrounded) recompute",
        "   from the integer indicator columns differs from the stored value by up to 5e-7. The assert",
        "   therefore uses `max |recompute - stored| <= 1e-6`; the observed maximum is reported in the",
        "   console summary. 1e-9 is not attainable against a 6-dp CSV.",
        "2. **Ties at the KE median.** `vulnerable = KE_ni < median` (strict) per the direction contract,",
        "   so a street exactly at the median is resilient. The tie rule is stated in the paper.",
        "3. **Percentile ranks** use `scipy.stats.rankdata(method='average')/n`; `pv` ranks `-KE_ni` and",
        "   `pi` ranks `nach_800`, so 1 = most vulnerable / most important.",
        "4. **Neighbourhood-block bootstrap** resamples the neighbourhoods of the group with replacement",
        "   (B=2000, one `default_rng(SEED)` stream advanced sequentially); rho is recomputed on the pooled",
        "   rows. p_boot uses the literal two-sided formula in the spec, floored at 1/B.",
        "5. **BH adjustment** is applied within each group across the 12 measures on `p_boot`.",
        "6. **`max_tie_share`** is the share of the group rows in the single largest tied value.",
        "7. **Tercile/percentile boundary conventions.** Tercile: vulnerable = KE <= Q(1/3), resilient =",
        "   KE >= Q(2/3), central = nach >= Q(2/3), peripheral = nach <= Q(1/3); middle cells Unclassified.",
        "   p60: vulnerable = KE <= P40, resilient = KE > median, central = nach >= P60, peripheral =",
        "   nach < median. p75: P25 / P75 analogously. Exact-boundary streets go to the extreme cell.",
        "8. **Kappa with Unclassified** is computed on the subset where both the baseline and the",
        "   alternative scheme assign one of the four named labels (`kappa_subset_n` records its size;",
        "   empty for the 11 four-class measure schemes). Note this kappa is 1.0 for `tercile`/`p60`/`p75`",
        "   by construction: each percentile scheme's four corner cells are strict subsets of the",
        "   corresponding baseline quadrant, so on the classified subset the two labellings agree",
        "   perfectly and all disagreement is carried by the Unclassified middle streets.",
        "9. **CRITIC** weights are computed on the building A indicators (A2,A3,A4,A5,A7, pairwise-complete",
        "   Pearson r) and on the street B indicators (B1-B6); dimension weights are AHP renormalised over",
        "   A and B. w_j ~ sd_j * sum_k (1 - r_jk).",
        "10. **Monte Carlo** draws Dirichlet(alpha * conc) with conc = AHP(A,B) for dimensions and the",
        "    within-dimension normalised BWM weights for indicators; alpha = 30 and 100, M = 500 each.",
        "    The Kendall-tau subsample (4000 streets) is drawn once with `default_rng(SEED)` and shared.",
        "11. **Variance decomposition** recomputes building KE_ni on the all-three-dimensions-present subset",
        "    with AHP renormalised over A,B,C so the three shares sum to exactly 1 (asserted to 1e-9). The",
        "    CSV KE_ni is 6-dp-rounded and would leave a ~1e-6 residual otherwise.",
        "",
        "## Data notes",
        "",
        f"- Streets analysed: {n_str:,} (core {n_core:,}, belt {n_belt:,}); neighbourhoods: 113.",
        "- All 12 importance measures are free of NaN, so no rows are dropped in the association step",
        "  (n equals the group size for every measure).",
        "- Betweenness-type measures have few distinct values (see n_distinct / max_tie_share in",
        "  `ph2_association.csv`), which limits rank inference for those measures.",
        "- Building C1/C5/C6 are complete; A7 is 30.8% missing; a few B indicators are missing (see",
        "  `ph1_indicator_provenance.csv`).",
        "",
        "## Self-checks",
        "",
        "- Baseline quadrant counts sum to the number of streets with both values; Critical Axis +",
        "  Locally Vulnerable equals the number of vulnerable streets.",
        "- `ph2_streets_quadrants.csv` has one row per street with unique OBJECTID.",
        "- Variance shares sum to 1 within 1e-9.",
        "- Re-running reproduces identical CSV bytes (fixed seeds, no timestamps).",
        f"- Elapsed: {elapsed:.1f} s.",
        "",
    ]
    (DOCS / "ph2_log.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
