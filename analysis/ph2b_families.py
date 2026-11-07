"""Phase 2b -- importance families, robust Critical Axis, sign decomposition (T02b).

Addendum to Phase 2.  The association between ``KE_ni`` and the importance
measures reverses sign between two families of measures:

* **angular** (choice + integration, positive association): ``nach_800``,
  ``nach_400``, ``nach_n``, ``nain_400``, ``nain_800``, ``nain_n``;
* **density** (metric/density type, negative association): ``betweenness_400``,
  ``betweenness_800``, ``harmonic_400``, ``harmonic_800``,
  ``gravity_bina_800``, ``reach_bina_800``.

This script quantifies how robust the Critical Axis is across the two families
(Part A), the correlation structure among the 12 measures (Part B), and which
dimension of the index (building-edge ``A_ni`` vs street ``B_ni``) drives the
sign of each measure's association (Part C, plus a rank-based partial
correlation controlling for carriageway class ``B1``).

Reads ``outputs/ph1_streets.csv`` (all columns needed) and
``outputs/ph2_streets_quadrants.csv`` (consistency check only) and produces:

* ``outputs/ph2b_streets_families.csv``
* ``outputs/tables/ph2b_ca_counts.csv``
* ``outputs/tables/ph2b_ca_by_level.csv``
* ``outputs/tables/ph2b_measure_correlation.csv``
* ``outputs/tables/ph2b_sign_decomposition.csv``
* ``outputs/tables/ph2b_partial.csv``
* ``outputs/ph2b_results.json``
* ``docs/ph2b_log.md``

Run with::

    python scripts/ph2b_families.py

Determinism: no random component is used and the written CSVs/JSON contain no
timestamps, so a re-run reproduces them byte for byte.  No input file is
modified.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import p03_common as common
from p03_common import DOCS, IMPORTANCE_COLS, OUT, write_json

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ANGULAR_FAMILY = ["nach_800", "nach_400", "nach_n", "nain_400", "nain_800", "nain_n"]
DENSITY_FAMILY = [
    "betweenness_400", "betweenness_800", "harmonic_400", "harmonic_800",
    "gravity_bina_800", "reach_bina_800",
]
ALL_MEASURES = list(IMPORTANCE_COLS)

# A family has a "majority" when at least 4 of its 6 measures flag the street.
MAJORITY_THRESHOLD = 4

PRIMARY = "nach_800"
GROUPS = ["district", "core", "belt"]

# Validate the family split against the canonical 12 measures.
assert len(ANGULAR_FAMILY) == 6 and len(DENSITY_FAMILY) == 6
assert len(ALL_MEASURES) == 12
assert set(ANGULAR_FAMILY) | set(DENSITY_FAMILY) == set(ALL_MEASURES)
assert len(set(ANGULAR_FAMILY)) == 6 and len(set(DENSITY_FAMILY)) == 6
assert PRIMARY in ANGULAR_FAMILY

FAMILY_OF = {m: "angular" for m in ANGULAR_FAMILY}
FAMILY_OF.update({m: "density" for m in DENSITY_FAMILY})


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------
def _r6(x: float) -> float:
    """Round a scalar to 6 decimals."""
    return round(float(x), 6)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rho without p-value (average ranks + Pearson correlation)."""
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    return float(np.corrcoef(rx, ry)[0, 1])


def _cohens_kappa_binary(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa between two binary (boolean) flags."""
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


def _rank_partial(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Rank-based partial correlation of x,y controlling for z.

    Ranks each variable (average ties), residualises the ranks of x and of y
    against the rank of z by ordinary least squares (with intercept), then
    returns the Pearson correlation of the two residual vectors.
    """
    mask = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(z)
    x, y, z = x[mask], y[mask], z[mask]
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    rz = rankdata(z, method="average")
    design = np.vstack([np.ones_like(rz), rz]).T
    bx, *_ = np.linalg.lstsq(design, rx, rcond=None)
    by, *_ = np.linalg.lstsq(design, ry, rcond=None)
    ex = rx - design @ bx
    ey = ry - design @ by
    return float(np.corrcoef(ex, ey)[0, 1])


# ---------------------------------------------------------------------------
# Part A -- Critical Axis count across the 12 measures
# ---------------------------------------------------------------------------
def part_a(strs: pd.DataFrame, res: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-street CA counts across families, district count table, level split."""
    ke = strs["KE_ni"].to_numpy(dtype=float)
    n = len(strs)
    med_ke = float(np.median(ke))
    vuln = ke < med_ke  # strict, per the direction contract

    # District medians for every measure; CA_m = vulnerable & central.
    ca_flags = {}
    for m in ALL_MEASURES:
        imp = strs[m].to_numpy(dtype=float)
        ca_flags[m] = vuln & (imp >= float(np.median(imp)))

    n_ca_all = np.zeros(n, dtype=int)
    n_ca_angular = np.zeros(n, dtype=int)
    n_ca_density = np.zeros(n, dtype=int)
    for m in ALL_MEASURES:
        flag = ca_flags[m].astype(int)
        n_ca_all += flag
        if m in ANGULAR_FAMILY:
            n_ca_angular += flag
        else:
            n_ca_density += flag

    ca_angular_majority = n_ca_angular >= MAJORITY_THRESHOLD
    ca_density_majority = n_ca_density >= MAJORITY_THRESHOLD
    ca_both_majority = ca_angular_majority & ca_density_majority
    ca_all12 = n_ca_all == 12
    ca_baseline = ca_flags[PRIMARY].astype(bool)

    # --- per-street output ---------------------------------------------------
    fam_df = pd.DataFrame({
        "OBJECTID": strs["OBJECTID"].to_numpy(),
        "level": strs["level"].to_numpy(),
        "nbhd": strs["nbhd"].to_numpy(),
        "n_ca_all": n_ca_all,
        "n_ca_angular": n_ca_angular,
        "n_ca_density": n_ca_density,
        "ca_angular_majority": ca_angular_majority.astype(int),
        "ca_density_majority": ca_density_majority.astype(int),
        "ca_both_majority": ca_both_majority.astype(int),
        "ca_all12": ca_all12.astype(int),
    })
    fam_df.to_csv(OUT / "ph2b_streets_families.csv", index=False, encoding="utf-8")

    # --- district count table -------------------------------------------------
    ca_baseline_n = int(ca_baseline.sum())
    ca_angular_n = int(ca_angular_majority.sum())
    ca_density_n = int(ca_density_majority.sum())
    ca_both_n = int(ca_both_majority.sum())
    ca_all12_n = int(ca_all12.sum())
    ca_union_n = int((ca_angular_majority | ca_density_majority).sum())

    inter = int((ca_angular_majority & ca_density_majority).sum())
    union = int((ca_angular_majority | ca_density_majority).sum())
    jaccard = inter / union if union else 0.0
    kappa = _cohens_kappa_binary(ca_angular_majority, ca_density_majority)

    share_nca_ge6 = 100.0 * int((n_ca_all >= 6).sum()) / n
    share_baseline_ca_ge6 = (
        100.0 * int((n_ca_all >= 6)[ca_baseline].sum()) / ca_baseline_n
        if ca_baseline_n else 0.0
    )

    # Build the count table as a section/item long form (mixes a distribution
    # and scalars, so a single rectangular schema would be ambiguous).
    rows: list[dict] = []
    for k in range(13):
        cnt = int((n_ca_all == k).sum())
        rows.append({"section": "distribution", "item": str(k), "n": cnt,
                     "share_pct": _r6(100.0 * cnt / n), "value": np.nan})
    sizes = [
        ("ca_baseline_nach800", ca_baseline_n),
        ("ca_angular_majority", ca_angular_n),
        ("ca_density_majority", ca_density_n),
        ("ca_both_majority", ca_both_n),
        ("ca_all12", ca_all12_n),
        ("ca_union_majority", ca_union_n),
    ]
    for name, cnt in sizes:
        rows.append({"section": "sizes", "item": name, "n": cnt,
                     "share_pct": _r6(100.0 * cnt / n), "value": np.nan})
    rows.append({"section": "metrics", "item": "ca_jaccard_families", "n": np.nan,
                 "share_pct": np.nan, "value": _r6(jaccard)})
    rows.append({"section": "metrics", "item": "ca_kappa_families", "n": np.nan,
                 "share_pct": np.nan, "value": _r6(kappa)})
    rows.append({"section": "shares", "item": "share_nca_ge6_pct", "n": np.nan,
                 "share_pct": np.nan, "value": _r6(share_nca_ge6)})
    rows.append({"section": "shares", "item": "share_baseline_ca_with_nca_ge6_pct",
                 "n": np.nan, "share_pct": np.nan,
                 "value": _r6(share_baseline_ca_ge6)})

    counts_df = pd.DataFrame(rows, columns=["section", "item", "n", "share_pct", "value"])
    counts_df.to_csv(OUT / "tables" / "ph2b_ca_counts.csv", index=False, encoding="utf-8")

    # --- level split ----------------------------------------------------------
    level_rows = []
    for level in ["core", "belt"]:
        lmask = (strs["level"] == level).to_numpy()
        n_lvl = int(lmask.sum())
        row = {"level": level, "n_streets": n_lvl}
        for name, flag in (
            ("ca_baseline_nach800", ca_baseline),
            ("ca_angular_majority", ca_angular_majority),
            ("ca_density_majority", ca_density_majority),
            ("ca_both_majority", ca_both_majority),
            ("ca_all12", ca_all12),
            ("ca_union_majority", ca_angular_majority | ca_density_majority),
        ):
            cnt = int((flag & lmask).sum())
            row[f"n_{name}"] = cnt
            row[f"share_{name}"] = _r6(100.0 * cnt / n_lvl if n_lvl else 0.0)
        level_rows.append(row)
        res[f"{level}_ca_angular_majority_pct"] = row["share_ca_angular_majority"]
        res[f"{level}_ca_density_majority_pct"] = row["share_ca_density_majority"]

    level_cols = ["level", "n_streets"]
    for name in ("ca_baseline_nach800", "ca_angular_majority", "ca_density_majority",
                 "ca_both_majority", "ca_all12", "ca_union_majority"):
        level_cols += [f"n_{name}", f"share_{name}"]
    level_df = pd.DataFrame(level_rows, columns=level_cols)
    level_df.to_csv(OUT / "tables" / "ph2b_ca_by_level.csv", index=False, encoding="utf-8")

    # --- results --------------------------------------------------------------
    res["ca_baseline_n"] = ca_baseline_n
    res["ca_angular_majority_n"] = ca_angular_n
    res["ca_density_majority_n"] = ca_density_n
    res["ca_both_majority_n"] = ca_both_n
    res["ca_all12_n"] = ca_all12_n
    res["ca_union_majority_n"] = ca_union_n
    res["ca_jaccard_families"] = _r6(jaccard)
    res["ca_kappa_families"] = _r6(kappa)
    res["share_nca_ge6_pct"] = _r6(share_nca_ge6)
    res["share_baseline_ca_with_nca_ge6_pct"] = _r6(share_baseline_ca_ge6)

    return fam_df, counts_df, level_df


# ---------------------------------------------------------------------------
# Part B -- correlation structure of the importance measures
# ---------------------------------------------------------------------------
def part_b(strs: pd.DataFrame, res: dict) -> pd.DataFrame:
    """Spearman matrix among the 12 measures and mean |rho| within/between families."""
    data = strs[ALL_MEASURES].to_numpy(dtype=float)
    p = len(ALL_MEASURES)

    rho_mat = np.eye(p)
    for i in range(p):
        for j in range(i + 1, p):
            r = _spearman(data[:, i], data[:, j])
            rho_mat[i, j] = r
            rho_mat[j, i] = r

    rows = [{"m1": ALL_MEASURES[i], "m2": ALL_MEASURES[j],
             "rho": _r6(rho_mat[i, j])} for i in range(p) for j in range(i + 1, p)]
    corr_df = pd.DataFrame(rows, columns=["m1", "m2", "rho"])
    corr_df.to_csv(OUT / "tables" / "ph2b_measure_correlation.csv",
                   index=False, encoding="utf-8")

    ang_idx = [i for i, m in enumerate(ALL_MEASURES) if m in ANGULAR_FAMILY]
    den_idx = [i for i, m in enumerate(ALL_MEASURES) if m in DENSITY_FAMILY]

    def _mean_abs(idx: list[int]) -> float:
        vals = [abs(rho_mat[i, j]) for a, i in enumerate(idx) for j in idx[a + 1:]]
        return float(np.mean(vals)) if vals else float("nan")

    within_angular = _mean_abs(ang_idx)
    within_density = _mean_abs(den_idx)
    between_families = float(np.mean([abs(rho_mat[i, j]) for i in ang_idx for j in den_idx]))

    res["within_angular"] = _r6(within_angular)
    res["within_density"] = _r6(within_density)
    res["between_families"] = _r6(between_families)

    return corr_df


# ---------------------------------------------------------------------------
# Part C -- what drives the sign (dimension decomposition)
# ---------------------------------------------------------------------------
def part_c(strs: pd.DataFrame, res: dict) -> pd.DataFrame:
    """Spearman of each measure with KE_ni / A_ni / B_ni per group, plus partials."""
    ke_all = strs["KE_ni"].to_numpy(dtype=float)
    a_all = strs["A_ni"].to_numpy(dtype=float)
    b_all = strs["B_ni"].to_numpy(dtype=float)
    b1_all = strs["B1"].to_numpy(dtype=float)

    rows = []
    rho_AB_by_group = {}
    for g in GROUPS:
        if g == "district":
            gmask = np.ones(len(strs), dtype=bool)
        else:
            gmask = (strs["level"] == g).to_numpy()
        ke = ke_all[gmask]
        a = a_all[gmask]
        b = b_all[gmask]
        n_g = int(gmask.sum())

        rho_A_list = []
        rho_B_list = []
        for m in ALL_MEASURES:
            imp = strs[m].to_numpy(dtype=float)[gmask]
            rho_KE = _spearman(imp, ke)
            valid_a = ~np.isnan(a)
            rho_A = _spearman(imp[valid_a], a[valid_a]) if int(valid_a.sum()) >= 2 else float("nan")
            rho_B = _spearman(imp, b)
            rows.append({"group": g, "measure": m, "family": FAMILY_OF[m],
                         "rho_KE": rho_KE, "rho_A": rho_A, "rho_B": rho_B, "n": n_g})
            rho_A_list.append(rho_A)
            rho_B_list.append(rho_B)
        rho_AB_by_group[g] = (rho_A_list, rho_B_list)

    decomp = pd.DataFrame(rows, columns=["group", "measure", "family",
                                         "rho_KE", "rho_A", "rho_B", "n"])
    for c in ["rho_KE", "rho_A", "rho_B"]:
        decomp[c] = decomp[c].astype(float).round(6)
    decomp.to_csv(OUT / "tables" / "ph2b_sign_decomposition.csv",
                  index=False, encoding="utf-8")

    # Share of the 12 measures whose rho_A and rho_B have strictly opposite signs.
    def _opposite_share(ra: list[float], rb: list[float]) -> float:
        n_opp = sum(1 for x, y in zip(ra, rb) if x * y < 0.0)
        return 100.0 * n_opp / len(ra)

    res["share_opposite_sign_AB_pct"] = _r6(
        _opposite_share(*rho_AB_by_group["district"]))
    res["core_share_opposite_sign_AB_pct"] = _r6(
        _opposite_share(*rho_AB_by_group["core"]))
    res["belt_share_opposite_sign_AB_pct"] = _r6(
        _opposite_share(*rho_AB_by_group["belt"]))

    # --- rank-based partial correlation controlling for B1 (district only) ----
    partial_rows = []
    for m in ("nach_800", "gravity_bina_800"):
        imp = strs[m].to_numpy(dtype=float)
        rho_raw = _spearman(imp, ke_all)
        rho_partial = _rank_partial(ke_all, imp, b1_all)
        partial_rows.append({"measure": m, "rho_raw": _r6(rho_raw),
                             "rho_partial_B1": _r6(rho_partial)})
        if m == "nach_800":
            res["partial_nach800_raw"] = _r6(rho_raw)
            res["partial_nach800_B1"] = _r6(rho_partial)
        else:
            res["partial_gravity_raw"] = _r6(rho_raw)
            res["partial_gravity_B1"] = _r6(rho_partial)

    partial_df = pd.DataFrame(partial_rows, columns=["measure", "rho_raw", "rho_partial_B1"])
    partial_df.to_csv(OUT / "tables" / "ph2b_partial.csv", index=False, encoding="utf-8")

    return decomp


# ---------------------------------------------------------------------------
# Self-checks
# ---------------------------------------------------------------------------
def self_checks(fam_df: pd.DataFrame, counts_df: pd.DataFrame, res: dict) -> None:
    """Invariants: distribution sums to n; baseline CA matches Phase 2; bounds."""
    n = len(fam_df)
    dist = counts_df[counts_df["section"] == "distribution"]
    assert int(dist["n"].sum()) == n, "n_ca_all distribution does not sum to streets"
    assert fam_df["OBJECTID"].is_unique, "duplicate OBJECTID in families CSV"

    # n_ca bounds
    assert fam_df["n_ca_all"].between(0, 12).all()
    assert fam_df["n_ca_angular"].between(0, 6).all()
    assert fam_df["n_ca_density"].between(0, 6).all()
    # flags consistent with counts
    assert (fam_df["ca_angular_majority"] == (fam_df["n_ca_angular"] >= 4).astype(int)).all()
    assert (fam_df["ca_density_majority"] == (fam_df["n_ca_density"] >= 4).astype(int)).all()
    assert (fam_df["ca_all12"] == (fam_df["n_ca_all"] == 12).astype(int)).all()

    # baseline CA must equal Phase 2's quad_district_ca_n.
    ph2 = json.loads((OUT / "ph2_results.json").read_text(encoding="utf-8"))
    assert res["ca_baseline_n"] == ph2["quad_district_ca_n"], \
        f"baseline CA {res['ca_baseline_n']} != quad_district_ca_n {ph2['quad_district_ca_n']}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)

    strs = pd.read_csv(OUT / "ph1_streets.csv")
    quad = pd.read_csv(OUT / "ph2_streets_quadrants.csv")

    # Consistency: the quadrants CSV carries the same OBJECTID set in the same order.
    assert len(quad) == len(strs)
    assert (quad["OBJECTID"].to_numpy() == strs["OBJECTID"].to_numpy()).all()

    res: dict = {}

    fam_df, counts_df, level_df = part_a(strs, res)
    part_b(strs, res)
    part_c(strs, res)

    res["n_streets"] = int(len(strs))
    res["n_core"] = int((strs["level"] == "core").sum())
    res["n_belt"] = int((strs["level"] == "belt").sum())

    write_json(res, OUT / "ph2b_results.json")

    self_checks(fam_df, counts_df, res)

    elapsed = time.perf_counter() - t0
    _write_log(strs, res)

    # --- Console summary -----------------------------------------------------
    print("=== Phase 2b -- importance families, robust Critical Axis, sign decomposition ===")
    print(f"  baseline CA (nach_800)          = {res['ca_baseline_n']}")
    print(f"  ca_angular_majority             = {res['ca_angular_majority_n']}")
    print(f"  ca_density_majority             = {res['ca_density_majority_n']}")
    print(f"  ca_both_majority                = {res['ca_both_majority_n']}")
    print(f"  ca_all12                        = {res['ca_all12_n']}")
    print(f"  ca_union_majority               = {res['ca_union_majority_n']}")
    print(f"  Jaccard (families)              = {res['ca_jaccard_families']}")
    print(f"  kappa (families)                = {res['ca_kappa_families']}")
    print(f"  share n_ca_all >= 6             = {res['share_nca_ge6_pct']}%")
    print(f"  baseline CA with n_ca_all >= 6  = {res['share_baseline_ca_with_nca_ge6_pct']}%")
    print(f"  within_angular |rho|            = {res['within_angular']}")
    print(f"  within_density |rho|            = {res['within_density']}")
    print(f"  between_families |rho|          = {res['between_families']}")
    print(f"  share opposite sign A vs B      = {res['share_opposite_sign_AB_pct']}%")
    print(f"  partial nach_800     raw/|B1    = {res['partial_nach800_raw']} / {res['partial_nach800_B1']}")
    print(f"  partial gravity      raw/|B1    = {res['partial_gravity_raw']} / {res['partial_gravity_B1']}")
    print(f"  core angular/density majority % = "
          f"{res['core_ca_angular_majority_pct']} / {res['core_ca_density_majority_pct']}")
    print(f"  belt angular/density majority % = "
          f"{res['belt_ca_angular_majority_pct']} / {res['belt_ca_density_majority_pct']}")
    print(f"  elapsed = {elapsed:.1f} s")


def _write_log(strs: pd.DataFrame, res: dict) -> None:
    n_str = len(strs)
    n_core = int((strs["level"] == "core").sum())
    n_belt = int((strs["level"] == "belt").sum())
    n_a_missing = int(strs["A_ni"].isna().sum())
    n_a_missing_core = int((strs["A_ni"].isna() & (strs["level"] == "core")).sum())
    n_a_missing_belt = int((strs["A_ni"].isna() & (strs["level"] == "belt")).sum())

    lines = [
        "# Phase 2b log -- importance families, robust Critical Axis, sign decomposition",
        "",
        "Written by `scripts/ph2b_families.py` (T02b). Deterministic; no random component and",
        "no timestamps in any output. Reuses the Phase 2 conventions; does not modify any input",
        "file and does not edit `scripts/p03_common.py`.",
        "",
        "## Ambiguities and choices",
        "",
        "1. **Families.** The 12 measures are split into the two 6-measure families listed in the",
        "   spec: angular = nach_800, nach_400, nach_n, nain_400, nain_800, nain_n; density =",
        "   betweenness_400, betweenness_800, harmonic_400, harmonic_800, gravity_bina_800,",
        "   reach_bina_800. The script asserts these exactly partition `IMPORTANCE_COLS`.",
        "2. **Medians are district-wide** for every measure (and for KE), per the direction",
        "   contract. `CA_m = vulnerable & central` uses `KE_ni < district_median` (strict) and",
        "   `measure >= district_median`. The core/belt split reuses the same district-wide flags",
        "   and only tabulates them per level, so level rows do not re-threshold at level medians.",
        "3. **Majority = at least 4 of 6** measures of the family flag the street; `ca_both_majority`",
        "   requires both families to reach 4/6; `ca_all12` means all 12 measures flag it.",
        "4. **Boolean flags** are written as 0/1 in `ph2b_streets_families.csv` for compactness",
        "   and deterministic byte-identical re-runs.",
        "5. **`ph2b_ca_counts.csv`** mixes a frequency distribution with a handful of scalars, so it",
        "   is written in a `section, item, n, share_pct, value` long form: `distribution` (n_ca_all",
        "   = 0..12), `sizes` (the six set sizes, n + share of all streets), `metrics` (Jaccard and",
        "   kappa between the two majority flags, in `value`), `shares` (the two n_ca_all >= 6 shares,",
        "   in `value`, as percentages). Empty numeric cells are left blank.",
        "6. **`A_ni` has missing values** on streets (see data notes). `rho_A` is therefore computed",
        "   pairwise-complete (rows with NaN `A_ni` dropped for that correlation only); `rho_KE` and",
        "   `rho_B` use the full group. The `n` column reports the group size (KE_ni and B_ni are",
        "   complete on streets).",
        "7. **Opposite-sign share** counts a measure when `rho_A * rho_B < 0` (strictly opposite",
        "   signs; an exact 0 counts as neither). Reported for the district (primary) plus core and",
        "   belt as extra keys.",
        "8. **Rank-based partial correlation.** For `nach_800` and `gravity_bina_800` the association",
        "   with `KE_ni` is recomputed after controlling for carriageway class `B1`: each of KE_ni,",
        "   the measure and B1 is average-ranked, the ranks of KE_ni and of the measure are",
        "   residualised against the rank of B1 by OLS (intercept), and the Pearson correlation of",
        "   the two residual vectors is reported. `rho_raw` is the ordinary Spearman rho (matches",
        "   the district `rho_KE` in `ph2b_sign_decomposition.csv`).",
        "9. **`ph2_streets_quadrants.csv`** is read only for a consistency check (same OBJECTID",
        "   order as `ph1_streets.csv`); all computation uses `ph1_streets.csv`, which already",
        "   carries KE_ni, A_ni, B_ni, B1, level, nbhd and the 12 measures.",
        "",
        "## Data notes",
        "",
        f"- Streets analysed: {n_str:,} (core {n_core:,}, belt {n_belt:,}).",
        f"- `A_ni` is missing for {n_a_missing:,} streets (core {n_a_missing_core:,}, belt",
        f"  {n_a_missing_belt:,}); `B_ni`, `B1`, `KE_ni` and all 12 measures are complete.",
        "- `B1` (carriageway class) takes the values 1-4; ties are handled by average ranks.",
        "",
        "## Self-checks",
        "",
        "- The `n_ca_all` distribution sums to the number of streets.",
        "- `ca_baseline_n` equals `quad_district_ca_n` of `ph2_results.json` (asserted).",
        "- `n_ca_all` in [0,12], `n_ca_angular`/`n_ca_density` in [0,6]; majority/all12 flags",
        "  are consistent with the counts.",
        "- Re-running reproduces identical CSV/JSON bytes (no random component, no timestamps).",
        "",
    ]
    (DOCS / "ph2b_log.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
