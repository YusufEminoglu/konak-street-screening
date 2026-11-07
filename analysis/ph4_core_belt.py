"""Phase 4 -- core vs belt contrasts, indicator discrimination, neighbourhood table (T04).

Reads the Phase 1/2/3 outputs and the raw Konak neighbourhood layer and produces:

Part A  -- core-vs-belt distributional contrasts (RQ6) for 13 street variables and
           7 building variables: median (continuous) or share (binary) per level,
           the difference, Cliff's delta, a neighbourhood-block bootstrap of the
           difference and of the delta, and a spatial-dependence-aware Mann-Whitney
           test on the neighbourhood means (Benjamini-Hochberg within each layer).
Part B  -- the three pre-stated hypotheses (H1 slope/B5, H2 height-to-width proxy
           classes, H3 Critical Axis share -- the latter already a Part A row).
Part C  -- indicator discrimination and contribution to the dimension score, plus
           the modal-class share (``discriminates = modal_class_share < 0.80``).
Part D  -- one row per neighbourhood supplement table.

Run with::

    python scripts/ph4_core_belt.py

Determinism: every random component is seeded from ``p03_common.SEED`` and the
written CSVs/JSON contain no timestamps, so a re-run reproduces them byte for byte.
No input file is modified. The only files created are those listed under
"Deliverables" in the T04 specification.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata

import p03_common as common
from p03_common import (
    DIM_A,
    DIM_B,
    DIM_C,
    KONAK_GPKG,
    OUT,
    SEED,
    core_names,
    fold_name,
    load_weights,
    write_json,
)

DOCS = common.DOCS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
B_BOOT = 2000            # neighbourhood-block bootstrap replicates
LEVELS = ["core", "belt"]
VULN_CLASSES = {"very_high", "high"}
CA_LABEL = "Critical Axis"
DISCRIMINATION_CUTOFF = 0.80
HW_CLASS_LABELS = ["<0.5", "0.5-1.0", "1.0-1.5", ">=1.5"]

# The 14 common indicators (network-independent), used for the
# "does the indicator discriminate" head-count in Part C.
COMMON_14 = DIM_A + DIM_B + DIM_C


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------
def _r6(x) -> float:
    """Round a scalar to 6 decimals (NaN/inf pass through as NaN)."""
    if x is None:
        return float("nan")
    x = float(x)
    if np.isnan(x) or np.isinf(x):
        return float("nan")
    return round(x, 6)


def _r6p(x) -> float:
    """Round a p-value to 6 significant figures (tiny p are not collapsed to 0.0)."""
    if x is None:
        return float("nan")
    x = float(x)
    if np.isnan(x) or np.isinf(x):
        return float("nan")
    if x == 0.0:
        return 0.0
    return round(x, -int(np.floor(np.log10(abs(x)))) + 5)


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


def _cliff_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta with ``delta > 0`` meaning ``x`` (core) tends to be larger.

    Uses the Mann-Whitney U statistic for the first sample (``x``):
    ``delta = 2*U/(n1*n2) - 1``. Average ranks are used, so ties (including the
    binary 0/1 case, where the delta reduces to the difference in proportions)
    are handled consistently.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return float("nan")
    pooled = np.concatenate([x, y])
    r = rankdata(pooled, method="average")
    rx = r[:n1]
    U = float(rx.sum()) - n1 * (n1 + 1) / 2.0
    return 2.0 * U / (n1 * n2) - 1.0


def _stat(kind: str, arr: np.ndarray) -> float:
    """Point statistic for a level: median (continuous) or mean (share)."""
    arr = np.asarray(arr, dtype=float)
    if len(arr) == 0:
        return float("nan")
    return float(np.median(arr)) if kind == "continuous" else float(np.mean(arr))


def _mw_p(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided Mann-Whitney U p-value (nan if a side is empty)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    return float(mannwhitneyu(x, y, alternative="two-sided").pvalue)


def _clusters(local_codes: np.ndarray) -> list[np.ndarray]:
    """Cluster index lists for a factorized neighbourhood-code array."""
    local_codes = np.asarray(local_codes)
    if len(local_codes) == 0:
        return []
    n = int(local_codes.max()) + 1
    return [np.flatnonzero(local_codes == c) for c in range(n)]


def _binary(cond: pd.Series, source: pd.Series) -> np.ndarray:
    """0/1 float array from a boolean condition, NaN where ``source`` is missing."""
    out = cond.astype(float).to_numpy().copy()
    out[source.isna().to_numpy()] = np.nan
    return out


# ---------------------------------------------------------------------------
# Part A -- one distributional contrast
# ---------------------------------------------------------------------------
def _contrast(values: np.ndarray, codes: np.ndarray, uniq_levels: np.ndarray,
              kind: str, rng: np.random.Generator) -> dict:
    """Compute the core-vs-belt contrast for one variable.

    ``values`` are the unit values (NaN = missing); ``codes`` are the
    neighbourhood factor codes over the full layer; ``uniq_levels`` maps each
    neighbourhood code to ``"core"`` or ``"belt"``.
    """
    values = np.asarray(values, dtype=float)
    codes = np.asarray(codes)
    valid = ~np.isnan(values)
    lvl = uniq_levels[codes]

    core_sel = valid & (lvl == "core")
    belt_sel = valid & (lvl == "belt")
    core_vals = values[core_sel]
    belt_vals = values[belt_sel]
    n_core = int(core_sel.sum())
    n_belt = int(belt_sel.sum())

    stat_core = _stat(kind, core_vals)
    stat_belt = _stat(kind, belt_vals)
    diff = stat_core - stat_belt
    delta = _cliff_delta(core_vals, belt_vals)

    # --- spatial-dependence-aware test: Mann-Whitney on the neighbourhood means
    means = np.full(len(uniq_levels), np.nan)
    for cc in range(len(uniq_levels)):
        m = valid & (codes == cc)
        if m.any():
            means[cc] = float(values[m].mean())
    core_means = means[uniq_levels == "core"]
    belt_means = means[uniq_levels == "belt"]
    core_means = core_means[~np.isnan(core_means)]
    belt_means = belt_means[~np.isnan(belt_means)]
    p_mw = _mw_p(core_means, belt_means)

    # --- neighbourhood-block bootstrap (separate within core and belt) -------
    core_local = pd.factorize(codes[core_sel])[0]
    belt_local = pd.factorize(codes[belt_sel])[0]
    core_clusters = _clusters(core_local)
    belt_clusters = _clusters(belt_local)
    nc, nb = len(core_clusters), len(belt_clusters)

    diffs = np.empty(B_BOOT)
    deltas = np.empty(B_BOOT)
    for b in range(B_BOOT):
        cp = rng.integers(0, nc, size=nc).tolist() if nc else []
        bp = rng.integers(0, nb, size=nb).tolist() if nb else []
        cx = np.concatenate([core_vals[core_clusters[k]] for k in cp]) if cp else core_vals[:0]
        bx = np.concatenate([belt_vals[belt_clusters[k]] for k in bp]) if bp else belt_vals[:0]
        diffs[b] = _stat(kind, cx) - _stat(kind, bx)
        deltas[b] = _cliff_delta(cx, bx)

    diff_lo, diff_hi = np.percentile(diffs, [2.5, 97.5])
    delta_lo, delta_hi = np.percentile(deltas, [2.5, 97.5])

    return {
        "n_core": n_core, "n_belt": n_belt,
        "stat_core": stat_core, "stat_belt": stat_belt,
        "diff": diff, "diff_lo": float(diff_lo), "diff_hi": float(diff_hi),
        "delta": delta, "delta_lo": float(delta_lo), "delta_hi": float(delta_hi),
        "p_mw": p_mw,
    }


# ---------------------------------------------------------------------------
# Part C -- indicator discrimination and contribution
# ---------------------------------------------------------------------------
def _discrimination(df: pd.DataFrame, level: str, dim_cols: list[str], dim_key: str,
                    layer: str, bwm: dict[str, float]) -> tuple[list[dict], dict[str, float]]:
    """Contribution-to-variance and modal-class share for one dimension/level.

    Uses complete rows only (all of ``dim_cols`` non-NaN). The dimension score is
    recomputed with within-dimension renormalised BWM weights so the contribution
    shares sum to exactly 1.
    """
    sub = df[df["level"] == level]
    complete = sub[dim_cols].notna().all(axis=1)
    n_complete = int(complete.sum())
    X = sub.loc[complete, dim_cols].to_numpy(dtype=float)

    w = np.array([bwm[c] for c in dim_cols], dtype=float)
    w = w / w.sum()
    score = X @ w
    var = float(np.var(score, ddof=0))

    rows: list[dict] = []
    modal_by_ind: dict[str, float] = {}
    for i, c in enumerate(dim_cols):
        xi = X[:, i]
        if var > 0.0:
            contrib = float(np.cov(w[i] * xi, score, ddof=0)[0, 1] / var)
        else:
            contrib = float("nan")
        shares = [float((xi == k).mean()) for k in range(1, 6)]
        modal = max(shares)
        sd = float(xi.std(ddof=0))
        modal_by_ind[c] = modal
        rows.append({
            "layer": layer, "level": level, "dimension": dim_key, "indicator": c,
            "n_complete": n_complete,
            "bwm_weight_in_dim": _r6(w[i]),
            "contribution_share": _r6(contrib),
            "modal_class_share": _r6(modal),
            "sd_class": _r6(sd),
            "share_class_1": _r6(shares[0]), "share_class_2": _r6(shares[1]),
            "share_class_3": _r6(shares[2]), "share_class_4": _r6(shares[3]),
            "share_class_5": _r6(shares[4]),
            "discriminates": bool(modal < DISCRIMINATION_CUTOFF),
        })
    return rows, modal_by_ind


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)

    print("=== Phase 4 -- core vs belt, indicator discrimination, neighbourhood table ===")

    _, bwm = load_weights()
    core_set = set(core_names())
    rng = np.random.default_rng(SEED)

    # --- load inputs ---------------------------------------------------------
    s = pd.read_csv(OUT / "ph1_streets.csv")
    b = pd.read_csv(OUT / "ph1_buildings.csv")
    p2 = pd.read_csv(OUT / "ph2_streets_quadrants.csv")
    p3 = pd.read_csv(OUT / "ph3_streets_benchmark.csv")

    s = s.merge(p2[["OBJECTID", "quad_baseline"]], on="OBJECTID", how="left")
    s = s.merge(p3[["OBJECTID", "HW", "lc_dist", "bridge"]], on="OBJECTID", how="left")

    s_codes, s_uniq = pd.factorize(s["nbhd"])
    b_codes, b_uniq = pd.factorize(b["nbhd"])
    s_lvl = np.where(np.isin(s_uniq.to_numpy(), sorted(core_set)), "core", "belt")
    b_lvl = np.where(np.isin(b_uniq.to_numpy(), sorted(core_set)), "core", "belt")

    # --- variable specifications ---------------------------------------------
    street_vars: list[tuple[str, str, str, np.ndarray]] = [
        ("KE_ni", "ke", "continuous", s["KE_ni"].to_numpy(dtype=float)),
        ("A_ni", "a", "continuous", s["A_ni"].to_numpy(dtype=float)),
        ("B_ni", "b", "continuous", s["B_ni"].to_numpy(dtype=float)),
        ("nach_800", "nach", "continuous", s["nach_800"].to_numpy(dtype=float)),
        ("HW", "hw", "continuous", s["HW"].to_numpy(dtype=float)),
        ("lc_dist", "lc", "continuous", s["lc_dist"].to_numpy(dtype=float)),
        ("uzunluk_m", "len", "continuous", s["uzunluk_m"].to_numpy(dtype=float)),
        ("yol_genislik_m", "width", "continuous", s["yol_genislik_m"].to_numpy(dtype=float)),
        ("egim_pct", "slope", "continuous", s["egim_pct"].to_numpy(dtype=float)),
        ("steep", "steep", "share", _binary(s["egim_pct"] >= 10.0, s["egim_pct"])),
        ("critical_axis", "ca", "share",
         (s["quad_baseline"] == CA_LABEL).astype(float).to_numpy()),
        ("very_high_or_high_vulnerability", "hv", "share",
         s["ke_class"].isin(VULN_CLASSES).astype(float).to_numpy()),
        ("bridge", "bridge", "share", s["bridge"].astype(float).to_numpy()),
    ]

    building_vars: list[tuple[str, str, str, np.ndarray]] = [
        ("KE_ni", "bke", "continuous", b["KE_ni"].to_numpy(dtype=float)),
        ("A_ni", "ba", "continuous", b["A_ni"].to_numpy(dtype=float)),
        ("B_ni", "bb", "continuous", b["B_ni"].to_numpy(dtype=float)),
        ("C_ni", "bc", "continuous", b["C_ni"].to_numpy(dtype=float)),
        ("hw_orani", "bhw", "continuous", b["hw_orani"].to_numpy(dtype=float)),
        ("yukseklik_m", "bh", "continuous", b["yukseklik_m"].to_numpy(dtype=float)),
        ("very_high_or_high_vulnerability", "bhv", "share",
         b["ke_class"].isin(VULN_CLASSES).astype(float).to_numpy()),
    ]

    # --- Part A --------------------------------------------------------------
    print("Part A: distributional contrasts ...")
    res: dict = {}
    contrast_rows: list[dict] = []
    for layer, codes, uniq, lvl, vars_ in (
        ("streets", s_codes, s_uniq, s_lvl, street_vars),
        ("buildings", b_codes, b_uniq, b_lvl, building_vars),
    ):
        p_mw_by_key: list[tuple[str, float]] = []
        for (name, key, kind, values) in vars_:
            c = _contrast(values, codes, lvl, kind, rng)
            contrast_rows.append({
                "layer": layer, "variable": name, "type": kind,
                "n_core": c["n_core"], "n_belt": c["n_belt"],
                "stat_core": _r6(c["stat_core"]), "stat_belt": _r6(c["stat_belt"]),
                "diff": _r6(c["diff"]), "diff_lo": _r6(c["diff_lo"]),
                "diff_hi": _r6(c["diff_hi"]), "cliff_delta": _r6(c["delta"]),
                "delta_lo": _r6(c["delta_lo"]), "delta_hi": _r6(c["delta_hi"]),
                "p_nbhd_mw": _r6p(c["p_mw"]), "p_nbhd_mw_bh": np.nan,
            })
            res[f"cb_{key}_core"] = _r6(c["stat_core"])
            res[f"cb_{key}_belt"] = _r6(c["stat_belt"])
            res[f"cb_{key}_diff"] = _r6(c["diff"])
            res[f"cb_{key}_diff_lo"] = _r6(c["diff_lo"])
            res[f"cb_{key}_diff_hi"] = _r6(c["diff_hi"])
            res[f"cb_{key}_delta"] = _r6(c["delta"])
            res[f"cb_{key}_delta_lo"] = _r6(c["delta_lo"])
            res[f"cb_{key}_delta_hi"] = _r6(c["delta_hi"])
            p_mw_by_key.append((key, c["p_mw"]))
        # BH across all variables within this layer.
        ps = np.array([p for _, p in p_mw_by_key], dtype=float)
        bh = _bh(ps)
        for (key, _), adj in zip(p_mw_by_key, bh):
            res[f"cb_{key}_p_bh"] = _r6p(adj)
        # back-fill the CSV rows for this layer by position (rows appended in order).
        n_layer = len(vars_)
        for i, adj in enumerate(bh):
            contrast_rows[len(contrast_rows) - n_layer + i]["p_nbhd_mw_bh"] = _r6p(adj)

    contrasts = pd.DataFrame(contrast_rows)
    contrasts.to_csv(OUT / "tables" / "ph4_core_belt_contrasts.csv",
                     index=False, encoding="utf-8")

    # --- Part B --------------------------------------------------------------
    print("Part B: pre-stated hypotheses ...")
    # H1: steep shares (already in Part A) + B5 class distribution + modal share.
    h1_rows: list[dict] = []
    for level in LEVELS:
        sub = s[s["level"] == level]
        egim = sub["egim_pct"]
        steep_n = int((egim >= 10.0).sum())
        steep_den = int(egim.notna().sum())
        steep_pct = 100.0 * steep_n / steep_den if steep_den else float("nan")
        h1_rows.append({"level": level, "metric": "steep_share", "class": "",
                        "n": steep_n, "share_pct": _r6(steep_pct)})
        res[f"h1_steep_{level}_pct"] = _r6(steep_pct)

        b5 = sub["B5"].dropna()
        n_valid = int(len(b5))
        counts = {k: int((b5 == k).sum()) for k in range(1, 6)}
        for k in range(1, 6):
            h1_rows.append({"level": level, "metric": "b5_class", "class": str(k),
                            "n": counts[k],
                            "share_pct": _r6(100.0 * counts[k] / n_valid if n_valid else float("nan"))})
        modal_cl = int(b5.mode().iloc[0]) if n_valid else np.nan
        modal_n = int(counts.get(modal_cl, 0)) if n_valid else 0
        modal_pct = 100.0 * modal_n / n_valid if n_valid else float("nan")
        h1_rows.append({"level": level, "metric": "b5_modal", "class": str(modal_cl),
                        "n": modal_n, "share_pct": _r6(modal_pct)})
        res[f"h1_b5_modal_{level}_pct"] = _r6(modal_pct)

    h1 = pd.DataFrame(h1_rows)
    h1.to_csv(OUT / "tables" / "ph4_h1_slope.csv", index=False, encoding="utf-8")

    # H2: HW fixed classes per level.
    h2_rows: list[dict] = []
    for level in LEVELS:
        sub = s[s["level"] == level]
        hw = sub["HW"].dropna()
        n_valid = int(len(hw))
        bins = [
            ("<0.5", hw < 0.5),
            ("0.5-1.0", (hw >= 0.5) & (hw < 1.0)),
            ("1.0-1.5", (hw >= 1.0) & (hw < 1.5)),
            (">=1.5", hw >= 1.5),
        ]
        ge15_pct = float("nan")
        for label, mask in bins:
            n = int(mask.sum())
            h2_rows.append({"level": level, "hw_class": label, "n": n,
                            "share_pct": _r6(100.0 * n / n_valid if n_valid else float("nan"))})
            if label == ">=1.5":
                ge15_pct = 100.0 * n / n_valid if n_valid else float("nan")
        res[f"h2_hw_ge15_{level}_pct"] = _r6(ge15_pct)

    h2 = pd.DataFrame(h2_rows)
    h2.to_csv(OUT / "tables" / "ph4_h2_hw_classes.csv", index=False, encoding="utf-8")

    # --- Part C --------------------------------------------------------------
    print("Part C: indicator discrimination ...")
    disc_rows: list[dict] = []
    nondisc_core: list[str] = []
    nondisc_belt: list[str] = []

    # Streets: B1-B6 on the street B score (counts toward the 14).
    for level in LEVELS:
        rows, modal_by_ind = _discrimination(s, level, DIM_B, "B", "street", bwm)
        disc_rows.extend(rows)
        for c in DIM_B:
            if modal_by_ind[c] >= DISCRIMINATION_CUTOFF:
                (nondisc_core if level == "core" else nondisc_belt).append(c)

    # Buildings: A on A_ni, C on C_ni, B (nearest-street copy) on B_ni.
    for level in LEVELS:
        for dim_cols, dim_key in ((DIM_A, "A"), (DIM_C, "C")):
            rows, modal_by_ind = _discrimination(b, level, dim_cols, dim_key, "building", bwm)
            disc_rows.extend(rows)
            if dim_key in ("A", "C"):
                for c in dim_cols:
                    if modal_by_ind[c] >= DISCRIMINATION_CUTOFF:
                        (nondisc_core if level == "core" else nondisc_belt).append(c)
        # B1-B6 copied from the nearest street (informational; not re-counted).
        rows, _ = _discrimination(b, level, DIM_B, "B", "building", bwm)
        disc_rows.extend(rows)

    disc = pd.DataFrame(disc_rows)
    disc.to_csv(OUT / "tables" / "ph4_indicator_discrimination.csv",
                index=False, encoding="utf-8")

    res["ind_n_nondiscriminating_core"] = int(len(nondisc_core))
    res["ind_n_nondiscriminating_belt"] = int(len(nondisc_belt))

    # --- Part D --------------------------------------------------------------
    print("Part D: neighbourhood table ...")
    mahalle = gpd.read_file(KONAK_GPKG, layer="mahalle")[["mahalle"]]
    mahalle["nbhd"] = mahalle["mahalle"].map(fold_name)
    mahalle = mahalle[mahalle["nbhd"] != "adalet"]
    name_map = dict(zip(mahalle["nbhd"], mahalle["mahalle"]))

    b_agg = b.groupby("nbhd").agg(
        n_bld=("ID", "size"),
        mean_KE_bld=("KE_ni", "mean"),
        median_KE_bld=("KE_ni", "median"),
        share_vulnerable_bld=("ke_class", lambda x: x.isin(VULN_CLASSES).mean()),
    )
    s_agg = s.groupby("nbhd").agg(
        n_str=("OBJECTID", "size"),
        length_km=("uzunluk_m", lambda x: x.sum() / 1000.0),
        mean_KE_str=("KE_ni", "mean"),
        median_KE_str=("KE_ni", "median"),
        share_critical_axis_str=("quad_baseline", lambda x: (x == CA_LABEL).mean()),
        mean_HW=("HW", "mean"),
        mean_nach_800=("nach_800", "mean"),
    )

    nbhd_table = pd.concat([b_agg, s_agg], axis=1).reset_index()
    nbhd_table["n_bld"] = nbhd_table["n_bld"].fillna(0).astype(int)
    nbhd_table["n_str"] = nbhd_table["n_str"].fillna(0).astype(int)
    nbhd_table["level"] = np.where(nbhd_table["nbhd"].isin(core_set), "core", "belt")
    nbhd_table["mahalle"] = nbhd_table["nbhd"].map(name_map)
    nbhd_table = nbhd_table.sort_values("nbhd").reset_index(drop=True)

    col_order = ["nbhd", "mahalle", "level", "n_bld", "n_str", "length_km",
                 "mean_KE_bld", "median_KE_bld", "mean_KE_str", "median_KE_str",
                 "share_vulnerable_bld", "share_critical_axis_str", "mean_HW",
                 "mean_nach_800"]
    for c in ["length_km", "mean_KE_bld", "median_KE_bld", "mean_KE_str",
              "median_KE_str", "share_vulnerable_bld", "share_critical_axis_str",
              "mean_HW", "mean_nach_800"]:
        nbhd_table[c] = nbhd_table[c].astype(float).round(6)
    nbhd_table[col_order].to_csv(OUT / "tables" / "ph4_neighbourhood_table.csv",
                                 index=False, encoding="utf-8")

    res["nbhd_n_core"] = int((nbhd_table["level"] == "core").sum())
    res["nbhd_n_belt"] = int((nbhd_table["level"] == "belt").sum())
    res["bootstrap_B"] = B_BOOT
    res["seed"] = SEED
    res["numpy_version"] = np.__version__
    res["pandas_version"] = pd.__version__
    res["scipy_version"] = __import__("scipy").__version__

    write_json(res, OUT / "ph4_results.json")

    # --- self-checks ---------------------------------------------------------
    _self_checks(contrasts, h1, h2, disc, nbhd_table, res)

    elapsed = time.perf_counter() - t0

    # --- log -----------------------------------------------------------------
    _write_log(res, s, b, nbhd_table)

    # --- console summary -----------------------------------------------------
    _print_summary(res, elapsed)


def _self_checks(contrasts, h1, h2, disc, nbhd_table, res):
    # neighbourhood counts
    assert res["nbhd_n_core"] == 13, f"nbhd_n_core = {res['nbhd_n_core']}"
    assert res["nbhd_n_core"] + res["nbhd_n_belt"] == len(nbhd_table), \
        "core+belt neighbourhoods != distinct neighbourhoods in data"
    # cliff's delta in [-1, 1]
    d = contrasts["cliff_delta"].to_numpy(dtype=float)
    assert np.all(d[~np.isnan(d)] >= -1.0 - 1e-9) and np.all(d[~np.isnan(d)] <= 1.0 + 1e-9)
    # shares in [0, 1]; percent columns in [0, 100]
    for df, cols in ((h1, ["share_pct"]), (h2, ["share_pct"])):
        v = df[cols].to_numpy(dtype=float)
        assert np.all(v[~np.isnan(v)] >= -1e-9) and np.all(v[~np.isnan(v)] <= 100.0 + 1e-9)
    for df, cols in ((disc, ["modal_class_share", "share_class_1", "share_class_2",
                             "share_class_3", "share_class_4", "share_class_5"]),
                     (nbhd_table, ["share_vulnerable_bld", "share_critical_axis_str"])):
        v = df[cols].to_numpy(dtype=float)
        assert np.all(v[~np.isnan(v)] >= -1e-9) and np.all(v[~np.isnan(v)] <= 1.0 + 1e-9)
    # neighbourhood table street/building counts sum to the district totals
    assert int(nbhd_table["n_str"].sum()) == 11772, "neighbourhood street counts != 11772"
    assert int(nbhd_table["n_bld"].sum()) == 63335, "neighbourhood building counts != 63335"
    print("  self-checks passed")


def _print_summary(res, elapsed):
    print("-" * 72)
    for key, label in (("ke", "KE_ni (median)"), ("ca", "Critical Axis share"),
                       ("steep", "steep share"), ("hw", "HW (median)")):
        core = res[f"cb_{key}_core"]
        belt = res[f"cb_{key}_belt"]
        lo = res[f"cb_{key}_diff_lo"]
        hi = res[f"cb_{key}_diff_hi"]
        delta = res[f"cb_{key}_delta"]
        print(f"  {label:20s} core={core:.4f} belt={belt:.4f} "
              f"diff={res[f'cb_{key}_diff']:.4f} [{lo:.4f},{hi:.4f}] "
              f"delta={delta:.4f} p_bh={res[f'cb_{key}_p_bh']:.4g}")
    print(f"  steep pct  core={res['h1_steep_core_pct']:.3f}% "
          f"belt={res['h1_steep_belt_pct']:.3f}%")
    print(f"  HW>=1.5 pct core={res['h2_hw_ge15_core_pct']:.3f}% "
          f"belt={res['h2_hw_ge15_belt_pct']:.3f}%")
    print(f"  B5 modal pct core={res['h1_b5_modal_core_pct']:.3f}% "
          f"belt={res['h1_b5_modal_belt_pct']:.3f}%")
    print(f"  nondiscriminating indicators core={res['ind_n_nondiscriminating_core']} "
          f"belt={res['ind_n_nondiscriminating_belt']}")
    print(f"  neighbourhoods core={res['nbhd_n_core']} belt={res['nbhd_n_belt']}")
    print(f"  elapsed = {elapsed:.1f} s")
    print("-" * 72)


def _write_log(res, s, b, nbhd_table):
    n_str = len(s)
    n_bld = len(b)
    lines = [
        "# Phase 4 log -- core vs belt, indicator discrimination, neighbourhood table",
        "",
        "Written by `scripts/ph4_core_belt.py` (T04). Deterministic; no timestamps in any",
        "output. This log records every ambiguity, the chosen reading, and anything unusual.",
        "",
        "## Ambiguities and choices",
        "",
        "1. **Cliff's delta for share (binary) variables.** The specification scopes the",
        "   `2U/(n1*n2) - 1` formula to continuous variables. Cliff's delta is nonetheless a",
        "   well-defined nonparametric effect size for binary data, where it reduces exactly to",
        "   the difference in proportions (delta = P(X>Y) - P(X<Y) = share_core - share_belt).",
        "   We therefore compute it for *all* rows (continuous and share) with the same",
        "   average-rank U, so `cliff_delta` equals `diff` for the share rows. The sign",
        "   convention is `delta > 0: core values tend to be larger`.",
        "2. **Missing values per variable.** For every continuous variable the contrast is",
        "   computed over the non-missing values in each level (this matches the spec's explicit",
        "   'missing slope -> drop' and 'HW missing excluded' rules). The binary `steep` drops",
        "   rows with missing `egim_pct` (19 streets); `HW` drops its 8 missing values; `lc_dist`",
        "   drops the 27 outside-LCC streets; street `A_ni` drops the 321 no-building-in-30 m",
        "   streets; building `B_ni` drops 13 buildings, `hw_orani` drops 264. `n_core`/`n_belt`",
        "   in the contrasts CSV are the post-drop counts.",
        "3. **Neighbourhood-mean test.** The spatial-dependence-aware test runs a two-sided",
        "   Mann-Whitney U on the per-neighbourhood *means* (for a binary variable this is the",
        "   neighbourhood share). A neighbourhood with no valid value for a variable contributes",
        "   no mean and is dropped from that test. 13 core means are compared against the belt",
        "   means. BH is applied across the 13 street variables and across the 7 building",
        "   variables separately, on this p-value (`p_nbhd_mw` -> `p_nbhd_mw_bh`).",
        "4. **Bootstrap.** Neighbourhood-block bootstrap, B = 2000, resampling the 13 core and",
        "   the 100 belt neighbourhoods with replacement *separately* inside each level, from a",
        "   single `default_rng(SEED)` stream advanced sequentially in the fixed variable order.",
        "   Reported percentiles: 2.5 and 97.5 of the difference (medians for continuous, shares",
        "   for binary) and of Cliff's delta. Medians use the street/building values directly",
        "   (medians are not additive, so neighbourhood aggregates are only used to form the",
        "   resample; see note 5).",
        "5. **Vectorisation.** Per-neighbourhood index lists are built once; each replicate",
        "   concatenates the sampled neighbourhoods' value arrays and takes the median (or mean)",
        "   and the rank-based delta. This is O(B * n) per variable and runs comfortably within",
        "   the 20-minute budget.",
        "6. **Part C contribution.** `contrib_i = cov(w_i * x_i, D)/var(D)` where `D` is the",
        "   dimension score recomputed on the complete rows with within-dimension renormalised",
        "   BWM weights. Using the same ddof (0) for cov and var makes the ratio scale-free, so",
        "   the contributions sum to exactly 1 over the indicators. Only complete rows (no",
        "   missing value among the dimension's indicators) are used; `n_complete` is reported.",
        "   `modal_class_share` and the class shares are computed on those same complete rows.",
        "7. **`ind_n_nondiscriminating_*`** counts indicators with `modal_class_share >= 0.80`",
        "   over the 14 common indicators only: street B1-B6 (6) and building A2,A3,A4,A5,A7 (5)",
        "   plus C1,C5,C6 (3). The building B1-B6 rows (the nearest-street copy) are emitted in",
        "   the discrimination table for transparency but are not re-counted (they are the same",
        "   six B indicators).",
        "8. **Display names.** `ph4_neighbourhood_table.csv` keys on the folded `nbhd` name and",
        "   adds the Turkish display name from `konak_v4.gpkg:mahalle` (field `mahalle`), mapped",
        "   through `fold_name`; Adalet is excluded. The mapping is 1:1 over the 113 kept rows.",
        "9. **H3** is reported as the Part A `critical_axis` row (and its JSON scalars",
        "   `cb_ca_*`); no separate table is produced, matching the spec.",
        "10. **Round-trip determinism.** Only `seed` and fixed package versions are stored; no",
        "    timestamps. Re-running reproduces identical bytes.",
        "11. **p-value precision.** Effect sizes, medians, shares, differences, CIs and Cliff's",
        "    delta are rounded to 6 decimals as specified. p-values (`p_nbhd_mw`, `p_nbhd_mw_bh`,",
        "    `cb_*_p_bh`) are rounded to 6 *significant figures* instead, so a value like",
        "    1.75e-7 is written as `1.75491e-07` rather than collapsing to `0.0` at 6 decimal",
        "    places (which would also make the BH-adjusted value appear larger than its raw",
        "    input). This is the only departure from a blanket 6-decimal rounding.",
        "",
        "## Data notes",
        "",
        f"- Streets analysed: {n_str:,} (core {int((s['level']=='core').sum()):,}, belt {int((s['level']=='belt').sum()):,}).",
        f"- Buildings analysed: {n_bld:,} (core {int((b['level']=='core').sum()):,}, belt {int((b['level']=='belt').sum()):,}).",
        f"- Neighbourhoods: core {res['nbhd_n_core']}, belt {res['nbhd_n_belt']}, district "
        f"{res['nbhd_n_core'] + res['nbhd_n_belt']}.",
        "- HW missing = 8; lc_dist outside LCC = 27; street egim_pct missing = 19; street A_ni",
        "  missing = 321 (no building within 30 m); building B_ni missing = 13; building",
        "  hw_orani missing = 264.",
        "",
        "## Self-checks",
        "",
        "- `nbhd_n_core == 13`; core+belt equals the distinct neighbourhoods in the data (113).",
        "- Cliff's delta in [-1, 1]; shares in [0, 1]; percent columns in [0, 100].",
        "- Neighbourhood table street counts sum to 11,772; building counts to 63,335.",
        "- Re-running reproduces identical files (runtime is reported on the console only, so",
        "  this log stays byte-identical across runs).",
        "",
    ]
    (DOCS / "ph4_log.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
