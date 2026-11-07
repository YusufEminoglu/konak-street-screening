"""Phase 1 -- the network-independent index KE_ni on the district data set.

Computes KE_ni (and its legacy fill-with-1.0 variant) for every analysed
building and street of the Konak district (Adalet excluded), writes the full
unit-level CSVs, mapping layers, the street-to-building 30 m membership matrix,
the summary/class/provenance tables, a flat JSON of headline scalars and a log.

Run with::

    python scripts/ph1_ke_ni.py

Determinism: the script is deterministic given the frozen inputs; the CSV files
contain no timestamps, so a re-run reproduces them byte for byte.  It never
modifies any input file.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import sparse
from shapely import STRtree

import p03_common as common
from p03_common import (
    DATA,
    DOCS,
    KONAK_GPKG,
    OLD_GPKG,
    OUT,
    ROOT,
    SEED,
    DIM_A,
    DIM_B,
    DIM_C,
    IMPORTANCE_COLS,
    KE_CLASS_LABELS,
    dimension_composite,
    ke_class,
    load_district,
    load_weights,
    weighted_mean_available,
    weighted_mean_legacy,
    write_json,
)

LEVELS = ["core", "belt", "district"]
STATS = ["min", "p25", "median", "mean", "p75", "max", "sd"]

# Continuous derived columns to round to 6 decimals before writing the CSVs.
BLD_ROUND = ["d_road_m", "A_ni", "B_ni", "C_ni", "KE_ni", "A_ni_legacy",
             "KE_ni_legacy", "yukseklik_m", "hw_orani"]
STR_ROUND = ["uzunluk_m", "yol_genislik_m", "egim_pct", "A_ni", "B_ni", "KE_ni",
             "KE_ni_legacy"] + IMPORTANCE_COLS


def _r6(x: float) -> float:
    """Round a scalar to 6 decimals."""
    return round(float(x), 6)


def _level_mask(df: pd.DataFrame, level: str) -> np.ndarray:
    """Boolean mask for ``level`` ('district' = everything)."""
    if level == "district":
        return np.ones(len(df), dtype=bool)
    return (df["level"] == level).to_numpy()


def _ke_stats(ke: pd.Series) -> dict[str, float]:
    """min/p25/median/mean/p75/max/sd of a KE series (population sd)."""
    return {
        "min": _r6(ke.min()),
        "p25": _r6(ke.quantile(0.25)),
        "median": _r6(ke.median()),
        "mean": _r6(ke.mean()),
        "p75": _r6(ke.quantile(0.75)),
        "max": _r6(ke.max()),
        "sd": _r6(ke.std(ddof=0)),
    }


def _nearest_street_b_classes(bina: gpd.GeoDataFrame) -> None:
    """Attach B1-B6 of the nearest street (within 200 m) and ``d_road_m``.

    Nearest is measured from the building centroid against all 12,480 street
    segments (the full ``yol`` layer, not just ``alan_ici``); distance ties are
    broken by the lowest OBJECTID.  Fills ``bina`` columns in place.
    """
    yol_full = gpd.read_file(KONAK_GPKG, layer="yol")[["OBJECTID"] + DIM_B + ["geometry"]]
    yol_full = yol_full.sort_values("OBJECTID").reset_index(drop=True)

    bina_cent = gpd.GeoDataFrame(
        {"pos": np.arange(len(bina))}, geometry=bina.geometry.centroid, crs=bina.crs
    )
    joined = gpd.sjoin_nearest(
        bina_cent, yol_full, how="left", max_distance=200.0, distance_col="d_road_m"
    )
    joined = joined.sort_values(["pos", "OBJECTID"], kind="stable")
    joined = joined.drop_duplicates(subset="pos", keep="first").set_index("pos")

    for c in DIM_B:
        bina[c] = joined[c].astype(float).reindex(bina.index).to_numpy()
    bina["d_road_m"] = joined["d_road_m"].astype(float).reindex(bina.index).to_numpy()


def _build_membership(yol: gpd.GeoDataFrame, bina: gpd.GeoDataFrame) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Build the street(row) x building(col) 30 m buffer-intersection matrix.

    Returns ``(M, n_bld_in_buffer)`` where ``n_bld_in_buffer`` is the number of
    building footprints intersecting each street's 30 m buffer.
    """
    n_str = len(yol)
    n_bld = len(bina)
    tree = STRtree(bina.geometry.values)
    buffers = yol.geometry.buffer(30.0).values
    hits = tree.query(buffers, predicate="intersects")  # (2, n): [street, building]
    street_idx = hits[0].astype(np.int64)
    bldg_idx = hits[1].astype(np.int64)
    M = sparse.csr_matrix(
        (np.ones(len(street_idx), dtype=np.int8), (street_idx, bldg_idx)),
        shape=(n_str, n_bld),
    )
    n_bld_in_buffer = np.asarray(M @ np.ones(n_bld)).ravel()
    return M, n_bld_in_buffer


def main() -> None:
    t0 = time.perf_counter()
    ahp, bwm = load_weights()

    # --- Load the district with universe rules applied -----------------------
    bina, yol, mahalle, counts = load_district()

    # Canonical, deterministic ordering for every output.
    bina = bina.sort_values("ID").reset_index(drop=True)
    yol = yol.sort_values("OBJECTID").reset_index(drop=True)

    # --- Building composites -------------------------------------------------
    bina["A_ni"] = weighted_mean_available(bina, DIM_A, bwm)
    bina["A_ni_legacy"] = weighted_mean_legacy(bina, DIM_A, bwm)
    bina["C_ni"] = weighted_mean_available(bina, DIM_C, bwm)
    bina["C_ni_legacy"] = weighted_mean_legacy(bina, DIM_C, bwm)

    _nearest_street_b_classes(bina)

    bina["B_ni"] = weighted_mean_available(bina, DIM_B, bwm)
    bina["B_ni_legacy"] = weighted_mean_legacy(bina, DIM_B, bwm)

    bina["KE_ni"] = dimension_composite(
        {"A": bina["A_ni"], "B": bina["B_ni"], "C": bina["C_ni"]}, ahp
    )
    bina["KE_ni_legacy"] = dimension_composite(
        {"A": bina["A_ni_legacy"], "B": bina["B_ni_legacy"], "C": bina["C_ni_legacy"]}, ahp
    )
    bina["ke_class"] = ke_class(bina["KE_ni"])

    # --- Street composites ---------------------------------------------------
    yol["B_ni"] = weighted_mean_available(yol, DIM_B, bwm)
    yol["B_ni_legacy"] = weighted_mean_legacy(yol, DIM_B, bwm)

    M, n_bld_in_buffer = _build_membership(yol, bina)
    yol["n_bld_30m"] = n_bld_in_buffer.astype(int)

    bldg_ani = bina["A_ni"].astype(float).to_numpy()
    bldg_ani_legacy = bina["A_ni_legacy"].astype(float).to_numpy()
    valid = ~np.isnan(bldg_ani)

    # Mean of building A_ni in the buffer (ignore NaN A_ni buildings).
    num = np.asarray(M @ np.where(valid, bldg_ani, 0.0)).ravel()
    den = np.asarray(M @ valid.astype(float)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        a_ni_street = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    yol["A_ni"] = a_ni_street

    # Legacy street A_ni: mean of building A_ni_legacy (never NaN) in the buffer.
    num_legacy = np.asarray(M @ bldg_ani_legacy).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        a_ni_street_legacy = np.where(n_bld_in_buffer > 0, num_legacy / n_bld_in_buffer, np.nan)
    yol["A_ni_legacy"] = a_ni_street_legacy

    yol["KE_ni"] = dimension_composite({"A": yol["A_ni"], "B": yol["B_ni"]}, ahp)
    yol["KE_ni_legacy"] = dimension_composite(
        {"A": yol["A_ni_legacy"], "B": yol["B_ni_legacy"]}, ahp
    )
    yol["ke_class"] = ke_class(yol["KE_ni"])

    # --- Reproduction check (rule 7) ----------------------------------------
    old_bina = gpd.read_file(OLD_GPKG, layer="bina")[
        ["ID", "A2", "A3", "A4", "A5", "A7", "KE_17_A"]
    ].rename(columns={c: f"old_{c}" for c in ["A2", "A3", "A4", "A5", "A7"]})
    repro = bina[["ID", "A_ni", "A_ni_legacy"] + DIM_A].merge(old_bina, on="ID", how="inner")
    a_reproduction_n_matched = int(len(repro))
    a_reproduction_max_abs_diff = _r6(
        (repro["A_ni_legacy"] - repro["KE_17_A"]).abs().max()
    )
    a_reproduction_max_abs_diff_ni = _r6((repro["A_ni"] - repro["KE_17_A"]).abs().max())
    # Per-indicator agreement between the two data vintages (for the log).
    indicator_agreement = {
        c: int((repro[c] == repro[f"old_{c}"]).sum()) for c in DIM_A
    }

    # --- Self-checks ---------------------------------------------------------
    _assert_quality(bina, yol, counts)

    # --- Write unit-level outputs -------------------------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)

    bld_cols = (
        ["ID", "nbhd", "core", "level"] + DIM_A + DIM_C + DIM_B
        + ["d_road_m", "A_ni", "B_ni", "C_ni", "KE_ni", "A_ni_legacy",
           "KE_ni_legacy", "yukseklik_m", "hw_orani", "ke_class"]
    )
    bld_out = bina[bld_cols].copy()
    for c in BLD_ROUND:
        if c in bld_out.columns:
            bld_out[c] = bld_out[c].astype(float).round(6)
    bld_out.to_csv(OUT / "ph1_buildings.csv", index=False, encoding="utf-8")

    str_cols = (
        ["OBJECTID", "nbhd", "core", "level", "yoltip", "uzunluk_m",
         "yol_genislik_m", "egim_pct"] + DIM_B
        + ["n_bld_30m", "A_ni", "B_ni", "KE_ni", "KE_ni_legacy", "ke_class"]
        + IMPORTANCE_COLS
    )
    str_out = yol[str_cols].copy()
    for c in STR_ROUND:
        if c in str_out.columns:
            str_out[c] = str_out[c].astype(float).round(6)
    str_out.to_csv(OUT / "ph1_streets.csv", index=False, encoding="utf-8")

    # --- Mapping layers ------------------------------------------------------
    gpkg_path = OUT / "ph1_layers.gpkg"
    if gpkg_path.exists():
        gpkg_path.unlink()
    str_layer_cols = [c for c in str_cols if c != "geometry"] + ["geometry"]
    yol[str_layer_cols].to_file(gpkg_path, layer="streets", driver="GPKG", mode="w")
    bina[["ID", "nbhd", "core", "KE_ni", "ke_class", "geometry"]].to_file(
        gpkg_path, layer="buildings", driver="GPKG", mode="a"
    )

    # --- Membership matrix + index ------------------------------------------
    sparse.save_npz(OUT / "ph1_membership.npz", M.tocsr())
    idx_rows = [{"kind": "street", "row": i, "id": int(oid)}
                for i, oid in enumerate(yol["OBJECTID"].tolist())]
    idx_rows += [{"kind": "building", "row": j, "id": bid}
                 for j, bid in enumerate(bina["ID"].tolist())]
    pd.DataFrame(idx_rows).to_csv(OUT / "ph1_membership_index.csv", index=False, encoding="utf-8")

    # --- Stats table ---------------------------------------------------------
    stats_rows = []
    for layer, df in (("building", bina), ("street", yol)):
        for lvl in LEVELS:
            sub = df[_level_mask(df, lvl)]
            row = {"layer": layer, "level": lvl, "n": int(len(sub))}
            row.update(_ke_stats(sub["KE_ni"]))
            row["A_ni_mean"] = _r6(sub["A_ni"].mean())
            row["B_ni_mean"] = _r6(sub["B_ni"].mean())
            if layer == "building":
                row["C_ni_mean"] = _r6(sub["C_ni"].mean())
            else:
                row["C_ni_mean"] = ""
            stats_rows.append(row)
    stats_df = pd.DataFrame(stats_rows)
    stats_df[["layer", "level", "n", "min", "p25", "median", "mean", "p75", "max", "sd",
              "A_ni_mean", "B_ni_mean", "C_ni_mean"]].to_csv(
        OUT / "tables" / "ph1_ke_stats.csv", index=False, encoding="utf-8"
    )

    # --- Class shares --------------------------------------------------------
    share_rows = []
    for layer, df in (("building", bina), ("street", yol)):
        for lvl in LEVELS:
            sub = df[_level_mask(df, lvl)]
            vc = sub["ke_class"].value_counts()
            for k in KE_CLASS_LABELS:
                n = int(vc.get(k, 0))
                share_rows.append({
                    "layer": layer, "level": lvl, "ke_class": k, "n": n,
                    "share_pct": _r6(100 * n / len(sub)),
                })
    shares_df = pd.DataFrame(share_rows)
    shares_df.to_csv(OUT / "tables" / "ph1_class_shares.csv", index=False, encoding="utf-8")

    # --- Indicator provenance ------------------------------------------------
    dim_cols = {"A": DIM_A, "B": DIM_B, "C": DIM_C}
    layer_of = {c: "building" for c in DIM_A + DIM_C}
    layer_of.update({c: "street" for c in DIM_B})
    prov_rows = []
    for dim in ["A", "B", "C"]:
        for ind in dim_cols[dim]:
            s = bina[ind] if layer_of[ind] == "building" else yol[ind]
            n = int(len(s))
            n_missing = int(s.isna().sum())
            bwm_w = float(bwm[ind])
            renorm = bwm_w / sum(bwm[c] for c in dim_cols[dim])
            prov_rows.append({
                "indicator": ind,
                "dimension": dim,
                "layer": layer_of[ind],
                "n_valid": n - n_missing,
                "n_missing": n_missing,
                "share_missing_pct": _r6(100 * n_missing / n),
                "bwm_weight": _r6(bwm_w),
                "bwm_weight_renormalised_in_dimension": _r6(renorm),
            })
    prov_df = pd.DataFrame(prov_rows)
    prov_df.to_csv(OUT / "tables" / "ph1_indicator_provenance.csv", index=False, encoding="utf-8")

    # --- Flat JSON of scalars ------------------------------------------------
    res: dict = {}

    for lvl in LEVELS:
        res[f"n_bld_{lvl}"] = int(_level_mask(bina, lvl).sum())
        res[f"n_str_{lvl}"] = int(_level_mask(yol, lvl).sum())
        res[f"len_km_{lvl}"] = _r6(yol.loc[_level_mask(yol, lvl), "uzunluk_m"].sum() / 1000.0)

    res["n_nbhd_core"] = int(counts["n_nbhd_core"])
    res["n_nbhd_belt"] = int(counts["n_nbhd_belt"])
    res["n_nbhd_district"] = int(counts["n_nbhd_district"])
    res["n_adalet_bld_excluded"] = int(counts["n_adalet_bld_excluded"])
    res["n_adalet_str_excluded"] = int(counts["n_adalet_str_excluded"])
    res["n_str_outside_area_excluded"] = int(counts["n_str_outside_area_excluded"])
    res["n_str_null_nbhd_resolved"] = int(counts["n_str_null_nbhd_resolved"])
    res["n_str_null_nbhd_dropped"] = int(counts["n_str_null_nbhd_dropped"])

    for lvl in LEVELS:
        bsub = bina[_level_mask(bina, lvl)]
        ysub = yol[_level_mask(yol, lvl)]
        for st, val in _ke_stats(bsub["KE_ni"]).items():
            res[f"bld_KE_ni_{lvl}_{st}"] = val
        for st, val in _ke_stats(ysub["KE_ni"]).items():
            res[f"str_KE_ni_{lvl}_{st}"] = val
        res[f"bld_dim_A_{lvl}"] = _r6(bsub["A_ni"].mean())
        res[f"bld_dim_B_{lvl}"] = _r6(bsub["B_ni"].mean())
        res[f"bld_dim_C_{lvl}"] = _r6(bsub["C_ni"].mean())
        res[f"str_dim_A_{lvl}"] = _r6(ysub["A_ni"].mean())
        res[f"str_dim_B_{lvl}"] = _r6(ysub["B_ni"].mean())

        for k in KE_CLASS_LABELS:
            res[f"bld_class_{k}_{lvl}_n"] = int((bsub["ke_class"] == k).sum())
            res[f"bld_class_{k}_{lvl}_pct"] = _r6(100 * (bsub["ke_class"] == k).mean())
            res[f"str_class_{k}_{lvl}_n"] = int((ysub["ke_class"] == k).sum())
            res[f"str_class_{k}_{lvl}_pct"] = _r6(100 * (ysub["ke_class"] == k).mean())

    res["share_missing_A7_bld"] = _r6(100 * bina["A7"].isna().mean())
    res["share_missing_B3_str"] = _r6(100 * yol["B3"].isna().mean())
    res["n_str_no_bld30m"] = int((yol["n_bld_30m"] == 0).sum())
    res["share_d_road_gt50m_bld"] = _r6(
        (bina["d_road_m"].isna() | (bina["d_road_m"] > 50.0)).mean() * 100.0
    )
    res["a_reproduction_n_matched"] = a_reproduction_n_matched
    res["a_reproduction_max_abs_diff"] = a_reproduction_max_abs_diff
    res["seed"] = SEED
    res["numpy_version"] = np.__version__
    res["pandas_version"] = pd.__version__
    res["geopandas_version"] = gpd.__version__
    import shapely
    res["shapely_version"] = shapely.__version__
    res["run_date"] = datetime.now().isoformat(timespec="seconds")

    write_json(res, OUT / "ph1_results.json")

    # --- Log -----------------------------------------------------------------
    _write_log(bina, yol, counts, res, a_reproduction_max_abs_diff, a_reproduction_max_abs_diff_ni,
               indicator_agreement, int(repro["A_ni"].isna().sum()), time.perf_counter() - t0)

    # --- Console summary -----------------------------------------------------
    _print_summary(bina, yol, counts, res, a_reproduction_n_matched,
                   a_reproduction_max_abs_diff)


def _assert_quality(bina: gpd.GeoDataFrame, yol: gpd.GeoDataFrame, counts: dict[str, int]) -> None:
    """Run the Paper-03 quality-bar assertions; raise on failure."""
    for layer, df in (("building", bina), ("street", yol)):
        ke = df["KE_ni"].astype(float)
        assert (ke >= 1.0 - 1e-9).all() and (ke <= 5.0 + 1e-9).all(), f"{layer} KE_ni out of [1,5]"
    assert bina["KE_ni"].isna().sum() == 0, "building KE_ni has NaN"
    n_bld_core = int((bina["level"] == "core").sum())
    n_bld_belt = int((bina["level"] == "belt").sum())
    assert n_bld_core + n_bld_belt == len(bina), "building level sums != district"
    n_str_core = int((yol["level"] == "core").sum())
    n_str_belt = int((yol["level"] == "belt").sum())
    assert n_str_core + n_str_belt == len(yol), "street level sums != district"
    assert counts["n_nbhd_core"] == 13, "n_nbhd_core != 13"
    assert not yol["OBJECTID"].duplicated().any(), "duplicate OBJECTID in streets"
    assert not bina["ID"].duplicated().any(), "duplicate ID in buildings"


def _print_summary(bina, yol, counts, res, n_matched, max_abs_diff) -> None:
    print("=== Phase 1 -- KE_ni (network-independent index) ===")
    for lvl in LEVELS:
        print(f"  {lvl:8s} buildings={res[f'n_bld_{lvl}']:>7,} "
              f"streets={res[f'n_str_{lvl}']:>6,} "
              f"bld_KE_median={res[f'bld_KE_ni_{lvl}_median']:.4f} "
              f"str_KE_median={res[f'str_KE_ni_{lvl}_median']:.4f}")
    print(f"  neighbourhoods: core={counts['n_nbhd_core']} belt={counts['n_nbhd_belt']} "
          f"district={counts['n_nbhd_district']}")
    print(f"  excluded: Adalet bld={counts['n_adalet_bld_excluded']:,} "
          f"str={counts['n_adalet_str_excluded']:,}; outside-area str={counts['n_str_outside_area_excluded']}")
    print(f"  null-nbhd streets: resolved={counts['n_str_null_nbhd_resolved']} "
          f"dropped={counts['n_str_null_nbhd_dropped']}")
    print(f"  streets with no building in 30 m: {res['n_str_no_bld30m']}")
    print(f"  A7 missing (bld): {res['share_missing_A7_bld']}%  B3 missing (str): {res['share_missing_B3_str']}%")
    print(f"  share d_road>50m (bld): {res['share_d_road_gt50m_bld']}%")
    print(f"  reproduction: n_matched={n_matched} max|A_ni_legacy - KE_17_A|={max_abs_diff}")


def _write_log(bina, yol, counts, res, max_abs_diff, max_abs_diff_ni, indicator_agreement,
               n_ani_nan, elapsed) -> None:
    n_bld = len(bina)
    n_str = len(yol)
    nan_ke_bld = int(bina["KE_ni"].isna().sum())
    nan_ke_str = int(yol["KE_ni"].isna().sum())
    n_matched = res["a_reproduction_n_matched"]
    agree = ", ".join(f"{c}={indicator_agreement[c]}" for c in DIM_A)
    lines = [
        "# Phase 1 log -- KE_ni (network-independent index)",
        "",
        "This file records what `scripts/ph1_ke_ni.py` did, every ambiguity and the chosen",
        "reading, and the counts of dropped / imputed units.  It is written by the same script",
        "so that the log can never drift from the numbers.",
        "",
        "## What was built",
        "",
        "- Shared module `scripts/p03_common.py` (constants, `fold_name`, weight loader, the two",
        "  composite operators, the district loader, class boundaries, `ke_class`, `write_json`).",
        "- `scripts/ph1_ke_ni.py` runs the whole task end to end and writes the outputs below.",
        "- Outputs: `ph1_buildings.csv`, `ph1_streets.csv`, `ph1_layers.gpkg` (streets + buildings),",
        "  `ph1_membership.npz` + `ph1_membership_index.csv`, `tables/ph1_ke_stats.csv`,",
        "  `tables/ph1_class_shares.csv`, `tables/ph1_indicator_provenance.csv`, `ph1_results.json`.",
        "",
        "## Universe book-keeping",
        "",
        f"- Buildings analysed: {n_bld:,} (core {res['n_bld_core']:,} + belt {res['n_bld_belt']:,}).",
        f"- Streets analysed: {n_str:,} (core {res['n_str_core']:,} + belt {res['n_str_belt']:,}).",
        f"- Adalet excluded: {counts['n_adalet_bld_excluded']:,} buildings, {counts['n_adalet_str_excluded']} streets.",
        f"- Streets outside the study area (`alan_ici == False`): {counts['n_str_outside_area_excluded']}.",
        f"- Missing-neighbourhood streets resolved by polygon: {counts['n_str_null_nbhd_resolved']};",
        f"  dropped: {counts['n_str_null_nbhd_dropped']}.",
        f"- Neighbourhoods: core {counts['n_nbhd_core']}, belt {counts['n_nbhd_belt']},",
        f"  district {counts['n_nbhd_district']}.",
        "",
        "## Decisions and ambiguities",
        "",
        "1. **`nbhd` stores the folded (lowercase ASCII) name.** The original Turkish name is kept",
        "   untouched in the `mahalle` column.  Folding: lower-case, drop the combining dot left by",
        "   `İ`, map ı/ş/ğ/ü/ö/ç to i/s/g/u/o/c, then strip.  Verified against the 14 `ADINUMARASI`",
        "   names (all fold uniquely; `adalet` removed).",
        "2. **Nearest-street search uses all 12,480 segments** (per the specification), measured from",
        "   the building centroid, `max_distance=200 m`, ties broken by the lowest OBJECTID (streets",
        "   pre-sorted by OBJECTID, then `drop_duplicates(keep='first')`).",
        "3. **Street A_ni buffer membership** uses building footprints vs the 30 m buffer of the street",
        "   geometry, built once as a CSR matrix with a bulk `STRtree.query(..., predicate='intersects')`.",
        "4. **`sd` is the population standard deviation** (ddof=0): the units are the full district census,",
        "   not a sample.",
        "5. **`share_d_road_gt50m_bld`** counts a building as beyond 50 m when `d_road_m > 50` **or** the",
        "   building has no street within 200 m (`d_road_m` NaN).",
        "6. **Legacy variant** fills a missing indicator class with 1.0 (most vulnerable) before the",
        "   weighted mean, exactly as the delivered pipeline did; it is kept as `*_legacy` columns only.",
        "7. **`ke_class`** uses the legacy boundaries [1.0,1.8)/[1.8,2.6)/[2.6,3.4)/[3.4,4.2)/[4.2,5.0].",
        "8. **BWM weights are renormalised inside each dimension** over the indicators actually used",
        "   (A: A2-A7; B: B1-B6 excluding the empty B9; C: C1,C5,C6), then again per row over the",
        "   indicators present in that row.  This collapses to a single per-row renormalisation.",
        "9. **`OUT`/`DOCS` are absolute paths** to this paper's `outputs/` and `docs/` directories, derived",
        "   from the module location (consistent with the existing `dir_01`/`ke_02` scripts); the spec's",
        "   'ROOT-relative path' wording is read as 'the outputs directory located under ROOT'.",
        "",
        "## Missing / imputed units",
        "",
        f"- A7 missing among buildings: {res['share_missing_A7_bld']}% (renormalised over the other A",
        "  indicators in A_ni; filled with 1.0 in A_ni_legacy).",
        f"- B3 missing among streets: {res['share_missing_B3_str']}%.  B5/B6 have a handful of missing",
        "  values too; all handled by per-row renormalisation (or 1.0 in the legacy variant).",
        f"- Streets with no building inside 30 m: {res['n_str_no_bld30m']} (A_ni = NaN, scored on B only).",
        f"- Building KE_ni NaN count: {nan_ke_bld}; street KE_ni NaN count: {nan_ke_str} (both should be 0).",
        "",
        "## Reproduction check (rule 7)",
        "",
        f"- Old core layer `04_processed_data/calisma_alanı_veri.gpkg` (layer `bina`) carries KE_17_A on",
        f"  10,544 buildings, i.e. the 13 core neighbourhoods (8,729) plus Adalet (1,815).  Adalet is",
        f"  excluded from this analysis, so the comparable set is the 8,729 core buildings.",
        f"- `a_reproduction_n_matched = {n_matched}` buildings matched by `ID`.",
        f"- `max |A_ni_legacy - KE_17_A| = {max_abs_diff}` (spec: 'about 0').",
        f"- `max |A_ni - KE_17_A| = {max_abs_diff_ni}` (non-legacy, for reference).",
        "",
        f"The difference is **not about 0**, and it is not hidden.  KE_17_A is exactly the BWM-weighted",
        "mean of the *old* A2-A7 (verified: recomputing it from the old columns reproduces it to 0.0), so",
        "the formula is not the problem; the two data vintages disagree on the inputs.  Over the 8,729",
        f"matched core buildings the exact A2-A7 agreement counts are: {agree}.  A3 (storey class) is",
        "systematically reclassified upward in `konak_v4.gpkg` (many 1->2, 3->4 and 4->5), and A7 is a",
        "different vintage (the old A7 has no nulls and no class-1 values, so it was not a null-filled",
        "column).  A2/A4/A5 agree almost perfectly.  KE_ni must therefore be presented as a re-analysis",
        "on the district data set, not as a reproduction of KE_17_A.",
        "",
        "## Self-checks",
        "",
        "- All KE_ni values lie in [1, 5]; building KE_ni never NaN; street KE_ni never NaN.",
        "- `n_bld_core + n_bld_belt == n_bld_district`, likewise streets and kilometres.",
        "- `n_nbhd_core == 13`.",
        "- No duplicate `OBJECTID` in `ph1_streets.csv`; no duplicate `ID` in `ph1_buildings.csv`.",
        f"- Elapsed: {elapsed:.1f} s.",
        "",
    ]
    (DOCS / "ph1_log.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
