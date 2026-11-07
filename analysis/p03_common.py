"""Shared helpers for Paper 03 -- screening the critical district (KE_ni pipeline).

This module is the single source of truth for the pieces every phase-1..N script
needs: path constants, Turkish-aware neighbourhood-name folding, weight loading,
the two composite operators (row-wise renormalised weighted mean and AHP
dimension composite), the district loader with the Paper-03 universe rules
already applied, the legacy KE class boundaries and a couple of small I/O
utilities.

Conventions (Paper 03 working rules + T01 specification):
- All code, comments and outputs are in English; UTF-8 everywhere.
- Indicator classes are coded 1-5 with 5 = least vulnerable.  Every composite
  is a weighted mean of those classes, so a *higher* KE means a *more resilient*
  unit.  Nothing in this module inverts that direction.
- The analysis universe is the Konak district data set (``konak_v4.gpkg``) with
  Adalet excluded.  Core = the 13 study neighbourhoods, belt = every other Konak
  neighbourhood, Adalet = excluded.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import STRtree

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]  # project root
PAPER = Path(__file__).resolve().parents[1]          # .../03_screening_critical_district
DATA = ROOT / "04_processed_data"
OUT = PAPER / "outputs"
DOCS = PAPER / "docs"

SEED = 20261024

KONAK_GPKG = DATA / "konak" / "konak_v4.gpkg"
CORE_GPKG = DATA / "mahalle_14.gpkg"
WEIGHTS_JSON = DATA / "derived" / "nihai_agirliklar_17.json"
OLD_GPKG = DATA / "calisma_alanı_veri.gpkg"

# --- Indicator sets (the 14 network-independent indicators) -------------------
DIM_A = ["A2", "A3", "A4", "A5", "A7"]
DIM_B = ["B1", "B2", "B3", "B4", "B5", "B6"]
DIM_C = ["C1", "C5", "C6"]

# The 12 network-importance measures kept on the street output.
IMPORTANCE_COLS = [
    "nach_800", "nach_400", "nain_400", "nain_800", "nach_n", "nain_n",
    "betweenness_400", "betweenness_800", "harmonic_400", "harmonic_800",
    "gravity_bina_800", "reach_bina_800",
]

# --- Legacy KE class boundaries (KE scale, 1.0 = most vulnerable) -------------
KE_CLASS_BREAKS = [1.0, 1.8, 2.6, 3.4, 4.2, 5.0]
KE_CLASS_LABELS = ["very_high", "high", "medium", "low", "very_low"]

_ADALET = "adalet"
_ADALET_RAW = "ADALET"

# Turkish-specific letters mapped to ASCII for matching.
_FOLD_TRANS = str.maketrans({
    "ı": "i", "ş": "s", "ğ": "g", "ü": "u", "ö": "o", "ç": "c",
})


# ---------------------------------------------------------------------------
# Name folding
# ---------------------------------------------------------------------------
def fold_name(name: Any) -> str:
    """Fold a Turkish neighbourhood name to lowercase ASCII for matching.

    Lower-cases, drops the combining dot left by ``İ``, maps the Turkish letters
    (dotless-i, s-cedilla, g-breve, u-umlaut, o-umlaut, c-cedilla) to ASCII,
    then strips whitespace.  ``None`` and NaN fold to the empty string.
    """
    if name is None:
        return ""
    if isinstance(name, float) and math.isnan(name):
        return ""
    return str(name).lower().replace("\u0307", "").translate(_FOLD_TRANS).strip()


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------
def load_weights() -> tuple[dict[str, float], dict[str, float]]:
    """Return ``(ahp, bwm)`` as plain dicts of dimension/indicator weights.

    ``ahp`` maps dimension letters A/B/C to weights; ``bwm`` maps the 17
    indicator codes to weights.  The BWM weights are renormalised inside each
    dimension by the composite operators below, over the indicators actually
    used.
    """
    payload = json.loads(WEIGHTS_JSON.read_text(encoding="utf-8"))
    return payload["AHP"], payload["BWM"]


# ---------------------------------------------------------------------------
# Composite operators
# ---------------------------------------------------------------------------
def weighted_mean_available(df: pd.DataFrame, cols: list[str], weights: dict[str, float]) -> pd.Series:
    """Row-wise weighted mean, renormalised over the indicators present in a row.

    For every row the weights of ``cols`` are renormalised over the columns that
    are non-NaN in that row; a row where none of ``cols`` is present yields NaN.
    Missing values are *not* imputed as "most vulnerable" here (see
    :func:`weighted_mean_legacy` for the legacy fill-with-1.0 variant).
    """
    sub = df[cols].astype(float)
    w = np.asarray([weights[c] for c in cols], dtype=float)
    arr = sub.to_numpy()
    mask = ~np.isnan(arr)
    num = np.nansum(arr * w, axis=1)
    den = (mask * w).sum(axis=1)
    result = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)
    return pd.Series(result, index=df.index)


def weighted_mean_legacy(df: pd.DataFrame, cols: list[str], weights: dict[str, float]) -> pd.Series:
    """Legacy weighted mean: NaN is filled with 1.0 before weighting.

    Reproduces the delivered pipeline's treatment of missing indicator classes
    (a missing class was recorded as class 1, the most vulnerable).  Weights are
    renormalised over all of ``cols`` (all present after the fill).
    """
    sub = df[cols].astype(float).fillna(1.0)
    w = np.asarray([weights[c] for c in cols], dtype=float)
    total = w.sum()
    return pd.Series((sub.to_numpy() * w).sum(axis=1) / total, index=df.index)


def dimension_composite(dim_dict: dict[str, pd.Series], ahp: dict[str, float]) -> pd.Series:
    """AHP-weighted composite over the dimensions available in each row.

    ``dim_dict`` maps a dimension letter (A/B/C) to a per-unit score Series.
    For each row the AHP weights are renormalised over the dimensions that are
    non-NaN in that row; a row with no available dimension yields NaN.
    """
    dims = list(dim_dict.keys())
    frame = pd.concat([dim_dict[d].astype(float) for d in dims], axis=1, keys=dims)
    w = np.asarray([ahp[d] for d in dims], dtype=float)
    arr = frame.to_numpy()
    mask = ~np.isnan(arr)
    num = np.nansum(arr * w, axis=1)
    den = (mask * w).sum(axis=1)
    result = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)
    return pd.Series(result, index=frame.index)


# ---------------------------------------------------------------------------
# Core neighbourhood names
# ---------------------------------------------------------------------------
def core_names() -> list[str]:
    """Return the 13 folded core neighbourhood names (Adalet removed)."""
    gdf = gpd.read_file(CORE_GPKG, layer="calisma_alanı_mahalle")
    names = {fold_name(n) for n in gdf["ADINUMARASI"].tolist()}
    names.discard(_ADALET)
    return sorted(names)


# ---------------------------------------------------------------------------
# KE class labels
# ---------------------------------------------------------------------------
def ke_class(series: pd.Series) -> pd.Series:
    """Map KE values to vulnerability class labels using the legacy boundaries.

    Bins: [1.0,1.8)=very_high, [1.8,2.6)=high, [2.6,3.4)=medium,
    [3.4,4.2)=low, [4.2,5.0]=very_low.  NaN maps to ``None``.
    """
    v = np.asarray(series, dtype=float)
    conds = [
        (v >= 1.0) & (v < 1.8),
        (v >= 1.8) & (v < 2.6),
        (v >= 2.6) & (v < 3.4),
        (v >= 3.4) & (v < 4.2),
        (v >= 4.2) & (v <= 5.0),
    ]
    labels = np.select(conds, KE_CLASS_LABELS, default=None)
    return pd.Series(labels, index=series.index, dtype="object")


# ---------------------------------------------------------------------------
# I/O utility
# ---------------------------------------------------------------------------
def write_json(obj: dict[str, Any], path: Path | str) -> None:
    """Write a dict as UTF-8 JSON, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# District loader
# ---------------------------------------------------------------------------
def _resolve_street_neighbourhoods(yol: gpd.GeoDataFrame, mahalle: gpd.GeoDataFrame) -> tuple[int, int]:
    """Resolve the neighbourhood of alan_ici streets whose ``mahalle`` is missing.

    For each street with an empty folded ``nbhd``: (1) the neighbourhood polygon
    containing the street's midpoint, else (2) the nearest polygon within 50 m,
    else the street is left unresolved (to be dropped).  Fills ``yol["nbhd"]``
    in place and returns ``(n_resolved, n_dropped)``.
    """
    missing_mask = yol["nbhd"] == ""
    n_missing = int(missing_mask.sum())
    if n_missing == 0:
        return 0, 0

    poly = mahalle[["mahalle", "geometry"]].copy()
    poly["nbhd"] = poly["mahalle"].map(fold_name)
    poly = poly[["nbhd", "geometry"]].reset_index(drop=True)

    sub = yol.loc[missing_mask].copy()
    sub["__mid"] = sub.geometry.interpolate(0.5, normalized=True)
    mid_gdf = gpd.GeoDataFrame(
        {"orig_idx": sub.index.values}, geometry=sub["__mid"].values, crs=yol.crs
    ).reset_index(drop=True)

    # Step 1: containment of the midpoint inside a neighbourhood polygon.
    cont = gpd.sjoin(mid_gdf, poly, how="left", predicate="within")
    cont = cont.drop_duplicates(subset="orig_idx", keep="first").set_index("orig_idx")
    assigned = cont["nbhd"].astype(object).copy()  # indexed by the street index

    # Step 2: nearest polygon within 50 m for the still-unresolved midpoints.
    still = assigned.isna()
    if still.any():
        rem_idx = still[still].index.tolist()
        rem = mid_gdf[mid_gdf["orig_idx"].isin(rem_idx)].copy()
        near = gpd.sjoin_nearest(rem, poly, how="left", max_distance=50.0, distance_col="__d")
        near = near.drop_duplicates(subset="orig_idx", keep="first").set_index("orig_idx")
        assigned.loc[near.index] = near["nbhd"].astype(object).values

    resolved = assigned.dropna()
    yol.loc[resolved.index, "nbhd"] = resolved.astype(str).values

    n_resolved = int(len(resolved))
    n_dropped = int(assigned.isna().sum())
    return n_resolved, n_dropped


def load_district() -> tuple[
    gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame, dict[str, int]
]:
    """Load the Konak district data set with the Paper-03 universe rules applied.

    Returns ``(bina, yol, mahalle, counts)`` where:
    - ``bina``: all buildings except Adalet, with ``nbhd`` (folded), ``core`` and
      ``level`` columns added (raw ``mahalle`` column retained untouched).
    - ``yol``: streets with ``alan_ici == True`` and Adalet excluded, with
      ``nbhd``/``core``/``level`` added and missing neighbourhoods resolved.
    - ``mahalle``: neighbourhood polygons (Adalet removed) with ``nbhd``/
      ``core``/``level`` added.
    - ``counts``: a dict of the universe book-keeping numbers.
    """
    bina = gpd.read_file(KONAK_GPKG, layer="bina")
    yol = gpd.read_file(KONAK_GPKG, layer="yol")
    mahalle = gpd.read_file(KONAK_GPKG, layer="mahalle")

    counts: dict[str, int] = {}

    # --- Street universe: alan_ici == True -----------------------------------
    counts["n_str_outside_area_excluded"] = int((yol["alan_ici"] != True).sum())  # noqa: E712
    yol = yol[yol["alan_ici"] == True].copy()

    # --- Folded neighbourhood names ------------------------------------------
    bina["nbhd"] = bina["mahalle"].map(fold_name)
    yol["nbhd"] = yol["mahalle"].map(fold_name)

    # --- Resolve missing street neighbourhoods (before dropping Adalet) ------
    n_resolved, n_dropped = _resolve_street_neighbourhoods(yol, mahalle)
    counts["n_str_null_nbhd_resolved"] = n_resolved
    counts["n_str_null_nbhd_dropped"] = n_dropped

    # --- Drop Adalet (recorded under Bayrakli in the municipal system) -------
    counts["n_adalet_bld_excluded"] = int((bina["nbhd"] == _ADALET).sum())
    counts["n_adalet_str_excluded"] = int((yol["nbhd"] == _ADALET).sum())
    bina = bina[bina["nbhd"] != _ADALET].copy()
    yol = yol[yol["nbhd"] != _ADALET].copy()

    # --- Drop streets that could not be assigned a neighbourhood -------------
    yol = yol[yol["nbhd"] != ""].copy()

    # --- Core / belt labelling ------------------------------------------------
    cnames = set(core_names())
    bina["core"] = bina["nbhd"].isin(cnames)
    yol["core"] = yol["nbhd"].isin(cnames)
    bina["level"] = np.where(bina["core"], "core", "belt")
    yol["level"] = np.where(yol["core"], "core", "belt")

    mahalle = mahalle.copy()
    mahalle["nbhd"] = mahalle["mahalle"].map(fold_name)
    mahalle = mahalle[mahalle["nbhd"] != _ADALET].copy()
    mahalle["core"] = mahalle["nbhd"].isin(cnames)
    mahalle["level"] = np.where(mahalle["core"], "core", "belt")

    counts["n_nbhd_core"] = int((mahalle["level"] == "core").sum())
    counts["n_nbhd_belt"] = int((mahalle["level"] == "belt").sum())
    counts["n_nbhd_district"] = int(len(mahalle))

    return bina, yol, mahalle, counts
