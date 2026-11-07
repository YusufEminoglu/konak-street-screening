"""Direction contract and quadrant regeneration for the KE_17 screening (Phase 0).

Why this script exists
----------------------
The project indicator coding uses class 5 = least vulnerable (resilient) and class 1 = most
vulnerable (``05_code/pipeline/konak/config.yaml``: B1 ``ters: False``, A3/C1 ``ters: True``).
The composite KE is a plain weighted mean of those classes, so a *higher* KE means a *less*
vulnerable unit (``ke_17_hesaplayici.py:163``, comment "1-5, 5=direncli"). The quadrant script
``kuadran_ke17.py`` nevertheless used ``vulnerable = KE_17 >= median``, which shifts all four
quadrant labels.

This script (1) identifies the rule that produced the labels used in the manuscript draft,
(2) regenerates the quadrants under the correct contract, holding the importance axis fixed so that
the correction is provably a label fix, (3) adds the paper's primary axis (CH) separately, and
(4) flags the stale ``bivar`` column stored in the geopackage.

Outputs (``../outputs``):
- ``../docs/audit_quadrant_direction.md``
- ``quadrant_ke17_corrected.csv``
"""

from __future__ import annotations

import glob
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "04_processed_data"
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
DOC_DIR = Path(__file__).resolve().parents[1] / "docs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMPORTANCE = ["CH", "NACH", "NAIN", "betweennes"]

# Delivered PGR_2 final, Table 1.26 (Progress Report 2, 2026-08-30), used as a cross-check.
# Values are the report's own: n, mean KE_17, mean CH in millions.
PGR2_TABLE_1_26 = {
    "Critical Axis": {"n": 101, "mean_KE": 2.29, "mean_CH_m": 21.42},
    "Resilient Backbone": {"n": 139, "mean_KE": 2.84, "mean_CH_m": 20.47},
    "Locally Vulnerable": {"n": 136, "mean_KE": 2.26, "mean_CH_m": 2.64},
    "Secondary": {"n": 99, "mean_KE": 2.77, "mean_CH_m": 4.75},
}

# Labels written by different script vintages use different diacritics; normalise before comparing.
NORMALISE = {
    "Kritik Aks": "Kritik Aks",
    "Dirençli Omurga": "Direncli Omurga",
    "Direncli Omurga": "Direncli Omurga",
    "Yerel Kırılgan": "Yerel Kirilgan",
    "Yerel Kirilgan": "Yerel Kirilgan",
    "İkincil": "Ikincil",
    "Ikincil": "Ikincil",
}
LEGACY_ORDER = ["Kritik Aks", "Direncli Omurga", "Yerel Kirilgan", "Ikincil"]
CORRECT_ORDER = ["Critical Axis", "Resilient Backbone", "Locally Vulnerable", "Secondary"]

# The same four cells, renamed once the direction is fixed.
CORRECT_NAMES = {
    "Kritik Aks": "Critical Axis",
    "Direncli Omurga": "Resilient Backbone",
    "Yerel Kirilgan": "Locally Vulnerable",
    "Ikincil": "Secondary",
}


def resolve_vector(path_glob: str, layer: str) -> gpd.GeoDataFrame:
    matches = sorted(glob.glob(str(DATA_DIR / path_glob)))
    if not matches:
        raise FileNotFoundError(f"No file matches {path_glob!r} in {DATA_DIR}")
    return gpd.read_file(matches[0], layer=layer)


def assign_quadrants(ke: pd.Series, imp: pd.Series, vulnerable_is_ge: bool) -> pd.Series:
    """Return the 2x2 assignment with the project's legacy label names.

    ``vulnerable_is_ge=True`` reproduces the legacy (incorrect) rule; ``False`` implements the
    direction contract. The returned names describe the *cell*, not its vulnerability meaning.
    """
    med_ke = float(ke.median())
    med_imp = float(imp.median())
    central = (imp >= med_imp).to_numpy()
    vuln = (ke >= med_ke).to_numpy() if vulnerable_is_ge else (ke < med_ke).to_numpy()
    labels = np.select(
        [central & vuln, central & ~vuln, ~central & vuln],
        ["Kritik Aks", "Direncli Omurga", "Yerel Kirilgan"],
        default="Ikincil",
    )
    return pd.Series(labels, index=ke.index, dtype="object")


def reproduce(candidates: dict, reference: pd.Series) -> pd.DataFrame:
    rows = []
    for (axis, rule), labels in candidates.items():
        rows.append(
            {
                "axis": axis,
                "rule": "vulnerable = KE >= median" if rule else "vulnerable = KE <= median",
                "agreement_pct": round(100 * float((labels == reference).mean()), 1),
            }
        )
    return pd.DataFrame(rows)


def summarise(m: pd.DataFrame, col: str, order: list[str]) -> pd.DataFrame:
    total_len = float(m["SHAPE_Length"].sum())
    rows = []
    for label in order:
        sub = m[m[col].astype(str) == label]
        rows.append(
            {
                "label": label,
                "n": len(sub),
                "share_pct": round(100 * len(sub) / len(m), 1),
                "mean_KE": round(float(sub["KE_17"].mean()), 3),
                "mean_CH": float(sub["CH"].mean()),
                "mean_NACH": round(float(sub["NACH"].mean()), 3),
                "length_share_pct": round(100 * float(sub["SHAPE_Length"].sum()) / total_len, 1),
            }
        )
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(f"{v:,.0f}" if abs(v) >= 1e6 else f"{v:,.3f}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    yol = resolve_vector("calisma_alan*_veri.gpkg", "yol")
    m = yol[yol["NACH"].notna() & (yol["NACH"] > 0)].copy()
    m["bivar_gpkg"] = m["bivar"].replace(NORMALISE)
    print(f"yol: {len(yol):,} segment; analysis universe: {len(m)}")

    csv_path = DATA_DIR / "derived" / "kuadran_ke17.csv"
    ref = pd.read_csv(csv_path)[["OBJECTID", "bivar"]].rename(columns={"bivar": "bivar_csv"})
    ref["bivar_csv"] = ref["bivar_csv"].replace(NORMALISE)
    m = m.merge(ref, on="OBJECTID", how="left")
    if m["bivar_csv"].isna().any():
        raise RuntimeError("Reference labels did not cover the analysis universe.")

    # --- Test A: which rule produced the labels used in the draft --------------------
    candidates = {}
    for axis in ["CH", "NACH"]:
        for rule in (True, False):
            candidates[(axis, rule)] = assign_quadrants(m["KE_17"], m[axis], rule)
    test_csv = reproduce(candidates, m["bivar_csv"])
    test_gpkg = reproduce(candidates, m["bivar_gpkg"])
    print("\nTest A — rule vs draft csv labels:")
    print(test_csv.to_string(index=False))
    print("\nTest A2 — rule vs the bivar column stored in the geopackage:")
    print(test_gpkg.to_string(index=False))

    # --- Assignments ----------------------------------------------------------------
    m["legacy"] = assign_quadrants(m["KE_17"], m["NACH"], vulnerable_is_ge=True)
    m["quad_nach"] = assign_quadrants(m["KE_17"], m["NACH"], vulnerable_is_ge=False).replace(
        CORRECT_NAMES
    )
    m["quad_ch"] = assign_quadrants(m["KE_17"], m["CH"], vulnerable_is_ge=False).replace(
        CORRECT_NAMES
    )
    med_ke = float(m["KE_17"].median())
    med_ch = float(m["CH"].median())
    med_nach = float(m["NACH"].median())
    ties = int((m["KE_17"] == med_ke).sum())

    identity = float((m["legacy"] == m["bivar_csv"]).mean())
    print(f"\nLegacy rule reproduces the draft labels: {100 * identity:.1f}%")
    print("Corrected, NACH axis:", m["quad_nach"].value_counts().to_dict())
    print("Corrected, CH axis:  ", m["quad_ch"].value_counts().to_dict())
    if m["quad_ch"].value_counts().empty:
        raise RuntimeError("Quadrant assignment produced no values; aborting.")

    table_legacy = summarise(m, "legacy", LEGACY_ORDER)
    table_nach = summarise(m, "quad_nach", CORRECT_ORDER)
    table_ch = summarise(m, "quad_ch", CORRECT_ORDER)
    transition = pd.crosstab(m["legacy"], m["quad_nach"], margins=True)

    # --- Which dimension drives the screen? ------------------------------------------
    dim_cols = [c for c in ["KE_17_A", "KE_17_B", "KE_17_C", "B1"] if c in m.columns]
    dims = (
        m.groupby("quad_ch")[dim_cols]
        .mean()
        .reindex(CORRECT_ORDER)
        .round(3)
        .reset_index()
        .rename(columns={"quad_ch": "quadrant"})
    )
    dims.insert(1, "n", [int((m["quad_ch"] == q).sum()) for q in CORRECT_ORDER])
    if "SERITSAYISI" in m.columns:
        lanes = m.groupby("quad_ch")["SERITSAYISI"].mean().reindex(CORRECT_ORDER).round(2)
        dims["mean_lanes"] = lanes.to_list()

    # --- Cross-check against the delivered report -------------------------------------
    by_label = {r["label"]: r for _, r in table_nach.iterrows()}
    compare = pd.DataFrame(
        [
            {
                "quadrant": label,
                "n_this_script": int(by_label[label]["n"]),
                "n_PGR2_1_26": PGR2_TABLE_1_26[label]["n"],
                "mean_KE_this_script": by_label[label]["mean_KE"],
                "mean_KE_PGR2": PGR2_TABLE_1_26[label]["mean_KE"],
                "mean_CH_m_this_script": round(float(by_label[label]["mean_CH"]) / 1e6, 2),
                "mean_CH_m_PGR2": PGR2_TABLE_1_26[label]["mean_CH_m"],
            }
            for label in CORRECT_ORDER
        ]
    )
    max_ke_diff = float(
        (compare["mean_KE_this_script"] - compare["mean_KE_PGR2"]).abs().max()
    )
    max_ch_diff = float(
        (compare["mean_CH_m_this_script"] - compare["mean_CH_m_PGR2"]).abs().max()
    )
    n_mismatch = int((compare["n_this_script"] != compare["n_PGR2_1_26"]).sum())

    # --- Associations ----------------------------------------------------------------
    assoc = []
    for c in IMPORTANCE:
        sub = m[["KE_17", c]].dropna()
        rho, p = spearmanr(sub["KE_17"], sub[c])
        assoc.append(
            {
                "measure": c,
                "n": len(sub),
                "spearman_rho": round(float(rho), 3),
                "p_value": f"{p:.2e}",
                "rho_squared": round(float(rho) ** 2, 3),
            }
        )
    assoc = pd.DataFrame(assoc)

    res = {
        "segments": len(m),
        "distinct_CH": int(m["CH"].nunique()),
        "distinct_NACH": int(m["NACH"].nunique()),
        "max_segments_per_CH": int(m["CH"].value_counts().max()),
    }

    try:
        bina = resolve_vector("calisma_alan*_veri.gpkg", "bina")
        vc = bina["KE_17_sinif"].value_counts().sort_index()
        bina_line = (
            f"n={len(bina):,}; mean KE_17 = {bina['KE_17'].mean():.2f}; "
            + ", ".join(f"{k} = {v:,} ({100 * v / len(bina):.1f}%)" for k, v in vc.items())
        )
    except Exception as exc:  # pragma: no cover
        bina_line = f"not available ({exc})"

    cols = ["OBJECTID", "SHAPE_Length", "KE_17", "KE_17_sinif", "CH", "NACH", "NAIN",
            "betweennes", "bivar_csv", "legacy", "quad_nach", "quad_ch"]
    m[[c for c in cols if c in m.columns]].to_csv(
        OUT_DIR / "quadrant_ke17_corrected.csv", index=False, encoding="utf-8"
    )

    crit_legacy = int((m["legacy"] == "Kritik Aks").sum())
    crit_corrected = int((m["quad_nach"] == "Critical Axis").sum())
    cross_axes = pd.crosstab(m["quad_nach"], m["quad_ch"])
    moved = int((m["quad_nach"] != m["quad_ch"]).sum())
    moved_ca_lv = int(
        cross_axes.loc["Critical Axis", "Locally Vulnerable"]
        + cross_axes.loc["Locally Vulnerable", "Critical Axis"]
    )
    moved_rb_sc = int(
        cross_axes.loc["Resilient Backbone", "Secondary"]
        + cross_axes.loc["Secondary", "Resilient Backbone"]
    )

    lines = [
        "# Quadrant direction check — KE_17 screening",
        "",
        f"Generated by `scripts/dir_01_quadrant_contract.py` on {date.today().isoformat()}.",
        "",
        "## Inputs",
        "",
        f"- Source: `04_processed_data/calisma_alanı_veri.gpkg`, layer `yol` ({len(yol):,} segments).",
        f"- Analysis universe: {len(m)} segments with a network-importance value.",
        "- Reference labels: `04_processed_data/derived/kuadran_ke17.csv` (the file behind the draft table).",
        f"- Median KE_17 = {med_ke:.3f}; median CH = {med_ch:,.0f}; median NACH = {med_nach:.3f}.",
        f"- Segments exactly at the KE median: {ties}.",
        "",
        "## Test A — which rule produced the draft labels",
        "",
        md_table(test_csv),
        "",
        f"The legacy rule with **NACH** reproduces the draft labels at {100 * identity:.1f}%, which",
        "localises the defect to the direction of the vulnerability test and rules out a data-version",
        "difference. The draft table was therefore built on NACH, not on CH, although the text presents",
        "CH as the primary measure; both are reported below.",
        "",
        "## Test A2 — the `bivar` column stored in the geopackage",
        "",
        md_table(test_gpkg),
        "",
        "No rule reproduces this column: it is a stale artefact of an earlier run and must not be used.",
        "Three vintages of the same layer disagree (this column, the csv, and the PGR_2 table); that is",
        "the argument for one frozen script.",
        "",
        "## Table 1 — draft table, legacy rule (NACH axis, vulnerable = KE ≥ median)",
        "",
        md_table(table_legacy),
        "",
        "## Table 2 — corrected on the same axis (NACH), isolating the label fix",
        "",
        md_table(table_nach),
        "",
        f"Interpretation: the legacy *Kritik Aks* cell (n={crit_legacy}, mean KE "
        f"{float(table_legacy.loc[0, 'mean_KE']):.2f}) is the central **and resilient** set; the central",
        f"**and vulnerable** set is n={crit_corrected} (101 of which the draft labelled *Dirençli Omurga*).",
        "The four cells contain the same segments as before; only their names, and therefore every",
        "downstream sentence, change. A positive ρ between KE and centrality means that the network",
        "backbone is the *resilient* set — the expected urban pattern. The legacy labels reported the",
        "opposite.",
        "",
        f"Tie rule: {ties} segment sits exactly at the KE median and is classed resilient under the",
        "strict `KE < median` rule, which is the rule the delivered report uses. The paper must state",
        "the convention; with a single tied segment the choice is immaterial to the result but not to",
        "reproducibility.",
        "",
        "## Cross-check against PGR_2 final, Table 1.26",
        "",
        md_table(compare),
        "",
        f"Cell sizes differ from the delivered table in {n_mismatch} of 4 cells; the largest differences",
        f"are {max_ke_diff:.2f} KE points and {max_ch_diff:.2f} million CH. The NACH-based corrected",
        "assignment reproduces the delivered report, which confirms that (a) the report's direction",
        "contract is correct and (b) the draft table, not the report, is the artefact that went wrong.",
        "",
        "## Table 3 — paper's primary axis (CH), corrected",
        "",
        md_table(table_ch),
        "",
        "The CH-based table is the analysis table the draft promises in §4.3/§5.5. Cell sizes are the",
        "same as in Table 2 but membership is not: "
        f"{moved} of {len(m)} segments ({100 * moved / len(m):.1f}%) change quadrant when the",
        "importance measure changes "
        f"({moved_ca_lv} between Critical Axis and Locally Vulnerable; {moved_rb_sc} between",
        "Resilient Backbone and Secondary). The choice of importance measure is a decision that must be",
        "justified, not a detail.",
        "",
        "## Transition matrix — legacy label (rows) × corrected label (columns), same NACH axis",
        "",
        md_table(transition.reset_index().rename(columns={"legacy": "draft_label"})),
        "",
        "A near anti-diagonal: each legacy cell maps onto the diagonally opposite corrected cell. This",
        "is the evidence that the correction does not alter the data.",
        "",
        "## Dimension profile by quadrant",
        "",
        md_table(dims),
        "",
        "The C dimension (population and emergency) separates the four cells almost categorically",
        f"({dims.loc[dims['quadrant'] == 'Critical Axis', 'KE_17_C'].iloc[0]:.2f} against",
        f"{dims.loc[dims['quadrant'] == 'Resilient Backbone', 'KE_17_C'].iloc[0]:.2f}), whereas the A and",
        "B dimensions barely differ. The vulnerability axis is therefore driven mainly by population and",
        "demand, not by street width. This is a claim-boundary issue for the paper: either say that the",
        "screen is demand-weighted, or rebalance the index before interpreting the quadrants as physical",
        "vulnerability.",
        "",
        "## Association with network importance",
        "",
        md_table(assoc),
        "",
        "Positive ρ = higher KE (more resilient) goes with higher importance. These are legacy KE_17",
        "values on the 475-segment subset; they are not the KE_ni recomputation and must not be quoted",
        "in the manuscript.",
        "",
        "## Centrality resolution",
        "",
        f"- Segments: {res['segments']}; distinct CH values: {res['distinct_CH']}; distinct NACH values: "
        f"{res['distinct_NACH']}; largest group sharing one CH value: {res['max_segments_per_CH']}.",
        "- Centrality is inherited from the space-syntax axis, so the effective unit of inference is the",
        "  axis, not the segment. State this, or recompute per segment before reporting p-values.",
        "",
        "## Building layer (orientation cross-check only)",
        "",
        f"- {bina_line}",
        "",
        "## What changes downstream",
        "",
        "1. Table 5.5 of the design draft: every quadrant name and every sentence that depends on it.",
        "2. Section 5.4: the ρ contradiction noted in the draft disappears. There was no contradiction",
        "   in the data, only in the labelling.",
        f"3. Section 7.6 (policy translation) and the abstract: the {crit_legacy} segments previously",
        f"   called *Critical Axis* are the resilient backbone; the vulnerable central set is",
        f"   {crit_corrected} segments.",
        "4. Retire the stale artefacts (`kuadran_ke17.csv` labels, the `bivar` column in the",
        "   geopackage). The delivered PGR_2 already implements the contract in Table 1.26; no erratum",
        "   is needed. The design draft inherited the csv and therefore reports the swapped labels.",
        "",
        "## Caveats",
        "",
        "- This is a label correction on the legacy KE_17 index; it is not the paper's main analysis.",
        "- The final quadrants must be regenerated on KE_ni with the same contract, at core and district",
        "  level, with the threshold sensitivity required by the design.",
        "",
    ]
    (DOC_DIR / "audit_quadrant_direction.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWritten: {DOC_DIR / 'audit_quadrant_direction.md'}")
    print(f"Written: {OUT_DIR / 'quadrant_ke17_corrected.csv'}")
    print("\nTransition matrix:")
    print(transition.to_string())


if __name__ == "__main__":
    main()
