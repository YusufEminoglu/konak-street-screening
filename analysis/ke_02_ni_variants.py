"""KE_ni variants — what can actually be computed without the network-derived indicators.

Why this script exists
----------------------
The design draft proposes KE_ni on "14 common indicators" (A2, A3, A4, A5, A7, B1-B6, C1, C5, C6),
assuming that dropping C2/C3 (traffic and pedestrian density) leaves a usable population/emergency
dimension. At *building* level that holds: the building layer carries C1, C5 and C6.

At *street-segment* level it does not. The road layer carries only C2 and C3, so the road C dimension
of KE_17 is by construction 100% network-derived (verified: max |recomputed - stored| = 0.0). Dropping
C2/C3 therefore empties the C dimension for streets.

This script computes three definitions side by side and reports what the choice does to the association
with network importance and to the 2x2 screen:

  V0  KE_17 (delivered)                A + B(B1-B9) + C(C2,C3)
  V1  KE_ni A+B                        A + B(B1-B6), dimension weights renormalised over A and B
  V2  KE_ni A+B+C1                     V1 plus C1 proxied from adjacent buildings (30 m buffer)

Building-level values are reported as well, since the building layer does support the full 14.

Outputs: ``../docs/audit_ke_ni_variants.md`` and ``../outputs/ke_ni_variants.csv``.
"""

from __future__ import annotations

import glob
import json
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from shapely import STRtree

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "04_processed_data"
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
DOC_DIR = Path(__file__).resolve().parents[1] / "docs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DIM_A = ["A2", "A3", "A4", "A5", "A7"]
DIM_B17 = ["B1", "B2", "B3", "B4", "B5", "B6", "B9"]
DIM_B_NI = ["B1", "B2", "B3", "B4", "B5", "B6"]
DIM_C17 = ["C1", "C2", "C3", "C5", "C6"]
DIM_C_NI = ["C1", "C5", "C6"]


def load_weights() -> tuple[dict, dict]:
    path = DATA_DIR / "derived" / "nihai_agirliklar_17.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["AHP"], payload["BWM"]


def resolve(path_glob: str) -> str:
    matches = sorted(glob.glob(str(DATA_DIR / path_glob)))
    if not matches:
        raise FileNotFoundError(path_glob)
    return matches[0]


def weighted_mean(df: pd.DataFrame, cols: list[str], weights: dict) -> pd.Series:
    """Weighted mean over the columns that exist, renormalising inside the set."""
    present = [c for c in cols if c in df.columns]
    if not present:
        raise ValueError(f"none of {cols} present")
    total = sum(weights[c] for c in present)
    acc = sum(df[c].astype(float) * weights[c] / total for c in present)
    return acc


def dimension_composite(df: pd.DataFrame, dims: dict[str, pd.Series], ahp: dict) -> pd.Series:
    """AHP-weighted composite over the dimensions available (renormalising over those)."""
    total = sum(ahp[d] for d in dims)
    return sum(series * ahp[d] / total for d, series in dims.items())


def buffer_mean_class(
    roads: gpd.GeoDataFrame, source: gpd.GeoDataFrame, column: str, radius: float = 30.0
) -> pd.Series:
    """Mean class value of source features within ``radius`` of each road geometry."""
    geoms = source.geometry.values
    values = source[column].astype(float).values
    tree = STRtree(geoms)
    out = np.full(len(roads), np.nan)
    for i, geom in enumerate(roads.geometry.values):
        if geom is None or geom.is_empty:
            continue
        hits = tree.query(geom.buffer(radius))
        vals = values[hits]
        vals = vals[~np.isnan(vals)]
        if len(vals):
            out[i] = float(vals.mean())
    return pd.Series(out, index=roads.index)


def quadrants(ke: pd.Series, importance: pd.Series) -> pd.Series:
    med_ke = float(ke.median())
    med_imp = float(importance.median())
    central = (importance >= med_imp).to_numpy()
    vuln = (ke < med_ke).to_numpy()
    return pd.Series(
        np.select(
            [central & vuln, central & ~vuln, ~central & vuln],
            ["Critical Axis", "Resilient Backbone", "Locally Vulnerable"],
            default="Secondary",
        ),
        index=ke.index,
        dtype="object",
    )


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(f"{v:,.2f}" if abs(v) < 1e5 else f"{v:,.0f}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    ahp, bwm = load_weights()
    path = resolve("calisma_alan*_veri.gpkg")
    bina = gpd.read_file(path, layer="bina")
    yol = gpd.read_file(path, layer="yol")
    print(f"bina {len(bina):,}; yol {len(yol):,}")

    # --- Building level -------------------------------------------------------------
    bina["A_ni"] = weighted_mean(bina, DIM_A, bwm)
    bina["B_ni"] = weighted_mean(bina, DIM_B_NI, bwm)
    bina["C_ni"] = weighted_mean(bina, DIM_C_NI, bwm)
    bina["KE_ni"] = dimension_composite(
        bina, {"A": bina["A_ni"], "B": bina["B_ni"], "C": bina["C_ni"]}, ahp
    )
    print(
        "bina KE_17 vs KE_ni: rho = %.3f; mean %.3f vs %.3f"
        % (
            spearmanr(bina["KE_17"], bina["KE_ni"]).statistic,
            bina["KE_17"].mean(),
            bina["KE_ni"].mean(),
        )
    )

    # --- Road level -----------------------------------------------------------------
    yol["A_ni"] = yol["KE_17_A"]  # A set unchanged, so the delivered buffer mean is reused
    yol["B_ni"] = weighted_mean(yol, DIM_B_NI, bwm)
    yol["C1_adj"] = buffer_mean_class(yol, bina, "C1")

    yol["KE_ni_AB"] = dimension_composite(yol, {"A": yol["A_ni"], "B": yol["B_ni"]}, ahp)
    yol["KE_ni_ABC1"] = dimension_composite(
        yol, {"A": yol["A_ni"], "B": yol["B_ni"], "C": yol["C1_adj"]}, ahp
    )

    # --- Association with importance (475-segment subset) ----------------------------
    m = yol[yol["NACH"].notna() & (yol["NACH"] > 0)].copy()
    variants = {
        "V0 KE_17 (A+B+C2/C3)": "KE_17",
        "V1 KE_ni A+B": "KE_ni_AB",
        "V2 KE_ni A+B+C1": "KE_ni_ABC1",
    }
    rows = []
    for label, col in variants.items():
        for measure in ["CH", "NACH", "NAIN", "betweennes"]:
            sub = m[[col, measure]].dropna()
            rho, p = spearmanr(sub[col], sub[measure])
            rows.append(
                {
                    "variant": label,
                    "measure": measure,
                    "n": len(sub),
                    "rho": round(float(rho), 3),
                    "p": f"{p:.1e}",
                }
            )
    assoc = pd.DataFrame(rows).pivot(index="measure", columns="variant", values="rho")
    assoc = assoc.reset_index()

    # --- Quadrant counts and dimension profile --------------------------------------
    qrows = []
    prof_rows = []
    for label, col in variants.items():
        m["quad"] = quadrants(m[col], m["NACH"])
        counts = m["quad"].value_counts()
        qrows.append(
            {
                "variant": label,
                "Critical Axis": int(counts.get("Critical Axis", 0)),
                "Resilient Backbone": int(counts.get("Resilient Backbone", 0)),
                "Locally Vulnerable": int(counts.get("Locally Vulnerable", 0)),
                "Secondary": int(counts.get("Secondary", 0)),
                "median": round(float(m[col].median()), 3),
            }
        )
        prof = (
            m.groupby("quad")[["A_ni", "B_ni", "C1_adj"]]
            .mean()
            .reindex(["Critical Axis", "Resilient Backbone", "Locally Vulnerable", "Secondary"])
            .round(2)
            .reset_index()
            .rename(columns={"quad": "quadrant"})
        )
        prof.insert(0, "variant", label)
        prof_rows.append(prof)
        m[f"quad_{col}"] = m["quad"]
    quad_table = pd.DataFrame(qrows)
    profile = pd.concat(prof_rows, ignore_index=True)

    # --- Distributions ---------------------------------------------------------------
    dist = pd.DataFrame(
        {
            "variant": list(variants),
            "min": [round(float(m[c].min()), 3) for c in variants.values()],
            "median": [round(float(m[c].median()), 3) for c in variants.values()],
            "mean": [round(float(m[c].mean()), 3) for c in variants.values()],
            "max": [round(float(m[c].max()), 3) for c in variants.values()],
            "sd": [round(float(m[c].std()), 3) for c in variants.values()],
        }
    )

    out_cols = ["OBJECTID", "KE_17", "A_ni", "B_ni", "C1_adj", "KE_ni_AB", "KE_ni_ABC1",
                "NACH", "CH", "quad_KE_17", "quad_KE_ni_AB", "quad_KE_ni_ABC1"]
    m[[c for c in out_cols if c in m.columns]].to_csv(
        OUT_DIR / "ke_ni_variants.csv", index=False, encoding="utf-8"
    )

    lines = [
        "# KE_ni variants — feasibility and consequences",
        "",
        f"Generated by `scripts/ke_02_ni_variants.py` on {date.today().isoformat()}.",
        "",
        "## The constraint",
        "",
        "The road layer carries only B1–B9, C2 and C3. The C dimension of the delivered KE_17 for",
        "streets is therefore exactly C2 + C3 (verified: max |recomputed − stored| = 0.0), i.e. 100%",
        "network-derived. The 14 common indicators of the design draft exist at building level only:",
        "dropping C2/C3 leaves streets with no population or emergency dimension.",
        "",
        "## Definitions compared",
        "",
        "- **V0** delivered KE_17: A + B(B1–B9) + C(C2, C3).",
        "- **V1** KE_ni A+B: A + B(B1–B6), AHP weights renormalised over the two available dimensions.",
        "- **V2** KE_ni A+B+C1: V1 plus C1 proxied by the mean C1 class of buildings within 30 m.",
        "",
        "## Distributions (475 segments with centrality)",
        "",
        md_table(dist),
        "",
        "## Association with network importance",
        "",
        md_table(assoc),
        "",
        "The key comparison is the first column: if ρ falls sharply from V0 to V1, the delivered",
        "association is structurally inflated by C2/C3, as the design draft suspected.",
        "",
        "## Quadrants under each definition (NACH axis, KE < median = vulnerable)",
        "",
        md_table(quad_table),
        "",
        "## Dimension profile by quadrant",
        "",
        md_table(profile),
        "",
        "## Reading",
        "",
        "- V0's separation is driven by the C dimension, which for streets is C2/C3 only.",
        "- V1 removes the contamination but also removes demand from the street index; the screen",
        "  becomes a physical-vulnerability × importance screen.",
        "- V2 restores a demand proxy at the cost of a new aggregation step (adjacent-building C1),",
        "  which must be documented as a paper-side construct, not as a project indicator.",
        "",
        "## Decision needed (B02)",
        "",
        "Lock one of V0 / V1 / V2 as the main index before any result is written. V0 cannot be presented",
        "as network-independent. V1 is the most defensible but changes the claim to physical",
        "vulnerability. V2 keeps a demand dimension but adds a derived proxy.",
        "",
    ]
    (DOC_DIR / "audit_ke_ni_variants.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nAssociation (rho):")
    print(assoc.to_string(index=False))
    print("\nQuadrants:")
    print(quad_table.to_string(index=False))
    print(f"\nWritten: {DOC_DIR / 'audit_ke_ni_variants.md'}")


if __name__ == "__main__":
    main()
