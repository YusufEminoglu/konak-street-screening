"""Rev2 W7 -- Decision robustness of priority lists across failure models (minimax regret).

Extends scripts/rev2/w6_regret.py (without modifying it) to include the empirically
calibrated failure model B_emp alongside W4's B_ke, B_haz, and B_mix.

Reads outputs/rev2/w4_curves.csv and outputs/rev2/w7_curves.csv (Scenario B,
district origins) and, for every budget k, destination (hospital, fire, combined)
and metric (cap, eff, disc), computes for each list:
  regret(model) = max_{l != L6_random} share_averted(l, model) - share_averted(list, model)
  max_regret    = max_{model in {B_ke, B_haz, B_mix, B_emp}} regret(model)
  mean_share    = mean_{model in {B_ke, B_haz, B_mix, B_emp}} share_averted(list, model)

The random list (L6_random) is reported for reference and excluded from the best set.
Also prints a sensitivity check substituting B_haz_mild for B_haz and B_emp_assessed for B_emp.

Outputs:
  - outputs/rev2/w7_regret.csv

Run with:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts/rev2/w7_regret.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

PAPER = Path(__file__).resolve().parents[2]
OUT_REV2 = PAPER / "outputs" / "rev2"

MODELS = ["B_ke", "B_haz", "B_mix", "B_emp"]
METRICS = {
    "cap": "averted_capped10km_loss_m_share_pct",
    "eff": "averted_eff_loss_pct_share_pct",
    "disc": "averted_disc_pop_share_pct",
}
SHORT = {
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


DESTINATIONS = ["hospital", "fire", "combined"]


def compute_regret(
    curves_df: pd.DataFrame,
    models: list[str] = MODELS,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Compute per-list regret table and flat combined-destination macro dict."""
    c = curves_df[
        (curves_df["scenario"] == "B_protection")
        & (curves_df["origin_scope"] == "district")
        & (curves_df["destination"].isin(DESTINATIONS))
        & (curves_df["failure_model"].isin(models))
    ].copy()

    present = sorted(c["failure_model"].unique().tolist())
    missing = [m for m in models if m not in present]
    if missing:
        raise ValueError(f"Missing failure models in combined curves: {missing} (present: {present})")

    rows: list[dict[str, Any]] = []
    flat: dict[str, int | float] = {}

    for (dest, k), g in c.groupby(["destination", "k"]):
        for mkey, col in METRICS.items():
            piv = g.pivot_table(index="list_name", columns="failure_model", values=col)[models]
            cand = piv.drop(index="L6_random", errors="ignore")
            best = cand.max(axis=0)
            reg = best - piv
            for ln in piv.index:
                r: dict[str, Any] = {
                    "destination": dest,
                    "k": int(k),
                    "metric": mkey,
                    "list": ln,
                    **{f"share_{m}": float(piv.loc[ln, m]) for m in models},
                    **{f"regret_{m}": float(reg.loc[ln, m]) for m in models},
                    "max_regret": float(reg.loc[ln].max()),
                    "mean_share": float(piv.loc[ln].mean()),
                }
                rows.append(r)
            mr = reg.drop(index="L6_random", errors="ignore").max(axis=1)
            winner = str(mr.idxmin())
            if dest == "combined":
                pre = f"regret_{mkey}_k{int(k)}"
                flat[f"{pre}_minimax_list_{SHORT[winner]}"] = 1
                flat[f"{pre}_minimax_max_regret_pp"] = round(float(mr.loc[winner]), 6)
                for ln in piv.index:
                    s = SHORT[str(ln)]
                    flat[f"{pre}_{s}_max_regret_pp"] = round(float(reg.loc[ln].max()), 6)
                    flat[f"{pre}_{s}_mean_share_pct"] = round(float(piv.loc[ln].mean()), 6)

    df = pd.DataFrame(rows)
    return df, flat


def load_w4_w7_curves() -> pd.DataFrame:
    c4 = pd.read_csv(OUT_REV2 / "w4_curves.csv")
    c7 = pd.read_csv(OUT_REV2 / "w7_curves.csv")
    assert list(c4.columns) == list(c7.columns), "w4_curves.csv and w7_curves.csv columns differ"
    return pd.concat([c4, c7], ignore_index=True)


def main() -> None:
    comb = load_w4_w7_curves()
    df, _flat = compute_regret(comb, MODELS)
    out_csv = OUT_REV2 / "w7_regret.csv"
    df.to_csv(out_csv, index=False, float_format="%.6f", encoding="utf-8")
    print(f"Wrote {out_csv} ({len(df)} rows)")

    sel = df[(df["destination"] == "combined") & (df["metric"] == "cap")]
    print("\n=== Max Regret (pp) across {B_ke, B_haz, B_mix, B_emp} -- Combined, Capped-10km ===")
    print(sel.pivot_table(index="list", columns="k", values="max_regret").round(2))
    print("\n=== Mean Share Averted (%) across {B_ke, B_haz, B_mix, B_emp} -- Combined, Capped-10km ===")
    print(sel.pivot_table(index="list", columns="k", values="mean_share").round(2))
    for k in sorted(sel["k"].unique()):
        s = sel[(sel["k"] == k) & (sel["list"] != "L6_random")].sort_values("max_regret")
        print(f"  k={k:4d} minimax winner: {s.iloc[0]['list']} (max_regret={s.iloc[0]['max_regret']:.2f} pp, "
              f"runner-up: {s.iloc[1]['list']} {s.iloc[1]['max_regret']:.2f} pp)")

    # Sensitivity check: replacing B_haz with B_haz_mild (and optionally B_emp_assessed)
    avail = set(comb["failure_model"].unique())
    for label, mset in [
        ("Mild hazard {B_ke, B_haz_mild, B_mix, B_emp}", ["B_ke", "B_haz_mild", "B_mix", "B_emp"]),
        ("Assessed emp {B_ke, B_haz, B_mix, B_emp_assessed}", ["B_ke", "B_haz", "B_mix", "B_emp_assessed"]),
    ]:
        if all(m in avail for m in mset):
            dfs, _ = compute_regret(comb, mset)
            ss = dfs[(dfs["destination"] == "combined") & (dfs["metric"] == "cap") & (dfs["k"] == 500) & (dfs["list"] != "L6_random")].sort_values("max_regret")
            print(f"\nSensitivity k=500 [{label}]:")
            for r in ss.head(4).itertuples(index=False):
                print(f"  {r.list:18s}: max_regret={r.max_regret:5.2f} pp, mean_share={r.mean_share:5.2f}%")


if __name__ == "__main__":
    main()
