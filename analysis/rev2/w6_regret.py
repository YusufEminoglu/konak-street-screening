"""Rev2 W6 -- decision robustness of priority lists across failure models (minimax regret).

Reads outputs/rev2/w4_curves.csv (Scenario B, district origins) and, for every budget k,
destination and metric, computes for each list the regret = (best list share averted) -
(list share averted) under each failure model (B_ke, B_haz, B_mix), then the maximum
regret across models and the mean share averted across models. The random list is
reported for reference but excluded from the "best" set.

Outputs: outputs/rev2/w6_regret.csv, outputs/rev2/r2w6_results.json (flat keys).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PAPER = Path(__file__).resolve().parents[2]
OUT = PAPER / "outputs" / "rev2"
MODELS = ["B_ke", "B_haz", "B_mix"]
METRICS = {"cap": "averted_capped10km_loss_m_share_pct",
           "eff": "averted_eff_loss_pct_share_pct",
           "disc": "averted_disc_pop_share_pct"}
SHORT = {"L1_twoaxis": "l1", "L2_composite": "l2", "L3_centrality": "l3", "L4_vuln": "l4",
         "L5_robust9": "l5r", "L5_tier5_8": "l5t", "L6_random": "l6", "L7_haz_ca": "l7",
         "L8_threeaxis_comp": "l8", "L9_consensus_ca": "l9"}


def main() -> None:
    c = pd.read_csv(OUT / "w4_curves.csv")
    c = c[(c.scenario == "B_protection") & (c.origin_scope == "district")
          & c.failure_model.isin(MODELS)]
    rows, flat = [], {}
    for (dest, k), g in c.groupby(["destination", "k"]):
        for mkey, col in METRICS.items():
            piv = g.pivot_table(index="list_name", columns="failure_model", values=col)[MODELS]
            cand = piv.drop(index="L6_random", errors="ignore")
            best = cand.max(axis=0)
            reg = best - piv
            for ln in piv.index:
                r = {"destination": dest, "k": int(k), "metric": mkey, "list": ln,
                     **{f"share_{m}": float(piv.loc[ln, m]) for m in MODELS},
                     **{f"regret_{m}": float(reg.loc[ln, m]) for m in MODELS},
                     "max_regret": float(reg.loc[ln].max()),
                     "mean_share": float(piv.loc[ln].mean())}
                rows.append(r)
            mr = reg.drop(index="L6_random", errors="ignore").max(axis=1)
            winner = mr.idxmin()
            if dest == "combined":
                pre = f"{mkey}_k{int(k)}"
                flat[f"{pre}_minimax_list_{SHORT[winner]}"] = 1
                for ln in piv.index:
                    s = SHORT[ln]
                    flat[f"{pre}_{s}_max_regret_pp"] = round(float(reg.loc[ln].max()), 6)
                    flat[f"{pre}_{s}_mean_share_pct"] = round(float(piv.loc[ln].mean()), 6)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "w6_regret.csv", index=False, float_format="%.6f")
    (OUT / "r2w6_results.json").write_text(json.dumps(flat, indent=1, sort_keys=True), encoding="utf-8")
    sel = df[(df.destination == "combined") & (df.metric == "cap")]
    print(sel.pivot_table(index="list", columns="k", values="max_regret").round(2))
    print(sel.pivot_table(index="list", columns="k", values="mean_share").round(2))
    for k in sorted(sel.k.unique()):
        s = sel[(sel.k == k) & (sel.list != "L6_random")].sort_values("max_regret")
        print(k, "minimax:", s.iloc[0]["list"], round(s.iloc[0]["max_regret"], 2))


if __name__ == "__main__":
    main()
