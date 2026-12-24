"""Flatten the W11/W12 checks into r2w11_results.json (macros of the manuscript)."""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "outputs" / "rev2"; S = dict(B_ke="ke", B_haz="haz", B_mix="mix", B_emp="emp"); out = {}
def put(t, lst, vals): out[f"{t}_{lst}_min_pct"], out[f"{t}_{lst}_max_pct"] = min(vals), max(vals)
for t in ("transfer", "length", "nearfac", "facility"):
    d = json.loads((R / f"w11_{t}.json").read_text(encoding="utf-8")); ms = [m for m in S if m in d]
    for l in d[ms[0]]: put(t, l, [d[m][l]["mean"] for m in ms])
    if t == "transfer":
        put("cross", "hospital_list_on_fire", [d[m]["built_hospital"]["fire"] for m in ms]); put("cross", "fire_list_on_hospital", [d[m]["built_fire"]["hospital"] for m in ms])
        for s in ("fire", "hospital"): put("cross", f"twoaxis_on_{s}", [d[m]["twoaxis"][s] for m in ms])
    if t == "facility":
        put("facility_each", "closure", [v for m in ms for k, v in d[m]["closure"].items() if k != "mean"]); put("facility_each", "nain400", [v for m in ms for k, v in d[m]["nain400"].items() if k != "mean"]); put("facility_each", "twoaxis", [v for m in ms for k, v in d[m]["twoaxis"].items() if k != "mean"])
for st in ("base", "cluster", "rate20"):
    d = json.loads((R / f"w12_{st}.json").read_text()); put(f"dam_{st}", "damaged", [d[m]["damaged"] for m in S])
out["nearfac_n"] = json.loads((R / "w11_nearfac.json").read_text())["n_near"]
(R / "r2w11_results.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: round(v, 1) for k, v in out.items()}))
