"""Write sections/floats/tab_regret.tex (rev2) from the flat rev2 result files.

Every cell is an \\R{} macro; the script checks that each referenced key exists in the
flat JSON it points to, so a missing number fails here and not silently in the PDF.
Usage: python make_tab_regret.py ../../outputs/rev2
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RDIR = Path(sys.argv[1] if len(sys.argv) > 1 else "../../outputs/rev2")
J = {p: json.loads((RDIR / f"{p}_results.json").read_text(encoding="utf-8")) for p in ("r2w4a", "r2w7", "r2w9")}

# (label, key stem in r2w9, fallback source for per-model shares)
ROWS = [
    ("Angular: $\\mathrm{NAIN}_{400}$", "c_nain400", "r2w9"),
    ("Angular + ground: \\NACH{800}", "g_nach800", "r2w9"),
    ("Angular + ground: \\NACH{n}", "g_nachn", "r2w9"),
    ("Angular: \\NACH{800} (L3)", "c_nach800", "r2w9"),
    ("Three-axis composite (L8)", "l8", "r2w9"),
    ("Vulnerability only (L4)", "l4", "w4w7"),
    ("Composite (L2)", "l2", "r2w9"),
    ("Two-axis (L1)", "l1", "r2w9"),
    ("Density: betweenness$_{800}$", "c_betw800", "r2w9"),
    ("Robust CA, $n_{12}\\ge 9$ (L5)", "l5r", "w4w7"),
    ("Random (L6, mean)", "l6", "r2w9"),
]
MODELS = ["b_ke", "b_haz", "b_mix", "b_emp"]


def ref(src: str, key: str) -> str:
    if key not in J[src]:
        raise KeyError(f"{src}:{key}")
    return f"\\R{{{src}:{key}}}"


def share(stem: str, src: str, model: str) -> str:
    key = f"{model}_comb_k500_{stem}_cap_pct"
    if src == "r2w9" and key in J["r2w9"]:
        return ref("r2w9", key)
    for s in ("r2w4a", "r2w7", "r2w9"):
        if key in J[s]:
            return ref(s, key)
    raise KeyError(key)


lines = [
    "\\begin{table}[!htbp]",
    "\\centering\\small\\setlength{\\tabcolsep}{4pt}",
    "\\caption{Share of the expected loss of access to hospitals and fire stations averted by protecting $k=500$ streets "
    "(4.2\\% of the network; capped distance, \\%) under the four failure models, and maximum regret across the models "
    "(percentage points) at $k=500$ and $k=1\\,177$, computed over all 25 lists tested. Selected lists; lower regret is more robust.}",
    "\\label{tab:regret}",
    "\\begin{tabular}{@{}lrrrrrr@{}}",
    "\\toprule",
    " & \\multicolumn{4}{c}{Share averted, $k=500$ (\\%)} & \\multicolumn{2}{c}{Max.\\ regret (pp)} \\\\",
    "\\cmidrule(lr){2-5}\\cmidrule(l){6-7}",
    "List & Index & Ground & Mixed & Empirical & $k=500$ & $k=1\\,177$ \\\\",
    "\\midrule",
]
for label, stem, src in ROWS:
    cells = [share(stem, src, m) for m in MODELS]
    r500 = ref("r2w9", f"regret_k500_{stem}_max_regret_pp")
    k1177 = f"regret_k1177_{stem}_max_regret_pp"
    r1177 = ref("r2w9", k1177) if k1177 in J["r2w9"] else "--"
    lines.append(f"{label} & " + " & ".join(cells) + f" & {r500} & {r1177} \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
out = Path("sections/floats/tab_regret.tex")
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {out}")
