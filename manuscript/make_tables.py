"""Write LaTeX tables into generated/tables/ from the CSV outputs.  Usage: python make_tables.py <results_dir> <out_dir>"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

R = Path(sys.argv[1])
O = Path(sys.argv[2]) / "tables"
O.mkdir(parents=True, exist_ok=True)


def rd(name):
    with (R / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f(x, d=3):
    if x in ("", None):
        return "--"
    return f"{float(x):.{d}f}"


def n(x):
    return f"{int(round(float(x))):,}"


def esc(s):
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def write(name, body):
    (O / name).write_text(body, encoding="utf-8")


# ---------------------------------------------------------------- Table 1: indicators
DEFS = {
    "A2": ("Building coverage ratio (TAKS) in 100 m cells", "Footprints and parcel proxy", "Formula-based derivation"),
    "A3": ("Number of storeys above ground", "Municipal building inventory", "Direct (inventory)"),
    "A4": ("Building order (none, island, detached, block, attached)", "Footprint adjacency", "Formula-based derivation"),
    "A5": ("Setback of the building from the street", "Footprints and street geometry (200 m search)", "Formula-based derivation"),
    "A7": ("Construction period", "Registry, insurance records, block mode (three tiers)", "External database or estimate"),
    "B1": ("Carriageway width", "Lanes $\\times$ 3.5 m plus assumed pavement (0.875 m per lane)", "Assumption-based"),
    "B2": ("Pavement width", "0.25 $\\times$ lanes $\\times$ 3.5 m (collinear with B1)", "Assumption-based"),
    "B3": ("Road type (hierarchy)", "Road-type attribute; class mapping proposed", "Draft mapping"),
    "B4": ("Segment length", "Street geometry", "Direct (geometry)"),
    "B5": ("Net slope along the segment", "5 m DEM, $|Z_{start}-Z_{end}|/L$", "DEM-derived"),
    "B6": ("Pavement surface class", "Road attribute; class mapping proposed", "Draft mapping"),
    "C1": ("Building population", "Registry dwelling units $\\times$ 2.2 persons", "Model-derived, assumption"),
    "C5": ("Network distance to the nearest assembly area", "Designated assembly areas, street network", "Derived"),
    "C6": ("Assembly-area capacity per person (1\\,500 m radius)", "Assembly-area polygons, population", "Derived, assumption"),
}
rows = []
for r in rd("ph1_indicator_provenance.csv"):
    d = DEFS[r["indicator"]]
    rows.append(f"{r['indicator']} & {r['dimension']} & {d[0]} & {d[1]} & {d[2]} & {float(r['share_missing_pct']):.1f} & {float(r['bwm_weight_renormalised_in_dimension']):.3f} \\\\")
body = r"""\begin{table}[!ht]
\centering\scriptsize\setlength{\tabcolsep}{3pt}
\caption{Physical and contextual indicator set and dimension weights for $\mathrm{KE}_{ni}$.}
\label{tab:indicators}
\begin{tabularx}{\textwidth}{@{}l c >{\raggedright\arraybackslash}X >{\raggedright\arraybackslash}X >{\raggedright\arraybackslash}p{2.6cm} r r@{}}
\toprule
Ind. & Dim. & Description & Derivation and source & Provenance class & Missing (\%) & Weight \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabularx}
\end{table}
"""
write("table_01_indicators.tex", body)

# ---------------------------------------------------------------- Table 2: KE statistics
stats = rd("ph1_ke_stats.csv")
cls = {(r["layer"], r["level"], r["ke_class"]): r for r in rd("ph1_class_shares.csv")}
lines = []
for r in stats:
    lay, lvl = r["layer"], r["level"]
    hv = float(cls[(lay, lvl, "very_high")]["share_pct"]) + float(cls[(lay, lvl, "high")]["share_pct"])
    med = float(cls[(lay, lvl, "medium")]["share_pct"])
    lo = float(cls[(lay, lvl, "low")]["share_pct"]) + float(cls[(lay, lvl, "very_low")]["share_pct"])
    cdim = f(r["C_ni_mean"], 2) if r["C_ni_mean"] else "--"
    lines.append(f"{lay.capitalize()} & {lvl} & {n(r['n'])} & {f(r['median'],2)} & {f(r['mean'],2)} ({f(r['sd'],2)}) & {f(r['p25'],2)}--{f(r['p75'],2)} & {f(r['A_ni_mean'],2)} & {f(r['B_ni_mean'],2)} & {cdim} & {hv:.1f} / {med:.1f} / {lo:.1f} \\\\")
body = r"""\begin{table}[!ht]
\centering\scriptsize\setlength{\tabcolsep}{2.5pt}
\caption{Distribution of $\mathrm{KE}_{ni}$ and vulnerability classes by study area level.}
\label{tab:ke_stats}
\begin{tabularx}{\textwidth}{@{}l l r r r c r r r c@{}}
\toprule
Layer & Level & $n$ & Median & Mean (SD) & P25--P75 & A & B & C & High / medium / low (\%) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabularx}
\end{table}
"""
write("table_02_ke_stats.tex", body)

# ---------------------------------------------------------------- Table 3: quadrants
q = rd("ph2_quadrant_summary.csv")
lines = []
for grp in ("district", "core", "belt"):
    sub = [r for r in q if r["group"] == grp]
    first = True
    for r in sub:
        if r["quadrant"] == "(medians)":
            continue
        g = f"\\multirow{{4}}{{*}}{{{grp.capitalize()}}}" if first else ""
        first = False
        lines.append(f"{g} & {r['quadrant']} & {n(r['n'])} ({float(r['share_pct']):.1f}) & {float(r['length_km']):,.1f} ({float(r['length_share_pct']):.1f}) & {f(r['mean_KE_ni'],2)} & {f(r['mean_nach_800'],2)} \\\\")
    lines.append("\\midrule" if grp != "belt" else "")
med = [r for r in q if r["quadrant"] == "(medians)" and r["group"] == "district"][0]
body = r"""\begin{table}[!ht]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Two-axis quadrant screening results for street segments by study area level.}
\label{tab:quadrants}
\begin{tabularx}{\textwidth}{@{}l l r r r r@{}}
\toprule
Group & Class & Segments (\%) & Length, km (\%) & Mean $\mathrm{KE}_{ni}$ & Mean \NACH{800} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabularx}
\end{table}
"""
write("table_03_quadrants.tex", body)

# ---------------------------------------------------------------- Table 4: sensitivity
ws = rd("ph2_weight_scenarios.csv")
mc = rd("ph2_weight_mc_summary.csv")
st = rd("ph2_quadrant_stability.csv")
NAMES = {"baseline": "Baseline", "equal_weights": "Equal dimension and indicator weights", "bwm_only_dim_equal": "BWM indicator weights, equal dimension weights",
         "ahp_only_indicator_equal": "AHP dimension weights, equal indicator weights", "critic": "CRITIC data-driven weights", "legacy_null_as_1": "Legacy rule: missing values as class 1",
         "experts_cr_lt_010": "Experts with CR $<$ 0.10 only ($n = " + str(json.loads((R / "ph2_results.json").read_text(encoding="utf-8")).get("wt_experts_cr_lt_010_n_experts", "?")) + "$)"}
a = []
for r in ws:
    a.append(f"{NAMES.get(r['scenario'], esc(r['scenario']))} & {f(r['kendall_tau'])} & {f(r['topk500'],2)} & {n(r['critical_axis_n'])} & {float(r['critical_axis_retained_share'])*100:.1f} \\\\")
for r in mc:
    a.append(f"Monte Carlo, Dirichlet $\\alpha={int(float(r['alpha']))}$ (mean; 5th percentile of $\\tau_b$) & {f(r['tau_mean'])} ({f(r['tau_p05'])}) & {f(r['top500_mean'],2)} & {float(r['critical_axis_n_mean']):,.0f} & {float(r['ca_p80_share'])*100:.1f}$^{{\\dagger}}$ \\\\")
LAB = {"nach_400": "\\NACH{400}", "nain_400": "NAIN$_{400}$", "nain_800": "NAIN$_{800}$", "nach_n": "NACH (global sample)", "nain_n": "NAIN (global sample)",
       "betweenness_400": "Betweenness$_{400}$", "betweenness_800": "Betweenness$_{800}$", "harmonic_400": "Harmonic closeness$_{400}$", "harmonic_800": "Harmonic closeness$_{800}$",
       "gravity_bina_800": "Gravity (buildings)$_{800}$", "reach_bina_800": "Reach (buildings)$_{800}$", "tercile": "Tercile scheme", "p60": "Percentile scheme, 40th and 60th", "p75": "Percentile scheme, 25th and 75th"}
b = []
for r in st:
    kap = f(r['cohen_kappa_4class'], 2) if r["cohen_kappa_4class"] else "--"
    b.append(f"{LAB.get(r['scheme'], esc(r['scheme']))} & {n(r['critical_axis_n'])} & {f(r['jaccard_critical_axis'],2)} & {float(r['share_of_baseline_critical_axis_retained'])*100:.1f} & {kap} \\\\")
body = r"""\begin{table}[!ht]
\centering\footnotesize
\caption{Sensitivity and stability of street ranking under weight perturbations and alternative centrality measures.}
\label{tab:sensitivity}
\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X r r r r@{}}
\toprule
\multicolumn{5}{@{}l}{\textit{Panel A. Weight scenarios}} \\
 & $\tau_b$ & Top-500 & Critical Axis & Retained (\%) \\
\midrule
""" + "\n".join(a) + r"""
\midrule
\multicolumn{5}{@{}l}{\textit{Panel B. Centrality measure and threshold scheme}} \\
 & Critical Axis & Jaccard & Retained (\%) & $\kappa$ \\
\midrule
""" + "\n".join(b) + r"""
\bottomrule
\end{tabularx}
\end{table}
"""
write("table_04_sensitivity.tex", body)

# ---------------------------------------------------------------- Table 6: related work (static)
prior = [
    ("Zhao et al.~\\cite{zhao2024bayesian}", "Bayesian-network framework: link failure probability times consequence for connectivity", "Probabilistic, needs fragility and hazard inputs; no expert index, no configurational axis, no two-axis screening"),
    ("Argyroudis et al.~\\cite{argyroudis2015systemic}", "Systemic risk of road networks with interaction of the built environment", "Simulation; no index and no centrality axis"),
    ("Toma-Danila et al.~\\cite{tomadanila2020network}", "Open GIS toolbox, segment damage probability, Monte Carlo", "Tool and simulation; no index"),
    ("Zhang et al.~\\cite{zhang2024integrated}", "Integrated seismic assessment of buildings and roads (physical and topological)", "Simulation; no index"),
    ("Byun and D'Ayala~\\cite{byun2022urban}", "Resilience mapping of the Istanbul network with debris", "Bayesian network; Turkish context; no index"),
    ("Chu et al.~\\cite{chu2023multi}", "Multi-index assessment of debris-induced road blockage risk", "Blockage model; no centrality axis"),
    ("El-Maissi et al.~\\cite{elmaissi2023integrated}", "Integrated index: intrinsic and environmental vulnerability of roads, access to services", "Closest index logic; no space-syntax axis, no decision-loss analysis"),
    ("Sasabe et al.~\\cite{sasabe2018road}", "Roadside collapse blockage probability times people flow", "Same two-axis logic; needs flow data"),
    ("\\c{S}ahin K\\\"ormeçli~\\cite{sahinkormecli2025investigating}; Mara et al.~\\cite{mara2026emergency}", "Space syntax in seismic settings (assembly-area access, closure and land use)", "No vulnerability index"),
    ("Parizi et al.~\\cite{parizi2022gis,parizi2024spatial}", "Urban physical-resilience indices from building and street indicators", "No network-centrality axis"),
    ("Kalkanl{\\i} et al.~\\cite{kalkanli2026mapping}", "Systematic review of morphological evacuation indicators", "Basis of the A, B, C indicator families; review, not a screening"),
    ("Shieh et al.~\\cite{shieh2014earthquake}", "Weighted street index for Tehran", "Closest weighted street index; no centrality, no sensitivity of the screening"),
    ("Chen~\\cite{chen2026linking}", "Ranking stability versus decision stability in composite screening (Hong Kong, other hazards)", "Method precedent for the stability analysis; not a road network"),
]
lines = [f"{a} & {esc(b) if '\\\\' not in b else b} & {c} \\\\" for a, b, c in prior]
body = r"""\begin{table}[!ht]
\centering\footnotesize
\caption{Methodological scope comparison with closely related prior studies.}
\label{tab:priorwork}
\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}p{3.4cm} >{\raggedright\arraybackslash}X >{\raggedright\arraybackslash}X@{}}
\toprule
Study & What it does & Difference from this paper \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabularx}
\end{table}
"""
write("table_06_priorwork.tex", body)
# ---------------------------------------------------------------- Table 5: benchmark and decision loss
ag = {r["variant"]: r for r in rd("ph3_benchmark_agreement.csv")}
dl = rd("ph3_decision_loss.csv")
bt = {(r["variant"], r["q"], r["k"]): r for r in rd("ph3_decision_loss_boot.csv")}
lab = {"KE_ni": "Full index", "KE_ni_no_A3_B1": "Without A3 and B1"}
linesA = []
for v in ("KE_ni", "KE_ni_no_A3_B1"):
    r = ag[v]
    linesA.append(f"{lab[v]} & {n(r['n'])} & {f(r['kappa_critical'])} & {float(r['pct_agreement']):.1f} & {f(r['rho_twoaxis_Sb'])} & {f(r['topk250'])} & {f(r['topk500'])} & {f(r['topk1000'])} & {f(r['rho_KE_HW'])} & {f(r['rho_KE_lc'])} \\\\")
cap = {(r["variant"], r["q"], r["k"], r["strategy"]): float(r["capture"]) for r in dl}
linesB = []
for v in ("KE_ni", "KE_ni_no_A3_B1"):
    for k in ("100", "250", "500"):
        c = [cap[(v, "10", k, s)] for s in ("s0", "s1", "s2", "s3", "s4")]
        b = bt[(v, "10", k)]
        linesB.append(f"{lab[v]} & {k} & " + " & ".join(f"{x:.3f}" for x in c) + f" & {float(b['loss_mean']):+.3f} [{float(b['loss_lo']):+.3f}, {float(b['loss_hi']):+.3f}] \\\\")
    if v == "KE_ni":
        linesB.append("\\midrule")
body = r"""\begin{table}[!ht]
\centering\scriptsize\setlength{\tabcolsep}{3pt}
\caption{Consequence benchmarking agreement and decision loss evaluations across selection strategies.}
\label{tab:benchmark}
\begin{tabularx}{\textwidth}{@{}l r r r r r r r r r@{}}
\multicolumn{10}{@{}l}{\textit{A. Agreement}} \\
\toprule
Index & $n$ & $\kappa$ & Agr.\ (\%) & $\rho(T,S_b)$ & Top 250 & Top 500 & Top 1000 & $\rho(\mathrm{KE},\mathrm{HW})$ & $\rho(\mathrm{KE},\mathrm{LC})$ \\
\midrule
""" + "\n".join(linesA) + r"""
\bottomrule
\end{tabularx}

\medskip
\begin{tabularx}{\textwidth}{@{}l r r r r r r >{\raggedleft\arraybackslash}X@{}}
\multicolumn{8}{@{}l}{\textit{B. Capture and decision loss ($q=10$)}} \\
\toprule
Index & $k$ & R & V & I & C & T & Loss $T-C$ [95\% interval] \\
\midrule
""" + "\n".join(linesB) + r"""
\bottomrule
\end{tabularx}
\end{table}
"""
write("table_05_benchmark.tex", body)

# ---------------------------------------------------------------- Table 7: core versus belt
LAB7 = {
    ("streets", "KE_ni"): ("Street", "$\\mathrm{KE}_{ni}$", 3),
    ("streets", "A_ni"): ("Street", "Dimension A score", 3),
    ("streets", "B_ni"): ("Street", "Dimension B score", 3),
    ("streets", "nach_800"): ("Street", "\\NACH{800}", 3),
    ("streets", "HW"): ("Street", "Height-to-width proxy", 2),
    ("streets", "lc_dist"): ("Street", "Link criticality, m", 1),
    ("streets", "uzunluk_m"): ("Street", "Segment length, m", 1),
    ("streets", "yol_genislik_m"): ("Street", "Carriageway width, m", 2),
    ("streets", "egim_pct"): ("Street", "Slope, \\%", 2),
    ("streets", "steep"): ("Street", "Steep segment (slope $\\geq 10$\\%), share", -1),
    ("streets", "critical_axis"): ("Street", "Critical Axis, share", -1),
    ("streets", "very_high_or_high_vulnerability"): ("Street", "High or very high vulnerability class, share", -1),
    ("streets", "bridge"): ("Street", "Bridge, share", -1),
    ("buildings", "KE_ni"): ("Building", "$\\mathrm{KE}_{ni}$", 3),
    ("buildings", "A_ni"): ("Building", "Dimension A score", 3),
    ("buildings", "B_ni"): ("Building", "Dimension B score", 3),
    ("buildings", "C_ni"): ("Building", "Dimension C score", 3),
    ("buildings", "yukseklik_m"): ("Building", "Height, m", 1),
    ("buildings", "very_high_or_high_vulnerability"): ("Building", "High or very high vulnerability class, share", -1),
}


def _fmt7(x, d):
    x = float(x)
    if d == -1:
        return f"{100 * x:.1f}"
    return f"{x:.{d}f}"


def _p7(x):
    x = float(x)
    return "$<0.001$" if x < 0.001 else f"{x:.3f}"


rows7 = []
prev = None
for r in rd("ph4_core_belt_contrasts.csv"):
    key = (r["layer"], r["variable"])
    if key not in LAB7:
        continue
    layer, label, d = LAB7[key]
    if prev is not None and prev != layer:
        rows7.append(r"\midrule")
        rows7.append(r"\multicolumn{6}{@{}l}{\textit{\textbf{Building inventory ($n=63,335$)}}} \\")
    elif prev is None:
        rows7.append(r"\multicolumn{6}{@{}l}{\textit{\textbf{Street network segments ($n=11,772$)}}} \\")
    prev = layer
    scale = 100 if d == -1 else 1
    dd = 1 if d == -1 else d
    diff = f"{scale * float(r['diff']):+.{dd}f} [{scale * float(r['diff_lo']):+.{dd}f}, {scale * float(r['diff_hi']):+.{dd}f}]"
    dl = f"{float(r['cliff_delta']):+.2f} [{float(r['delta_lo']):+.2f}, {float(r['delta_hi']):+.2f}]"
    rows7.append(f"{label} & {_fmt7(r['stat_core'], d)} & {_fmt7(r['stat_belt'], d)} & {diff} & {dl} & {_p7(r['p_nbhd_mw_bh'])} \\\\")

body = r"""\begin{table}[!htbp]
\centering\scriptsize\singlespacing\renewcommand{\arraystretch}{0.95}
\caption{Comparative contrast between core and belt neighbourhoods across street and building indicators.}
\label{tab:corebelt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l r r r r r@{}}
\toprule
Variable & Core & Belt & Difference [95\% interval] & Cliff's $\delta$ [95\% interval] & $p_{\mathrm{BH}}$ \\
\midrule
""" + "\n".join(rows7) + r"""
\bottomrule
\end{tabular}%
}
\end{table}
"""
write("table_07_corebelt.tex", body)

# ---------------------------------------------------------------- Table 0: levels
import json
P1 = json.loads((R / "ph1_results.json").read_text(encoding="utf-8"))
body = r"""\begin{table}[!ht]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Summary of the two study area levels (core and belt) in Konak District.}
\label{tab:levels}
\begin{tabular}{@{}l r r r r@{}}
\toprule
Level & Neighbourhoods & Buildings & Street segments & Street length, km \\
\midrule
Core (critical urban district) & """ + f"{P1['n_nbhd_core']} & {P1['n_bld_core']:,} & {P1['n_str_core']:,} & {P1['len_km_core']:,.1f}" + r""" \\
Test belt & """ + f"{P1['n_nbhd_belt']} & {P1['n_bld_belt']:,} & {P1['n_str_belt']:,} & {P1['len_km_belt']:,.1f}" + r""" \\
\midrule
District & """ + f"{P1['n_nbhd_district']} & {P1['n_bld_district']:,} & {P1['n_str_district']:,} & {P1['len_km_district']:,.1f}" + r""" \\
\bottomrule
\end{tabular}
\end{table}
"""
write("table_00_levels.tex", body)
print("tables written:", sorted(p.name for p in O.glob("*.tex")))
