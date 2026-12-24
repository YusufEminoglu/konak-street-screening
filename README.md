# konak-street-screening

Code and aggregated results for the article

> Erdin, H. E., Eminoğlu, Y., Seyhan, Ç., Horoz, Ç., Şanlı, N., Ekşioğlu Çetintahra, G., Topçu, H.
> *Which streets should a city keep open after an earthquake? Testing vulnerability, centrality and access loss in Konak, İzmir.* Manuscript in preparation.

The study builds a network-independent vulnerability index (KE_ni, 14 expert-weighted indicators) for 63,335 buildings and 11,772 street segments of Konak District, İzmir. It audits the provenance of the indicators, adds a ground-condition score from site-class and liquefaction maps, checks the index against building inspections after the 2020 Samos earthquake, and compares ways of choosing which streets to protect: vulnerability, centrality, ground conditions, and the access residents would lose if a street closed. Each list is scored by the expected loss of access to hospitals and fire stations it prevents under four blockage models.

Funded by TÜBİTAK 1001, project 324K214.

## Contents

| Folder | What it holds |
|---|---|
| `pipeline/konak/` | District pipeline: indicator classes and the 12 centrality measures on the municipal street-centreline network (1,000 m buffer). `planx_engine/` is a NumPy/SciPy copy of the PlanX QGIS plugin 4.19.0 network engine (GPL-3.0). All settings are in `config.yaml`. |
| `analysis/` | Index and screening analyses: `ph1_ke_ni.py` (index), `ph2_association_quadrants.py` (association, quadrants, sensitivity, weight scenarios), `ph2b_families.py` (centrality families), `ph3_benchmark_decision_loss.py`, `ph4_core_belt.py`, `rev1_checks.py`, `build_figure_*.py`. |
| `analysis/rev2/` | Analyses of the current manuscript: `w1_reliability.py` (indicator provenance and variants), `w2_hazard.py` (ground-condition score), `w4_damage.py` (check against observed 2020 damage, exposure-controlled), `w3_access.py` / `w4_access2.py` / `w4_fetch_facilities.py` (emergency-accessibility test, OSM facilities), `w5_*` (sources of list change), `w6_regret.py` / `w7_*` (failure models, empirical model, maximum regret), `w8_workflow.py`, `w9_centrality.py`, `w10_direct.py` (closure effect of each street), `w11_stress.py` / `w12_stress_rank.py` (checks and harder settings), `w13_final.py` / `w13b_flat.py` (final comparison), `fig_ag.py` (main figures) and `fig_nh_*.py` (study area and supplementary figures). |
| `manuscript/` | `make_macros.py`, `make_tables.py`, `rev2_nh/make_*.py` and `rev3/make_*.py` (current version), which write every number and table of the manuscript from the result files. |
| `results/` | Aggregated result tables and JSON files; `results/rev2/` holds those of the current manuscript; `w13_curves.csv` has the main comparison (list, blockage model, setting, number of streets). |
| `weights/` | Aggregated workshop weights (AHP dimension weights, BWM indicator weights; group means of 17 experts). |

Direction convention: indicator class 5 = least vulnerable, class 1 = most vulnerable; a higher KE_ni means a **less** vulnerable unit.

## Data

The input layers (municipal building inventory and street centrelines of İzmir Metropolitan Municipality, civil registry and DASK construction-period records, AFAD post-earthquake inspection records, AFAD assembly areas, municipal DEM) are held under agreements with their custodians and are **not** included. Street-level and neighbourhood-level outputs derived from them are also not included, nor are the individual responses of the expert workshop. Access to the input data can be requested from the institutions concerned. Public inputs: AFAD Turkish Earthquake Hazard Map parameters, USGS ShakeMap us7000c7y0, OpenStreetMap hospitals and fire stations. The scripts expect the project's internal folder layout (`p03_common.py`), so they document the computation but do not run without the restricted inputs.

## Software

Python 3.12 with the packages in `requirements.txt`. Random seed 20261024.

## Licence

GPL-3.0 (see `LICENSE`), because `planx_engine` is GPL-3.0.
