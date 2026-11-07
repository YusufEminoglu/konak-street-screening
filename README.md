# konak-street-screening

Code and aggregated results for the article

> Erdin, H. E., Eminoğlu, Y., Seyhan, Ç., Horoz, Ç., Şanlı, N., Ekşioğlu Çetintahra, G., Topçu, H.
> *Where vulnerability meets network centrality: a two-axis screening of streets in Konak District, İzmir, and how much its priorities depend on the centrality measure.* Submitted to *Progress in Disaster Science*.

The study builds a network-independent vulnerability index (KE_ni, 14 expert-weighted indicators) for 63,335 buildings and 11,772 street segments of Konak District, İzmir, crosses it with 12 network-centrality measures in a two-by-two screening, and tests the result against threshold schemes, weight uncertainty and a simple consequence benchmark.

Funded by TÜBİTAK 1001, project 324K214.

## Contents

| Folder | What it holds |
|---|---|
| `pipeline/konak/` | District pipeline: indicator classes and the 12 centrality measures on the municipal street-centreline network (1,000 m buffer). `planx_engine/` is a NumPy/SciPy copy of the PlanX QGIS plugin 4.19.0 network engine (GPL-3.0). All settings are in `config.yaml`. |
| `analysis/` | Paper analyses: `ph1_ke_ni.py` (index), `ph2_association_quadrants.py` (association, quadrants, sensitivity, weight scenarios), `ph2b_families.py` (centrality families), `ph3_benchmark_decision_loss.py` (benchmark, decision loss), `ph4_core_belt.py` (core vs belt), `rev1_checks.py` (revision checks), `build_figure_*.py` (figures). |
| `manuscript/` | `make_macros.py` and `make_tables.py`, which write every number and table of the manuscript from the result files. |
| `results/` | Aggregated result tables and JSON files used in the manuscript. |
| `weights/` | Aggregated workshop weights (AHP dimension weights, BWM indicator weights; group means of 17 experts). |

Direction convention: indicator class 5 = least vulnerable, class 1 = most vulnerable; a higher KE_ni means a **less** vulnerable unit.

## Data

The input layers (municipal building inventory and street centrelines of İzmir Metropolitan Municipality, civil registry and DASK construction-period records, AFAD assembly areas, municipal DEM) are held under agreements with their custodians and are **not** included. Street-level and neighbourhood-level outputs derived from them are also not included, nor are the individual responses of the expert workshop. Access to the input data can be requested from the institutions concerned. The scripts expect the project's internal folder layout (`p03_common.py`), so they document the computation but do not run without these inputs.

## Software

Python 3.12 with the packages in `requirements.txt`. Random seed 20261024.

## Licence

GPL-3.0 (see `LICENSE`), because `planx_engine` is GPL-3.0.
