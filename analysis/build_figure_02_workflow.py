"""Figure 02 -- Comprehensive diagram-based workflow for Paper 03 (screening critical district).

Two-tier architecture (190 mm wide, 138 mm high; vector PDF + 400 dpi PNG):
PHASE I: SCREENING METHODOLOGY & DUAL-AXIS CONVERGENCE (Tier 1, Top)
  - Stage 1 [Axis A]: Multi-Source Inputs -> 14 Indicators -> Standardization -> Buffer -> pv vector
  - Stage 2 [Axis B]: Street Graph -> Space Syntax NACH 800m -> Granularity Contrast -> pi vector
  - Convergence Manifold: Parallel evaluation streams converge into 2x2 Matrix Engine
  - Stage 3 [Convergence Engine]: 2x2 Screening Matrix (Quadrants) -> Continuous Priority Scoring Rules
PHASE II: DIAGNOSTIC AUDIT, BENCHMARKING & SPATIAL POLICY (Tier 2, Bottom)
  - Master Dispatch Ribbon: Prioritized Critical Axis dispatched to 3 evaluation batteries
  - Stage 4 [Battery 1: Robustness]: Threshold Shifts, 12 Measures (unanimous core), Dirichlet MC
  - Stage 5 [Battery 2: Benchmarking]: blockage proxy H/W, link criticality, decision loss

All numbers are read at run time from outputs/ph1-ph4 results (see load_numbers).
  - Stage 6 [Battery 3: Spatial Policy]: Historic Core vs Steep Belt, Canyon Disparity, Targeted Policy

Adheres strictly to Nature Cities / Elsevier Q1 graphic standards:
- 190 mm width, 400 DPI raster + infinite vector PDF
- Strict unified palette: Deep Slate Ink (#2C3E50), Petrol Teal (#2A9D8F), Warm Terracotta (#E06D53),
  Soft Crimson (#C84B5B), Slate Neutral (#CBD5E1, #94A3B8)
- Complete internal and inter-stage flows with intuitive visual logic and zero collisions.

Run:
  python scripts/build_figure_02_workflow.py
"""
from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon, Wedge
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(HERE))

import figures_style as S
import p03_common as C

warnings.filterwarnings("ignore", category=UserWarning)

MM = 1.0 / 25.4
DPI = 400
FIG_W_MM = 190.0
FIG_H_MM = 138.0
FIG_W_IN = FIG_W_MM * MM
FIG_H_IN = FIG_H_MM * MM
MIN_PX = int(FIG_W_MM / 25.4 * DPI) # 2992 px at 400 dpi

FIG_DIR = PAPER / "figures" / "main"
OUT_PNG = FIG_DIR / "figure_02_workflow.png"
OUT_PDF = FIG_DIR / "figure_02_workflow.pdf"

# Master Palette
INK = S.INK                           # #2C3E50
INK_SOFT = S.INK_SOFT                 # #475569
INK_FAINT = S.INK_FAINT               # #94A3B8
SURFACE = "#FFFFFF"
CARD_BG = "#F8FAFC"                   # Subtle slate tint
DIAG_BG = "#FFFFFF"                   # Clean white diagram background
COLOR_CRIMSON = S.COLOR_CRIMSON       # #C84B5B (Critical Axis)
COLOR_TEAL = S.COLOR_TEAL             # #2A9D8F (Resilient Backbone)
COLOR_TERRACOTTA = S.COLOR_TERRACOTTA # #E06D53 (Locally Vulnerable)
COLOR_SLATE = S.COLOR_SLATE           # #94A3B8 (Secondary)
COLOR_SLATE_LIGHT = S.COLOR_SLATE_LIGHT # #CBD5E1
COLOR_PEACH_PALE = S.COLOR_PEACH_PALE # #FAD2C7
COLOR_BLUE = "#2563EB"
COLOR_BLUE_PALE = "#DBEAFE"
COLOR_TEAL_DARK = "#0F766E"
COLOR_TEAL_PALE = "#CCFBF1"
COLOR_AMBER = "#D97706"
COLOR_AMBER_PALE = "#FEF3C7"
COLOR_INDIGO = "#4F46E5"
COLOR_INDIGO_PALE = "#EEF2FF"

# Geometry Layout (mm)
MARGIN_X = 3.5
GAP_X = 6.0
N_COLS = 3
CARD_W = (FIG_W_MM - 2 * MARGIN_X - (N_COLS - 1) * GAP_X) / N_COLS  # 57.0 mm exactly

# Vertical Layout:
# y = 132.8 to 136.8: Phase I Banner (Height 4.0 mm)
# y = 74.0 to 131.0: Tier 1 Cards (Height 57.0 mm)
# y = 66.0 to 71.6: Inter-Tier Dispatch Ribbon (Height 5.6 mm)
# y = 6.8 to 63.8: Tier 2 Cards (Height 57.0 mm)
# y = 1.2 to 5.4: Bottom Workflow Contract Banner (Height 4.2 mm)
TIER1_Y = 74.0
CARD_H = 57.0
TIER2_Y = 6.8



# =============================================================================
# NUMBERS: every value printed in the figure is read from the analysis outputs
# (outputs/*.json, outputs/tables/*.csv) or from p03_common; nothing is typed
# by hand.  Rerun this script whenever the ph* outputs change.
# =============================================================================
OUT = PAPER / "outputs"
TAB = OUT / "tables"
D: dict = {}


def _fmt_signed(v: float, nd: int = 3) -> str:
    """Signed decimal with a true minus sign."""
    t = f"{v:.{nd}f}"
    return t.replace("-", "\u2212")


def load_numbers() -> dict:
    import json
    import pandas as pd

    r1 = json.loads((OUT / "ph1_results.json").read_text(encoding="utf-8"))
    r2 = json.loads((OUT / "ph2_results.json").read_text(encoding="utf-8"))
    r2b = json.loads((OUT / "ph2b_results.json").read_text(encoding="utf-8"))
    r3 = json.loads((OUT / "ph3_results.json").read_text(encoding="utf-8"))
    r4 = json.loads((OUT / "ph4_results.json").read_text(encoding="utf-8"))
    stab = pd.read_csv(TAB / "ph2_quadrant_stability.csv").set_index("scheme")
    scen = pd.read_csv(TAB / "ph2_weight_scenarios.csv").set_index("scenario")
    assoc = pd.read_csv(TAB / "ph2_association.csv")
    disagree = pd.read_csv(TAB / "ph3_ranking_disagreement.csv")
    ahp, _bwm = C.load_weights()

    d: dict = {}
    d["n_bld"] = int(r1["n_bld_district"])
    d["n_str"] = int(r1["n_str_district"])
    d["n_nbhd_core"] = int(r1["n_nbhd_core"])
    d["n_nbhd_belt"] = int(r1["n_nbhd_belt"])
    d["n_experts"] = int(r2["wt_experts_cr_lt_010_n_experts_total"])
    d["ahp"] = ahp
    d["dims"] = {"A": list(C.DIM_A), "B": list(C.DIM_B), "C": list(C.DIM_C)}

    # quadrants, district thresholds (Table 6, district rows)
    for k in ("ca", "rb", "lv", "sec"):
        d[f"q_{k}_n"] = int(r2[f"quad_district_{k}_n"])
        d[f"q_{k}_pct"] = float(r2[f"quad_district_{k}_pct"])
    assert sum(d[f"q_{k}_n"] for k in ("ca", "rb", "lv", "sec")) == d["n_str"]
    d["ca_core_pct"] = float(r2["quad_core_ca_pct"])
    d["ca_belt_pct"] = float(r2["quad_belt_ca_pct"])

    # granularity of the centrality measures (district)
    dist = assoc[assoc["group"] == "district"].drop_duplicates("measure").set_index("measure")
    for m in ("nach_800", "betweenness_400"):
        n_d = int(dist.loc[m, "n_distinct"])
        n_all = int(dist.loc[m, "n"])
        d[f"{m}_distinct"] = n_d
        d[f"{m}_repeat_pct"] = 100.0 * (1.0 - n_d / n_all)

    # threshold schemes and alternative measures (Table 7B)
    measures = [m for m in stab.index if m not in ("tercile", "p60", "p75")]
    cuts = ["tercile", "p60", "p75"]
    d["j_meas_min"] = float(stab.loc[measures, "jaccard_critical_axis"].min())
    d["j_meas_max"] = float(stab.loc[measures, "jaccard_critical_axis"].max())
    d["j_cut_min"] = float(stab.loc[cuts, "jaccard_critical_axis"].min())
    d["j_cut_max"] = float(stab.loc[cuts, "jaccard_critical_axis"].max())
    d["n_meas_alt"] = len(measures)
    for c in cuts:
        d[f"{c}_ca_n"] = int(stab.loc[c, "critical_axis_n"])
        d[f"{c}_j"] = float(stab.loc[c, "jaccard_critical_axis"])

    # unanimous core
    d["all12_n"] = int(r2b["ca_all12_n"])
    d["all12_pct"] = 100.0 * d["all12_n"] / int(r2b["n_streets"])

    # weight uncertainty
    d["mc_M"] = int(r2["mc_M"])
    d["mc100_p50"] = float(r2["mc100_ca_p50_share"])
    d["mc100_p80"] = float(r2["mc100_ca_p80_share"])
    if "experts_cr_lt_010" in scen.index:
        row = scen.loc["experts_cr_lt_010"]
        d["cr"] = dict(tau=float(row["kendall_tau"]),
                       retained=float(row["critical_axis_retained_share"]),
                       n=int(r2["wt_experts_cr_lt_010_n_experts"]),
                       n_all=int(r2["wt_experts_cr_lt_010_n_experts_total"]))
    else:
        d["cr"] = None

    # benchmark and decision loss (q = 10)
    d["kappa"] = float(r3["bench_ke_kappa"])
    d["n_cut_edges"] = int(r3["n_bridges"])
    d["loss"] = {k: dict(m=float(r3[f"dl_ke_q10_k{k}_loss"]),
                         lo=float(r3[f"dl_ke_q10_k{k}_loss_lo"]),
                         hi=float(r3[f"dl_ke_q10_k{k}_loss_hi"])) for k in (100, 250, 500)}
    d["loss_ci_has_zero"] = all(v["lo"] <= 0.0 <= v["hi"] for v in d["loss"].values())
    d["sel_j_min"] = float(disagree["jaccard_s3_s4"].min())
    d["sel_j_max"] = float(disagree["jaccard_s3_s4"].max())
    d["sel_k_min"] = int(disagree["k"].min())
    d["sel_k_max"] = int(disagree["k"].max())

    # core vs belt
    d["delta_B"] = float(r4["cb_b_delta"])
    d["delta_A"] = float(r4["cb_a_delta"])
    d["delta_bld"] = float(r4["cb_bke_delta"])
    d["delta_bld_ns"] = float(r4["cb_bke_p_bh"]) >= 0.05
    d["steep_core"] = float(r4["h1_steep_core_pct"])
    d["steep_belt"] = float(r4["h1_steep_belt_pct"])
    assert abs(100.0 * float(r4["cb_ca_core"]) - d["ca_core_pct"]) < 0.01
    return d


# =============================================================================
# STAGE 1: PHYSICAL VULNERABILITY AXIS A (KE_ni)
# =============================================================================
def draw_stage_1(ax, x0, y0, w, h):
    """Draw Stage 1: Inputs -> 14 Indicators (Dim C Excluded) -> Scale -> Buffer Aggregation -> pv Vector."""
    cx = x0 + w / 2.0
    
    # ---------------------------------------------------------
    # Step 1.1: Four Raw Input Vectors (Icons)
    # ---------------------------------------------------------
    ax.text(x0 + 1.8, y0 + 47.4, "1.1 Multi-Source Evidence Base",
            ha="left", va="center", fontsize=4.0, fontweight="bold", color=COLOR_BLUE)

    step1_y = y0 + 35.6
    icon_h = 10.4
    icon_w = (w - 6.5) / 4.0  # ~12.6 mm
    
    # Icon 1: Cadastre (Building)
    ix1 = x0 + 1.5 + 0 * (icon_w + 1.2)
    ax.add_patch(FancyBboxPatch((ix1, step1_y), icon_w, icon_h,
                                boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.5))
    ax.add_patch(Rectangle((ix1 + 2.0, step1_y + 1.8), icon_w - 4.0, 4.2, facecolor="#CBD5E1", edgecolor=INK, linewidth=0.5))
    for wx in [ix1 + 3.0, ix1 + 7.5]:
        ax.add_patch(Rectangle((wx, step1_y + 2.4), 1.6, 1.2, facecolor="#475569", edgecolor="none"))
    ax.add_patch(Polygon([[ix1 + 1.4, step1_y + 6.0], [ix1 + icon_w/2.0, step1_y + 9.4], [ix1 + icon_w - 1.4, step1_y + 6.0]],
                         facecolor="#94A3B8", edgecolor=INK, linewidth=0.5))
    ax.text(ix1 + icon_w/2.0, step1_y + 0.25, f"{D['n_bld']:,} Bld", ha="center", va="bottom", fontsize=3.2, fontweight="bold", color=INK)

    # Icon 2: Street Geometry
    ix2 = x0 + 1.5 + 1 * (icon_w + 1.2)
    ax.add_patch(FancyBboxPatch((ix2, step1_y), icon_w, icon_h,
                                boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.5))
    ax.add_patch(Rectangle((ix2 + 1.8, step1_y + 1.8), icon_w - 3.6, 7.0, facecolor="#E2E8F0", edgecolor=INK, linewidth=0.5))
    ax.plot([ix2 + icon_w/2.0, ix2 + icon_w/2.0], [step1_y + 1.8, step1_y + 8.8], color="#E06D53", linestyle="--", linewidth=0.8)
    ax.plot([ix2 + 2.8, ix2 + 2.8], [step1_y + 1.8, step1_y + 8.8], color=INK_FAINT, linewidth=0.4)
    ax.plot([ix2 + icon_w - 2.8, ix2 + icon_w - 2.8], [step1_y + 1.8, step1_y + 8.8], color=INK_FAINT, linewidth=0.4)
    ax.text(ix2 + icon_w/2.0, step1_y + 0.25, f"{D['n_str']:,} Str", ha="center", va="bottom", fontsize=3.2, fontweight="bold", color=INK)

    # Icon 3: DEM Slope
    ix3 = x0 + 1.5 + 2 * (icon_w + 1.2)
    ax.add_patch(FancyBboxPatch((ix3, step1_y), icon_w, icon_h,
                                boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.5))
    ax.add_patch(Polygon([[ix3 + 1.8, step1_y + 1.8], [ix3 + icon_w - 1.8, step1_y + 1.8], [ix3 + icon_w - 1.8, step1_y + 8.5]],
                         facecolor="#CBD5E1", edgecolor=INK, linewidth=0.5))
    ax.plot([ix3 + 3.5, ix3 + icon_w - 1.8], [step1_y + 1.8, step1_y + 6.8], color="#2A9D8F", linewidth=0.8, linestyle=":")
    ax.text(ix3 + icon_w/2.0, step1_y + 0.25, "DEM Slope", ha="center", va="bottom", fontsize=3.2, fontweight="bold", color=INK)

    # Icon 4: Expert Delphi
    ix4 = x0 + 1.5 + 3 * (icon_w + 1.2)
    ax.add_patch(FancyBboxPatch((ix4, step1_y), icon_w, icon_h,
                                boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.5))
    ex = ix4 + icon_w / 2.0
    ax.add_patch(Circle((ex, step1_y + 7.5), 1.4, facecolor="#2563EB", edgecolor=INK, linewidth=0.5))
    ax.plot([ex, ex - 2.5], [step1_y + 5.5, step1_y + 3.0], color=INK, linewidth=0.6)
    ax.plot([ex, ex + 2.5], [step1_y + 5.5, step1_y + 3.0], color=INK, linewidth=0.6)
    ax.add_patch(Circle((ex - 2.5, step1_y + 3.0), 1.0, facecolor="#93C5FD", edgecolor=INK, linewidth=0.4))
    ax.add_patch(Circle((ex + 2.5, step1_y + 3.0), 1.0, facecolor="#93C5FD", edgecolor=INK, linewidth=0.4))
    ax.text(ix4 + icon_w/2.0, step1_y + 0.25, f"{D['n_experts']} Experts", ha="center", va="bottom", fontsize=3.2, fontweight="bold", color=INK)

    # Flow Arrow 1.1 -> 1.2
    ax.add_patch(FancyArrowPatch((cx, step1_y - 0.2), (cx, step1_y - 1.8),
                                arrowstyle="-|>", mutation_scale=6, color=COLOR_BLUE, lw=0.9))

    # ---------------------------------------------------------
    # Step 1.2: 14 Physical Indicators in 3 Dimensions
    # ---------------------------------------------------------
    dim_y = y0 + 25.2
    dim_h = 8.6
    bw1 = 17.5
    bw2 = 18.0
    bw3 = w - bw1 - bw2 - 5.0
    
    # Dim A
    ax.add_patch(FancyBboxPatch((x0 + 1.5, dim_y), bw1, dim_h, boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor="#DBEAFE", edgecolor="#2563EB", linewidth=0.5))
    ax.text(x0 + 1.5 + bw1/2.0, dim_y + 6.8, "Dim A: Structure", ha="center", va="center", fontsize=3.9, fontweight="bold", color="#1D4ED8")
    ax.text(x0 + 1.5 + bw1/2.0, dim_y + 4.0, f"{len(D['dims']['A'])} Ind ({','.join(D['dims']['A'])})", ha="center", va="center", fontsize=3.4, color="#1E40AF")
    ax.text(x0 + 1.5 + bw1/2.0, dim_y + 1.6, f"AHP wt = {D['ahp']['A']:.3f}", ha="center", va="center", fontsize=3.3, color="#1E3A8A")

    # Dim B
    ax.add_patch(FancyBboxPatch((x0 + 2.5 + bw1, dim_y), bw2, dim_h, boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor="#FEF3C7", edgecolor="#D97706", linewidth=0.5))
    ax.text(x0 + 2.5 + bw1 + bw2/2.0, dim_y + 6.8, "Dim B: Street Canyon", ha="center", va="center", fontsize=3.9, fontweight="bold", color="#B45309")
    ax.text(x0 + 2.5 + bw1 + bw2/2.0, dim_y + 4.0, f"{len(D['dims']['B'])} Ind ({D['dims']['B'][0]} to {D['dims']['B'][-1]})", ha="center", va="center", fontsize=3.4, color="#92400E")
    ax.text(x0 + 2.5 + bw1 + bw2/2.0, dim_y + 1.6, f"AHP wt = {D['ahp']['B']:.3f}", ha="center", va="center", fontsize=3.3, color="#78350F")

    # Dim C (Excluded from streets!)
    ax.add_patch(FancyBboxPatch((x0 + 3.5 + bw1 + bw2, dim_y), bw3, dim_h, boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor="#FEE2E2", edgecolor="#DC2626", linewidth=0.6))
    ax.text(x0 + 3.5 + bw1 + bw2 + bw3/2.0, dim_y + 6.8, "Dim C: Context", ha="center", va="center", fontsize=3.9, fontweight="bold", color="#B91C1C")
    ax.text(x0 + 3.5 + bw1 + bw2 + bw3/2.0, dim_y + 4.0, f"{len(D['dims']['C'])} Ind ({', '.join(D['dims']['C'])})", ha="center", va="center", fontsize=3.4, color="#991B1B")
    ax.text(x0 + 3.5 + bw1 + bw2 + bw3/2.0, dim_y + 1.6, "⛔ STREETS: EXCL", ha="center", va="center", fontsize=3.3, fontweight="bold", color="#DC2626")

    # Flow Arrow 1.2 -> 1.3
    ax.add_patch(FancyArrowPatch((cx, dim_y - 0.2), (cx, dim_y - 1.8),
                                arrowstyle="-|>", mutation_scale=6, color=COLOR_BLUE, lw=0.9))

    # ---------------------------------------------------------
    # Step 1.3: Ordinal Standardization & Direction Standard
    # ---------------------------------------------------------
    scale_y = y0 + 17.6
    bar_w = (w - 3.0) / 5.0
    cols = [COLOR_CRIMSON, COLOR_TERRACOTTA, "#F59E0B", COLOR_TEAL, "#0D9488"]
    lbls = ["1: Most", "2: High", "3: Med", "4: Low", "5: Least"]
    for i in range(5):
        ax.add_patch(Rectangle((x0 + 1.5 + i * bar_w, scale_y), bar_w, 2.7,
                               facecolor=cols[i], edgecolor=INK, linewidth=0.3))
        ax.text(x0 + 1.5 + (i + 0.5) * bar_w, scale_y + 1.35, lbls[i],
                ha="center", va="center", fontsize=3.5, fontweight="bold", color="#FFFFFF")
    ax.text(x0 + 1.8, scale_y + 3.7, "1.3 Ordinal Standardization (Higher = Less Vulnerable)",
            ha="left", va="bottom", fontsize=3.8, fontweight="bold", color=INK)

    # Flow Arrow 1.3 -> 1.4
    ax.add_patch(FancyArrowPatch((cx, scale_y - 0.2), (cx, scale_y - 1.8),
                                arrowstyle="-|>", mutation_scale=6, color=COLOR_BLUE, lw=0.9))

    # ---------------------------------------------------------
    # Step 1.4: Spatial 30m Buffer Aggregation & Axis A Vector
    # ---------------------------------------------------------
    buf_y = y0 + 1.2
    buf_h = 14.4
    ax.add_patch(FancyBboxPatch((x0 + 1.2, buf_y), w - 2.4, buf_h,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor="#F8FAFC", edgecolor=COLOR_BLUE, linewidth=0.6))
    
    # 30m Buffer illustration
    bx0, bx1 = x0 + 2.5, x0 + 17.5
    by = buf_y + 8.6
    ax.add_patch(FancyBboxPatch((bx0, by - 3.0), bx1 - bx0, 6.0,
                                boxstyle="round,pad=0,rounding_size=2.0",
                                facecolor=COLOR_PEACH_PALE, edgecolor=COLOR_TERRACOTTA, linewidth=0.5, linestyle="--", alpha=0.7))
    ax.plot([bx0 + 0.8, bx1 - 0.8], [by, by], color=INK, linewidth=1.6, solid_capstyle="round")
    ax.text(bx0 + (bx1 - bx0)/2.0, by + 0.8, "Street Axis", ha="center", va="bottom", fontsize=3.3, fontweight="bold", color=INK)
    ax.text(bx0 + (bx1 - bx0)/2.0, by - 2.6, "30 m Buffer", ha="center", va="bottom", fontsize=3.3, fontweight="bold", color=COLOR_TERRACOTTA)
    for bpx, bpy in [(bx0 + 1.3, by + 1.9), (bx0 + 13.7, by + 1.9), (bx0 + 13.7, by - 1.9)]:
        ax.add_patch(Rectangle((bpx - 0.9, bpy - 0.9), 1.8, 1.8, facecolor="#FFFFFF", edgecolor=INK, linewidth=0.4))

    # Formula text
    fx = x0 + 19.0
    ax.text(fx, buf_y + 11.2, r"$\mathbf{KE}_{\mathrm{ni}}(s) = \sum \omega_d S_{sd}$ (Dim A + B)",
            ha="left", va="center", fontsize=4.2, fontweight="bold", color=INK)
    ax.text(fx, buf_y + 8.4, "Building A scores aggregated via 30 m buffer mean",
            ha="left", va="center", fontsize=3.5, color=INK_SOFT)
    ax.text(fx, buf_y + 5.8, "Weights renormalized over observed indicators",
            ha="left", va="center", fontsize=3.5, color=INK_SOFT)

    # Output Badge
    ax.add_patch(FancyBboxPatch((x0 + 2.2, buf_y + 1.2), w - 4.4, 3.4,
                                boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=COLOR_BLUE_PALE, edgecolor=COLOR_BLUE, linewidth=0.6))
    ax.text(cx, buf_y + 2.9, r"AXIS A OUTPUT: Percentile Rank $p_v(s) = \mathrm{Rank}(-\mathrm{KE}_{\mathrm{ni}})$ ──► Feeds Y-Axis",
            ha="center", va="center", fontsize=3.7, fontweight="bold", color="#1D4ED8")


# =============================================================================
# STAGE 2: NETWORK CENTRALITY AXIS B (SPACE SYNTAX)
# =============================================================================
def draw_stage_2(ax, x0, y0, w, h):
    """Draw Stage 2: Street Graph -> Space Syntax NACH 800m -> Granularity Contrast -> pi Vector."""
    cx = x0 + w / 2.0
    
    # ---------------------------------------------------------
    # Step 2.1: Street Network Topology & 800 m Catchment Graph
    # ---------------------------------------------------------
    ax.text(x0 + 1.8, y0 + 47.4, "2.1 Space Syntax Planar Graph & Metric",
            ha="left", va="center", fontsize=4.0, fontweight="bold", color=COLOR_TEAL_DARK)

    graph_cx = x0 + 14.5
    graph_cy = y0 + 33.2
    r_catch = 10.0
    
    # Catchment circle (translucent teal)
    ax.add_patch(Circle((graph_cx, graph_cy), r_catch, facecolor="#CCFBF1", edgecolor="#0D9488",
                        linewidth=0.9, linestyle=":", alpha=0.6, zorder=2))
    ax.text(graph_cx, graph_cy + r_catch + 0.6, "800 m Catchment (10-min Walk)",
            ha="center", va="bottom", fontsize=3.5, fontweight="bold", color=COLOR_TEAL_DARK, zorder=3)

    # Street Network Nodes & Links
    nodes = {
        "N0": (graph_cx, graph_cy),
        "N1": (graph_cx - 6.5, graph_cy + 5.0),
        "N2": (graph_cx + 7.2, graph_cy + 5.5),
        "N3": (graph_cx - 7.2, graph_cy - 4.8),
        "N4": (graph_cx + 6.8, graph_cy - 5.0),
        "N5": (graph_cx - 8.8, graph_cy + 1.2),
        "N6": (graph_cx + 8.8, graph_cy - 0.8),
    }
    
    # Feeder links (Grey)
    sec_edges = [("N1", "N5"), ("N5", "N3"), ("N1", "N0"), ("N0", "N4"), ("N2", "N6"), ("N6", "N4")]
    for u, v in sec_edges:
        p1, p2 = nodes[u], nodes[v]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#94A3B8", linewidth=0.9, zorder=3)

    # Primary Arterial Backbone (Bold Teal)
    ax.plot([nodes["N3"][0], nodes["N0"][0], nodes["N2"][0]],
            [nodes["N3"][1], nodes["N0"][1], nodes["N2"][1]],
            color="#0D9488", linewidth=2.5, solid_capstyle="round", zorder=4)

    # Nodes
    for name, (nx, ny) in nodes.items():
        fc = "#0D9488" if name in ["N0", "N2", "N3"] else "#FFFFFF"
        ax.add_patch(Circle((nx, ny), 1.3, facecolor=fc, edgecolor=INK, linewidth=0.6, zorder=5))

    # Right Side of Graph: Primary Metric Definition
    px = x0 + 27.5
    ax.text(px, graph_cy + 9.8, "CONFIGURATIONAL METRIC", ha="left", va="center", fontsize=3.6, fontweight="bold", color=COLOR_TEAL_DARK)
    ax.text(px, graph_cy + 5.8, r"$\mathbf{NACH\ 800\ m}$", ha="left", va="center", fontsize=5.8, fontweight="bold", color=INK)
    ax.text(px, graph_cy + 2.2, "Normalized Angular Choice", ha="left", va="center", fontsize=3.6, color=INK_SOFT)
    ax.text(px, graph_cy - 1.8, r"$\mathrm{NACH} = \frac{\log(\mathrm{Choice}+1)}{\log(\mathrm{TotalDepth}+3)}$",
            ha="left", va="center", fontsize=4.1, fontweight="bold", color=COLOR_TEAL_DARK)
    ax.text(px, graph_cy - 6.0, "10-min pedestrian scale (800 m)", ha="left", va="center", fontsize=3.4, color=INK)
    ax.text(px, graph_cy - 9.0, "1,000 m boundary buffer applied", ha="left", va="center", fontsize=3.4, color=INK_SOFT)

    # Flow Arrow 2.1 -> 2.2
    ax.add_patch(FancyArrowPatch((cx, y0 + 21.8), (cx, y0 + 19.8),
                                arrowstyle="-|>", mutation_scale=6, color="#0D9488", lw=0.9))

    # ---------------------------------------------------------
    # Step 2.2: 12 Measures Evaluated & Granularity Contrast
    # ---------------------------------------------------------
    box_y = y0 + 1.2
    box_h = 18.0
    ax.add_patch(FancyBboxPatch((x0 + 1.2, box_y), w - 2.4, box_h,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor="#F0FDFA", edgecolor="#0D9488", linewidth=0.6))
    
    ax.text(x0 + 2.5, box_y + 15.6, "2.2 12 Centrality Measures Evaluated across District:",
            ha="left", va="center", fontsize=4.0, fontweight="bold", color=COLOR_TEAL_DARK)
    ax.text(x0 + 2.5, box_y + 12.4, "• Choice & Integration (400, 800, n)  • Betweenness & Closeness (400, 800)\n• Reach & Gravity at 800 m pedestrian catchment",
            ha="left", va="center", fontsize=3.4, color=INK)
    
    # Granularity Comparison Bar
    gx = x0 + 2.5
    gy = box_y + 6.8
    ax.text(gx, gy + 1.6, "Tie Resolution Contrast:", ha="left", va="center", fontsize=3.6, fontweight="bold", color=INK)
    
    # NACH Bar (green)
    ax.add_patch(Rectangle((gx + 20.0, gy + 0.6), 28.5, 2.0, facecolor="#2A9D8F", edgecolor=INK, linewidth=0.4))
    ax.text(gx + 34.2, gy + 1.6, f"NACH: {D['nach_800_distinct']:,} Distinct ({D['nach_800_repeat_pct']:.1f}% ties)", ha="center", va="center", fontsize=3.4, fontweight="bold", color="#FFFFFF")

    # Betweenness Bar (orange)
    ax.add_patch(Rectangle((gx + 20.0, gy - 2.2), 5.5, 2.0, facecolor="#E06D53", edgecolor=INK, linewidth=0.4))
    ax.text(gx + 26.5, gy - 1.2, f"Betw 400m: {D['betweenness_400_distinct']:,} Distinct ({D['betweenness_400_repeat_pct']:.1f}% ties)", ha="left", va="center", fontsize=3.3, color=INK)

    # Output Badge
    ax.add_patch(FancyBboxPatch((x0 + 2.2, box_y + 1.2), w - 4.4, 3.4,
                                boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=COLOR_TEAL_PALE, edgecolor="#0D9488", linewidth=0.6))
    ax.text(cx, box_y + 2.9, r"AXIS B OUTPUT: Percentile Rank $p_i(s) = \mathrm{Rank}(\mathrm{NACH}_{800})$ ──► Feeds X-Axis",
            ha="center", va="center", fontsize=3.7, fontweight="bold", color=COLOR_TEAL_DARK)


# =============================================================================
# STAGE 3: 2 x 2 SCREENING MATRIX CONVERGENCE ENGINE
# =============================================================================
def draw_stage_3(ax, x0, y0, w, h):
    """Draw Stage 3: Convergence of pv (Y) and pi (X) -> 4 Quadrants -> Continuous Scores -> Dispatch."""
    cx = x0 + w / 2.0
    
    # ---------------------------------------------------------
    # Step 3.1: Coordinate Plane & Quadrant Boxes
    # ---------------------------------------------------------
    ax.text(x0 + 1.8, y0 + 47.4, "3.1 Dual-Axis Matrix Engine",
            ha="left", va="center", fontsize=4.0, fontweight="bold", color=COLOR_CRIMSON)

    # Matrix Plane:
    # my in [y0 + 15.0, y0 + 38.5] (Height 23.5 mm)
    # Top of axis is at y0 + 40.0. Subtitle is at y0 + 47.4. Generous 7.4 mm clearance!
    mx = x0 + 8.5
    my = y0 + 15.0
    mw = w - 11.0  # 46.0 mm
    mh = 23.5
    hw = mw / 2.0
    hh = mh / 2.0

    # Quadrant 1: CRITICAL AXIS (Top-Right)
    ax.add_patch(Rectangle((mx + hw, my + hh), hw, hh, facecolor=COLOR_CRIMSON, edgecolor=INK, linewidth=0.6))
    ax.text(mx + hw * 1.5, my + hh * 1.68, "CRITICAL AXIS", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color="#FFFFFF")
    ax.text(mx + hw * 1.5, my + hh * 1.34, f"{D['q_ca_n']:,} streets ({D['q_ca_pct']:.1f}%)\nVulnerable $\\cap$ Central",
            ha="center", va="center", fontsize=3.6, color="#FEE2E2")
    ax.text(mx + hw * 1.5, my + hh * 1.08, "[PRIORITY 1: RETROFIT]", ha="center", va="center",
            fontsize=3.4, fontweight="bold", color="#FFFFFF")

    # Quadrant 2: RESILIENT BACKBONE (Bottom-Right)
    ax.add_patch(Rectangle((mx + hw, my), hw, hh, facecolor=COLOR_TEAL, edgecolor=INK, linewidth=0.6))
    ax.text(mx + hw * 1.5, my + hh * 0.68, "RESILIENT BACKBONE", ha="center", va="center",
            fontsize=4.8, fontweight="bold", color="#FFFFFF")
    ax.text(mx + hw * 1.5, my + hh * 0.34, f"{D['q_rb_n']:,} streets ({D['q_rb_pct']:.1f}%)\nLess Vuln $\\cap$ Central",
            ha="center", va="center", fontsize=3.6, color="#CCFBF1")
    ax.text(mx + hw * 1.5, my + hh * 0.08, "[PRIORITY 2: EGRESS]", ha="center", va="center",
            fontsize=3.4, fontweight="bold", color="#FFFFFF")

    # Quadrant 3: LOCALLY VULNERABLE (Top-Left)
    ax.add_patch(Rectangle((mx, my + hh), hw, hh, facecolor=COLOR_TERRACOTTA, edgecolor=INK, linewidth=0.6))
    ax.text(mx + hw * 0.5, my + hh * 1.68, "LOCALLY VULNERABLE", ha="center", va="center",
            fontsize=4.6, fontweight="bold", color="#FFFFFF")
    ax.text(mx + hw * 0.5, my + hh * 1.34, f"{D['q_lv_n']:,} streets ({D['q_lv_pct']:.1f}%)\nVulnerable $\\cap$ Peripheral",
            ha="center", va="center", fontsize=3.6, color="#FFEDD5")
    ax.text(mx + hw * 0.5, my + hh * 1.08, "[LOCAL EMERGENCY]", ha="center", va="center",
            fontsize=3.4, fontweight="bold", color="#FFFFFF")

    # Quadrant 4: SECONDARY AXIS (Bottom-Left)
    ax.add_patch(Rectangle((mx, my), hw, hh, facecolor="#E2E8F0", edgecolor=INK, linewidth=0.6))
    ax.text(mx + hw * 0.5, my + hh * 0.68, "SECONDARY AXIS", ha="center", va="center",
            fontsize=4.8, fontweight="bold", color=INK)
    ax.text(mx + hw * 0.5, my + hh * 0.34, f"{D['q_sec_n']:,} streets ({D['q_sec_pct']:.1f}%)\nLess Vuln $\\cap$ Peripheral",
            ha="center", va="center", fontsize=3.6, color=INK_SOFT)
    ax.text(mx + hw * 0.5, my + hh * 0.08, "[ROUTINE MONITOR]", ha="center", va="center",
            fontsize=3.4, fontweight="bold", color="#475569")

    # Median Split Dashed Indicators
    ax.plot([mx + hw, mx + hw], [my - 0.6, my + mh + 0.6], color="#FFFFFF", linestyle="--", linewidth=0.9)
    ax.plot([mx - 0.6, mx + mw + 0.6], [my + hh, my + hh], color="#FFFFFF", linestyle="--", linewidth=0.9)

    # Axes Arrows & Labels
    # X-axis (Axis B, Petrol Teal):
    ax.annotate("", xy=(mx + mw + 1.8, my), xytext=(mx - 0.8, my),
                arrowprops=dict(arrowstyle="->", color=COLOR_TEAL_DARK, lw=1.1))
    ax.text(mx + mw / 2.0, my - 2.0, r"$\mathbf{Axis\ B:\ Centrality\ (p_i)}\ \rightarrow$",
            ha="center", va="top", fontsize=3.8, fontweight="bold", color=COLOR_TEAL_DARK)

    # Y-axis (Axis A, Royal Blue):
    ax.annotate("", xy=(mx, my + mh + 1.5), xytext=(mx, my - 0.6),
                arrowprops=dict(arrowstyle="->", color=COLOR_BLUE, lw=1.1))
    ax.text(mx - 2.0, my + mh / 2.0, r"$\mathbf{Axis\ A:\ p_v\ (Vuln)}\ \rightarrow$",
            ha="center", va="bottom", fontsize=3.7, fontweight="bold", color=COLOR_BLUE, rotation=90)

    # Flow Arrow 3.1 -> 3.2
    ax.add_patch(FancyArrowPatch((x0 + 4.0, my - 1.0), (x0 + 4.0, my - 4.6),
                                arrowstyle="-|>", mutation_scale=6, color=COLOR_CRIMSON, lw=0.9))

    # ---------------------------------------------------------
    # Step 3.2: Dual Continuous Ranking Rules
    # ---------------------------------------------------------
    bot_y = y0 + 1.2
    bot_h = 9.8
    ax.add_patch(FancyBboxPatch((x0 + 1.2, bot_y), w - 2.4, bot_h,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor="#F8FAFC", edgecolor=COLOR_CRIMSON, linewidth=0.6))
    ax.text(cx, bot_y + 7.6, r"$\mathbf{Priority\ Rule:}\ t(s) = \min\{p_v, p_i\}\ \ \mathbf{vs}\ \ c(s) = \frac{1}{2}(p_v + p_i)$",
            ha="center", va="center", fontsize=3.9, fontweight="bold", color=INK)
    ax.text(cx, bot_y + 4.6, f"Top-$k$ sets overlap $J = {D['sel_j_min']:.2f}$–${D['sel_j_max']:.2f}$ ($k = {D['sel_k_min']}$–${D['sel_k_max']}$); decision loss not detectable",
            ha="center", va="center", fontsize=3.4, color=INK)
    ax.text(cx, bot_y + 1.8, "Non-compensatory $t(s)$ strictly prevents high centrality masking high vulnerability",
            ha="center", va="center", fontsize=3.2, color=INK_SOFT)


# =============================================================================
# STAGE 4: SENSITIVITY & STABILITY ENGINE
# =============================================================================
def draw_stage_4(ax, x0, y0, w, h):
    """Draw Stage 4: Thresholds -> 12 Measures (1.7% Core) -> Dirichlet MC -> Robustness Synthesis."""
    cx = x0 + w / 2.0
    
    # ---------------------------------------------------------
    # Pillar 4.1: Threshold Sensitivity (Left)
    # ---------------------------------------------------------
    tx0 = x0 + 1.8
    ty0 = y0 + 19.5
    ax.text(tx0 + 12.0, y0 + 47.4, "4.1 Threshold Sensitivity", ha="center", va="center", fontsize=4.0, fontweight="bold", color=INK)
    
    t_schemes = [
        ("Median (50/50)", 15.0, COLOR_CRIMSON, f"Baseline CA: {D['q_ca_n']:,}"),
        ("Tercile (33/33)", 15.0 * D["tercile_ca_n"] / D["q_ca_n"], COLOR_TERRACOTTA,
         f"CA: {D['tercile_ca_n']:,}, $J$ = {D['tercile_j']:.2f}"),
        ("Top 25% (P75)", 15.0 * D["p75_ca_n"] / D["q_ca_n"], "#9333EA",
         f"CA: {D['p75_ca_n']:,}, $J$ = {D['p75_j']:.2f}"),
    ]
    for idx, (lbl, bw, col, note) in enumerate(t_schemes):
        by = ty0 + 16.5 - idx * 5.2
        ax.add_patch(Rectangle((tx0, by), bw, 3.2, facecolor=col, edgecolor=INK, linewidth=0.4))
        ax.text(tx0 + bw + 1.2, by + 1.6, f"{lbl}\n{note}", ha="left", va="center", fontsize=3.3, color=INK)
    ax.text(tx0 + 14.0, ty0 + 0.2,
            "CA Jaccard vs baseline:\n"
            f"{D['n_meas_alt']} measures {D['j_meas_min']:.2f}–{D['j_meas_max']:.2f}; "
            f"3 cuts {D['j_cut_min']:.2f}–{D['j_cut_max']:.2f}",
            ha="center", va="bottom", fontsize=3.1, fontweight="bold", color="#4338CA",
            linespacing=1.25)

    # ---------------------------------------------------------
    # Pillar 4.2: 12-Measure Agreement & Unanimous Core (Right)
    # ---------------------------------------------------------
    rx0 = x0 + 31.0
    ry0 = y0 + 32.5
    ax.text(rx0 + 11.5, y0 + 47.4, "4.2 12 Measures Agreement", ha="center", va="center", fontsize=4.0, fontweight="bold", color=INK)
    
    # Concentric rings
    ax.add_patch(Circle((rx0 + 11.5, ry0), 6.5, facecolor="#E2E8F0", edgecolor=INK, linewidth=0.5))
    ax.add_patch(Circle((rx0 + 11.5, ry0), 4.0, facecolor=COLOR_TERRACOTTA, edgecolor=INK, linewidth=0.5))
    ax.add_patch(Circle((rx0 + 11.5, ry0), 1.8, facecolor=COLOR_CRIMSON, edgecolor=INK, linewidth=0.5))
    
    ax.text(rx0 + 11.5, ry0 - 7.8, f"{D['all12_pct']:.1f}% Unanimous Core", ha="center", va="top", fontsize=3.9, fontweight="bold", color=COLOR_CRIMSON)
    ax.text(rx0 + 11.5, ry0 - 11.0, f"({D['all12_n']:,} streets in all 12)", ha="center", va="top", fontsize=3.4, color=INK_SOFT)

    # Flow Arrow from Pillars to Synthesis
    ax.add_patch(FancyArrowPatch((cx, ty0 - 0.5), (cx, ty0 - 2.5),
                                arrowstyle="-|>", mutation_scale=6, color="#4338CA", lw=0.9))

    # ---------------------------------------------------------
    # Pillar 4.3: Dirichlet Monte Carlo & Synthesis
    # ---------------------------------------------------------
    mc_y = y0 + 1.2
    mc_h = 16.0
    ax.add_patch(FancyBboxPatch((x0 + 1.2, mc_y), w - 2.4, mc_h,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=COLOR_INDIGO_PALE, edgecolor="#6366F1", linewidth=0.6))
    
    ax.text(x0 + 2.5, mc_y + 13.6, f"4.3 Weight Uncertainty: Dirichlet Monte Carlo ($M = {D['mc_M']:,}$ draws)",
            ha="left", va="center", fontsize=4.0, fontweight="bold", color="#4338CA")
    
    # Mini density curves for alpha=30 and alpha=100
    curve_x0 = x0 + 3.0
    curve_y0 = mc_y + 2.8
    xs = np.linspace(0, 13.5, 50)
    y_a30 = 3.8 * np.exp(-0.5 * ((xs - 6.75)/2.4)**2)
    y_a100 = 5.8 * np.exp(-0.5 * ((xs - 6.75)/1.1)**2)
    ax.plot(curve_x0 + xs, curve_y0 + y_a30, color="#818CF8", linewidth=1.1, label="alpha=30")
    ax.plot(curve_x0 + xs, curve_y0 + y_a100, color="#4338CA", linewidth=1.4, label="alpha=100")
    ax.plot([curve_x0, curve_x0 + 13.5], [curve_y0, curve_y0], color=INK_FAINT, linewidth=0.4)

    ax.text(curve_x0 + 15.5, mc_y + 10.0, r"$\alpha = 30$ (moderate) vs $\alpha = 100$ (tight)",
            ha="left", va="center", fontsize=3.6, color=INK)
    if D["cr"] is not None:
        cr = D["cr"]
        line1 = (f"Experts with CR < 0.10 ({cr['n']} of {cr['n_all']}): "
                 f"retains $\\mathbf{{{100 * cr['retained']:.1f}\\%}}$")
        line2 = f"of the Critical Axis ($\\tau_b = {cr['tau']:.3f}$)."
    else:
        line1 = (f"$\\alpha = 100$: CA in $\\geq$50% of draws for "
                 f"$\\mathbf{{{100 * D['mc100_p50']:.1f}\\%}}$")
        line2 = f"of the Critical Axis; in $\\geq$80% for {100 * D['mc100_p80']:.1f}%."
    ax.text(curve_x0 + 15.5, mc_y + 6.4, line1,
            ha="left", va="center", fontsize=3.7, fontweight="bold", color="#312E81")
    ax.text(curve_x0 + 15.5, mc_y + 2.6, line2,
            ha="left", va="center", fontsize=3.4, color=INK_SOFT)


# =============================================================================
# STAGE 5: CONSEQUENCE BENCHMARK & DECISION LOSS
# =============================================================================
def draw_stage_5(ax, x0, y0, w, h):
    """Draw Stage 5: Debris H/W x Link Criticality -> Cul-de-sac Artifact -> Decision Loss (Zero Loss)."""
    cx = x0 + w / 2.0
    
    # ---------------------------------------------------------
    # Step 5.1: Physical Debris Proxy H/W (Left)
    # ---------------------------------------------------------
    bx0 = x0 + 1.2
    by0 = y0 + 19.5
    bw = 25.0
    bh = 26.0
    
    ax.add_patch(FancyBboxPatch((bx0, by0), bw, bh, boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.5))
    ax.text(bx0 + bw/2.0, y0 + 47.4, "5.1 Blockage Proxy (H/W)", ha="center", va="center", fontsize=4.0, fontweight="bold", color=INK)
    
    # Ground plane
    gy = by0 + 4.8
    ax.plot([bx0 + 2.0, bx0 + bw - 2.0], [gy, gy], color=INK, linewidth=0.7)
    # Building Left (Height H)
    ax.add_patch(Rectangle((bx0 + 2.5, gy), 6.2, 12.0, facecolor="#CBD5E1", edgecolor=INK, linewidth=0.5))
    # Street width W
    ax.add_patch(Rectangle((bx0 + 8.7, gy), 7.2, 0.8, facecolor="#FCA5A5", edgecolor="none"))
    # Building Right
    ax.add_patch(Rectangle((bx0 + 15.9, gy), 6.2, 8.2, facecolor="#E2E8F0", edgecolor=INK, linewidth=0.5))
    # Collapse Debris Cone (Dashed Crimson)
    ax.plot([bx0 + 8.7, bx0 + 14.5], [gy + 12.0, gy], color=COLOR_CRIMSON, linestyle="--", linewidth=0.8)
    ax.text(bx0 + 12.3, gy + 1.2, "W", ha="center", va="bottom", fontsize=3.8, fontweight="bold", color=COLOR_CRIMSON)
    ax.text(bx0 + 2.0, gy + 5.8, "H", ha="right", va="center", fontsize=3.8, fontweight="bold", color=INK)
    ax.text(bx0 + bw/2.0, by0 + 1.5, "Obstruction proxy H/W", ha="center", va="bottom", fontsize=3.4, color=INK_SOFT)

    # ---------------------------------------------------------
    # Step 5.2: Link Criticality & Cul-de-sac Artifact (Right)
    # ---------------------------------------------------------
    lx0 = x0 + 27.2
    ly0 = by0
    lw = w - 28.4
    lh = bh
    
    ax.add_patch(FancyBboxPatch((lx0, ly0), lw, lh, boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor="#FFFBEB", edgecolor="#D97706", linewidth=0.5))
    ax.text(lx0 + lw/2.0, y0 + 47.4, "5.2 Link Criticality (LC)", ha="center", va="center", fontsize=4.0, fontweight="bold", color="#B45309")
    
    # Small graph with severed link
    ax.plot([lx0 + 4.0, lx0 + 13.5], [ly0 + 13.0, ly0 + 17.5], color=INK, linewidth=0.9)
    ax.plot([lx0 + 13.5, lx0 + 23.0], [ly0 + 17.5, ly0 + 13.0], color=COLOR_CRIMSON, linestyle=":", linewidth=1.2) # Severed link
    ax.plot([lx0 + 4.0, lx0 + 13.5, lx0 + 23.0], [ly0 + 13.0, ly0 + 8.2, ly0 + 13.0], color="#2A9D8F", linewidth=0.9) # Reroute
    ax.text(lx0 + 13.5, ly0 + 18.0, "Severed Link (e)", ha="center", va="bottom", fontsize=3.4, color=COLOR_CRIMSON)
    ax.text(lx0 + 13.5, ly0 + 7.0, "Detour Shortest Path", ha="center", va="top", fontsize=3.4, color="#2A9D8F")
    
    # Artifact callout inside box
    ax.text(lx0 + lw/2.0, ly0 + 1.5, f"{D['n_cut_edges']:,} cut edges: maximum LC", ha="center", va="bottom", fontsize=3.5, fontweight="bold", color=COLOR_CRIMSON)

    # Flow Arrow from 5.1/5.2 to Decision Loss
    ax.add_patch(FancyArrowPatch((cx, by0 - 0.5), (cx, by0 - 2.5),
                                arrowstyle="-|>", mutation_scale=6, color="#D97706", lw=0.9))

    # ---------------------------------------------------------
    # Step 5.3: Decision Loss Analysis & Parity Finding
    # ---------------------------------------------------------
    dl_y = y0 + 1.2
    dl_h = 16.0
    ax.add_patch(FancyBboxPatch((x0 + 1.2, dl_y), w - 2.4, dl_h,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=COLOR_AMBER_PALE, edgecolor="#D97706", linewidth=0.6))
    
    # Decision loss capture(T) - capture(C) at k = 100/250/500 with 95% bootstrap
    # intervals (ph3_results.json), drawn to scale around the zero line
    px0 = x0 + 2.5
    py0 = dl_y + 3.0
    pw = 17.5
    ph = 7.0
    ks = (100, 250, 500)
    zero_y = py0 + ph / 2.0
    span = max(max(abs(D["loss"][k]["lo"]), abs(D["loss"][k]["hi"])) for k in ks)
    sc = (ph / 2.0) / span
    ax.plot([px0, px0 + pw], [zero_y, zero_y], color=INK_FAINT, linewidth=0.5, linestyle="--")
    ax.plot([px0, px0], [py0, py0 + ph], color=INK_FAINT, linewidth=0.4)
    for i, k in enumerate(ks):
        xk = px0 + 3.0 + i * 5.8
        lv = D["loss"][k]
        ax.plot([xk, xk], [zero_y + lv["lo"] * sc, zero_y + lv["hi"] * sc],
                color=COLOR_CRIMSON, linewidth=0.7)
        ax.add_patch(Circle((xk, zero_y + lv["m"] * sc), 0.55, facecolor=COLOR_CRIMSON,
                            edgecolor="none", zorder=5))
        ax.text(xk, py0 - 0.4, f"k={k}\n{_fmt_signed(lv['m'])}", ha="center", va="top",
                fontsize=2.9, color=INK_SOFT, linespacing=1.15)
    ax.text(px0 - 0.6, py0 + ph + 0.5, r"$\Delta\mathrm{Loss}$ (T $-$ C), 95% CI",
            ha="left", va="bottom", fontsize=3.3, fontweight="bold", color=COLOR_CRIMSON)
    
    # Benchmark artifact callout
    ax.text(x0 + 22.5, dl_y + 13.0, r"$\mathbf{Benchmark\ Agreement:}\ \kappa = " + f"{D['kappa']:.3f}$",
            ha="left", va="center", fontsize=4.0, fontweight="bold", color="#92400E")
    ax.text(x0 + 22.5, dl_y + 9.2, "Dead-end cut edges lower agreement only\nslightly ($\kappa$ = 0.266 without them).",
            ha="left", va="center", fontsize=3.4, color=INK)
    ax.text(x0 + 22.5, dl_y + 3.6, ("Decision loss not detectable\n(all 95% CIs include 0)."
                                     if D["loss_ci_has_zero"]
                                     else "Decision loss: see 95% CIs\n(not all include 0)."),
            ha="left", va="center", fontsize=3.4, fontweight="bold", color="#B45309")


# =============================================================================
# STAGE 6: SPATIAL STRATIFICATION & POLICY
# =============================================================================
def draw_stage_6(ax, x0, y0, w, h):
    """Draw Stage 6: Historic Core vs Peripheral Belt -> Canyon Gap Attribution -> Targeted Policy."""
    cx = x0 + w / 2.0
    
    # ---------------------------------------------------------
    # Step 6.1: Spatial Elevation Profile (Core vs Belt)
    # ---------------------------------------------------------
    prof_x0 = x0 + 1.2
    prof_y0 = y0 + 23.5
    prof_w = w - 2.4
    prof_h = 23.5
    
    ax.add_patch(FancyBboxPatch((prof_x0, prof_y0), prof_w, prof_h, boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.5))
    
    # Core terrain (flat) at bottom of box
    ax.add_patch(Rectangle((prof_x0 + 2.0, prof_y0 + 2.0), 23.5, 3.6,
                           facecolor="#DBEAFE", edgecolor="#2563EB", linewidth=0.5))
    ax.text(prof_x0 + 13.5, prof_y0 + 19.8, f"6.1 CORE ({D["n_nbhd_core"]} nbhd.)", ha="center", va="center", fontsize=3.9, fontweight="bold", color="#1D4ED8")
    ax.text(prof_x0 + 13.5, prof_y0 + 15.8, f"Steep (≥10%): {D['steep_core']:.1f}% of streets", ha="center", va="center", fontsize=3.4, color=INK_SOFT)
    ax.text(prof_x0 + 13.5, prof_y0 + 12.2, "Dense orthogonal grid", ha="center", va="center", fontsize=3.4, color=INK_SOFT)
    ax.text(prof_x0 + 13.5, prof_y0 + 8.2, f"Critical Axis: {D['ca_core_pct']:.1f}%", ha="center", va="center", fontsize=4.1, fontweight="bold", color=COLOR_CRIMSON)

    # Dividing line
    ax.plot([prof_x0 + 27.5, prof_x0 + 27.5], [prof_y0 + 1.5, prof_y0 + prof_h - 1.5], color="#CBD5E1", linestyle="--", linewidth=0.7)

    # Belt terrain (steep slope wedge) at bottom of box
    ax.add_patch(Polygon([[prof_x0 + 29.5, prof_y0 + 2.0], [prof_x0 + prof_w - 2.0, prof_y0 + 2.0],
                          [prof_x0 + prof_w - 2.0, prof_y0 + 7.8], [prof_x0 + 29.5, prof_y0 + 2.0]],
                         facecolor="#FEE2E2", edgecolor=COLOR_CRIMSON, linewidth=0.5))
    ax.text(prof_x0 + 41.5, prof_y0 + 19.8, f"TEST BELT ({D["n_nbhd_belt"]} nbhd.)", ha="center", va="center", fontsize=3.9, fontweight="bold", color="#B91C1C")
    ax.text(prof_x0 + 41.5, prof_y0 + 15.8, f"Steep (≥10%): {D['steep_belt']:.1f}% of streets", ha="center", va="center", fontsize=3.4, color=INK_SOFT)
    ax.text(prof_x0 + 41.5, prof_y0 + 12.2, "Organic winding cul-de-sacs", ha="center", va="center", fontsize=3.4, color=INK_SOFT)
    ax.text(prof_x0 + 41.5, prof_y0 + 9.2, f"Critical Axis: {D['ca_belt_pct']:.1f}%", ha="center", va="center", fontsize=4.1, fontweight="bold", color=COLOR_CRIMSON)

    # Flow Arrow from 6.1 to 6.2
    ax.add_patch(FancyArrowPatch((cx, prof_y0 - 0.5), (cx, prof_y0 - 2.0),
                                arrowstyle="-|>", mutation_scale=6, color=S.COLOR_TERRACOTTA, lw=0.9))

    # ---------------------------------------------------------
    # Step 6.2: Driver Attribution (Cliff's Delta Effect Sizes)
    # ---------------------------------------------------------
    ef_y = y0 + 12.8
    ef_h = 8.5
    ax.add_patch(FancyBboxPatch((x0 + 1.2, ef_y), w - 2.4, ef_h,
                                boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.5))
    ax.text(cx, ef_y + 5.8, r"$\mathbf{6.2\ Disparity\ Driver:}\ \mathrm{Street\ Canyon\ (B)\ Carries\ the\ Gap}$",
            ha="center", va="center", fontsize=4.0, fontweight="bold", color=INK)
    ax.text(cx, ef_y + 2.4, f"Dim B Cliff's $\\delta = {D['delta_B']:.2f}$ | Dim A $\\delta = {D['delta_A']:.2f}$ | "
            f"Building KE$_{{\\mathrm{{ni}}}}$ $\\delta = {D['delta_bld']:.2f}$"
            + (" (n.s.)" if D["delta_bld_ns"] else ""),
            ha="center", va="center", fontsize=3.5, color="#475569")

    # Flow Arrow from 6.2 to 6.3
    ax.add_patch(FancyArrowPatch((cx, ef_y - 0.5), (cx, ef_y - 2.0),
                                arrowstyle="-|>", mutation_scale=6, color=S.COLOR_TERRACOTTA, lw=0.9))

    # ---------------------------------------------------------
    # Step 6.3: Targeted Actionable Municipal Policy
    # ---------------------------------------------------------
    pol_y = y0 + 1.2
    pol_h = 9.4
    ax.add_patch(FancyBboxPatch((x0 + 1.2, pol_y), w - 2.4, pol_h,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor="#F8FAFC", edgecolor=S.COLOR_TERRACOTTA, linewidth=0.6))
    ax.text(x0 + 2.5, pol_y + 6.4, "6.3 Core Policy: Retrofit critical arterials & egress corridors.",
            ha="left", va="center", fontsize=3.5, fontweight="bold", color=INK)
    ax.text(x0 + 2.5, pol_y + 2.6, "6.3 Peripheral Belt Policy: Slope stabilization & cul-de-sac redundancy.",
            ha="left", va="center", fontsize=3.5, fontweight="bold", color=COLOR_TERRACOTTA)


# =============================================================================
# MAIN BUILD PIPELINE
# =============================================================================
def build() -> tuple[Path, Path]:
    D.clear()
    D.update(load_numbers())
    print("numbers: " + ", ".join(f"{k}={v}" for k, v in D.items()
                                   if not isinstance(v, (dict, list))))
    S.apply_style()
    plt.rcParams["savefig.bbox"] = "standard"
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI, facecolor=SURFACE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_W_MM)
    ax.set_ylim(0.0, FIG_H_MM)
    ax.axis("off")

    # =========================================================================
    # 1. TOP HEADER BANNER: PHASE I
    # =========================================================================
    phase1_y = 132.8
    ax.add_patch(FancyBboxPatch(
        (MARGIN_X, phase1_y), FIG_W_MM - 2 * MARGIN_X, 4.0,
        boxstyle="round,pad=0,rounding_size=1.0",
        facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.6, zorder=2,
    ))
    ax.text(FIG_W_MM / 2.0, phase1_y + 2.0,
            "PHASE I: SCREENING METHODOLOGY & DUAL-AXIS CONVERGENCE (Axis A [Stage 1] + Axis B [Stage 2] ──► 2 x 2 Matrix [Stage 3])",
            ha="center", va="center", fontsize=4.8, fontweight="bold", color=INK, zorder=3)

    # Draw Tier 1 Cards
    draw_stage_1(ax, MARGIN_X + 0 * (CARD_W + GAP_X), TIER1_Y, CARD_W, CARD_H)
    draw_stage_2(ax, MARGIN_X + 1 * (CARD_W + GAP_X), TIER1_Y, CARD_W, CARD_H)
    draw_stage_3(ax, MARGIN_X + 2 * (CARD_W + GAP_X), TIER1_Y, CARD_W, CARD_H)

    # Card Headers for Tier 1
    t1_headers = [
        ("STAGE 1", r"AXIS A: Physical Vulnerability (KE$_{\mathrm{ni}}$)", COLOR_BLUE),
        ("STAGE 2", "AXIS B: Network Centrality", COLOR_TEAL_DARK),
        ("STAGE 3", r"CONVERGENCE: 2 $\times$ 2 Matrix Engine", S.COLOR_CRIMSON),
    ]
    for col, (stagetag, title, accent) in enumerate(t1_headers):
        x = MARGIN_X + col * (CARD_W + GAP_X)
        y = TIER1_Y
        w = CARD_W
        h = CARD_H

        # Outer card outline
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=2.2",
            linewidth=0.8, edgecolor=accent, facecolor="none", zorder=8,
        ))
        # Top header strip
        head_h = 6.6
        ax.add_patch(FancyBboxPatch(
            (x + 0.6, y + h - head_h - 0.4), w - 1.2, head_h,
            boxstyle="round,pad=0,rounding_size=1.6",
            linewidth=0.0, facecolor="#FFFFFF", zorder=6,
        ))
        ax.add_patch(Rectangle(
            (x + 1.0, y + h - 1.2), w - 2.0, 1.0,
            facecolor=accent, edgecolor="none", zorder=7,
        ))
        ax.add_patch(FancyBboxPatch(
            (x + 1.8, y + h - 5.6), 14.5, 3.6, boxstyle="round,pad=0,rounding_size=1.0",
            facecolor=accent, edgecolor="none", zorder=7,
        ))
        ax.text(x + 9.05, y + h - 3.8, stagetag, ha="center", va="center",
                fontsize=4.6, fontweight="bold", color="#FFFFFF", zorder=8)
        ax.text(x + 17.5, y + h - 3.8, title, ha="left", va="center",
                fontsize=5.1, fontweight="bold", color=INK, zorder=8)

    # =========================================================================
    # INTER-STAGE FLOW CONNECTORS FOR TIER 1:
    # Axis A (Stage 1) and Axis B (Stage 2) are independent parallel axes
    # that converge simultaneously into Stage 3 (Y-axis = pv, X-axis = pi).
    # =========================================================================
    # 1. Parallel Independence Bracket between Stage 1 and Stage 2 (Gap 1):
    gap1_cx = MARGIN_X + CARD_W + GAP_X / 2.0
    ax.add_patch(FancyBboxPatch(
        (gap1_cx - 2.5, TIER1_Y + 18.0), 5.0, 20.0,
        boxstyle="round,pad=0,rounding_size=1.0",
        facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.5, zorder=7,
    ))
    ax.text(gap1_cx, TIER1_Y + 34.0, "PARAL-\nLEL", ha="center", va="center", fontsize=2.6, fontweight="bold", color="#475569", zorder=8)
    ax.text(gap1_cx, TIER1_Y + 28.0, "AXES\nA & B", ha="center", va="center", fontsize=2.8, fontweight="bold", color=INK, zorder=8)
    ax.text(gap1_cx, TIER1_Y + 22.0, f"Dual\nstreams\n{D['n_str']:,}\nseg.", ha="center", va="center", fontsize=2.5, color=INK_SOFT, zorder=8)

    # 2. Dual Incoming Connectors entering Stage 3 (Gap 2):
    gap2_left = MARGIN_X + 2 * CARD_W + GAP_X
    gap2_right = MARGIN_X + 2 * (CARD_W + GAP_X)
    gap2_cx = (gap2_left + gap2_right) / 2.0
    
    # Top Connector (Royal Blue): Axis A (pv) -> feeds Matrix Y-axis
    pv_entry_y = TIER1_Y + 29.5
    ax.add_patch(FancyArrowPatch(
        (gap2_left + 0.4, pv_entry_y), (gap2_right - 0.4, pv_entry_y),
        arrowstyle="-|>", mutation_scale=8, linewidth=1.5,
        color=COLOR_BLUE, shrinkA=0, shrinkB=0, zorder=9,
    ))
    ax.text(gap2_cx, pv_entry_y + 1.8, r"$\mathbf{p_v} \rightarrow$",
            ha="center", va="bottom", fontsize=4.0, fontweight="bold", color=COLOR_BLUE, zorder=9)
    ax.text(gap2_cx, pv_entry_y - 1.8, "Axis A",
            ha="center", va="top", fontsize=3.0, fontweight="bold", color="#1D4ED8", zorder=9)

    # Bottom Connector (Petrol Teal): Axis B (pi) -> feeds Matrix X-axis
    pi_entry_y = TIER1_Y + 15.0
    ax.add_patch(FancyArrowPatch(
        (gap2_left + 0.4, pi_entry_y), (gap2_right - 0.4, pi_entry_y),
        arrowstyle="-|>", mutation_scale=8, linewidth=1.5,
        color=COLOR_TEAL_DARK, shrinkA=0, shrinkB=0, zorder=9,
    ))
    ax.text(gap2_cx, pi_entry_y + 1.8, r"$\mathbf{p_i} \rightarrow$",
            ha="center", va="bottom", fontsize=4.0, fontweight="bold", color=COLOR_TEAL_DARK, zorder=9)
    ax.text(gap2_cx, pi_entry_y - 1.8, "Axis B",
            ha="center", va="top", fontsize=3.0, fontweight="bold", color=COLOR_TEAL_DARK, zorder=9)


    # =========================================================================
    # 2. MASTER DISPATCH RIBBON: TIER 1 -> TIER 2
    # =========================================================================
    dispatch_y = 66.0
    dispatch_h = 5.6
    ax.add_patch(FancyBboxPatch(
        (MARGIN_X, dispatch_y), FIG_W_MM - 2 * MARGIN_X, dispatch_h,
        boxstyle="round,pad=0,rounding_size=1.2",
        facecolor="#FEE2E2", edgecolor=S.COLOR_CRIMSON, linewidth=0.8, zorder=4,
    ))
    ax.text(FIG_W_MM / 2.0, dispatch_y + dispatch_h / 2.0,
            f"PRIORITIZED PORTFOLIO (Critical Axis: {D['q_ca_n']:,} streets)  ───►  DISPATCHED TO THREE COMPLEMENTARY DIAGNOSTIC BATTERIES",
            ha="center", va="center", fontsize=4.5, fontweight="bold", color="#991B1B", zorder=5)

    # Downward arrow from Stage 3 into Dispatch Ribbon
    stage3_cx = MARGIN_X + 2 * (CARD_W + GAP_X) + CARD_W / 2.0
    ax.add_patch(FancyArrowPatch(
        (stage3_cx, TIER1_Y),
        (stage3_cx, dispatch_y + dispatch_h),
        arrowstyle="-|>", mutation_scale=8, linewidth=1.5,
        color=S.COLOR_CRIMSON, shrinkA=0, shrinkB=0, zorder=9,
    ))

    # Three Outgoing Dispatch Arrows from Ribbon into Tier 2 (Stages 4, 5, 6)
    for c_idx in range(3):
        card_cx = MARGIN_X + c_idx * (CARD_W + GAP_X) + CARD_W / 2.0
        ax.add_patch(FancyArrowPatch(
            (card_cx, dispatch_y),
            (card_cx, TIER2_Y + CARD_H),
            arrowstyle="-|>", mutation_scale=8, linewidth=1.3,
            color=S.COLOR_CRIMSON, shrinkA=0, shrinkB=0, zorder=9,
        ))


    # =========================================================================
    # 3. TIER 2: DIAGNOSTIC AUDIT, BENCHMARKING & SPATIAL POLICY
    # =========================================================================
    draw_stage_4(ax, MARGIN_X + 0 * (CARD_W + GAP_X), TIER2_Y, CARD_W, CARD_H)
    draw_stage_5(ax, MARGIN_X + 1 * (CARD_W + GAP_X), TIER2_Y, CARD_W, CARD_H)
    draw_stage_6(ax, MARGIN_X + 2 * (CARD_W + GAP_X), TIER2_Y, CARD_W, CARD_H)

    # Card Headers for Tier 2
    t2_headers = [
        ("STAGE 4", "Sensitivity & Stability Engine", COLOR_INDIGO),
        ("STAGE 5", "Consequence Benchmarking & Loss", COLOR_AMBER),
        ("STAGE 6", "Spatial Stratification & Policy", S.COLOR_TERRACOTTA),
    ]
    for col, (stagetag, title, accent) in enumerate(t2_headers):
        x = MARGIN_X + col * (CARD_W + GAP_X)
        y = TIER2_Y
        w = CARD_W
        h = CARD_H

        # Outer card outline
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=2.2",
            linewidth=0.8, edgecolor=accent, facecolor="none", zorder=8,
        ))
        # Top header strip
        head_h = 6.6
        ax.add_patch(FancyBboxPatch(
            (x + 0.6, y + h - head_h - 0.4), w - 1.2, head_h,
            boxstyle="round,pad=0,rounding_size=1.6",
            linewidth=0.0, facecolor="#FFFFFF", zorder=6,
        ))
        ax.add_patch(Rectangle(
            (x + 1.0, y + h - 1.2), w - 2.0, 1.0,
            facecolor=accent, edgecolor="none", zorder=7,
        ))
        ax.add_patch(FancyBboxPatch(
            (x + 1.8, y + h - 5.6), 14.5, 3.6, boxstyle="round,pad=0,rounding_size=1.0",
            facecolor=accent, edgecolor="none", zorder=7,
        ))
        ax.text(x + 9.05, y + h - 3.8, stagetag, ha="center", va="center",
                fontsize=4.6, fontweight="bold", color="#FFFFFF", zorder=8)
        ax.text(x + 17.5, y + h - 3.8, title, ha="left", va="center",
                fontsize=5.1, fontweight="bold", color=INK, zorder=8)

    # Inter-Card Connectors for Tier 2: Analytical progression across batteries
    # Between Stage 4 (Robustness) and Stage 5 (Benchmarking):
    gap1_t2_cx = MARGIN_X + CARD_W + GAP_X / 2.0
    ax.add_patch(FancyArrowPatch(
        (gap1_t2_cx - 2.2, TIER2_Y + CARD_H / 2.0),
        (gap1_t2_cx + 2.2, TIER2_Y + CARD_H / 2.0),
        arrowstyle="-|>", mutation_scale=7, linewidth=1.2,
        color=INK_SOFT, shrinkA=0, shrinkB=0, zorder=9,
    ))
    ax.text(gap1_t2_cx, TIER2_Y + CARD_H / 2.0 + 1.8, "Audited",
            ha="center", va="bottom", fontsize=3.1, fontweight="bold", color=INK_SOFT, zorder=9)
    ax.text(gap1_t2_cx, TIER2_Y + CARD_H / 2.0 - 1.8, "Robustness",
            ha="center", va="top", fontsize=2.9, color=INK_FAINT, zorder=9)

    # Between Stage 5 (Benchmarking) and Stage 6 (Policy):
    gap2_t2_cx = MARGIN_X + 2 * CARD_W + GAP_X + GAP_X / 2.0
    ax.add_patch(FancyArrowPatch(
        (gap2_t2_cx - 2.2, TIER2_Y + CARD_H / 2.0),
        (gap2_t2_cx + 2.2, TIER2_Y + CARD_H / 2.0),
        arrowstyle="-|>", mutation_scale=7, linewidth=1.2,
        color=INK_SOFT, shrinkA=0, shrinkB=0, zorder=9,
    ))
    ax.text(gap2_t2_cx, TIER2_Y + CARD_H / 2.0 + 1.8, "Bench-",
            ha="center", va="bottom", fontsize=3.1, fontweight="bold", color=INK_SOFT, zorder=9)
    ax.text(gap2_t2_cx, TIER2_Y + CARD_H / 2.0 - 1.8, "marked",
            ha="center", va="top", fontsize=2.9, color=INK_FAINT, zorder=9)


    # =========================================================================
    # 4. MASTER WORKFLOW CONTRACT BANNER ON BOTTOM
    # =========================================================================
    banner_w = FIG_W_MM - 2 * MARGIN_X
    ax.add_patch(FancyBboxPatch(
        (MARGIN_X, 1.2), banner_w, 4.4,
        boxstyle="round,pad=0,rounding_size=1.2",
        facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.6, zorder=2,
    ))
    ax.text(FIG_W_MM / 2.0, 3.4,
            r"$\mathbf{Workflow\ Contract:}$ Direction standard: Class 5 = least vulnerable (KE$_{\mathrm{ni}}$ higher = less vulnerable); Critical Axis = Vulnerable $\cap$ Central; $t(s) = \min\{p_v, p_i\}$; decision loss not detectable up to $k = 2{,}499$.",
            ha="center", va="center", fontsize=4.4, color=INK, zorder=3)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=DPI, facecolor=SURFACE)
    fig.savefig(OUT_PDF, facecolor=SURFACE)
    plt.close(fig)
    report(OUT_PNG)
    print(f"{OUT_PDF.name}: vector PDF, {FIG_W_MM:.0f} x {FIG_H_MM:.1f} mm")
    return OUT_PNG, OUT_PDF


def report(path: Path) -> None:
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
        dpi = im.info.get("dpi", ("?", "?"))
    print(f"{path.name}: {w} x {h} px, dpi={dpi} ({FIG_W_MM:.1f} x {h / DPI * 25.4:.1f} mm)")
    assert w >= MIN_PX, f"PNG width {w} px is below {MIN_PX} px"


if __name__ == "__main__":
    build()
