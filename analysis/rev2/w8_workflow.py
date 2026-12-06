"""Rev2 W8 -- Build new publication workflow figure fig_r2_workflow.(png|pdf).

Depicts the revised Paper 03 methodology (manuscript/rev2_nh/sections/methods.tex):
  Row 1: Four input groups (colour-coded: KE_ni inputs vs independent inputs)
  Row 2: Three axes (Vulnerability KE_ni, Centrality, Ground-condition score H)
  Row 3: Screening rules -> Priority lists L1-L9
  Row 4: Three evaluation tests (uncertainty, observed damage, emergency access)
  Row 5: Operational output (rule for selecting and reporting priority streets)

Specifications:
  - 174 mm wide x 142 mm high, 300 dpi PNG + deterministic vector PDF
  - Clean matplotlib boxes and arrows (no 3D, no icons)
  - All text >= 6.5 pt at print size
  - Counts read from outputs/ph1_results.json and outputs/ph2_results.json

Run:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts\\rev2\\w8_workflow.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
PAPER_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import figures_style as S  # noqa: E402
import p03_common as C  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# CONSTANTS & PALETTE
# =============================================================================
SEED = C.SEED
np.random.seed(SEED)

MM = 1.0 / 25.4
DPI = 300
FIG_W_MM = 174.0
FIG_H_MM = 142.0

OUT_DIR = PAPER_DIR / "outputs"
FIG_DIR = PAPER_DIR / "figures" / "rev2"
STEM = "fig_r2_workflow"

# House palette (from figures_style.py) + soft tints for clean boxes
INK = S.INK                       # #2C3E50
INK_SOFT = S.INK_SOFT             # #475569
SURFACE = S.SURFACE               # #FFFFFF

# Role 1: Inputs used in KE_ni (Warm Terracotta)
KE_EDGE = S.COLOR_TERRACOTTA      # #E06D53
KE_FILL = "#FDF3F0"
KE_HEAD = "#F8DDD5"
KE_TEXT = "#8F3622"

# Role 2: Independent inputs (not in KE_ni) (Petrol Teal)
IND_EDGE = S.COLOR_TEAL           # #2A9D8F
IND_FILL = "#F0FAF8"
IND_HEAD = "#D4F0EC"
IND_TEXT = "#186259"

# Role 3: Screening & Evaluation Stages (Slate)
PROC_EDGE = "#64748B"
PROC_FILL = "#F8FAFC"
PROC_HEAD = "#E2E8F0"
PROC_TEXT = INK

# Role 4: Operational Output (Soft Brick Crimson)
OUT_EDGE = S.COLOR_CRIMSON        # #C84B5B
OUT_FILL = "#FDF2F4"
OUT_HEAD = "#F6D5DA"
OUT_TEXT = "#8B2635"

ARROW_DARK = "#475569"

# Typography (every font >= 6.5 pt at 174 mm print width)
FS_STAGE = 6.8
FS_TITLE = 7.2
FS_BODY = 6.6
FS_LABEL = 6.6
FS_LEGEND = 6.7
FS_OUT_TITLE = 7.5
FS_OUT_BODY = 6.8


# =============================================================================
# DATA LOADER (no hard-coded counts)
# =============================================================================
def load_counts() -> dict[str, int]:
    """Read district counts and expert count from pipeline JSON outputs."""
    ph1 = json.loads((OUT_DIR / "ph1_results.json").read_text(encoding="utf-8"))
    ph2 = json.loads((OUT_DIR / "ph2_results.json").read_text(encoding="utf-8"))
    return {
        "n_bld": int(ph1["n_bld_district"]),
        "n_str": int(ph1["n_str_district"]),
        "n_experts": int(ph2["wt_experts_cr_lt_010_n_experts_total"]),
        "n_ind": len(C.DIM_A) + len(C.DIM_B) + len(C.DIM_C),
        "n_meas": len(C.IMPORTANCE_COLS),
    }


# =============================================================================
# DRAWING HELPERS
# =============================================================================
def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body_lines: list[str],
    *,
    edge: str,
    fill: str,
    head_fill: str,
    title_color: str,
    head_h: float = 5.0,
    lw: float = 0.85,
    body_fs: float = FS_BODY,
    title_fs: float = FS_TITLE,
    body_align: str = "left",
    zorder: int = 10,
) -> None:
    """Draw a clean rounded box with a tinted header band and crisp body text."""
    # Main card background
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0,rounding_size=1.4",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(card)

    # Header band (clipped cleanly inside top of card via slight inset)
    inset = 0.22
    head = FancyBboxPatch(
        (x + inset, y + h - head_h),
        w - 2 * inset,
        head_h - inset,
        boxstyle="round,pad=0,rounding_size=1.1",
        facecolor=head_fill,
        edgecolor="none",
        zorder=zorder + 1,
    )
    ax.add_patch(head)
    # Square off bottom corners of header band
    ax.add_patch(
        plt.Rectangle(
            (x + inset, y + h - head_h),
            w - 2 * inset,
            1.2,
            facecolor=head_fill,
            edgecolor="none",
            zorder=zorder + 1,
        )
    )
    # Subtle divider below header
    ax.plot(
        [x + inset, x + w - inset],
        [y + h - head_h, y + h - head_h],
        color=edge,
        linewidth=0.45,
        alpha=0.55,
        zorder=zorder + 2,
    )

    # Title text
    ax.text(
        x + w / 2.0,
        y + h - head_h / 2.0,
        title,
        ha="center",
        va="center",
        fontsize=title_fs,
        fontweight="bold",
        color=title_color,
        zorder=zorder + 3,
    )

    # Body text
    body_text = "\n".join(body_lines)
    body_cy = y + (h - head_h) / 2.0
    if body_align == "left":
        tx = x + 2.0
        ha = "left"
    else:
        tx = x + w / 2.0
        ha = "center"
    ax.text(
        tx,
        body_cy,
        body_text,
        ha=ha,
        va="center",
        fontsize=body_fs,
        color=INK,
        linespacing=1.28,
        zorder=zorder + 3,
    )


def draw_stage_tag(ax: plt.Axes, y: float, h: float, label: str) -> None:
    """Draw a subtle vertical stage label in the left margin."""
    x = 2.0
    w = 7.2
    pill = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0,rounding_size=1.0",
        facecolor="#F1F5F9",
        edgecolor="#CBD5E1",
        linewidth=0.55,
        zorder=5,
    )
    ax.add_patch(pill)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        label,
        ha="center",
        va="center",
        rotation=90,
        fontsize=FS_STAGE,
        fontweight="bold",
        color=INK_SOFT,
        zorder=6,
    )


def draw_arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    color: str = ARROW_DARK,
    lw: float = 0.95,
    ls: str = "-",
    zorder: int = 8,
) -> None:
    """Draw a crisp straight arrow from p1 to p2."""
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=3.4,head_width=2.1",
        color=color,
        linewidth=lw,
        linestyle=ls,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)


# =============================================================================
# MAIN FIGURE BUILDER
# =============================================================================
def build_workflow() -> tuple[Path, Path]:
    S.apply_style()
    plt.rcParams["savefig.bbox"] = "standard"

    counts = load_counts()

    fig = plt.figure(figsize=(FIG_W_MM * MM, FIG_H_MM * MM), dpi=DPI, facecolor=SURFACE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_W_MM)
    ax.set_ylim(0.0, FIG_H_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    # -------------------------------------------------------------------------
    # Horizontal geometry
    # Left stage strip: x = 2.0 .. 9.2
    # Main content area: x = 11.2 .. 171.8 (width = 160.6 mm)
    # -------------------------------------------------------------------------
    X0 = 11.2
    X1 = 171.8
    W_FULL = X1 - X0  # 160.6 mm

    # Right bypass channel for Independent Outcomes (Row 1 -> Row 4):
    # Rows 2 and 3 span X0 .. X_MAIN_R, leaving a 13.8 mm lane on the right
    BYPASS_LANE_W = 13.8
    X_MAIN_R = X1 - BYPASS_LANE_W  # 158.0 mm
    W_MAIN = X_MAIN_R - X0         # 146.8 mm
    X_BYPASS = X_MAIN_R + BYPASS_LANE_W / 2.0  # 164.9 mm

    # -------------------------------------------------------------------------
    # Vertical geometry (mm, bottom to top)
    # -------------------------------------------------------------------------
    Y_R5, H_R5 = 2.2, 13.0         # 2.2 .. 15.2   Output
    Y_R4, H_R4 = 20.4, 30.6        # 20.4 .. 51.0  Three tests
    Y_R3, H_R3 = 58.6, 20.0        # 58.6 .. 78.6  Screening rules
    Y_R2, H_R2 = 84.4, 23.6        # 84.4 .. 108.0 Axes
    Y_R1, H_R1 = 113.6, 20.6       # 113.6 .. 134.2 Inputs
    Y_LEG = 138.2                  # Top legend strip

    # -------------------------------------------------------------------------
    # TOP LEGEND BAR (colour-coding KE_ni inputs vs independent inputs)
    # -------------------------------------------------------------------------
    leg_handles = [
        Patch(facecolor=KE_FILL, edgecolor=KE_EDGE, linewidth=0.9, label="Inputs used in $\\mathrm{KE}_{ni}$"),
        Patch(facecolor=IND_FILL, edgecolor=IND_EDGE, linewidth=0.9, label="Independent inputs (not in $\\mathrm{KE}_{ni}$)"),
        Patch(facecolor=PROC_FILL, edgecolor=PROC_EDGE, linewidth=0.9, label="Screening & evaluation stages"),
        Patch(facecolor=OUT_FILL, edgecolor=OUT_EDGE, linewidth=0.9, label="Operational output"),
    ]
    ax.legend(
        handles=leg_handles,
        loc="center",
        bbox_to_anchor=(0.52, Y_LEG / FIG_H_MM),
        ncol=4,
        frameon=False,
        fontsize=FS_LEGEND,
        handlelength=1.4,
        handleheight=0.9,
        columnspacing=1.2,
        handletextpad=0.45,
    )

    # -------------------------------------------------------------------------
    # LEFT STAGE LABELS
    # -------------------------------------------------------------------------
    draw_stage_tag(ax, Y_R1, H_R1, "1  INPUTS")
    draw_stage_tag(ax, Y_R2, H_R2, "2  AXES")
    draw_stage_tag(ax, Y_R3, H_R3, "3  LISTS")
    draw_stage_tag(ax, Y_R4, H_R4, "4  TESTS")
    draw_stage_tag(ax, Y_R5, H_R5, "5  OUT")

    # -------------------------------------------------------------------------
    # ROW 1: FOUR INPUT GROUPS
    # -------------------------------------------------------------------------
    gap1 = 2.6
    w1 = (W_FULL - 3 * gap1) / 4.0  # 38.2 mm each
    r1_xs = [X0 + i * (w1 + gap1) for i in range(4)]

    draw_box(
        ax, r1_xs[0], Y_R1, w1, H_R1,
        title="Inventory",
        body_lines=[
            f"Municipal buildings ({counts['n_bld']:,})",
            f"& streets ({counts['n_str']:,})",
            "MAKS register, DASK policies",
            "Assembly areas",
        ],
        edge=KE_EDGE, fill=KE_FILL, head_fill=KE_HEAD, title_color=KE_TEXT,
        head_h=4.6, body_fs=6.5,
    )
    draw_box(
        ax, r1_xs[1], Y_R1, w1, H_R1,
        title="Street network",
        body_lines=[
            "District centreline graph",
            "+1 km buffer (centrality)",
            "+3 km buffer (emergency",
            "access detours & facilities)",
        ],
        edge=IND_EDGE, fill=IND_FILL, head_fill=IND_HEAD, title_color=IND_TEXT,
        head_h=4.6, body_fs=6.5,
    )
    draw_box(
        ax, r1_xs[2], Y_R1, w1, H_R1,
        title="Ground conditions",
        body_lines=[
            "TBDY site class ($V_{s30}$)",
            "Liquefaction zonation",
            "MTA mapped landslides",
            "(debris-flow layer excluded)",
        ],
        edge=IND_EDGE, fill=IND_FILL, head_fill=IND_HEAD, title_color=IND_TEXT,
        head_h=4.6, body_fs=6.5,
    )
    draw_box(
        ax, r1_xs[3], Y_R1, w1, H_R1,
        title="Independent outcomes",
        body_lines=[
            "AFAD 2020 inspections",
            "+ USGS ShakeMap",
            "OSM hospitals & fire stations",
            "(assembly areas excluded)",
        ],
        edge=IND_EDGE, fill=IND_FILL, head_fill=IND_HEAD, title_color=IND_TEXT,
        head_h=4.6, body_fs=6.5,
    )

    # -------------------------------------------------------------------------
    # ROW 2: THREE AXES (spanning X0 .. X_MAIN_R)
    # -------------------------------------------------------------------------
    gap2 = 2.8
    w2 = (W_MAIN - 2 * gap2) / 3.0  # 47.07 mm each
    r2_xs = [X0 + i * (w2 + gap2) for i in range(3)]

    draw_box(
        ax, r2_xs[0], Y_R2, w2, H_R2,
        title="Vulnerability index ($\\mathrm{KE}_{ni}$)",
        body_lines=[
            f"{counts['n_ind']} indicators (A, B, C; streets A+B",
            "via 30 m buffer); class 5 = least vuln.",
            f"AHP / BWM weights ({counts['n_experts']} experts)",
            "Provenance audit & variants V0–V7",
        ],
        edge=KE_EDGE, fill=KE_FILL, head_fill=KE_HEAD, title_color=KE_TEXT,
        head_h=4.8, body_fs=6.5,
    )
    draw_box(
        ax, r2_xs[1], Y_R2, w2, H_R2,
        title="Network centrality",
        body_lines=[
            f"{counts['n_meas']} segment measures (+1 km buffer)",
            "Primary: NACH 800 m (10-min walk)",
            "Angular (NACH, NAIN) vs metric /",
            "density (betw., harm., reach, gravity)",
        ],
        edge=IND_EDGE, fill=IND_FILL, head_fill=IND_HEAD, title_color=IND_TEXT,
        head_h=4.8, body_fs=6.5,
    )
    draw_box(
        ax, r2_xs[2], Y_R2, w2, H_R2,
        title="Ground-condition score ($H$)",
        body_lines=[
            "Ordinal $H \\in \\{1, 2, 3\\}$ (length-weighted",
            "majority site & liquefaction classes):",
            "$H=3$ (ZE/ZF or high liq.), $H=2$ (ZD),",
            "$H=1$ (other); landslide flag separate",
        ],
        edge=IND_EDGE, fill=IND_FILL, head_fill=IND_HEAD, title_color=IND_TEXT,
        head_h=4.8, body_fs=6.5,
    )

    # Arrows: Row 1 -> Row 2 (direct vertical drops aligned to overlapping x)
    # 1.1 -> 2.1
    x_a1 = r1_xs[0] + w1 / 2.0
    draw_arrow(ax, (x_a1, Y_R1), (x_a1, Y_R2 + H_R2), color=KE_EDGE, lw=1.0)
    # 1.2 -> 2.2
    x_a2 = r1_xs[1] + w1 * 0.62
    draw_arrow(ax, (x_a2, Y_R1), (x_a2, Y_R2 + H_R2), color=IND_EDGE, lw=1.0)
    # 1.3 -> 2.3
    x_a3 = r1_xs[2] + w1 * 0.68
    draw_arrow(ax, (x_a3, Y_R1), (x_a3, Y_R2 + H_R2), color=IND_EDGE, lw=1.0)

    # -------------------------------------------------------------------------
    # ROW 3: SCREENING RULES -> PRIORITY LISTS L1-L9 (spanning X0 .. X_MAIN_R)
    # -------------------------------------------------------------------------
    r3_head_h = 4.8
    r3_card = FancyBboxPatch(
        (X0, Y_R3), W_MAIN, H_R3,
        boxstyle="round,pad=0,rounding_size=1.4",
        facecolor=PROC_FILL, edgecolor=PROC_EDGE, linewidth=0.9, zorder=10,
    )
    ax.add_patch(r3_card)
    inset = 0.22
    ax.add_patch(
        FancyBboxPatch(
            (X0 + inset, Y_R3 + H_R3 - r3_head_h), W_MAIN - 2 * inset, r3_head_h - inset,
            boxstyle="round,pad=0,rounding_size=1.1",
            facecolor=PROC_HEAD, edgecolor="none", zorder=11,
        )
    )
    ax.add_patch(
        plt.Rectangle(
            (X0 + inset, Y_R3 + H_R3 - r3_head_h), W_MAIN - 2 * inset, 1.2,
            facecolor=PROC_HEAD, edgecolor="none", zorder=11,
        )
    )
    ax.plot(
        [X0 + inset, X0 + W_MAIN - inset],
        [Y_R3 + H_R3 - r3_head_h, Y_R3 + H_R3 - r3_head_h],
        color=PROC_EDGE, linewidth=0.45, alpha=0.55, zorder=12,
    )
    ax.text(
        X0 + W_MAIN / 2.0,
        Y_R3 + H_R3 - r3_head_h / 2.0,
        "Screening rules  $\\rightarrow$  Priority lists L1–L9 (top $k$ streets: $k = 100, 250, 500, 589, 1\\,177$)",
        ha="center", va="center", fontsize=FS_TITLE, fontweight="bold", color=PROC_TEXT, zorder=13,
    )

    # 3-column structured grid of L1-L9 inside Row 3
    col_xs = [X0 + 2.2, X0 + 49.0, X0 + 96.4]
    row_ys = [Y_R3 + 11.4, Y_R3 + 7.4, Y_R3 + 3.4]
    list_grid = [
        [
            "L1  Two-axis CA: $t = \\min(p_v, p_i)$",
            "L2  Composite: $c = (p_v + p_i)/2$",
            "L3  Centrality only: $p_i$",
        ],
        [
            "L4  Vulnerability only: $p_v$",
            "L5  Stability tiers ($n_{12} \\geq 9$ / $5$–$8$)",
            "L6  Random baseline (200 draws)",
        ],
        [
            "L7  Hazard-conditioned CA ($H$, then $t$)",
            "L8  Three-axis composite: $c_3$",
            "L9  Consensus (12-meas. median)",
        ],
    ]
    for r_idx, row_items in enumerate(list_grid):
        for c_idx, txt in enumerate(row_items):
            ax.text(
                col_xs[c_idx], row_ys[r_idx], txt,
                ha="left", va="center", fontsize=6.5, color=INK, zorder=13,
            )

    # Arrows: Row 2 -> Row 3 with percentile-rank axis labels
    axis_labels = [
        (r2_xs[0] + w2 / 2.0, "$p_v$ ($-\\mathrm{KE}_{ni}$ rank)", KE_EDGE),
        (r2_xs[1] + w2 / 2.0, "$p_i$ (centrality rank)", IND_EDGE),
        (r2_xs[2] + w2 / 2.0, "$p_h$ ($H$ rank)", IND_EDGE),
    ]
    for xc, lbl, col in axis_labels:
        draw_arrow(ax, (xc, Y_R2), (xc, Y_R3 + H_R3), color=col, lw=1.0)
        ax.text(
            xc + 1.6,
            (Y_R2 + Y_R3 + H_R3) / 2.0,
            lbl,
            ha="left", va="center", fontsize=6.5, color=INK_SOFT, zorder=14,
        )

    # -------------------------------------------------------------------------
    # ROW 4: THREE EVALUATION TESTS (spanning full width X0 .. X1)
    # -------------------------------------------------------------------------
    gap4 = 2.8
    w4 = (W_FULL - 2 * gap4) / 3.0  # 51.67 mm each
    r4_xs = [X0 + i * (w4 + gap4) for i in range(3)]

    draw_box(
        ax, r4_xs[0], Y_R4, w4, H_R4,
        title="(1) Sources of list uncertainty",
        body_lines=[
            "Perturb baseline CA (NACH 800, med.):",
            "• Provenance (V1–V5) & bounds (V6–V7)",
            "• Weights (6 fixed + Dirichlet MC)",
            "• Thresholds (tercile, P60, P75)",
            "• Centrality (11 alternative measures)",
            "Metrics: CA retention, Jaccard, $\\kappa$",
        ],
        edge=PROC_EDGE, fill=PROC_FILL, head_fill=PROC_HEAD, title_color=PROC_TEXT,
        head_h=5.0, body_fs=6.5,
    )
    draw_box(
        ax, r4_xs[1], Y_R4, w4, H_R4,
        title="(2) Observed-damage check",
        body_lines=[
            "2020 AFAD MOD+ street outcomes",
            "(30 m buffer; assessed buildings)",
            "Raw & exposure-controlled AUC",
            "(within assessed-count quintiles;",
            "neighbourhood-block bootstrap)",
            "Scores: $p_v$, $p_i$, $c$, $t$ & hazard-aug.",
        ],
        edge=PROC_EDGE, fill=PROC_FILL, head_fill=PROC_HEAD, title_color=PROC_TEXT,
        head_h=5.0, body_fs=6.5,
    )
    draw_box(
        ax, r4_xs[2], Y_R4, w4, H_R4,
        title="(3) Emergency-access test",
        body_lines=[
            "4 failure models (200 shared draws):",
            "index, ground, mixed, empirical",
            "Protect top $k$ streets on +3 km graph",
            "to OSM hospitals & fire stations",
            "Share of expected access loss averted",
            "& maximum regret across models",
        ],
        edge=PROC_EDGE, fill=PROC_FILL, head_fill=PROC_HEAD, title_color=PROC_TEXT,
        head_h=5.0, body_fs=6.5,
    )

    # Arrows: Row 3 -> Row 4 (three vertical drops)
    t1_x = r4_xs[0] + w4 * 0.50
    t2_x = r4_xs[1] + w4 * 0.36
    t3_x = r4_xs[2] + w4 * 0.30  # ~135.7 mm (well inside X_MAIN_R = 158.0)
    for tx in (t1_x, t2_x, t3_x):
        draw_arrow(ax, (tx, Y_R3), (tx, Y_R4 + H_R4), color=ARROW_DARK, lw=1.0, zorder=8)

    # -------------------------------------------------------------------------
    # RIGHT BYPASS CHANNEL: Independent outcomes (Box 1.4) -> Tests (2) & (3)
    # -------------------------------------------------------------------------
    y_bus = Y_R4 + H_R4 + 3.6  # mid-gap between Row 3 and Row 4
    # Main vertical trunk down the right bypass lane
    ax.plot(
        [X_BYPASS, X_BYPASS],
        [Y_R1, y_bus],
        color=IND_EDGE, linewidth=1.1, linestyle="--", zorder=7,
    )
    # Vertical label along bypass channel
    ax.text(
        X_BYPASS + 2.1,
        (Y_R2 + Y_R3 + H_R3) / 2.0 + 3.0,
        "Independent validation & destinations",
        ha="center", va="center", rotation=90,
        fontsize=6.5, color=IND_TEXT, fontweight="bold", zorder=14,
    )
    # Branch 1: straight down into Test (3)
    draw_arrow(ax, (X_BYPASS, y_bus), (X_BYPASS, Y_R4 + H_R4), color=IND_EDGE, lw=1.1, ls="--", zorder=9)
    # Branch 2: horizontal bus left to Test (2), with crisp white halo over t3_x crossing
    t2_ind_x = r4_xs[1] + w4 * 0.74
    ax.plot(
        [X_BYPASS, t2_ind_x],
        [y_bus, y_bus],
        color=SURFACE, linewidth=2.8, zorder=8.5,
    )
    ax.plot(
        [X_BYPASS, t2_ind_x],
        [y_bus, y_bus],
        color=IND_EDGE, linewidth=1.1, linestyle="--", zorder=9,
    )
    draw_arrow(ax, (t2_ind_x, y_bus), (t2_ind_x, Y_R4 + H_R4), color=IND_EDGE, lw=1.1, ls="--", zorder=9)

    # -------------------------------------------------------------------------
    # ROW 5: OPERATIONAL OUTPUT (full width X0 .. X1)
    # -------------------------------------------------------------------------
    draw_box(
        ax, X0, Y_R5, W_FULL, H_R5,
        title="Operational rule for selecting and reporting priority streets",
        body_lines=[
            "Choice of screening rule grounded in accessibility loss and minimax regret; transparent reporting of dominant",
            "uncertainty sources (centrality measure, thresholds, weights, provenance) and ground-condition conditioning.",
        ],
        edge=OUT_EDGE, fill=OUT_FILL, head_fill=OUT_HEAD, title_color=OUT_TEXT,
        head_h=4.6, body_fs=FS_OUT_BODY, title_fs=FS_OUT_TITLE, body_align="center",
    )

    # Arrows: Row 4 -> Row 5 (three vertical drops)
    for x_r4 in r4_xs:
        xc = x_r4 + w4 / 2.0
        draw_arrow(ax, (xc, Y_R4), (xc, Y_R5 + H_R5), color=OUT_EDGE, lw=1.0, zorder=8)

    # -------------------------------------------------------------------------
    # SAVE PNG (300 dpi) & VECTOR PDF
    # -------------------------------------------------------------------------
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{STEM}.png"
    pdf_path = FIG_DIR / f"{STEM}.pdf"

    fig.savefig(png_path, dpi=DPI, facecolor=SURFACE, bbox_inches=None)
    fig.savefig(
        pdf_path,
        facecolor=SURFACE,
        bbox_inches=None,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)

    from PIL import Image
    with Image.open(png_path) as im:
        w_px, h_px = im.size
    w_mm_out = w_px / DPI * 25.4
    h_mm_out = h_px / DPI * 25.4
    assert abs(w_mm_out - FIG_W_MM) < 0.6, (w_mm_out, FIG_W_MM)
    print(
        f"Saved {png_path} ({w_px}x{h_px} px, {w_mm_out:.1f}x{h_mm_out:.1f} mm @ {DPI} dpi)\n"
        f"Saved {pdf_path}"
    )
    return png_path, pdf_path


if __name__ == "__main__":
    build_workflow()
