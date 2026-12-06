"""Figure 2: Methodological framework (illustrated flowchart) for Natural Hazards submission.

Built in the _figkit visual language (Lato typography, dashed tier frames, numbered stage
cards, mini-illustrations, formula boxes, result chips, and rounded conduits) and harmonised
to the binding Natural Hazards palette, common mm/px grid, equal gutters, and consistent
line spacing. Every reported statistic is read at runtime from the pipeline JSON outputs.

Canvas: 4110 x 5400 px at 600 dpi (exact 174.0 x 228.6 mm Springer double-column print size).
Outputs:
    P/figures/nh/fig02_framework.png  (600 dpi)
    P/figures/nh/fig02_framework.pdf  (vector PDF, pdf.fonttype = 42)

Run:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts\\rev2\\fig_nh_02_framework.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Path setup (import shared helpers & figkit without modifying them)
# ---------------------------------------------------------------------------
THIS_FILE = Path(__file__).resolve()
REV2_DIR = THIS_FILE.parent                 # P/scripts/rev2
SCRIPTS_DIR = THIS_FILE.parents[1]          # P/scripts
PAPER_DIR = THIS_FILE.parents[2]            # P = 03_screening_critical_district
MANUSCRIPTS_DIR = PAPER_DIR.parent          # 11_manuscripts
FIGKIT_DIR = MANUSCRIPTS_DIR / "_figkit"
P02_SCRIPTS_DIR = MANUSCRIPTS_DIR / "02_road_network_disruption_accessibility" / "scripts"

for _p in (str(REV2_DIR), str(FIGKIT_DIR), str(P02_SCRIPTS_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fig_nh_supp_common as S  # noqa: E402
import figkit as K  # noqa: E402
import p03_common as C  # noqa: E402

# Calligraphic math (e.g. D_u) would fall back to the "cursive" family (Comic Sans on Windows).
plt.rcParams["mathtext.cal"] = "STIXGeneral:italic"

# ---------------------------------------------------------------------------
# Binding harmonised palette (strictly from fig_nh_supp_common / figkit)
# ---------------------------------------------------------------------------
NAVY = S.NAVY                  # #2C4A6F -- L3 NACH800, angular family, fire stations
TEAL = S.TEAL                  # #2A7F75 -- L4 vulnerability
PINE = S.PINE                  # #2E523C -- NACH800 + ground
OCHRE = S.OCHRE                # #B87333 -- L2 composite, H=2
BRICK = S.BRICK                # #9E4740 -- L1 two-axis, H=3, hospitals
PLUM = S.PLUM                  # #6E4C7E -- NAIN400
INK = S.INK                    # #1E293B -- L8 three-axis, primary text
GREY = S.SOFT                  # #64748B -- secondary text / subtitles
SLATE = S.SLATE                # #8FA9C4 -- H=1, soft blue-slate
DENSITY_BLUE = S.DENSITY_BLUE  # #6E8EAD -- metric / density centrality family
RAND_FILL = S.RAND_FILL        # #D9DEE5 -- random baseline fill
RAND_LINE = S.RAND_LINE        # #8A94A3 -- random baseline line
AREA_FILL = S.AREA_FILL        # #F3F5F8 -- light neutral fill
DIST_EDGE = S.DIST_EDGE        # #8FA0B5 -- muted blue-grey edge
FRAME_EDGE = S.FRAME_EDGE      # #CBD5E1 -- medium neutral border
HAIR = S.LEGEND_EDGE           # #D5DCE5 -- hairline card/box border
ROAD_FAINT = S.ROAD_FAINT      # #D5DCE5 -- context line
GRID = S.GRID                  # #E2E8F0 -- subtle grid
WHITE = "#FFFFFF"

PROV_COL = {
    "direct": NAVY,
    "derived": SLATE,
    "assumed": OCHRE,
    "flagged": BRICK,
}

# Consistent typography & line-spacing constants
FS_TIER = 6.8
FS_CARD_TITLE = 7.8
FS_CARD_SUB = 6.5
FS_HEAD = 6.7
FS_BODY = 6.5
LSP = 1.20

# Canvas geometry: exact 174.0 x 228.6 mm at 600 dpi (Springer double column)
DPI = 600
PW = 4110
PH = 5400

# Common grid constants (3.0 mm = 71 px outer margin; equal 36 px gutters)
MARGIN_PX = 74
PAD_X = 36
PAD_BOT = 36
PAD_TOP = 46
CARD_GAP = 36
TIER_GAP = 152
TIER_GAP_OUT = 108

OUT_DIR = PAPER_DIR / "outputs"
OUT_REV2 = OUT_DIR / "rev2"
FIG_OUT_DIR = PAPER_DIR / "figures" / "nh"
OUT_STEM = FIG_OUT_DIR / "fig02_framework"


# ---------------------------------------------------------------------------
# Runtime data loading (zero hard-coded results)
# ---------------------------------------------------------------------------
def load_all_data() -> dict[str, Any]:
    """Load all JSON outputs and indicator weights at runtime."""
    ph1 = json.loads((OUT_DIR / "ph1_results.json").read_text(encoding="utf-8"))
    ph2 = json.loads((OUT_DIR / "ph2_results.json").read_text(encoding="utf-8"))
    w1 = json.loads((OUT_REV2 / "r2w1_results.json").read_text(encoding="utf-8"))
    w2 = json.loads((OUT_REV2 / "r2w2_results.json").read_text(encoding="utf-8"))
    w4a = json.loads((OUT_REV2 / "r2w4a_results.json").read_text(encoding="utf-8"))
    w4d = json.loads((OUT_REV2 / "r2w4d_results.json").read_text(encoding="utf-8"))
    w5 = json.loads((OUT_REV2 / "r2w5_results.json").read_text(encoding="utf-8"))
    w7 = json.loads((OUT_REV2 / "r2w7_results.json").read_text(encoding="utf-8"))
    w9 = json.loads((OUT_REV2 / "r2w9_results.json").read_text(encoding="utf-8"))
    ahp, bwm = C.load_weights()

    # Compute effective weights (%) across the 14 KE_ni indicators
    dim_map = {"A": C.DIM_A, "B": C.DIM_B, "C": C.DIM_C}
    eff_w: dict[str, float] = {}
    for d, cols in dim_map.items():
        s = sum(bwm[c] for c in cols)
        for c in cols:
            eff_w[c] = 100.0 * ahp[d] * (bwm[c] / s)

    # Centrality-KE_ni association ranges by family
    ang_cols = ["nach_400", "nach_800", "nach_n", "nain_400", "nain_800", "nain_n"]
    met_cols = ["betweenness_400", "betweenness_800", "harmonic_400", "harmonic_800",
                "gravity_bina_800", "reach_bina_800"]
    ang_rhos = [ph2[f"assoc_district_{c}_rho"] for c in ang_cols]
    met_rhos = [ph2[f"assoc_district_{c}_rho"] for c in met_cols]

    return {
        "ph1": ph1,
        "ph2": ph2,
        "w1": w1,
        "w2": w2,
        "w4a": w4a,
        "w4d": w4d,
        "w5": w5,
        "w7": w7,
        "w9": w9,
        "ahp": ahp,
        "bwm": bwm,
        "eff_w": eff_w,
        "ang_rho_range": (min(ang_rhos), max(ang_rhos)),
        "met_rho_range": (min(met_rhos), max(met_rhos)),
    }


# ---------------------------------------------------------------------------
# Styled wrappers around figkit primitives (bounds audit + clipped accents)
# ---------------------------------------------------------------------------
_BOUNDS_CHECK: list[tuple[Any, float, float, float | None, float | None, str]] = []


def _track(t, x_lo: float, x_hi: float, tag: str = "",
           y_lo: float | None = None, y_hi: float | None = None):
    _BOUNDS_CHECK.append((t, x_lo, x_hi, y_lo, y_hi, tag))
    return t


def rr_accent(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    accent: str,
    side: str = "top",
    thickness: float = 12.0,
    r: float = 10.0,
    fc: str = WHITE,
    ec: str = HAIR,
    lw: float = 1.0,
    z: float = 4.5,
    shadow: bool = False,
    alpha_accent: float = 1.0,
):
    """Draw a rounded card with an accent strip cleanly clipped to the rounded corners."""
    box = K.rr(ax, x, y, w, h, r=r, fc=fc, ec=ec, lw=lw, z=z, shadow=shadow)
    if side == "top":
        strip = K.rect(ax, x, y + h - thickness, w, thickness, fc=accent, z=z + 0.5, alpha=alpha_accent)
    elif side == "left":
        strip = K.rect(ax, x, y, thickness, h, fc=accent, z=z + 0.5, alpha=alpha_accent)
    else:
        raise ValueError(f"Unsupported side={side!r}")
    strip.set_clip_path(box)
    # Re-stroke border on top so clipped strip doesn't cover border edge
    K.rr(ax, x, y, w, h, r=r, fc="none", ec=ec, lw=lw, z=z + 0.6)
    return box


def tier_frame_lg(ax, x0, x1, y_bot, y_top, label, accent, solid_pill: bool = False):
    """Tier frame restricted to NAVY / TEAL / OCHRE / BRICK / PLUM accents."""
    assert accent in (NAVY, TEAL, OCHRE, BRICK, PLUM), f"Unexpected tier accent: {accent}"
    K.rr(
        ax, x0, y_bot, x1 - x0, y_top - y_bot, r=26,
        fc=K.TINT[accent], ec=accent, lw=1.25, z=1,
        ls="-" if solid_pill else (0, (4.0, 3.0)), alpha=0.95,
    )
    ax.text(
        x0 + PAD_X, y_top, label,
        fontsize=FS_TIER, fontweight=700,
        color=WHITE if solid_pill else accent,
        ha="left", va="center", zorder=8,
        bbox=dict(
            boxstyle="round,pad=0.34,rounding_size=0.55",
            fc=accent if solid_pill else WHITE,
            ec=accent, lw=1.1,
        ),
    )


def card_lg(ax, x0, y0, x1, y1, n, accent, title, subtitle=None, badge=True):
    """White stage card aligned to the common grid with consistent header height."""
    K.rr(ax, x0, y0, x1 - x0, y1 - y0, r=20, fc=WHITE, ec=HAIR, lw=1.1, z=2, shadow=True)
    tx = x0 + 102 if badge else x0 + 32
    if badge:
        K.stage_badge(ax, x0 + 54, y1 - 62, n, accent, r=32, size=7.4)
    _track(
        K.txt(ax, tx, y1 - 44, title, size=FS_CARD_TITLE, weight=700, color=INK,
              maxw=x1 - tx - 26, minsize=FS_BODY, lsp=LSP),
        x0, x1, f"card{n}_title", y0, y1,
    )
    if subtitle:
        _track(
            K.txt(ax, tx, y1 - 102, subtitle, size=FS_CARD_SUB, color=GREY,
                  maxw=x1 - tx - 26, minsize=FS_BODY, lsp=LSP),
            x0, x1, f"card{n}_sub", y0, y1,
        )
    yr = y1 - 142
    K.line(ax, (x0 + 24, yr), (x1 - 24, yr), color=HAIR, lw=1.1, z=5)
    return yr


def chip_lg(ax, x, y, w, h, title, value, color, sub=None, tag="chip"):
    """Crisp result chip with >= 6.5 pt typography, consistent line spacing, and bounds tracking."""
    K.rr(ax, x, y, w, h, r=10, fc=WHITE, ec=HAIR, lw=1.0, z=5)
    K.rect(ax, x + 16, y + h - 54, 22, 22, fc=color, z=6)
    _track(
        K.txt(ax, x + 48, y + h - 43, title, size=6.6, weight=700, color=INK, z=7,
              maxw=w * 0.58, minsize=FS_BODY, lsp=LSP),
        x, x + w, f"{tag}_title", y, y + h,
    )
    _track(
        K.txt(ax, x + w - 16, y + h - 43, value, size=6.9, weight=700, color=color,
              ha="right", z=7, lsp=LSP),
        x, x + w, f"{tag}_val", y, y + h,
    )
    if sub:
        _track(
            K.txt(ax, x + 20, y + 38, sub, size=FS_BODY, color=GREY, z=7,
                  maxw=w - 36, minsize=FS_BODY, lsp=LSP),
            x, x + w, f"{tag}_sub", y, y + h,
        )


def formula_box_lg(ax, x, y, w, h, lines, color=INK, sub=None, line_colors=None, tag="fbox"):
    K.rr(ax, x, y, w, h, r=10, fc=WHITE, ec=HAIR, lw=1.1, z=5)
    n = len(lines) + (1 if sub else 0)
    step = h / (n + 1)
    for i, s in enumerate(lines):
        col = line_colors[i] if line_colors else (color if i == 0 else BRICK)
        _track(
            K.txt(ax, x + 20, y + h - step * (i + 1), s, size=FS_HEAD, color=col, z=6,
                  maxw=w - 38, minsize=FS_BODY, lsp=LSP),
            x, x + w, f"{tag}_l{i}", y, y + h,
        )
    if sub:
        _track(
            K.txt(ax, x + 20, y + step * 0.85, sub, size=FS_BODY, color=GREY, z=6,
                  maxw=w - 38, minsize=FS_BODY, lsp=LSP),
            x, x + w, f"{tag}_sub", y, y + h,
        )


def fire_icon(ax, c, r=22, color=NAVY, z=7):
    """Fire-station pictogram using binding NAVY (consistent with Fig. S6)."""
    K.circle(ax, c, r, fc=WHITE, ec=color, lw=1.3, z=z)
    cx, cy = c
    pts = [
        (cx, cy + r * 0.68),
        (cx + r * 0.36, cy + r * 0.15),
        (cx + r * 0.48, cy - r * 0.25),
        (cx + r * 0.22, cy - r * 0.60),
        (cx, cy - r * 0.42),
        (cx - r * 0.22, cy - r * 0.60),
        (cx - r * 0.48, cy - r * 0.25),
        (cx - r * 0.36, cy + r * 0.15),
    ]
    K.poly(ax, pts, fc=color, ec=color, lw=0.4, z=z + 0.1)


# ---------------------------------------------------------------------------
# TOP TIER ILLUSTRATIONS
# ---------------------------------------------------------------------------
def draw_indicator_columns(ax, x0, y0, w, h, D):
    """Three dimension columns (A, B, C) showing all 14 KE_ni indicators & effective weight bars."""
    ahp = D["ahp"]
    eff_w = D["eff_w"]
    specs = {
        "A": (
            f"A · built form ({ahp['A']*100:.1f}%)", OCHRE,
            [
                ("A2", "Coverage", "derived"),
                ("A3", "Storeys", "direct"),
                ("A4", "Order", "derived"),
                ("A5", "Setback", "derived"),
                ("A7", "Period*", "flagged"),
            ],
        ),
        "B": (
            f"B · street ({ahp['B']*100:.1f}%)", NAVY,
            [
                ("B1", "Road width", "assumed"),
                ("B2", "Sidewalk*", "flagged"),
                ("B3", "Road type", "assumed"),
                ("B4", "Length", "direct"),
                ("B5", "Slope", "derived"),
                ("B6", "Surface", "assumed"),
            ],
        ),
        "C": (
            f"C · context ({ahp['C']*100:.1f}%)", TEAL,
            [
                ("C1", "Residents", "derived"),
                ("C5", "Asm. dist.", "derived"),
                ("C6", "Asm. cap.", "derived"),
            ],
        ),
    }

    gap = 20
    cw = (w - 2 * gap) / 3.0
    wmax = max(eff_w.values())
    head_h = 72
    step = (h - head_h - 32) / 6.0

    for k, d in enumerate("ABC"):
        x = x0 + k * (cw + gap)
        title, col, items = specs[d]
        rr_accent(
            ax, x, y0, cw, h, accent=col, side="top", thickness=head_h,
            r=10, fc=AREA_FILL, ec=HAIR, lw=1.0, z=3.0, alpha_accent=0.95,
        )
        _track(
            K.txt(ax, x + 16, y0 + h - head_h / 2.0, title, size=6.6, weight=700, color=WHITE,
                  maxw=cw - 28, minsize=FS_BODY, z=6, lsp=LSP),
            x, x + cw, f"dim_{d}_head", y0, y0 + h,
        )

        for i, (code, label, prov) in enumerate(items):
            yy = y0 + h - head_h - 48 - i * step
            K.circle(ax, (x + 22, yy), 10, fc=PROV_COL[prov], z=6)
            K.txt(ax, x + 40, yy, code, size=FS_BODY, weight=700,
                  color=BRICK if prov == "flagged" else INK, z=6, lsp=LSP)
            _track(
                K.txt(ax, x + 118, yy, label, size=FS_BODY,
                      color=BRICK if prov == "flagged" else INK,
                      weight=700 if prov == "flagged" else 400,
                      maxw=cw * 0.44, minsize=FS_BODY, z=6, lsp=LSP),
                x, x + cw, f"ind_{code}_lab", y0, y0 + h,
            )
            bx = x + cw * 0.685
            bw_max = cw * 0.115
            wt = eff_w[code]
            bw = bw_max * wt / wmax
            K.rect(ax, bx, yy - 12, bw, 24, fc=BRICK if prov == "flagged" else col, z=6, alpha=0.88)
            _track(
                K.txt(ax, bx + bw + 6, yy, f"{wt:.1f}", size=FS_BODY, color=GREY, z=6, lsp=LSP),
                x, x + cw, f"ind_{code}_val", y0, y0 + h,
            )

        # Use empty lower half of column C for street-aggregation rule note
        if d == "C":
            ny0 = y0 + 20
            nh = 3 * step - 20
            K.rr(ax, x + 16, ny0, cw - 32, nh, r=8, fc=WHITE, ec=HAIR, lw=0.95, z=4)
            _track(K.txt(ax, x + 30, ny0 + nh - 40, "Unit scope", size=6.6, weight=700,
                         color=TEAL, z=6, lsp=LSP), x, x + cw, "scope_h", ny0, ny0 + nh)
            _track(K.txt(ax, x + 30, ny0 + nh - 96, "Buildings: A + B + C", size=FS_BODY,
                         color=INK, z=6, lsp=LSP), x, x + cw, "scope_b", ny0, ny0 + nh)
            _track(K.txt(ax, x + 30, ny0 + nh - 152, "Streets: A + B only", size=FS_BODY,
                         weight=700, color=NAVY, z=6, lsp=LSP), x, x + cw, "scope_s", ny0, ny0 + nh)
            _track(K.txt(ax, x + 30, ny0 + 44, "mean A in 30 m buf.", size=FS_BODY,
                         color=GREY, z=6, lsp=LSP), x, x + cw, "scope_buf", ny0, ny0 + nh)


def draw_centrality_graph(ax, x0, y0, w, h):
    """Mini street-graph pictogram contrasting angular through-routes vs dense metric fabric."""
    K.rr(ax, x0, y0, w, h, r=12, fc=AREA_FILL, ec=HAIR, lw=1.0, z=3)

    # Outer dashed +1 km buffer context frame inside pictogram
    K.rr(ax, x0 + 18, y0 + 18, w - 36, h - 36, r=10, fc="none", ec=DIST_EDGE, lw=1.0,
         ls=(0, (4, 3)), z=3.5)

    # Top-left & top-right clean labels well clear of dashed border & lines
    _track(K.txt(ax, x0 + 34, y0 + h - 58, "angular arterial", size=FS_BODY, weight=700,
                 color=NAVY, z=6.5, lsp=LSP), x0, x0 + w, "cg_art", y0, y0 + h)
    _track(K.txt(ax, x0 + w - 34, y0 + h - 58, "+1 km buffer", size=FS_BODY,
                 color=GREY, ha="right", z=6.5, lsp=LSP), x0, x0 + w, "cg_buf", y0, y0 + h)

    # Fine-grain dense hillside block cluster (right-middle, DENSITY_BLUE)
    gx0, gy0 = x0 + w * 0.56, y0 + h * 0.24
    gx1, gy1 = x0 + w * 0.90, y0 + h * 0.56
    xs = np.linspace(gx0, gx1, 5)
    ys = np.linspace(gy0, gy1, 4)
    for xv in xs:
        K.line(ax, (xv, gy0), (xv, gy1), color=DENSITY_BLUE, lw=2.0, z=4.5)
    for yv in ys:
        K.line(ax, (gx0, yv), (gx1, yv), color=DENSITY_BLUE, lw=2.0, z=4.5)
    for ix in range(len(xs) - 1):
        for iy in range(len(ys) - 1):
            bx = xs[ix] + 8
            by = ys[iy] + 8
            K.rect(ax, bx, by, (xs[1] - xs[0]) - 16, (ys[1] - ys[0]) - 16,
                   fc=SLATE, ec=DENSITY_BLUE, lw=0.5, alpha=0.28, z=4.2)

    # Main angular through-arterials (NAVY, thick)
    art1_x = [x0 + 48, x0 + w * 0.34, x0 + w * 0.62, x0 + w - 48]
    art1_y = [y0 + h * 0.26, y0 + h * 0.42, y0 + h * 0.62, y0 + h * 0.74]
    art2_x = [x0 + w * 0.26, x0 + w * 0.41, x0 + w * 0.47]
    art2_y = [y0 + h * 0.76, y0 + h * 0.52, y0 + h * 0.14]

    # Secondary local streets
    sec_lines = [
        ((x0 + 68, y0 + h * 0.56), (x0 + w * 0.44, y0 + h * 0.54)),
        ((x0 + 82, y0 + h * 0.72), (x0 + w * 0.52, y0 + h * 0.70)),
        ((x0 + w * 0.16, y0 + h * 0.30), (x0 + w * 0.24, y0 + h * 0.72)),
        ((x0 + w * 0.34, y0 + h * 0.42), (x0 + w * 0.56, y0 + h * 0.32)),
        ((x0 + w * 0.44, y0 + h * 0.54), (x0 + w * 0.62, y0 + h * 0.62)),
    ]
    for p0, p1 in sec_lines:
        K.line(ax, p0, p1, color=FRAME_EDGE, lw=1.7, z=4.3)

    K.pline(ax, art1_x, art1_y, color=NAVY, lw=4.0, z=5.5)
    K.pline(ax, art2_x, art2_y, color=NAVY, lw=3.4, z=5.5)

    # Local angular integration hub highlight (PLUM)
    hub = (x0 + w * 0.41, y0 + h * 0.50)
    K.circle(ax, hub, 30, fc=PLUM, ec=WHITE, lw=1.2, alpha=0.22, z=5.2)
    K.circle(ax, hub, 10, fc=PLUM, ec=WHITE, lw=1.2, z=6.2)

    for pt in [(art1_x[1], art1_y[1]), (art1_x[2], art1_y[2]), (art2_x[1], art2_y[1])]:
        K.circle(ax, pt, 8, fc=WHITE, ec=NAVY, lw=1.4, z=6.0)

    _track(K.txt(ax, (gx0 + gx1) / 2, gy0 - 44, "dense cluster", size=FS_BODY, weight=700,
                 color=DENSITY_BLUE, ha="center", z=6.5, lsp=LSP), x0, x0 + w, "cg_dens", y0, y0 + h)


def draw_geology_section(ax, x0, y0, w, h):
    """Mini geological cross-section: flat alluvial Core (H=3) vs steep rock Belt (H=1)."""
    K.rr(ax, x0, y0, w, h, r=12, fc=AREA_FILL, ec=HAIR, lw=1.0, z=3)

    xl, xr = x0 + 18, x0 + w - 18
    yb = y0 + 18
    y_sea = y0 + h * 0.45
    x_shore = x0 + w * 0.14
    x_toe = x0 + w * 0.61

    # Bedrock (H=1, SLATE)
    rock_pts = [
        (xl, yb), (xr, yb), (xr, y0 + h * 0.72),
        (x0 + w * 0.78, y0 + h * 0.62), (x_toe, y_sea + 6),
        (x0 + w * 0.45, y0 + h * 0.16), (xl, y0 + h * 0.14),
    ]
    K.poly(ax, rock_pts, fc=SLATE, ec=DENSITY_BLUE, lw=1.0, alpha=0.72, z=4)

    # Moderate ZD transition wedge (H=2, OCHRE)
    zd_pts = [
        (x_shore, y0 + h * 0.16), (x0 + w * 0.45, y0 + h * 0.16),
        (x_toe + 38, y_sea + 16), (x_toe, y_sea + 6),
        (x_shore, y_sea - 72),
    ]
    K.poly(ax, zd_pts, fc=OCHRE, ec=OCHRE, lw=0.8, alpha=0.58, z=4.3)

    # Soft coastal alluvium / high liquefaction layer (H=3, BRICK)
    alluv_pts = [
        (x_shore, y_sea - 74), (x_toe - 6, y_sea - 34),
        (x_toe, y_sea + 8), (x_shore, y_sea + 8),
    ]
    K.poly(ax, alluv_pts, fc=BRICK, ec=BRICK, lw=0.8, alpha=0.86, z=4.6)

    # Schematic coast margin (SLATE low-alpha, no ad-hoc sea blue)
    sea_pts = [(xl, y0 + h * 0.14), (x_shore, y0 + h * 0.16), (x_shore, y_sea), (xl, y_sea)]
    K.poly(ax, sea_pts, fc=SLATE, ec=DIST_EDGE, lw=0.8, alpha=0.25, z=4.5)
    K.txt(ax, (xl + x_shore) / 2, y_sea + 36, "Sea", size=FS_BODY, color=NAVY, ha="center", z=6, lsp=LSP)

    # Flat Core buildings + wide street on soft alluvium
    y_core = y_sea + 8
    K.rect(ax, x_shore + 22, y_core, 52, 108, fc=FRAME_EDGE, ec=NAVY, lw=0.8, z=5.5)
    K.rect(ax, x_shore + 88, y_core - 7, 88, 9, fc=DIST_EDGE, ec=INK, lw=0.6, z=5.5)
    K.rect(ax, x_shore + 190, y_core, 60, 124, fc=FRAME_EDGE, ec=NAVY, lw=0.8, z=5.5)
    K.rect(ax, x_shore + 264, y_core, 50, 84, fc=FRAME_EDGE, ec=NAVY, lw=0.8, z=5.5)

    # Steep Belt hillside small buildings + narrow road on rock
    hill_blds = [
        (x_toe + 42, y_sea + 34, 42, 52),
        (x_toe + 114, y_sea + 72, 42, 48),
        (x_toe + 192, y_sea + 108, 44, 50),
        (x_toe + 260, y_sea + 136, 40, 46),
    ]
    for bx, by, bw, bh in hill_blds:
        K.rect(ax, bx, by, bw, bh, fc=RAND_FILL, ec=NAVY, lw=0.7, z=5.5)
    K.rect(ax, x_toe + 86, y_sea + 54, 24, 8, fc=DIST_EDGE, ec=INK, lw=0.5, z=5.5)

    # Crisp zone annotations at top
    _track(K.txt(ax, x0 + w * 0.36, y0 + h - 42, "Alluvial Core", size=6.6, weight=700,
                 color=BRICK, ha="center", z=6.5, lsp=LSP), x0, x0 + w, "geo_core", y0, y0 + h)
    _track(K.txt(ax, x0 + w * 0.36, y0 + h - 94, "wide flat streets", size=FS_BODY,
                 color=GREY, ha="center", z=6.5, lsp=LSP), x0, x0 + w, "geo_core_s", y0, y0 + h)
    _track(K.txt(ax, x0 + w * 0.79, y0 + h - 42, "Rock Belt", size=6.6, weight=700,
                 color=NAVY, ha="center", z=6.5, lsp=LSP), x0, x0 + w, "geo_belt", y0, y0 + h)
    _track(K.txt(ax, x0 + w * 0.79, y0 + h - 94, "narrow steep", size=FS_BODY,
                 color=GREY, ha="center", z=6.5, lsp=LSP), x0, x0 + w, "geo_belt_s", y0, y0 + h)

    # Subsurface labels positioned cleanly inside their geological layers
    _track(K.txt(ax, (x_shore + x_toe) / 2, y_sea - 32, "Alluvium (H=3)", size=FS_BODY,
                 weight=700, color=WHITE, ha="center", z=6.5, lsp=LSP), x0, x0 + w, "geo_h3", y0, y0 + h)
    _track(K.txt(ax, x0 + w * 0.64, y0 + 62, "Stiff rock ZB/ZC (H=1)", size=FS_BODY,
                 weight=700, color=INK, ha="center", z=6.5, lsp=LSP), x0, x0 + w, "geo_h1", y0, y0 + h)


# ---------------------------------------------------------------------------
# MIDDLE TIER ILLUSTRATIONS
# ---------------------------------------------------------------------------
def draw_quadrant_diagram(ax, x0, y0, s, D):
    """2x2 quadrant diagram (p_v vs p_i with district medians)."""
    ph2 = D["ph2"]
    ca_n = int(ph2["quad_district_ca_n"])
    ca_pct = float(ph2["quad_district_ca_pct"])
    rb_pct = float(ph2["quad_district_rb_pct"])
    lv_pct = float(ph2["quad_district_lv_pct"])
    sec_pct = float(ph2["quad_district_sec_pct"])

    half = s / 2.0
    K.rect(ax, x0, y0, half, half, fc=AREA_FILL, z=3.5)
    K.rect(ax, x0 + half, y0, half, half, fc=K.TINT[TEAL], z=3.5)
    K.rect(ax, x0, y0 + half, half, half, fc=K.TINT[NAVY], z=3.5)
    K.rect(ax, x0 + half, y0 + half, half, half, fc=BRICK, alpha=0.16, z=3.5)

    K.rect(ax, x0, y0, s, s, fc="none", ec=INK, lw=1.1, z=5)
    K.line(ax, (x0 + half, y0), (x0 + half, y0 + s), color=INK, lw=1.1, ls=(0, (4, 3)), z=5.5)
    K.line(ax, (x0, y0 + half), (x0 + s, y0 + half), color=INK, lw=1.1, ls=(0, (4, 3)), z=5.5)

    K.txt(ax, x0 + s * 0.75, y0 + s * 0.75, f"CA\n{ca_n:,}\n({ca_pct:.1f}%)", size=FS_BODY,
          weight=700, color=BRICK, ha="center", lsp=LSP, z=6)
    K.txt(ax, x0 + s * 0.25, y0 + s * 0.75, f"Resilient\n{rb_pct:.1f}%", size=FS_BODY, color=NAVY,
          ha="center", lsp=LSP, z=6)
    K.txt(ax, x0 + s * 0.75, y0 + s * 0.25, f"Loc. vuln.\n{lv_pct:.1f}%", size=FS_BODY, color=TEAL,
          ha="center", lsp=LSP, z=6)
    K.txt(ax, x0 + s * 0.25, y0 + s * 0.25, f"Secondary\n{sec_pct:.1f}%", size=FS_BODY, color=GREY,
          ha="center", lsp=LSP, z=6)

    K.txt(ax, x0 + half, y0 + s + 34, "2×2 medians", size=FS_HEAD, weight=700, color=INK, ha="center", lsp=LSP)
    K.txt(ax, x0 + half, y0 - 34, r"$p_v$ (more vuln. $\rightarrow$)", size=FS_BODY, color=TEAL, ha="center", lsp=LSP)
    K.txt(ax, x0 - 30, y0 + half, r"$p_i$ (more central $\rightarrow$)", size=FS_BODY, color=NAVY,
          ha="center", rotation=90, lsp=LSP)


def draw_rule_contours(ax, x0, y0, s):
    """Non-compensatory t = min(p_v, p_i) L-contours vs compensatory c = (p_v+p_i)/2 diagonals."""
    K.rect(ax, x0, y0, s, s, fc=AREA_FILL, ec=INK, lw=1.1, z=4)

    t_cut = 0.68
    K.rect(ax, x0 + s * t_cut, y0 + s * t_cut, s * (1 - t_cut), s * (1 - t_cut),
           fc=BRICK, alpha=0.22, z=4.5)

    c_cut = 0.77
    a = 2 * c_cut - 1.0
    K.poly(ax, [(x0 + s * a, y0 + s), (x0 + s, y0 + s), (x0 + s, y0 + s * a)],
           fc=OCHRE, alpha=0.20, z=4.3)

    for cv in (0.40, 0.60, c_cut):
        pts = []
        for pv in (0.0, 1.0):
            pi = 2 * cv - pv
            if 0.0 <= pi <= 1.0:
                pts.append((pv, pi))
        for pi in (0.0, 1.0):
            pv = 2 * cv - pi
            if 0.0 <= pv <= 1.0:
                pts.append((pv, pi))
        pts = sorted(set(pts))
        if len(pts) >= 2:
            K.line(ax, (x0 + s * pts[0][0], y0 + s * pts[0][1]),
                   (x0 + s * pts[-1][0], y0 + s * pts[-1][1]),
                   color=OCHRE, lw=2.2 if cv == c_cut else 1.2,
                   ls="-" if cv == c_cut else (0, (4, 3)), z=5.5)

    for tv in (0.35, 0.55, t_cut):
        lw = 2.4 if tv == t_cut else 1.3
        K.pline(ax, [x0 + s * tv, x0 + s * tv, x0 + s],
                [y0 + s, y0 + s * tv, y0 + s * tv],
                color=BRICK, lw=lw, z=6.0)

    K.txt(ax, x0 + s * 0.84, y0 + s * 0.85, r"$t$", size=7.2, weight=700, color=BRICK, ha="center", z=6.5)
    K.txt(ax, x0 + s * 0.50, y0 + s * 0.85, r"$c$", size=7.2, weight=700, color=OCHRE, ha="center", z=6.5)
    K.txt(ax, x0 + s * 0.10, y0 + s * 0.16, "L-gate vs\ndiagonal", size=FS_BODY, color=GREY,
          ha="left", lsp=LSP, z=6.5)

    K.txt(ax, x0 + s / 2, y0 + s + 34, r"$t$ vs $c$ contours", size=FS_HEAD, weight=700,
          color=INK, ha="center", lsp=LSP)
    K.txt(ax, x0 + s / 2, y0 - 34, r"$p_v$", size=FS_BODY, color=TEAL, ha="center")
    K.txt(ax, x0 - 26, y0 + s / 2, r"$p_i$", size=FS_BODY, color=NAVY, ha="center", rotation=90)


def draw_list_chips(ax, x0, y0, w, h):
    """3x3 grid of semantic-coloured list chips L1-L9 plus expanded 25-list banner."""
    lists = [
        ("L1", "Two-axis CA", r"CA ordered by $t = \min(p_v, p_i)$", BRICK, BRICK),
        ("L2", "Composite", r"$c = (p_v + p_i)/2$", OCHRE, OCHRE),
        ("L3", "Centrality", r"$p_i$ ($\mathrm{NACH}_{800}$ alone)", NAVY, NAVY),
        ("L4", "Vulnerability", r"$p_v$ ($-\mathrm{KE}_{ni}$ alone)", TEAL, TEAL),
        ("L5", "Stability tiers", r"CA in $\geq 9$ or $5$–$8$ of 12", OCHRE, OCHRE),
        ("L6", "Random", "200 random draws", RAND_LINE, GREY),
        ("L7", "Hazard CA", r"CA by $H$, then $t$", BRICK, BRICK),
        ("L8", "Three-axis", r"$c_3 = (p_v + p_i + p_h)/3$", INK, INK),
        ("L9", "Consensus", "two-axis, 12-meas. med.", SLATE, GREY),
    ]

    banner_h = 148
    grid_y0 = y0 + banner_h + 22
    grid_h = h - banner_h - 22
    gap_x, gap_y = 22, 22
    cw = (w - 2 * gap_x) / 3.0
    ch = (grid_h - 2 * gap_y) / 3.0

    for idx, (code, name, rule, bar_col, txt_col) in enumerate(lists):
        col_i = idx % 3
        row_i = idx // 3
        cx = x0 + col_i * (cw + gap_x)
        cy = grid_y0 + (2 - row_i) * (ch + gap_y)
        rr_accent(
            ax, cx, cy, cw, ch, accent=bar_col, side="left", thickness=22,
            r=10, fc=WHITE, ec=HAIR, lw=1.0, z=4.5,
        )
        _track(
            K.txt(ax, cx + 36, cy + ch - 44, f"{code}  {name}", size=6.8, weight=700,
                  color=txt_col, maxw=cw - 50, minsize=FS_BODY, z=6, lsp=LSP),
            cx, cx + cw, f"list_{code}_t", cy, cy + ch,
        )
        _track(
            K.txt(ax, cx + 36, cy + 44, rule, size=FS_BODY, color=INK,
                  maxw=cw - 50, minsize=FS_BODY, z=6, lsp=LSP),
            cx, cx + cw, f"list_{code}_r", cy, cy + ch,
        )

    # Expanded 25-list pool banner below L1-L9
    K.rr(ax, x0, y0, w, banner_h, r=10, fc=AREA_FILL, ec=NAVY, lw=1.1, z=4.5)
    y_top = y0 + banner_h - 46
    y_bot = y0 + 44

    K.circle(ax, (x0 + 30, y_top), 11, fc=PLUM, z=6)
    _track(K.txt(ax, x0 + 52, y_top, "+ 12 single measures (angular & metric)", size=FS_BODY,
                 weight=700, color=INK, z=6, lsp=LSP), x0, x0 + w, "pool_12", y0, y0 + banner_h)
    x_mid = x0 + w * 0.51
    K.circle(ax, (x_mid, y_top), 11, fc=PINE, z=6)
    _track(K.txt(ax, x_mid + 22, y_top, r"+ 5 centrality+ground $(p_i + p_h)/2$", size=FS_BODY,
                 weight=700, color=INK, z=6, lsp=LSP), x0, x0 + w, "pool_5", y0, y0 + banner_h)

    _track(K.txt(ax, x0 + 30, y_bot, "= 25 distinct lists tested", size=6.8,
                 weight=700, color=NAVY, z=6, lsp=LSP), x0, x0 + w, "pool_25", y0, y0 + banner_h)
    _track(K.txt(ax, x0 + w - 26, y_bot, "Budgets k = 100, 250, 500, 589 (5%), 1,177 (10%)",
                 size=FS_BODY, color=GREY, ha="right", z=6, lsp=LSP), x0, x0 + w, "pool_k", y0, y0 + banner_h)


# ---------------------------------------------------------------------------
# BOTTOM TIER ILLUSTRATIONS (CARDS 4, 5, 6)
# ---------------------------------------------------------------------------
def draw_uncertainty_bars(ax, x0, y0, w, h, D):
    """Horizontal median retained (%) bars with min-max range whiskers for 5 sources."""
    w5 = D["w5"]
    rows = [
        ("Provenance\n(V1–V5)", "src_indicator_provenance", TEAL),
        ("Weights\n(6 fixed+MC)", "src_expert_weights", OCHRE),
        ("A7 bounds\n(V6, V7)", "src_imputation_bounds", PLUM),
        ("Centrality\n(11 alt.)", "src_centrality_measure", BRICK),
        ("Thresholds\n(nested)", "src_threshold_scheme", GREY),
    ]

    label_w = 345
    bx0 = x0 + label_w
    bw = w - label_w - 205
    step = h / len(rows)

    for gv in (25, 50, 75, 100):
        gx = bx0 + bw * gv / 100.0
        K.line(ax, (gx, y0 + 18), (gx, y0 + h - 8), color=HAIR, lw=0.8, z=3.5)
        K.txt(ax, gx, y0 - 20, f"{gv}%", size=FS_BODY, color=GREY, ha="center", z=5, lsp=LSP)

    for i, (lab, key, col) in enumerate(rows):
        yc = y0 + h - (i + 0.5) * step
        med = w5[f"{key}_retained_median"] * 100.0
        lo = w5[f"{key}_retained_min"] * 100.0
        hi = w5[f"{key}_retained_max"] * 100.0

        _track(
            K.txt(ax, bx0 - 16, yc, lab, size=FS_BODY, weight=700 if col == BRICK else 400,
                  color=BRICK if col == BRICK else INK, ha="right", lsp=LSP, z=6),
            x0, x0 + w, f"u_lab_{i}",
        )
        K.rect(ax, bx0, yc - 22, bw, 44, fc=AREA_FILL, z=4)
        K.rect(ax, bx0, yc - 22, bw * med / 100.0, 44, fc=col, alpha=0.88, z=4.8)

        x_lo = bx0 + bw * lo / 100.0
        x_hi = bx0 + bw * hi / 100.0
        K.line(ax, (x_lo, yc), (x_hi, yc), color=INK, lw=1.8, z=5.8)
        K.line(ax, (x_lo, yc - 14), (x_lo, yc + 14), color=INK, lw=1.5, z=5.8)
        K.line(ax, (x_hi, yc - 14), (x_hi, yc + 14), color=INK, lw=1.5, z=5.8)

        tx = max(bx0 + bw * med / 100.0, x_hi) + 18
        _track(
            K.txt(ax, tx, yc, f"{med:.1f}%", size=FS_BODY, weight=700,
                  color=BRICK if col == BRICK else INK, z=6, lsp=LSP),
            x0, x0 + w, f"u_val_{i}",
        )

    _track(
        K.txt(ax, x0 + 6, y0 + h + 26, "Median % CA retained (whisker = min–max)",
              size=FS_BODY, color=GREY, maxw=w - 12, minsize=FS_BODY, lsp=LSP),
        x0, x0 + w, "u_head",
    )


def draw_damage_auc(ax, x0, y0, w, h, D):
    """Mini ROC schematic (top) + exposure-controlled AUC lollipop chart (bottom)."""
    w4d = D["w4d"]

    roc_h = 240
    roc_w = 256
    roc_x = x0 + 56
    roc_y = y0 + h - roc_h - 14
    K.rect(ax, roc_x, roc_y, roc_w, roc_h, fc=AREA_FILL, ec=HAIR, lw=0.9, z=3.5)
    K.mini_axes(ax, roc_x, roc_y, roc_w, roc_h, color=INK, lw=1.1, z=5)
    K.line(ax, (roc_x, roc_y), (roc_x + roc_w, roc_y + roc_h), color=GREY, lw=1.0, ls=(0, (4, 3)), z=4.5)
    xs = np.linspace(0, 1, 80)
    y_exp = xs ** 0.16
    K.pline(ax, roc_x + roc_w * xs, roc_y + roc_h * y_exp, color=OCHRE, lw=1.8, ls=(0, (4, 2)), z=5.5)
    y_ctrl = xs ** 0.73
    K.pline(ax, roc_x + roc_w * xs, roc_y + roc_h * y_ctrl, color=PINE, lw=2.2, z=5.8)
    y_t = xs ** 1.06
    K.pline(ax, roc_x + roc_w * xs, roc_y + roc_h * y_t, color=BRICK, lw=2.0, z=5.8)
    K.txt(ax, roc_x + roc_w * 0.28, roc_y + roc_h * 0.84, "exp.", size=FS_BODY, weight=700,
          color=OCHRE, ha="center", z=6)
    K.txt(ax, roc_x + roc_w / 2, roc_y - 26, "FPR", size=FS_BODY, color=GREY, ha="center")
    K.txt(ax, roc_x - 32, roc_y + roc_h / 2, "TPR", size=FS_BODY, color=GREY, ha="center", rotation=90)

    # Explanation callout beside ROC (using K.TINT[OCHRE], wider in 1:1:1 grid)
    nx = roc_x + roc_w + 26
    nw = x0 + w - nx
    K.rr(ax, nx, roc_y - 8, nw, roc_h + 16, r=10, fc=K.TINT[OCHRE], ec=HAIR, lw=1.0, z=4)
    _track(K.txt(ax, nx + 20, roc_y + roc_h - 32, "Request-based inspections", size=6.6,
                 weight=700, color=OCHRE, maxw=nw - 36, minsize=FS_BODY, z=6, lsp=LSP),
           nx, nx + nw, "roc_t", roc_y - 8, roc_y + roc_h + 8)
    _track(K.txt(ax, nx + 20, roc_y + roc_h - 90, "Assessed count alone:", size=FS_BODY,
                 color=INK, z=6, lsp=LSP), nx, nx + nw, "roc_l1", roc_y - 8, roc_y + roc_h + 8)
    _track(K.txt(ax, nx + 20, roc_y + roc_h - 142, f"AUC = {w4d['exp_auc_nassessed']:.3f}",
                 size=6.8, weight=700, color=OCHRE, z=6, lsp=LSP),
           nx, nx + nw, "roc_l2", roc_y - 8, roc_y + roc_h + 8)
    _track(K.txt(ax, nx + 20, roc_y + 38, "Controlled in quintiles", size=FS_BODY,
                 color=GREY, maxw=nw - 36, minsize=FS_BODY, z=6, lsp=LSP),
           nx, nx + nw, "roc_l3", roc_y - 8, roc_y + roc_h + 8)

    # Exposure-controlled AUC dot/lollipop chart (generous gap below FPR)
    cy0 = y0 + 44
    ch = roc_y - cy0 - 114
    items = [
        (r"$p_v + p_h$", w4d["exp_ctrl_auc_pv_h"], w4d["str_auc_dist_pv_h"], PINE),
        (r"$p_v$ (vuln.)", w4d["exp_ctrl_auc_pv"], w4d["str_auc_dist_pv"], TEAL),
        (r"$c$ (comp.)", w4d["exp_ctrl_auc_composite"], w4d["str_auc_dist_composite"], OCHRE),
        (r"$t$ (two-axis)", w4d["exp_ctrl_auc_twoaxis"], w4d["str_auc_dist_twoaxis"], BRICK),
        (r"$p_i$ (cent.)", w4d["exp_ctrl_auc_pi"], w4d["str_auc_dist_pi"], NAVY),
    ]

    lab_w = 295
    px0 = x0 + lab_w
    pw = w - lab_w - 170
    vmin, vmax = 0.38, 0.68

    def sx(val):
        return px0 + pw * (val - vmin) / (vmax - vmin)

    _track(
        K.txt(ax, x0 + 6, cy0 + ch + 30, "Exposure-controlled AUC (open = raw)",
              size=FS_BODY, weight=700, color=INK, maxw=w - 12, minsize=FS_BODY, lsp=LSP),
        x0, x0 + w, "auc_h",
    )

    for tv in (0.40, 0.50, 0.60):
        tx = sx(tv)
        K.line(ax, (tx, cy0), (tx, cy0 + ch), color=INK if tv == 0.50 else HAIR,
               lw=1.3 if tv == 0.50 else 0.8, ls=(0, (4, 3)) if tv == 0.50 else "-", z=4)
        K.txt(ax, tx, cy0 - 26, f"{tv:.2f}", size=FS_BODY, weight=700 if tv == 0.50 else 400,
              color=INK if tv == 0.50 else GREY, ha="center")

    step = ch / len(items)
    x50 = sx(0.50)
    for i, (lab, ctrl, raw, col) in enumerate(items):
        yc = cy0 + ch - (i + 0.5) * step
        _track(K.txt(ax, px0 - 16, yc, lab, size=FS_BODY, weight=700, color=col, ha="right", z=6),
               x0, x0 + w, f"auc_l_{i}")
        xc = sx(ctrl)
        xr = sx(raw)
        K.line(ax, (x50, yc), (xc, yc), color=col, lw=3.2, z=5)
        K.line(ax, (xc, yc), (xr, yc), color=col, lw=1.0, ls=(0, (2, 2)), alpha=0.65, z=4.8)
        K.circle(ax, (xr, yc), 11, fc=WHITE, ec=col, lw=1.5, z=5.6)
        K.circle(ax, (xc, yc), 13, fc=col, ec=WHITE, lw=1.0, z=6.2)
        _track(K.txt(ax, px0 + pw + 18, yc, f"{ctrl:.3f}", size=FS_BODY, weight=700, color=col, z=6),
               x0, x0 + w, f"auc_v_{i}")


def draw_access_network(ax, x0, y0, w, h):
    """Mini disrupted emergency-access street graph with hospital/fire icons, failed & protected edges."""
    K.rr(ax, x0, y0, w, h, r=12, fc=AREA_FILL, ec=HAIR, lw=1.0, z=3)

    # Inner +3 km buffer dashed boundary (above legend strip)
    leg_strip_h = 74
    K.rr(ax, x0 + 18, y0 + leg_strip_h, w - 36, h - leg_strip_h - 18, r=8, fc="none",
         ec=DIST_EDGE, lw=0.9, ls=(0, (4, 3)), z=3.5)

    # 4 x 3 stylized road grid inside upper portion
    xs = np.linspace(x0 + 54, x0 + w - 54, 4)
    ys = np.linspace(y0 + leg_strip_h + 44, y0 + h - 54, 3)
    P = {(i, j): (xs[i], ys[j]) for i in range(4) for j in range(3)}

    edges = [
        ((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (3, 0)),
        ((0, 1), (1, 1)), ((1, 1), (2, 1)), ((2, 1), (3, 1)),
        ((0, 2), (1, 2)), ((1, 2), (2, 2)), ((2, 2), (3, 2)),
        ((0, 0), (0, 1)), ((0, 1), (0, 2)),
        ((1, 0), (1, 1)), ((1, 1), (1, 2)),
        ((2, 0), (2, 1)), ((2, 1), (2, 2)),
        ((3, 0), (3, 1)), ((3, 1), (3, 2)),
    ]
    failed = {((1, 1), (2, 1)), ((2, 0), (2, 1)), ((0, 1), (1, 1))}
    protected = {((1, 1), (1, 2)), ((1, 2), (2, 2)), ((2, 2), (3, 2))}

    for a, b in edges:
        if (a, b) in protected:
            K.line(ax, P[a], P[b], color=PINE, lw=4.2, z=5.2)
        elif (a, b) in failed:
            K.line(ax, P[a], P[b], color=BRICK, lw=2.0, ls=(0, (3, 3)), alpha=0.35, z=4.5)
            mx, my = (P[a][0] + P[b][0]) / 2, (P[a][1] + P[b][1]) / 2
            K.line(ax, (mx - 11, my - 11), (mx + 11, my + 11), color=BRICK, lw=2.3, z=6.2)
            K.line(ax, (mx - 11, my + 11), (mx + 11, my - 11), color=BRICK, lw=2.3, z=6.2)
        else:
            K.line(ax, P[a], P[b], color=DIST_EDGE, lw=2.3, z=4.3)

    for pt in P.values():
        K.circle(ax, pt, 7, fc=WHITE, ec=NAVY, lw=1.1, z=5.6)

    # Demand origin bottom-left + detour arrow stopping cleanly at hospital icon edge
    K.circle(ax, P[(0, 0)], 12, fc=NAVY, ec=WHITE, lw=1.3, z=6.4)
    hosp_stop = (P[(3, 2)][0] - 26, P[(3, 2)][1])
    K.conduit(ax, [P[(0, 0)], P[(1, 0)], P[(1, 2)], hosp_stop], color=PINE, lw=2.0, head=17,
              radius=16, ls=(0, (4, 2)), z=6.0)

    K.hospital_icon(ax, P[(3, 2)], r=22, color=BRICK, z=7)
    fire_icon(ax, P[(3, 0)], r=21, color=NAVY, z=7)

    # Balanced legend strip at bottom of box (clean gap between items)
    ly = y0 + leg_strip_h * 0.50
    K.line(ax, (x0 + 18, ly), (x0 + 44, ly), color=PINE, lw=4.0, z=6)
    _track(K.txt(ax, x0 + 54, ly, "protected", size=FS_BODY, color=PINE, weight=700, z=6, lsp=LSP),
           x0, x0 + w, "net_leg1", y0, y0 + leg_strip_h)
    x_fx = x0 + w * 0.62
    K.line(ax, (x_fx - 8, ly - 8), (x_fx + 8, ly + 8), color=BRICK, lw=2.2, z=6)
    K.line(ax, (x_fx - 8, ly + 8), (x_fx + 8, ly - 8), color=BRICK, lw=2.2, z=6)
    _track(K.txt(ax, x_fx + 18, ly, "10% fail", size=FS_BODY, color=BRICK, weight=700, z=6, lsp=LSP),
           x0, x0 + w, "net_leg2", y0, y0 + leg_strip_h)


def draw_failure_models(ax, x0, y0, w, h):
    """Four failure-model pills stacked neatly beside the access-network pictogram."""
    models = [
        ("1  Index-driven", r"$p_e \propto p_v$", TEAL),
        ("2  Ground-driven", "H = 1:2:4 (slide ×2)", BRICK),
        ("3  Mixed", "geom. mean of 1 & 2", OCHRE),
        ("4  Empirical", "2020 MOD+ logit fit", PLUM),
    ]
    gap = 18
    mh = (h - 3 * gap) / 4.0
    for i, (title, desc, col) in enumerate(models):
        my = y0 + (3 - i) * (mh + gap)
        rr_accent(
            ax, x0, my, w, mh, accent=col, side="left", thickness=18,
            r=9, fc=WHITE, ec=HAIR, lw=1.0, z=4.5,
        )
        _track(
            K.txt(ax, x0 + 30, my + mh * 0.68, title, size=6.6, weight=700, color=col,
                  maxw=w - 40, minsize=FS_BODY, z=6, lsp=LSP),
            x0, x0 + w, f"fm_{i}_t", my, my + mh,
        )
        _track(
            K.txt(ax, x0 + 30, my + mh * 0.28, desc, size=FS_BODY, color=INK,
                  maxw=w - 40, minsize=FS_BODY, z=6, lsp=LSP),
            x0, x0 + w, f"fm_{i}_d", my, my + mh,
        )


# ---------------------------------------------------------------------------
# OUTPUT STRIP: OPERATIONAL RULE (5 STEPS, EQUAL GUTTERS, PLUM TIER ACCENT)
# ---------------------------------------------------------------------------
def draw_operational_rule(ax, x0, y0, x1, y1):
    """Output strip summarising the 5 operational screening steps aligned to the common grid."""
    tier_frame_lg(
        ax, x0, x1, y0, y1,
        "OUTPUT · OPERATIONAL RULE FOR MUNICIPAL SCREENING", PLUM, solid_pill=True,
    )

    steps = [
        ("1", "Consequence first",
         "Rank by local angular\ncentrality (NAIN 400,\nNACH 800); avoid metric.", NAVY),
        ("2", "Condition on ground",
         "Combine with TBDY site\nclass & liquefaction (H)\nto fix geomorphic bias.", OCHRE),
        ("3", "Index picks measure",
         "Use $\\mathrm{KE}_{ni}$ inside chosen\nstreets to pick actions,\nnot to select streets.", TEAL),
        ("4", "Use minimax regret",
         "Test under ground- and\nindex-driven failures;\npick lowest max regret.", PLUM),
        ("5", "Report provenance",
         "Flag proxy / imputed\nfields (A7, B2); treat\ncut-offs as budget k.", BRICK),
    ]

    x_in0 = x0 + PAD_X
    x_in1 = x1 - PAD_X
    sw = (x_in1 - x_in0 - 4 * CARD_GAP) / 5.0
    sy0 = y0 + PAD_BOT
    sh = (y1 - PAD_TOP) - sy0

    for i, (num, title, body, col) in enumerate(steps):
        sx = x_in0 + i * (sw + CARD_GAP)
        rr_accent(
            ax, sx, sy0, sw, sh, accent=col, side="top", thickness=12,
            r=14, fc=WHITE, ec=HAIR, lw=1.1, z=3.0, shadow=False,
        )
        K.stage_badge(ax, sx + 42, sy0 + sh - 54, num, col, r=26, size=6.8)
        _track(
            K.txt(ax, sx + 80, sy0 + sh - 54, title, size=FS_HEAD, weight=700, color=INK,
                  maxw=sw - 92, minsize=FS_BODY, z=6, lsp=LSP),
            sx, sx + sw, f"op_{i}_t", sy0, sy0 + sh,
        )
        _track(
            K.txt(ax, sx + 22, sy0 + sh - 104, body, size=FS_BODY, color=GREY, va="top",
                  lsp=LSP, maxw=sw - 38, minsize=FS_BODY, z=6),
            sx, sx + sw, f"op_{i}_b", sy0, sy0 + sh,
        )

        if i < 4:
            ax_l = sx + sw + 5
            ax_r = sx + sw + CARD_GAP - 5
            yc = sy0 + sh * 0.5
            K.arrow(ax, (ax_l, yc), (ax_r, yc), color=PLUM, lw=1.8, head=16, z=6)


# ---------------------------------------------------------------------------
# MAIN BUILDER
# ---------------------------------------------------------------------------
def build() -> None:
    _BOUNDS_CHECK.clear()
    np.random.seed(C.SEED)
    D = load_all_data()
    ph1, ph2 = D["ph1"], D["ph2"]
    w1, w2, w4a, w4d, w5, w7, w9 = (
        D["w1"], D["w2"], D["w4a"], D["w4d"], D["w5"], D["w7"], D["w9"]
    )

    fig, ax = K.setup(PW, PH, dpi=DPI)
    L, R = MARGIN_PX, PW - MARGIN_PX          # 71 .. 4039 (exact 3.0 mm outer margins)
    X_IN0, X_IN1 = L + PAD_X, R - PAD_X       # 107 .. 4003 (3896 px usable inner width)
    W_IN = X_IN1 - X_IN0

    # Vertical tier coordinates (bottom-up; >= 3.0 mm outer margin all four sides)
    out_y0, out_y1 = MARGIN_PX, MARGIN_PX + 394             # 74 .. 468
    t3b = out_y1 + TIER_GAP_OUT                             # 576
    t3t = t3b + 1554                                        # 2130
    t2b = t3t + TIER_GAP                                    # 2282
    t2t = t2b + 1064                                        # 3346
    t1b = t2t + TIER_GAP                                    # 3498
    t1t = PH - MARGIN_PX - 52                               # 5274 (pill top cleanly at ~72 px = 3.05 mm)

    # =======================================================================
    # TOP TIER: INPUTS & THREE SCREENING AXES (STAGES 1-3, 2:1:1 COMMON GRID)
    # =======================================================================
    tier_frame_lg(ax, L, R, t1b, t1t,
                  "TOP TIER · STAGES 1–3   INPUTS AND SCREENING AXES", NAVY)

    cy0, cy1 = t1b + PAD_BOT, t1t - PAD_TOP
    u_top = (W_IN - 2 * CARD_GAP) / 4.0                     # 956.0 px exact

    # --- Card (1): Vulnerability index KE_ni (width = 2u = 1912 px)
    c1 = (X_IN0, cy0, X_IN0 + 2 * u_top, cy1)
    yr1 = card_lg(
        ax, *c1, 1, TEAL,
        r"Vulnerability index ($\mathrm{KE}_{ni}$)",
        f"{ph1['n_bld_district']:,} buildings · {ph1['n_str_district']:,} streets ({ph1['len_km_district']:.1f} km) · "
        f"14 indicators · {ph2['wt_experts_cr_lt_010_n_experts_total']} experts",
    )

    # Indicator columns (top half of Card 1)
    ind_y0 = cy0 + 735
    ind_h = yr1 - ind_y0 - 26
    draw_indicator_columns(ax, c1[0] + 26, ind_y0, c1[2] - c1[0] - 52, ind_h, D)

    # Provenance legend strip right under the 3 indicator columns
    leg_y = ind_y0 - 38
    leg_specs = [
        (c1[0] + 30, "direct", "direct"),
        (c1[0] + 248, "derived", "derived"),
        (c1[0] + 502, "assumed", "assumed"),
        (c1[0] + 786, "flagged", "proxy / imputed (A7, B2)"),
    ]
    for lx, pkey, plab in leg_specs:
        K.circle(ax, (lx + 10, leg_y), 9.5, fc=PROV_COL[pkey], z=6)
        _track(K.txt(ax, lx + 28, leg_y, plab, size=FS_BODY, color=GREY, z=6, lsp=LSP),
               c1[0], c1[2], f"leg_{pkey}")
    _track(K.txt(ax, c1[2] - 26, leg_y, "bar = eff. wt %", size=FS_BODY, color=GREY, ha="right", z=6, lsp=LSP),
           c1[0], c1[2], "leg_wt")

    # Lower half of Card 1: Formula + Direction (left) & 3 provenance chips (right)
    bot_y0 = cy0 + 26
    bot_y1 = leg_y - 34
    split_x = c1[0] + 920

    dir_h = 192
    f_y0 = bot_y0 + dir_h + 20
    formula_box_lg(
        ax, c1[0] + 26, f_y0, split_x - c1[0] - 42, bot_y1 - f_y0,
        [
            r"$S_{ud} = (\Sigma_{i \in d,\;\mathrm{obs}}\, w_i\,x_{ui})\,/\,(\Sigma_{i \in d,\;\mathrm{obs}}\, w_i)$",
            r"$\mathrm{KE}_{ni}(u) = (\Sigma_{d \in \mathcal{D}_u}\, \omega_d\,S_{ud})\,/\,(\Sigma_{d \in \mathcal{D}_u}\, \omega_d)$",
        ],
        line_colors=[INK, TEAL],
        sub="missing renormalised (not set to 1)",
        tag="f_keni",
    )
    dir_w = split_x - c1[0] - 42
    K.rr(ax, c1[0] + 26, bot_y0, dir_w, dir_h, r=10, fc=K.TINT[TEAL], ec=TEAL, lw=1.1, z=5)
    _track(K.txt(ax, c1[0] + 46, bot_y0 + dir_h - 42, "Coding direction", size=6.6,
                 weight=700, color=TEAL, z=6, lsp=LSP), c1[0] + 26, c1[0] + 26 + dir_w, "dir_h", bot_y0, bot_y0 + dir_h)
    _track(K.txt(ax, c1[0] + 46, bot_y0 + 96, "class 5 = least vulnerable", size=6.6,
                 weight=700, color=INK, z=6, lsp=LSP), c1[0] + 26, c1[0] + 26 + dir_w, "dir_l1", bot_y0, bot_y0 + dir_h)
    _track(K.txt(ax, c1[0] + 46, bot_y0 + 40, r"higher $\mathrm{KE}_{ni}$ = more resilient", size=FS_BODY,
                 color=INK, z=6, lsp=LSP), c1[0] + 26, c1[0] + 26 + dir_w, "dir_l2", bot_y0, bot_y0 + dir_h)

    # 3 stacked provenance chips (right)
    rx = split_x + 12
    rw = c1[2] - rx - 26
    ch_gap = 20
    ch_h = (bot_y1 - bot_y0 - 2 * ch_gap) / 3.0
    chip_lg(
        ax, rx, bot_y0 + 2 * (ch_h + ch_gap), rw, ch_h,
        r"Street median $\mathrm{KE}_{ni}$", f"{ph1['str_KE_ni_district_median']:.2f}", TEAL,
        sub=f"{ph1['n_nbhd_core']} core ({ph1['n_str_core']:,}) · {ph1['n_nbhd_belt']} belt ({ph1['n_str_belt']:,})",
        tag="c1_ch1",
    )
    chip_lg(
        ax, rx, bot_y0 + 1 * (ch_h + ch_gap), rw, ch_h,
        "A7 period (bldg records)", f"{w1['a7_district_observed_pct']:.1f}% obs", BRICK,
        sub=f"{w1['a7_district_imputed_pct']:.1f}% imputed · {w1['a7_district_missing_pct']:.1f}% missing",
        tag="c1_ch2",
    )
    chip_lg(
        ax, rx, bot_y0, rw, ch_h,
        "B2 derived proxy", rf"$\rho = {w1['b1_b2_cont_spearman_rho']:.2f}$", BRICK,
        sub=f"B2 = 0.2×B1 · {w1['b2_class2_pct']:.1f}% in class 2",
        tag="c1_ch3",
    )

    # --- Card (2): Network centrality (width = u = 956 px)
    c2 = (c1[2] + CARD_GAP, cy0, c1[2] + CARD_GAP + u_top, cy1)
    yr2 = card_lg(ax, *c2, 2, NAVY, "Network centrality", "12 measures · +1 km buffer")

    g2_y0 = cy0 + 810
    draw_centrality_graph(ax, c2[0] + 26, g2_y0, c2[2] - c2[0] - 52, yr2 - g2_y0 - 24)

    fam_y0 = cy0 + 234
    fam_h = (g2_y0 - fam_y0 - 46) / 2.0
    fw2 = c2[2] - c2[0] - 52

    # Angular family
    fy_ang = fam_y0 + fam_h + 22
    rr_accent(
        ax, c2[0] + 26, fy_ang, fw2, fam_h, accent=NAVY, side="top", thickness=14,
        r=10, fc=WHITE, ec=HAIR, lw=1.0, z=4.5,
    )
    _track(K.txt(ax, c2[0] + 44, fy_ang + fam_h - 54, "Angular family (6)", size=FS_HEAD, weight=700,
                 color=NAVY, z=6, lsp=LSP), c2[0] + 26, c2[2] - 26, "c2_ang_h", fy_ang, fy_ang + fam_h)
    _track(K.txt(ax, c2[0] + 44, fy_ang + fam_h - 114, "NACH & NAIN (400, 800 m, n)", size=FS_BODY,
                 color=INK, z=6, lsp=LSP), c2[0] + 26, c2[2] - 26, "c2_ang_1", fy_ang, fy_ang + fam_h)
    _track(K.txt(ax, c2[0] + 44, fy_ang + 44, r"Primary: $\mathrm{NACH}_{800}$ (10-min walk)",
                 size=FS_BODY, weight=700, color=PLUM, z=6, lsp=LSP), c2[0] + 26, c2[2] - 26, "c2_ang_2", fy_ang, fy_ang + fam_h)

    # Metric & density family
    rr_accent(
        ax, c2[0] + 26, fam_y0, fw2, fam_h, accent=DENSITY_BLUE, side="top", thickness=14,
        r=10, fc=WHITE, ec=HAIR, lw=1.0, z=4.5,
    )
    _track(K.txt(ax, c2[0] + 44, fam_y0 + fam_h - 54, "Metric & density family (6)", size=FS_HEAD,
                 weight=700, color=DENSITY_BLUE, z=6, lsp=LSP), c2[0] + 26, c2[2] - 26, "c2_met_h", fam_y0, fam_y0 + fam_h)
    _track(K.txt(ax, c2[0] + 44, fam_y0 + fam_h - 114, "Betweenness, harmonic (400, 800)",
                 size=FS_BODY, color=INK, maxw=fw2 - 36, minsize=FS_BODY, z=6, lsp=LSP),
           c2[0] + 26, c2[2] - 26, "c2_met_1", fam_y0, fam_y0 + fam_h)
    _track(K.txt(ax, c2[0] + 44, fam_y0 + 44, "Gravity & reach (800 m, bld-wt.)",
                 size=FS_BODY, color=GREY, maxw=fw2 - 36, minsize=FS_BODY, z=6, lsp=LSP),
           c2[0] + 26, c2[2] - 26, "c2_met_2", fam_y0, fam_y0 + fam_h)

    ang_lo, ang_hi = D["ang_rho_range"]
    met_lo, met_hi = D["met_rho_range"]
    chip_lg(
        ax, c2[0] + 26, cy0 + 26, fw2, 182,
        r"$\rho(\mathrm{KE}_{ni},\,\mathrm{NACH}_{800})$",
        f"+{ph2['assoc_district_nach_800_rho']:.2f}", NAVY,
        sub=f"ang +{ang_lo:.2f}..+{ang_hi:.2f} · met {met_lo:.2f}..{met_hi:.2f}",
        tag="c2_ch",
    )

    # --- Card (3): Ground conditions H (width = u = 956 px, identical to Card 2)
    c3 = (c2[2] + CARD_GAP, cy0, X_IN1, cy1)
    yr3 = card_lg(ax, *c3, 3, OCHRE, "Ground conditions (H)", "TBDY site class + liquefaction")

    g3_y0 = cy0 + 810
    draw_geology_section(ax, c3[0] + 26, g3_y0, c3[2] - c3[0] - 52, yr3 - g3_y0 - 24)

    fw3 = c3[2] - c3[0] - 52
    h_strips = [
        ("H = 3  high", "ZE/ZF or high liq.",
         f"{w2['h3_district_n_pct']:.1f}% dist · {w2['h3_core_n_pct']:.1f}% core", BRICK),
        ("H = 2  mod.", "majority TBDY ZD",
         f"{100.0*w2['h2_district_n']/w2['n_streets']:.1f}% dist · {w2['h2_core_n_pct']:.1f}% core", OCHRE),
        ("H = 1  low", "ZB / ZC stiff rock",
         f"{100.0*w2['h1_district_n']/w2['n_streets']:.1f}% dist · {w2['h1_belt_n_pct']:.1f}% belt", SLATE),
    ]
    hy_top = g3_y0 - 26
    sh_h = 146
    sh_gap = 18
    for i, (hl, hdef, hstat, hcol) in enumerate(h_strips):
        sy = hy_top - (i + 1) * sh_h - i * sh_gap
        rr_accent(
            ax, c3[0] + 26, sy, fw3, sh_h, accent=hcol, side="left", thickness=20,
            r=10, fc=WHITE, ec=HAIR, lw=1.0, z=4.5,
        )
        _track(K.txt(ax, c3[0] + 58, sy + sh_h - 46, hl, size=FS_HEAD, weight=700,
                     color=INK if hcol == SLATE else hcol, z=6, lsp=LSP), c3[0] + 26, c3[2] - 26, f"h_{i}_l", sy, sy + sh_h)
        _track(K.txt(ax, c3[2] - 42, sy + sh_h - 46, hdef, size=FS_BODY, color=INK,
                     ha="right", z=6, lsp=LSP), c3[0] + 26, c3[2] - 26, f"h_{i}_d", sy, sy + sh_h)
        _track(K.txt(ax, c3[0] + 58, sy + 42, hstat, size=FS_BODY, color=GREY, z=6, lsp=LSP),
               c3[0] + 26, c3[2] - 26, f"h_{i}_s", sy, sy + sh_h)

    _track(K.txt(ax, c3[0] + 30, cy0 + 252,
                 f"MTA landslides flagged ({w2['landslide_belt_streets_n']} belt seg)",
                 size=FS_BODY, color=GREY, z=6, lsp=LSP), c3[0] + 26, c3[2] - 26, "c3_slide")

    chip_lg(
        ax, c3[0] + 26, cy0 + 26, fw3, 182,
        r"PGA $\approx$ uniform", "0.45–0.46 g", OCHRE,
        sub=rf"TDTH · $\rho(H,\mathrm{{KE}}_{{ni}}) = +{w2['rho_h_ke_district']:.2f}$ (inverts)",
        tag="c3_ch",
    )

    # =======================================================================
    # CONDUITS: TOP TIER -> MIDDLE TIER
    # =======================================================================
    mid12 = (t1b + t2t) / 2.0
    for xc, col, lbl in [
        ((c1[0] + c1[2]) / 2.0, TEAL, r"$p_v = \mathrm{rank}(-\mathrm{KE}_{ni})$"),
        ((c2[0] + c2[2]) / 2.0, NAVY, r"$p_i = \mathrm{rank}(\mathrm{centrality})$"),
        ((c3[0] + c3[2]) / 2.0, OCHRE, r"$p_h = \mathrm{rank}(H)$"),
    ]:
        K.conduit(ax, [(xc, t1b + 6), (xc, t2t - 6)], color=col, lw=2.8, head=24)
        K.conduit_label(ax, xc, mid12, lbl, col, size=FS_BODY)

    # =======================================================================
    # MIDDLE TIER: CANDIDATE PRIORITY LISTS (TEAL TIER ACCENT)
    # =======================================================================
    tier_frame_lg(ax, L, R, t2b, t2t,
                  "MIDDLE TIER · SCREENING RULES AND CANDIDATE PRIORITY LISTS", TEAL)

    cm = (X_IN0, t2b + PAD_BOT, X_IN1, t2t - PAD_TOP)
    yrm = card_lg(
        ax, *cm, "", TEAL,
        "Percentile screening rules and 25 candidate priority lists",
        r"district percentile ranks $p_v, p_i, p_h \in [0,1]$ · non-compensatory corner rule vs compensatory composites",
        badge=False,
    )

    # Left: 2x2 Quadrant pictogram + Non-compensatory t vs Composite c diagram
    sq = 516
    sq_y = cm[1] + 220
    q1_x = cm[0] + 68
    q2_x = q1_x + sq + 74
    draw_quadrant_diagram(ax, q1_x, sq_y, sq, D)
    draw_rule_contours(ax, q2_x, sq_y, sq)

    # Formula strip under both diagrams
    fmid_w = (q2_x + sq) - (cm[0] + 28)
    K.rr(ax, cm[0] + 28, cm[1] + 26, fmid_w, 128, r=10, fc=AREA_FILL, ec=HAIR, lw=1.0, z=4.5)
    _track(K.txt(ax, cm[0] + 46, cm[1] + 114,
                 r"$t = \min(p_v, p_i)$   ·   $c = (p_v + p_i)/2$",
                 size=FS_BODY, weight=700, color=INK, z=6, lsp=LSP),
           cm[0] + 28, cm[0] + 28 + fmid_w, "mid_f1", cm[1] + 26, cm[1] + 154)
    _track(K.txt(ax, cm[0] + 46, cm[1] + 58,
                 r"$c_3 = (p_v + p_i + p_h)/3$  ·  CA: $p_v, p_i \geq 0.5$",
                 size=FS_BODY, color=GREY, z=6, lsp=LSP),
           cm[0] + 28, cm[0] + 28 + fmid_w, "mid_f2", cm[1] + 26, cm[1] + 154)

    # Right: L1-L9 semantic colour chips + 25-list banner (clean 44 px gutter after q2)
    lx0 = q2_x + sq + 44
    draw_list_chips(ax, lx0, cm[1] + 26, cm[2] - lx0 - 28, yrm - cm[1] - 54)

    # =======================================================================
    # BOTTOM TIER: THREE TESTS (CARDS 4, 5, 6 — EXACT 1:1:1 COMMON GRID)
    # =======================================================================
    tier_frame_lg(ax, L, R, t3b, t3t,
                  "BOTTOM TIER · STAGES 4–6   UNCERTAINTY, OBSERVED DAMAGE AND EMERGENCY-ACCESS TESTS", BRICK)

    b_y0, b_y1 = t3b + PAD_BOT, t3t - PAD_TOP
    w_bot = (W_IN - 2 * CARD_GAP) / 3.0                     # 1274.67 px exact equal width
    c4 = (X_IN0, b_y0, X_IN0 + w_bot, b_y1)
    c5 = (c4[2] + CARD_GAP, b_y0, c4[2] + CARD_GAP + w_bot, b_y1)
    c6 = (c5[2] + CARD_GAP, b_y0, X_IN1, b_y1)

    # Conduits: Middle Tier -> Bottom Tier
    mid23 = (t2b + t3t) / 2.0
    for xc, col, lbl in [
        ((c4[0] + c4[2]) / 2.0, NAVY, f"baseline CA ({w5['baseline_ca_n']:,} seg)"),
        ((c5[0] + c5[2]) / 2.0, OCHRE, r"scores $p_v, p_i, c, t, H$"),
        ((c6[0] + c6[2]) / 2.0, BRICK, "25 lists (top k)"),
    ]:
        K.conduit(ax, [(xc, t2b + 6), (xc, t3t - 6)], color=col, lw=2.8, head=24)
        K.conduit_label(ax, xc, mid23, lbl, col, size=FS_BODY)

    # --- Card (4): Sources of list change
    yr4 = card_lg(
        ax, *c4, 4, NAVY, "Sources of list change",
        f"{w5['n_perturbations_total']} perturbations of baseline CA ({w5['baseline_ca_pct']:.1f}% of net)",
    )
    fw4 = c4[2] - c4[0] - 52
    draw_uncertainty_bars(ax, c4[0] + 26, b_y0 + 468, fw4, yr4 - b_y0 - 534, D)

    chip_lg(
        ax, c4[0] + 26, b_y0 + 230, fw4, 180,
        "Centrality dominates", f"J = {w1['cent_fam_jaccard']:.2f}", BRICK,
        sub=f"ang. vs dens. · only {w1['cons_cent12_always_n']} seg CA in all 12",
        tag="c4_ch1",
    )
    chip_lg(
        ax, c4[0] + 26, b_y0 + 26, fw4, 180,
        "Index choices minor", f"{w1['cons_v0_v5_always_n']:,} seg", TEAL,
        sub=f"stay CA in V0–V5 · V5 retains {w1['v5_ca_retained']*100:.1f}%",
        tag="c4_ch2",
    )

    # --- Card (5): Observed 2020 damage check
    yr5 = card_lg(
        ax, *c5, 5, OCHRE, "Observed 2020 damage",
        f"AFAD {w4d['rec_linked_n']:,} linked · {w4d['total_mod_buildings_n']} MOD+ ({w4d['str_base_rate_district_pct']:.1f}% str)",
    )
    fw5 = c5[2] - c5[0] - 52
    draw_damage_auc(ax, c5[0] + 26, b_y0 + 432, fw5, yr5 - b_y0 - 454, D)

    chip_lg(
        ax, c5[0] + 26, b_y0 + 230, fw5, 180,
        "2020 shaking & MOD+", f"{w4d['bld_district_pga_median_pctg']:.1f}% g", OCHRE,
        sub=f"{w4d['bld_district_insp_pct']:.1f}% inspected · bld AUC {w4d['bld_auc_minus_keni_mod']:.2f}",
        tag="c5_ch1",
    )
    chip_lg(
        ax, c5[0] + 26, b_y0 + 26, fw5, 180,
        "Empirical risk contrast", f"×{w7['emp_p_max_over_min']:.2f}", PLUM,
        sub=r"max/min predicted $p_e$ · weak signal",
        tag="c5_ch2",
    )

    # --- Card (6): Emergency-access test
    yr6 = card_lg(
        ax, *c6, 6, BRICK, "Emergency-access test",
        f"+3 km graph · {w4a['hosp_total_n']} hosp · {w4a['fire_total_n']} fire · 200 draws",
    )
    fw6 = c6[2] - c6[0] - 52
    top6_y0 = b_y0 + 720
    top6_h = yr6 - top6_y0 - 24
    net_w = 608
    draw_access_network(ax, c6[0] + 26, top6_y0, net_w, top6_h)
    draw_failure_models(ax, c6[0] + 26 + net_w + 22, top6_y0, fw6 - net_w - 22, top6_h)

    # Regret formula box
    reg_y0 = b_y0 + 434
    reg_h = top6_y0 - reg_y0 - 24
    formula_box_lg(
        ax, c6[0] + 26, reg_y0, fw6, reg_h,
        [
            r"$\mathrm{Regret}(L) = \max_{m \in \{1..4\}}\;[\,\mathrm{best}_m - \mathrm{share}_m(L)\,]$",
        ],
        line_colors=[INK],
        sub=r"$\mathrm{share}_m$ = % access-loss averted at $k$ (capped dist.)",
        tag="f_reg",
    )

    # Minimax regret result chips (k = 500, all 25 lists)
    chip_lg(
        ax, c6[0] + 26, b_y0 + 230, fw6, 180,
        "Minimax best (k=500)", rf"$\mathrm{{NAIN}}_{{400}}$  {w9['regret_k500_c_nain400_max_regret_pp']:.1f} pp", PLUM,
        sub=rf"G-$\mathrm{{NACH}}_{{800}}$ {w9['regret_k500_g_nach800_max_regret_pp']:.1f} · $\mathrm{{NACH}}_{{800}}$ {w9['regret_k500_c_nach800_max_regret_pp']:.1f} pp (rank {w9['regret_k500_c_nach800_rank']})",
        tag="c6_ch1",
    )
    chip_lg(
        ax, c6[0] + 26, b_y0 + 26, fw6, 180,
        "Index lists (k=500)", f"L1  {w9['regret_k500_l1_max_regret_pp']:.1f} pp", BRICK,
        sub=f"L2 {w9['regret_k500_l2_max_regret_pp']:.1f} · L8 {w9['regret_k500_l8_max_regret_pp']:.1f} pp (rank {w9['regret_k500_l8_rank']}) · L1 ≈ L2",
        tag="c6_ch2",
    )

    # =======================================================================
    # CONDUITS: BOTTOM TIER -> OPERATIONAL RULE
    # =======================================================================
    for xc, col in [
        ((c4[0] + c4[2]) / 2.0, NAVY),
        ((c5[0] + c5[2]) / 2.0, OCHRE),
        ((c6[0] + c6[2]) / 2.0, BRICK),
    ]:
        K.conduit(ax, [(xc, t3b + 6), (xc, out_y1 + 6)], color=col, lw=2.6, head=22)

    # =======================================================================
    # OUTPUT STRIP: OPERATIONAL RULE (5 STEPS, PLUM ACCENT)
    # =======================================================================
    draw_operational_rule(ax, L, out_y0, R, out_y1)

    # =======================================================================
    # RENDER, AUDIT FONT SIZES & HORIZONTAL/VERTICAL BOUNDS, SAVE
    # =======================================================================
    K.apply_fits(fig)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()

    overflows = []
    for t, x_lo, x_hi, y_lo, y_hi, tag in _BOUNDS_CHECK:
        bb_disp = t.get_window_extent(renderer=rend)
        (dx0, dy0), (dx1, dy1) = inv.transform([(bb_disp.x0, bb_disp.y0), (bb_disp.x1, bb_disp.y1)])
        bad_x = dx0 < x_lo - 2 or dx1 > x_hi + 2
        bad_y = (y_lo is not None and dy0 < y_lo - 2) or (y_hi is not None and dy1 > y_hi + 2)
        if bad_x or bad_y:
            overflows.append((
                tag,
                dx0 - x_lo,
                dx1 - x_hi,
                (dy0 - y_lo) if y_lo is not None else 0.0,
                (dy1 - y_hi) if y_hi is not None else 0.0,
                t.get_text().replace("\n", " | "),
            ))

    sizes = [t.get_fontsize() for t in ax.texts if t.get_text().strip()]
    min_fs = min(sizes)
    below_65 = [(t.get_fontsize(), t.get_text().replace("\n", " ")) for t in ax.texts if t.get_fontsize() < 6.49]

    OUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=DPI, facecolor=WHITE)
    fig.savefig(
        OUT_STEM.with_suffix(".pdf"),
        facecolor=WHITE,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)

    png_mb = OUT_STEM.with_suffix(".png").stat().st_size / (1024 * 1024)
    pdf_mb = OUT_STEM.with_suffix(".pdf").stat().st_size / (1024 * 1024)
    print(f"Saved: {OUT_STEM.with_suffix('.png')} ({png_mb:.2f} MB)")
    print(f"Saved: {OUT_STEM.with_suffix('.pdf')} ({pdf_mb:.2f} MB)")
    print(f"Canvas: {PW} x {PH} px @ {DPI} dpi = {PW/DPI*25.4:.1f} x {PH/DPI*25.4:.1f} mm")
    print(f"Text objects: {len(sizes)}, min fontsize: {min_fs:.2f} pt, count < 6.5 pt: {len(below_65)}")
    print(f"Box overflows (H/V): {len(overflows)}")
    for tag, dl, dr, db, dt, s in overflows:
        print(f"  OVERFLOW [{tag}] L={dl:+.1f} R={dr:+.1f} B={db:+.1f} T={dt:+.1f} : {s}")


if __name__ == "__main__":
    build()
