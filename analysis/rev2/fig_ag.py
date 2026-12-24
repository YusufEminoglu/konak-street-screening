"""Figures of the Applied Geography manuscript (rev3): fig02 approach, fig05 results, fig06 maps.
All values from outputs/rev2/w13_curves.csv and w13_lists500.csv. usage: fig_ag.py [02|05|06]"""
import sys
import matplotlib as mpl; mpl.use("Agg")
import numpy as np, pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import fig_nh_supp_common as C
OUT = C.PAPER / "figures" / "rev3"; MOD = ["B_ke", "B_haz", "B_mix", "B_emp"]; MLAB = ["Index-driven", "Ground-driven", "Mixed", "Fitted to 2020"]
RED, OCH, NAVY, PINE, PLUM, TEAL, INK, SOFT = C.BRICK, C.OCHRE, C.NAVY, C.PINE, C.PLUM, C.TEAL, C.INK, C.SOFT


def fig02():
    C.configure_style(); W, Hh = C.FULL_W_MM, 137
    fig = C.new_figure(h_mm=Hh); ax = C.add_axes_mm(fig, 0, 0, W, Hh); ax.set_xlim(0, W); ax.set_ylim(0, Hh); ax.axis("off")
    def box(x, y, w, h, ec, fc="white", lw=.9): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=fc, ec=ec, lw=lw))
    def head(y, t, s): ax.text(3, y, t, fontsize=8.4, fontweight="bold", color=INK, va="center"); ax.text(3, y - 4.2, s, fontsize=6.8, color=SOFT, va="center")
    def arrow(x, y0, y1): ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=8, color=SOFT, lw=1))
    head(133.5, "1  Four questions about the same street", "Each question gives a score for all 11,772 street segments")
    cw, gap = 39, 4; xs = [3 + i * (cw + gap) for i in range(4)]
    Q = [("Is it fragile?", "Vulnerability index", "storeys, age, width, slope", RED), ("Is it central?", "Network centrality", "12 measures of position", NAVY),
         ("Is the ground soft?", "Ground class", "site class, liquefaction", OCH), ("What if it closes?", "Closure effect", "extra distance to help", PINE)]
    nodes = {"a": (4, 5), "b": (14, 5), "c": (24, 5), "d": (35, 5), "e": (4, 17), "f": (14, 17), "g": (24, 17), "h": (35, 17), "i": (24, 25)}
    E = ["ab", "bc", "ef", "fg", "gh", "ae", "bf", "cg", "gi", "cd"]
    for x, (q, n, s, col) in zip(xs, Q):
        y = 77; box(x, y, cw, 47, col); ax.text(x + cw / 2, y + 43, q, ha="center", va="center", fontsize=7.8, fontweight="bold", color=col)
        P = {k: (x + a, y + 11 + b) for k, (a, b) in nodes.items()}
        if q.startswith("Is the g"):
            ax.add_patch(Rectangle((x + 2, y + 13.5), 17, 24, fc=OCH, alpha=.22, ec="none")); ax.text(x + 9, y + 35, "soft", fontsize=6.2, color=OCH, ha="center", va="center", fontweight="bold")
        for e in E:
            hi = {RED: ("fg",), NAVY: ("ef", "fg", "gh"), OCH: ("ab", "ae", "ef", "bf"), PINE: ("gh",)}[col]
            (x0, y0), (x1, y1) = P[e[0]], P[e[1]]; on = e in hi
            ax.plot([x0, x1], [y0, y1], color=col if on else "#C3CDD9", lw=2.6 if on else 1.4, solid_capstyle="round", zorder=3 if on else 2)
        if col == RED:
            for k in range(4):
                for dy in (1.4, -3.6): ax.add_patch(Rectangle((P["f"][0] + 1 + k * 2.1, P["f"][1] + dy), 1.6, 2.2, fc="#E7C9C5", ec=RED, lw=.5, zorder=4))
        if col == PINE:
            m = ((P["g"][0] + P["h"][0]) / 2, P["g"][1]); ax.plot(*m, marker="x", ms=8, mew=2.2, color=RED, zorder=5)
            ax.plot(*P["i"], marker="o", ms=3.4, color=INK, zorder=5); ax.text(P["i"][0] - 1.6, P["i"][1], "homes", fontsize=6.2, ha="right", va="center", color=INK)
            dd = [P["i"], P["g"], P["c"], P["d"], P["h"]]; ax.plot([p[0] + .9 for p in dd[:4]] + [P["h"][0] + .9], [p[1] - .9 for p in dd[:4]] + [P["h"][1] - .9], color=PLUM, lw=1.1, ls=(0, (3, 1.5)), zorder=4)
            ax.plot([P["d"][0], P["h"][0]], [P["d"][1], P["h"][1]], color="#C3CDD9", lw=1.4, zorder=2)
            ax.plot(*P["h"], marker="s", ms=8, color=RED, zorder=6); ax.text(*P["h"], "+", color="white", fontsize=8, fontweight="bold", ha="center", va="center", zorder=7)
        else: ax.plot([P["d"][0], P["h"][0]], [P["d"][1], P["h"][1]], color="#C3CDD9", lw=1.4, zorder=2)
        ax.text(x + cw / 2, y + 7.6, n, ha="center", va="center", fontsize=7, fontweight="bold", color=INK); ax.text(x + cw / 2, y + 3.6, s, ha="center", va="center", fontsize=6.5, color=SOFT)
    arrow(W / 2, 76, 71.8)
    head(68.5, "2  Lists of streets to protect", "Take the top 500 streets (4.2%); other budgets from 100 to 1,177 are also tested")
    LL = [("Used in earlier studies", "vulnerability and centrality", RED), ("Position", "centrality, with or without ground", NAVY), ("Direct effect", "closure effect alone", PINE), ("Direct effect on soft ground", "closure effect × ground", TEAL)]
    for x, (a, b, col) in zip(xs, LL):
        box(x, 48.5, cw, 11.5, col, "#F8FAFC"); ax.text(x + cw / 2, 56.4, a, ha="center", va="center", fontsize=6.8, fontweight="bold", color=col); ax.text(x + cw / 2, 51.8, b, ha="center", va="center", fontsize=6.4, color=INK)
    arrow(W / 2, 48, 43.6)
    head(40.5, "3  One test for every list", "Block streets, protect the list, and measure how much access to 37 hospitals and 4 fire stations is saved")
    T = [("Where do blockages occur?", ["on vulnerable streets", "on soft ground", "a mix of both", "as damage in 2020 suggests"]), ("How do they occur?", ["10% of streets, scattered", "10%, clustered by neighbourhood", "20% of streets"]), ("Is the result an artefact?", ["other distance caps and measures", "equal kilometres, not streets", "a fire station out of service"])]
    tw = (W - 6 - 8) / 3
    for i, (t, ls) in enumerate(T):
        x = 3 + i * (tw + 4); box(x, 3, tw, 28.5, "#94A3B8", "#F8FAFC"); ax.text(x + 3, 27.7, t, fontsize=7.2, fontweight="bold", color=INK, va="center")
        for j, l in enumerate(ls): ax.plot(x + 4, 22.4 - 5 * j, "o", ms=2.4, color=NAVY); ax.text(x + 6.2, 22.4 - 5 * j, l, fontsize=6.7, color=INK, va="center")
    C.save_nh_figure(fig, OUT / "fig02_approach")


LIST = [("twoaxis", "Vulnerability + centrality", RED), ("vuln", "Vulnerability only", RED), ("nach800", r"Centrality (NACH$_{800}$)", NAVY), ("nain400", r"Centrality (NAIN$_{400}$)", NAVY),
        ("gnach800", r"Centrality (NACH$_{800}$) + ground", OCH), ("gnachn", r"Centrality (NACH$_n$) + ground", OCH), ("flow", "Route use", PLUM), ("closure", "Closure effect", PINE), ("clvuln", "Closure effect × vulnerability", PINE), ("clground", "Closure effect × ground", TEAL), ("random", "Random", SOFT)]


def fig03():
    C.configure_style(); b = C.load_konak_base(); s = pd.read_csv(C.OUT / "ph1_streets.csv"); z = pd.read_csv(C.OUT_REV2 / "w2_streets_hazard.csv")
    assert (s.OBJECTID.values == b["streets"].OBJECTID.values).all() and (s.OBJECTID.values == z.OBJECTID.values).all()
    H = z.H.to_numpy(int); hi = (s.ke_class == "high").to_numpy() | (s.ke_class == "very_high").to_numpy(); core = (s.level == "core").to_numpy(); print(sorted(s.ke_class.unique()), hi[core].mean(), hi[~core].mean())
    mw = (C.FULL_W_MM - 13) / 2; mh = mw / b["map_aspect"]; y = 47; fig = C.new_figure(h_mm=y + mh + 11)
    for i, t in enumerate(["Where the ground is soft", "Where the index finds high vulnerability"]):
        x = 3 + i * (mw + 7); ax = C.add_axes_mm(fig, x, y, mw, mh); C.setup_study_map(ax, b)
        if i == 0: C.plot_streets(ax, b["segs"], b["parents"], colors=np.array([C.H_COLORS[int(h)] for h in H], dtype=object), lw=.45, zorder=3); C.draw_scalebar_north(ax, length_m=2000., loc=(.04, .42), fontsize=6.2)
        else: C.plot_streets(ax, b["segs"], b["parents"], colors=C.ROAD_FAINT, lw=.3, zorder=2); C.plot_streets(ax, b["segs"], b["parents"], mask=hi, colors=PLUM, lw=.6, zorder=3)
        C.finish_study_map(ax, b, core_lw=.9, dist_lw=.5); C.panel_title(fig, ax, "ab"[i], t, x_mm=x, top_mm=y + mh)
        hs = [Line2D([], [], color=C.H_COLORS[k], lw=2, label=l) for k, l in ((3, "Soft"), (2, "Intermediate"), (1, "Firm"))] if i == 0 else [Line2D([], [], color=PLUM, lw=2, label="High vulnerability"), Line2D([], [], color=INK, lw=.9, label="Core")]
        fig.legend(handles=hs, loc="center", bbox_to_anchor=(C.mm_to_fx(fig, x + mw / 2), C.mm_to_fy(fig, y - 4)), ncol=3, fontsize=6.6, frameon=False)
    ax = C.add_axes_mm(fig, 50, 9, 121, 22); V = [(3, "Streets on soft ground", core, H == 3), (0, "Streets with high vulnerability", core, hi)]
    for yy, l, _, v in V:
        for dy, g, col, n in ((.45, core, NAVY, "core"), (-.45, ~core, "#9DB2C9", "belt")):
            q = 100 * v[g].mean(); ax.barh(yy + dy, q, .8, color=col); ax.text(q + 1, yy + dy, ("<1%" if q < 1 else f"{q:.0f}%") + f"  {n}", va="center", fontsize=6.6, color=INK)
    ax.set_yticks([3, 0]); ax.set_yticklabels([v[1] for v in V], fontsize=7); ax.tick_params(axis="y", length=0); ax.set_xlim(0, 90); ax.set_ylim(-1.1, 4.1); ax.grid(False, axis="y"); ax.set_xlabel("Share of streets (%)", fontsize=C.FS_LABEL); ax.tick_params(axis="x", labelsize=C.FS_TICK)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    C.panel_title(fig, ax, "c", "The core and the belt compared", x_mm=3, top_mm=31.5); C.save_nh_figure(fig, OUT / "fig03_ground")


def fig04():
    C.configure_style(); b = C.load_konak_base(); sd = pd.read_csv(C.OUT_REV2 / "w4_streets_damage.csv"); w = C.load_json(C.OUT_REV2 / "w7_results.json")
    mw = 78; mh = mw / b["map_aspect"]; fig = C.new_figure(h_mm=2 * mh + 39); y1 = mh + 29
    ax = C.add_axes_mm(fig, 13, y1, 68, mh); B = [(-1, 0, "0"), (0, 2, "1\u20132"), (2, 5, "3\u20135"), (5, 10, "6\u201310"), (10, 20, "11\u201320"), (20, 1e5, ">20")]
    for i, (lo, hi, l) in enumerate(B):
        v = 100 * sd[(sd.n_assessed > lo) & (sd.n_assessed <= hi)].y_mod.mean(); ax.bar(i, v, .62, color="#9DB2C9"); ax.text(i, v + .35, f"{v:.0f}%", ha="center", fontsize=6.6, color=INK)
    ax.set_xticks(range(6)); ax.set_xticklabels([t[2] for t in B]); ax.set_ylim(0, 17); ax.grid(False, axis="x"); ax.set_xlabel("Buildings inspected within 30 m of the street", fontsize=C.FS_LABEL); ax.set_ylabel("Streets with damage (%)", fontsize=C.FS_LABEL)
    C.panel_title(fig, ax, "a", "More inspections, more damage found", x_mm=3, top_mm=y1 + mh)
    ax = C.add_axes_mm(fig, 121, y1, 50, mh); D = w["damage_exposure_ctrl_auc_boot"]["scores"]; S = [("pv", "Vulnerability"), ("pi", "Centrality"), ("twoaxis", "Vulnerability\n+ centrality"), ("pv_H", "Vulnerability\n+ ground")]
    for i, (k, l) in enumerate(S):
        d = D[k]; ax.plot([d["exp_ctrl_ci_lo"], d["exp_ctrl_ci_hi"]], [3 - i] * 2, color=NAVY, lw=1.6); ax.plot(d["exp_ctrl_auc"], 3 - i, "o", color=NAVY, ms=5); ax.text(d["exp_ctrl_auc"], 3 - i + .17, f"{d['exp_ctrl_auc']:.2f}", ha="center", va="bottom", fontsize=6.6, color=INK)
    ax.axvline(.5, color=SOFT, ls="--", lw=.8); ax.text(.503, -.62, "chance", fontsize=6.4, color=SOFT, va="center"); ax.set_xlim(.38, .7); ax.set_xticks([.4, .5, .6, .7]); ax.set_ylim(-.8, 3.6); ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels([a[1] for a in S], fontsize=6.8); ax.tick_params(axis="y", length=0); ax.grid(False, axis="y"); ax.set_xlabel("Ability to tell damaged streets apart (AUC)", fontsize=C.FS_LABEL)
    C.panel_title(fig, ax, "b", "How well each score finds damage", x_mm=93, top_mm=y1 + mh)
    ax = C.add_axes_mm(fig, 13, 11, 68, mh); e = w["empirical_calibration"]
    for y, t, c in ((1, "All streets (11,772)", e["primary_all_streets_logit"]["B_emp"]["coefficients"]), (0, "Streets with inspections (4,662)", e["sensitivity_assessed_ge1_logit"]["B_emp_assessed"]["coefficients"])):
        ax.text(-.5, y + .36, t, fontsize=6.8, fontweight="bold", color=INK, va="center")
        for dy, k, col in ((.12, "pv", PLUM), (-.14, "Hpct", OCH)): q = c[k]; ax.plot([q["ci_lo"], q["ci_hi"]], [y + dy] * 2, color=col, lw=1.6); ax.plot(q["coef"], y + dy, "o", ms=5, color=col); ax.text(q["ci_hi"] + .06, y + dy, f"{q['coef']:.2f}", va="center", fontsize=6.6, color=col)
    ax.axvline(0, color=SOFT, ls="--", lw=.8); ax.set_xlim(-.55, 2.2); ax.set_ylim(-.4, 1.75); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.grid(False, axis="y"); ax.set_xlabel("Link with damage (log-odds; 0 = none)", fontsize=C.FS_LABEL)
    ax.legend(handles=[Line2D([], [], color=PLUM, marker="o", ms=4, label="Vulnerability"), Line2D([], [], color=OCH, marker="o", ms=4, label="Soft ground")], loc="upper right", ncol=2, fontsize=6.6, frameon=False)
    C.panel_title(fig, ax, "c", "Vulnerability and ground together", x_mm=3, top_mm=11 + mh)
    ax = C.add_axes_mm(fig, 93, 11, mw, mh); g = 100 * sd.groupby("nbhd").y_mod.mean().rename("p"); m = b["mahalle"].merge(g, on="nbhd"); assert len(m) == 113; C.setup_study_map(ax, b)
    m[m.p == 0].plot(ax=ax, facecolor=C.AREA_FILL, edgecolor="#D5DCE5", lw=.2, zorder=2); m[m.p > 0].plot(ax=ax, column="p", cmap=C.SEQ, vmin=0, vmax=40, edgecolor="white", lw=.2, zorder=3); C.finish_study_map(ax, b, core_lw=.9, dist_lw=.5); C.draw_scalebar_north(ax, length_m=2000., loc=(.68, .055))
    cb = fig.colorbar(mpl.cm.ScalarMappable(cmap=C.SEQ, norm=mpl.colors.Normalize(0, 40)), cax=ax.inset_axes([.05, .82, .32, .05]), orientation="horizontal", extend="max"); cb.set_ticks([0, 20, 40]); cb.set_ticklabels(["0", "20", "40%"]); cb.ax.tick_params(labelsize=C.FS_TICK, length=1.8)
    C.panel_title(fig, ax, "d", "Streets with damage, by neighbourhood", x_mm=93, top_mm=11 + mh); C.save_nh_figure(fig, OUT / "fig04_damage")


def fig05():
    C.configure_style(); d = pd.read_csv(C.OUT_REV2 / "w13_curves.csv"); fig = C.new_figure(h_mm=150)
    cur = [("twoaxis", RED, "-"), ("nain400", NAVY, "-"), ("gnach800", OCH, "-"), ("flow", PLUM, "-"), ("closure", PINE, "--"), ("clground", TEAL, "-"), ("random", SOFT, ":")]
    w, g, x0, y0, h = 34.5, 6.5, 13, 103, 33
    for i, m in enumerate(MOD):
        ax = C.add_axes_mm(fig, x0 + i * (w + g), y0, w, h)
        for n, col, ls in cur:
            q = d[(d.setting == "base") & (d.model == m) & (d.list == n)].sort_values("k"); ax.plot([0, *q.k], [0, *q.pct], color=col, ls=ls, lw=1.5, marker="o", ms=2, zorder=3)
        ax.axvline(500, color=C.GRID, lw=.9, zorder=1); ax.set_xlim(0, 1200); ax.set_ylim(0, 90); ax.set_yticks([0, 20, 40, 60, 80]); ax.set_xticks([0, 500, 1000]); ax.tick_params(labelsize=C.FS_TICK)
        if i: ax.set_yticklabels([])
        else: ax.set_ylabel("Access loss prevented (%)", fontsize=C.FS_LABEL)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.set_title(MLAB[i], fontsize=7, fontweight="bold", color=INK, pad=3, loc="left")
    fig.text(.53, C.mm_to_fy(fig, 96.3), "Number of streets protected", ha="center", va="center", fontsize=C.FS_LABEL, color=INK)
    nm = {a: b for a, b, _ in LIST}
    fig.legend(handles=[Line2D([], [], color=c, ls=l, lw=1.6, label=nm[n]) for n, c, l in cur], loc="center", bbox_to_anchor=(.5, C.mm_to_fy(fig, 88.7)), ncol=4, fontsize=6.4, frameon=False, columnspacing=1.4, handlelength=2)
    T = lambda y, t, s: (fig.text(C.mm_to_fx(fig, 3), C.mm_to_fy(fig, y), t, fontsize=C.FS_TITLE, fontweight="bold", color=INK, va="center"))
    T(146, "(a) Access loss prevented as more streets are protected (10% of streets blocked, scattered)", ""); T(80.5, "(b) Loss prevented with 500 streets (%)", "")
    ax = C.add_axes_mm(fig, 45, 3, 126, 66); n = len(LIST); ax.set_xlim(0, 12.8); ax.set_ylim(n, 0); ax.axis("off")
    for s, (st, t) in enumerate([("base", "10% blocked, scattered"), ("cluster", "10% blocked, clustered"), ("rate20", "20% blocked")]):
        ax.text(s * 4.4 + 2, -1.05, t, ha="center", va="center", fontsize=7, fontweight="bold", color=INK)
        for j, m in enumerate(MOD):
            v = d[(d.setting == st) & (d.model == m) & (d.k == 500)].set_index("list").pct; ax.text(s * 4.4 + j + .5, -.35, ["Index", "Ground", "Mixed", "2020"][j], ha="center", va="center", fontsize=6.3, color=SOFT)
            best = max(v[a] for a, _, _ in LIST)
            for i, (a, _, _) in enumerate(LIST):
                r = C.SEQ_COOL(min(v[a] / 70, 1)); ax.add_patch(Rectangle((s * 4.4 + j + .03, i + .06), .94, .88, fc=r, ec="none")); L = .2126 * r[0] + .7152 * r[1] + .0722 * r[2]
                ax.text(s * 4.4 + j + .5, i + .5, f"{v[a]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if L < .45 else INK, fontweight="bold" if v[a] == best else "normal")
    for i, (_, b, col) in enumerate(LIST): ax.text(-.15, i + .5, b, ha="right", va="center", fontsize=6.6, color=col, fontweight="bold")
    C.save_nh_figure(fig, OUT / "fig05_results")


def fig06():
    C.configure_style(); b = C.load_konak_base(); L = pd.read_csv(C.OUT_REV2 / "w13_lists500.csv"); z = pd.read_csv(C.OUT_REV2 / "w2_streets_hazard.csv"); s = pd.read_csv(C.OUT / "ph1_streets.csv")
    assert (L.OBJECTID.values == b["streets"].OBJECTID.values).all() and (L.OBJECTID.values == z.OBJECTID.values).all()
    H = z.H.to_numpy(int); core = (s.level == "core").to_numpy(); cols = np.array([C.H_COLORS[int(h)] for h in H], dtype=object); mw = (C.FULL_W_MM - 6 - 7) / 2; mh = mw / b["map_aspect"]
    fig = C.new_figure(h_mm=2 * mh + 39)
    for i, (n, t) in enumerate([("twoaxis", "Vulnerability + centrality"), ("gnach800", r"Centrality (NACH$_{800}$) + ground"), ("closure", "Closure effect"), ("clground", "Closure effect × ground")]):
        x, y = 3 + (i % 2) * (mw + 7), 11 + (1 - i // 2) * (mh + 13); ax = C.add_axes_mm(fig, x, y, mw, mh); m = L[n].to_numpy(bool); assert m.sum() == 500
        C.setup_study_map(ax, b); C.plot_streets(ax, b["segs"], b["parents"], colors=C.ROAD_FAINT, lw=.25, zorder=2); C.plot_streets(ax, b["segs"], b["parents"], mask=m, colors=cols, lw=1.15, zorder=4); C.finish_study_map(ax, b, core_lw=.9, dist_lw=.5)
        if i == 0: C.draw_scalebar_north(ax, length_m=2000., loc=(.04, .42), fontsize=6.2)
        C.panel_title(fig, ax, "abcd"[i], t, sub=f"{int((m & (H == 3)).sum())} of 500 on soft ground, {int((m & core).sum())} in the core", x_mm=x, top_mm=y + mh)
    fig.legend(handles=[Line2D([], [], color=C.H_COLORS[3], lw=2, label="Soft ground (H = 3)"), Line2D([], [], color=C.H_COLORS[2], lw=2, label="Intermediate (H = 2)"), Line2D([], [], color=C.H_COLORS[1], lw=2, label="Firm ground (H = 1)"), Line2D([], [], color=INK, lw=.9, label="Core")], loc="lower center", bbox_to_anchor=(.5, .012), ncol=4, fontsize=6.6, frameon=False)
    C.save_nh_figure(fig, OUT / "fig06_maps")


for k in (sys.argv[1:] or ["02", "03", "04", "05", "06"]): globals()[f"fig{k}"]()
