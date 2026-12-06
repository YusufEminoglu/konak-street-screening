"""Rev2 W7 Part 3 -- Generate and validate flat macro JSONs (r2w4a, r2w4d, r2w7).

Reads:
  - outputs/rev2/w4_results.json               -> outputs/rev2/r2w4a_results.json
  - outputs/rev2/w4damage_results_snapshot.json -> outputs/rev2/r2w4d_results.json
  - outputs/rev2/w7_results.json + w7_regret   -> outputs/rev2/r2w7_results.json

All output files are strictly flat {snake_case_key: int | float} dicts with keys
matching ^[a-z][a-z0-9_]*$ and explicit _pct (0..100), _share (0..1), _pp (signed
percentage points), _km, _m, _n suffixes. Every key is validated using fmt_float
and fmt_int imported from manuscript/src/make_macros.py (without modifying it).

Run with:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts/rev2/w7_macros.py
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
P_SCRIPTS = SCRIPT_DIR.parent
PAPER_DIR = P_SCRIPTS.parent
SRC_DIR = PAPER_DIR / "manuscript" / "src"

for _p in (str(P_SCRIPTS), str(SCRIPT_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import make_macros as MM  # noqa: E402
import p03_common as C  # noqa: E402
import w7_regret as W7R  # noqa: E402

OUT_REV2 = PAPER_DIR / "outputs" / "rev2"
KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")

LIST_SHORT = {
    "L1_twoaxis": "l1",
    "L2_composite": "l2",
    "L3_centrality": "l3",
    "L4_vuln": "l4",
    "L5_robust9": "l5r",
    "L5_tier5_8": "l5t",
    "L6_random": "l6",
    "L7_haz_ca": "l7",
    "L8_threeaxis_comp": "l8",
    "L9_consensus_ca": "l9",
}


def _r6(v: float) -> float:
    return round(float(v), 6)


# ---------------------------------------------------------------------------
# 1. r2w4a_results.json (W4 emergency accessibility v2)
# ---------------------------------------------------------------------------
def build_r2w4a(w4: dict[str, Any]) -> dict[str, int | float]:
    nd = w4["network_and_data"]
    gk = nd["graph_konak_only"]
    ge = nd["graph_extended_3km"]
    orig = nd["origins"]
    dest = nd["destinations"]
    fs = w4["facilities_fetch_summary"]
    b_ext = nd["baseline_with_extension"]["district"]
    b_noext = nd["baseline_without_extension"]["district"]

    out: dict[str, int | float] = {
        # Facilities
        "fac_raw_overpass_n": int(fs["raw_elements_total"]),
        "fac_in_buffer_n": int(fs["after_dedup_total"]),
        "fac_dedup_removed_n": int(fs["duplicates_removed"]),
        "hosp_total_n": int(dest["hospital"]["n_features"]),
        "hosp_konak_n": int(dest["hospital"]["in_konak"]),
        "hosp_buf3km_n": int(dest["hospital"]["in_buffer_3km"]),
        "hosp_emergency_yes_n": int(dest["hospital_emergency"]["n_features"]),
        "hosp_emergency_konak_n": int(dest["hospital_emergency"]["in_konak"]),
        "hosp_emergency_buf3km_n": int(dest["hospital_emergency"]["in_buffer_3km"]),
        "hosp_unnamed_n": int(fs["hospital"]["unnamed_count"]),
        "hosp_snap_median_m": _r6(dest["hospital"]["snap_dist_ext_median_m"]),
        "hosp_snap_max_m": _r6(dest["hospital"]["snap_dist_ext_max_m"]),
        "fire_total_n": int(dest["fire"]["n_features"]),
        "fire_konak_n": int(dest["fire"]["in_konak"]),
        "fire_buf3km_n": int(dest["fire"]["in_buffer_3km"]),
        "fire_unnamed_n": int(fs["fire_station"]["unnamed_count"]),
        "fire_snap_median_m": _r6(dest["fire"]["snap_dist_ext_median_m"]),
        "fire_snap_max_m": _r6(dest["fire"]["snap_dist_ext_max_m"]),
        # Graph extension & origins
        "konak_streets_n": int(gk["n_streets"]),
        "konak_nodes_total_n": int(gk["n_nodes_total"]),
        "konak_nodes_lcc_n": int(gk["n_nodes_lcc"]),
        "konak_components_n": int(gk["n_components"]),
        "ext_nodes_total_n": int(ge["n_nodes_total"]),
        "ext_nodes_lcc_n": int(ge["n_nodes_lcc"]),
        "ext_buf_new_nodes_n": int(ge["n_buf_new_nodes"]),
        "ext_buf_edges_added_n": int(ge["n_buf_edges_added"]),
        "ext_buf_edges_lcc_n": int(ge["n_buf_edges_in_lcc"]),
        "ext_boundary_endpoints_snapped_n": int(ge["n_boundary_endpoints_snapped"]),
        "ext_boundary_konak_nodes_n": int(ge["n_boundary_konak_nodes_connected"]),
        "ext_boundary_buf_edges_n": int(ge["n_boundary_buffer_edges"]),
        "ext_snap_tol_m": _r6(ge["snap_tolerance_m"]),
        "ext_buffer_m": _r6(w4["metadata"]["buffer_m"]),
        "orig_bld_total_n": int(orig["n_buildings_district_total"]),
        "orig_bld_res_n": int(orig["n_buildings_with_res_pop"]),
        "orig_pop_district": _r6(orig["total_pop_district"]),
        "orig_pop_core": _r6(orig["total_pop_core"]),
        "orig_pop_belt": _r6(orig["total_pop_belt"]),
        "orig_pop_nodes_n": int(orig["n_populated_nodes_ext"]),
        # Baseline distances WITH extension (district)
        "base_ext_hosp_mean_m": _r6(b_ext["hospital"]["pop_weighted_mean_m"]),
        "base_ext_hosp_median_m": _r6(b_ext["hospital"]["pop_weighted_median_m"]),
        "base_ext_hosp_gt2km_pct": _r6(b_ext["hospital"]["pop_share_gt2km_pct"]),
        "base_ext_hosp_gt3km_pct": _r6(b_ext["hospital"]["pop_share_gt3km_pct"]),
        "base_ext_hosp_emerg_mean_m": _r6(b_ext["hospital_emergency"]["pop_weighted_mean_m"]),
        "base_ext_hosp_emerg_median_m": _r6(b_ext["hospital_emergency"]["pop_weighted_median_m"]),
        "base_ext_hosp_emerg_gt2km_pct": _r6(b_ext["hospital_emergency"]["pop_share_gt2km_pct"]),
        "base_ext_hosp_emerg_gt3km_pct": _r6(b_ext["hospital_emergency"]["pop_share_gt3km_pct"]),
        "base_ext_fire_mean_m": _r6(b_ext["fire"]["pop_weighted_mean_m"]),
        "base_ext_fire_median_m": _r6(b_ext["fire"]["pop_weighted_median_m"]),
        "base_ext_fire_gt2km_pct": _r6(b_ext["fire"]["pop_share_gt2km_pct"]),
        "base_ext_fire_gt3km_pct": _r6(b_ext["fire"]["pop_share_gt3km_pct"]),
        # Baseline distances WITHOUT extension (Konak-only)
        "base_noext_hosp_mean_m": _r6(b_noext["hospital_konak_only"]["pop_weighted_mean_m"]),
        "base_noext_hosp_median_m": _r6(b_noext["hospital_konak_only"]["pop_weighted_median_m"]),
        "base_noext_hosp_gt2km_pct": _r6(b_noext["hospital_konak_only"]["pop_share_gt2km_pct"]),
        "base_noext_hosp_gt3km_pct": _r6(b_noext["hospital_konak_only"]["pop_share_gt3km_pct"]),
        "base_noext_fire_mean_m": _r6(b_noext["fire_konak_only"]["pop_weighted_mean_m"]),
        "base_noext_fire_median_m": _r6(b_noext["fire_konak_only"]["pop_weighted_median_m"]),
        "base_noext_fire_gt2km_pct": _r6(b_noext["fire_konak_only"]["pop_share_gt2km_pct"]),
        "base_noext_fire_gt3km_pct": _r6(b_noext["fire_konak_only"]["pop_share_gt3km_pct"]),
    }

    w4_pairs = [
        ("L1_twoaxis_vs_L2_composite", "l1_vs_l2"),
        ("L7_haz_ca_vs_L1_twoaxis", "l7_vs_l1"),
        ("L8_threeaxis_comp_vs_L2_composite", "l8_vs_l2"),
        ("L9_consensus_ca_vs_L1_twoaxis", "l9_vs_l1"),
        ("L1_twoaxis_vs_L3_centrality", "l1_vs_l3"),
        ("L1_twoaxis_vs_L4_vuln", "l1_vs_l4"),
    ]

    for mname in ("B_ke", "B_haz", "B_mix"):
        mk = mname.lower()
        ms = w4["scenario_b"][mname]
        cal = ms["calibration"]
        out[f"{mk}_mc_n"] = int(cal["n_mc_runs"])
        out[f"{mk}_closures_mean"] = _r6(cal["realized_closures_mean"])
        out[f"{mk}_closures_pct"] = _r6(cal["realized_closures_pct"])

        sc = ms["scopes"]["district"]
        for dname, dk in (("combined", "comb"), ("hospital", "hosp"), ("fire", "fire")):
            unp = sc[dname]["unprotected_expected_loss"]
            out[f"{mk}_unprot_{dk}_cap_m"] = _r6(unp["capped10km_loss_m"]["mean"])
            if dname == "combined":
                out[f"{mk}_unprot_{dk}_disc_pop"] = _r6(unp["disc_pop"]["mean"])
                out[f"{mk}_unprot_{dk}_eff_pct"] = _r6(unp["eff_loss_pct"]["mean"])

        # Combined at k=500 and k=1177: all lists & paired CIs
        for k in (500, 1177):
            bk = sc["combined"]["by_k"][str(k)]
            ld = bk["lists"]
            for lname, ls in LIST_SHORT.items():
                out[f"{mk}_comb_k{k}_{ls}_cap_pct"] = _r6(ld[lname]["capped10km_loss_m"]["share_averted_pct"])
                out[f"{mk}_comb_k{k}_{ls}_eff_pct"] = _r6(ld[lname]["eff_loss_pct"]["share_averted_pct"])
                out[f"{mk}_comb_k{k}_{ls}_disc_pct"] = _r6(ld[lname]["disc_pop"]["share_averted_pct"])
                if lname == "L6_random":
                    out[f"{mk}_comb_k{k}_{ls}_cap_lo95_pct"] = _r6(ld[lname]["capped10km_loss_m"]["share_averted_p025"])
                    out[f"{mk}_comb_k{k}_{ls}_cap_hi95_pct"] = _r6(ld[lname]["capped10km_loss_m"]["share_averted_p975"])
            pc = bk["paired_comparisons"]
            for pkey, pslug in w4_pairs:
                c = pc[pkey]["capped10km_loss_m"]
                out[f"{mk}_comb_k{k}_{pslug}_delta_pp"] = _r6(c["delta_share_pp"])
                out[f"{mk}_comb_k{k}_{pslug}_ci_lo_pp"] = _r6(c["ci_lo_pp"])
                out[f"{mk}_comb_k{k}_{pslug}_ci_hi_pp"] = _r6(c["ci_hi_pp"])
                out[f"{mk}_comb_k{k}_{pslug}_p_boot"] = _r6(c["p_boot_two_sided"])

        # Hospital & fire at k=500 for all lists (capped-10km)
        for dname, dk in (("hospital", "hosp"), ("fire", "fire")):
            ld = sc[dname]["by_k"]["500"]["lists"]
            for lname, ls in LIST_SHORT.items():
                out[f"{mk}_{dk}_k500_{ls}_cap_pct"] = _r6(ld[lname]["capped10km_loss_m"]["share_averted_pct"])

    return out


# ---------------------------------------------------------------------------
# 2. r2w4d_results.json (W4 observed 2020 earthquake damage validation)
# ---------------------------------------------------------------------------
def build_r2w4d(snap: dict[str, Any]) -> dict[str, int | float]:
    rec = snap["records"]
    sc_map = rec["status_counts"]
    blds = snap["buildings"]
    bt = snap["building_tests"]
    st = snap["streets"]
    a7g = snap["a7_coverage_gain"]

    out: dict[str, int | float] = {
        # Records
        "rec_konak_raw_n": int(rec["konak_raw"]),
        "rec_event2020_n": int(rec["event_2020"]),
        "rec_linked_n": int(rec["linked_to_universe"]),
        "rec_hasarsiz_n": int(sc_map.get("Hasarsız", 0)),
        "rec_az_hasarli_n": int(sc_map.get("Az Hasarlı", 0)),
        "rec_orta_hasarli_n": int(sc_map.get("Orta Hasarlı", 0)),
        "rec_agir_hasarli_n": int(sc_map.get("Ağır Hasarlı", 0)),
        "rec_yikik_n": int(sc_map.get("Yıkık", 0)),
        "rec_acil_yikilacak_n": int(sc_map.get("Acil Yıkılacak", 0)),
        "rec_girilemedi_n": int(sc_map.get("Girilemedi", 0)),
        "rec_tespit_yapilamadi_n": int(sc_map.get("Tespit Yapılamadı", 0)),
        # Building tests
        "bld_auc_minus_ani_mod": _r6(bt["auc_minus_A_ni_mod"]),
        "bld_auc_minus_keni_mod": _r6(bt["auc_minus_KE_ni_mod"]),
        "bld_auc_pga_mod": _r6(bt["auc_pga_mod"]),
        "bld_auc_minus_ani_light": _r6(bt["auc_minus_A_ni_light"]),
        "bld_auc_minus_a7_mod_obsa7": _r6(bt["auc_minus_A7_mod_obsA7"]),
        "total_mod_buildings_n": int(st["total_mod_buildings"]),
        "n_boot": int(snap["n_boot"]),
        # A7 gain
        "a7_new_year_bld_n": int(a7g["buildings_with_new_year"]),
        "a7_new_year_missing_ph1_n": int(a7g["of_which_A7_missing_in_ph1"]),
        "a7_new_year_share": _r6(a7g["share_of_universe"]),
        "a7_new_year_pct": _r6(100.0 * float(a7g["share_of_universe"])),
    }

    # Building summaries by stratum
    for g in ("district", "core", "belt"):
        bg = blds[g]
        out[f"bld_{g}_n"] = int(bg["buildings"])
        out[f"bld_{g}_inspected_n"] = int(bg["inspected"])
        out[f"bld_{g}_insp_share"] = _r6(bg["inspection_rate"])
        out[f"bld_{g}_insp_pct"] = _r6(100.0 * float(bg["inspection_rate"]))
        out[f"bld_{g}_assessed_n"] = int(bg["assessed"])
        out[f"bld_{g}_light_n"] = int(bg["light_plus"])
        out[f"bld_{g}_mod_n"] = int(bg["mod_plus"])
        out[f"bld_{g}_mod_share"] = _r6(bg["mod_rate_among_assessed"])
        out[f"bld_{g}_mod_pct"] = _r6(100.0 * float(bg["mod_rate_among_assessed"]))
        out[f"bld_{g}_pga_median_pctg"] = _r6(bg["pga_2020_g_pct_median"])
        # Street base rates
        br = float(st["base_rate_y_mod"][g])
        out[f"str_base_rate_{g}_share"] = _r6(br)
        out[f"str_base_rate_{g}_pct"] = _r6(100.0 * br)

    # Street AUCs + block CIs + dAUC vs composite
    score_slugs = [
        ("pv", "pv"), ("pi", "pi"), ("composite", "composite"),
        ("twoaxis", "twoaxis"), ("pv_H", "pv_h"), ("twoaxis_H", "twoaxis_h"),
    ]
    diag_slugs = [("vA", "va"), ("vB", "vb"), ("Hpct", "hpct"), ("pga", "pga")]

    for raw_s, s in score_slugs:
        out[f"str_auc_dist_{s}"] = _r6(st["auc"]["district"][raw_s]["auc_mod"])
        out[f"str_auc_dist_{s}_ci_lo"] = _r6(st["auc_ci_district"][raw_s][0])
        out[f"str_auc_dist_{s}_ci_hi"] = _r6(st["auc_ci_district"][raw_s][1])
        out[f"str_auc_core_{s}"] = _r6(st["auc"]["core"][raw_s]["auc_mod"])
        out[f"str_auc_belt_{s}"] = _r6(st["auc"]["belt"][raw_s]["auc_mod"])
        out[f"str_prauc_dist_{s}"] = _r6(st["auc"]["district"][raw_s]["prauc_mod"])
        out[f"str_auc_light_dist_{s}"] = _r6(st["auc"]["district"][raw_s]["auc_light"])
        if raw_s != "composite":
            dv = st["auc_diff_vs_composite_district"][raw_s]
            out[f"str_dauc_vs_comp_{s}"] = _r6(dv["mean"])
            out[f"str_dauc_vs_comp_{s}_ci_lo"] = _r6(dv["ci"][0])
            out[f"str_dauc_vs_comp_{s}_ci_hi"] = _r6(dv["ci"][1])
            out[f"str_dauc_vs_comp_{s}_p_le0"] = _r6(dv["p_le_0"])

    for raw_d, d in diag_slugs:
        out[f"str_auc_dist_{d}"] = _r6(st["auc"]["district"][raw_d]["auc_mod"])
        out[f"str_auc_core_{d}"] = _r6(st["auc"]["core"][raw_d]["auc_mod"])
        out[f"str_auc_belt_{d}"] = _r6(st["auc"]["belt"][raw_d]["auc_mod"])

    # Exposure control
    ea = st["exposure_auc"]
    out["exp_auc_nbld"] = _r6(ea["n_bld"])
    out["exp_auc_ninsp"] = _r6(ea["n_insp"])
    out["exp_auc_nassessed"] = _r6(ea["n_assessed"])
    for raw_s, s in score_slugs + diag_slugs:
        out[f"exp_ctrl_auc_{s}"] = _r6(st["auc_within_exposure_quintiles"][raw_s])

    ra3 = st["rate_assoc_spearman"]
    out["rate_spearman_min3_n"] = int(ra3["n_streets"])
    out["rate_spearman_min3_pga"] = _r6(ra3["pga_2020_mean"])
    for raw_s, s in score_slugs:
        out[f"rate_spearman_min3_{s}"] = _r6(ra3[raw_s])

    ra5 = st["rate_assoc_spearman_min5"]
    out["rate_spearman_min5_n"] = int(ra5["n_streets"])
    for raw_s, s in score_slugs + diag_slugs:
        out[f"rate_spearman_min5_{s}"] = _r6(ra5[raw_s])

    # Capture table at CA length budget
    cap = st["capture_at_CA_length_budget"]
    out["cap_budget_km"] = _r6(st["budget_km"])
    rc = cap["random_length_matched"]
    out["cap_rand_mean_share"] = _r6(rc["mean"])
    out["cap_rand_mean_pct"] = _r6(100.0 * float(rc["mean"]))
    out["cap_rand_p025_share"] = _r6(rc["p2.5"])
    out["cap_rand_p975_share"] = _r6(rc["p97.5"])
    out["cap_rand_p025_pct"] = _r6(100.0 * float(rc["p2.5"]))
    out["cap_rand_p975_pct"] = _r6(100.0 * float(rc["p97.5"]))

    for raw_s, s in score_slugs:
        cs = cap[raw_s]
        out[f"cap_{s}_streets_n"] = int(cs["streets"])
        out[f"cap_{s}_len_km"] = _r6(cs["km"])
        out[f"cap_{s}_mod_share"] = _r6(cs["mod_captured"])
        out[f"cap_{s}_mod_pct"] = _r6(100.0 * float(cs["mod_captured"]))
        out[f"cap_{s}_ratio_vs_rand"] = _r6(cs["ratio_vs_random"])
        out[f"cap_{s}_rand_below_share"] = _r6(cs["pct_rank_in_random"])

    for raw_r, r in (("CA_baseline", "ca_baseline"), ("CA_and_H3", "ca_and_h3"), ("CA_and_H23", "ca_and_h23")):
        cr = cap[raw_r]
        out[f"cap_{r}_streets_n"] = int(cr["streets"])
        out[f"cap_{r}_len_km"] = _r6(cr["km"])
        out[f"cap_{r}_mod_share"] = _r6(cr["mod_captured"])
        out[f"cap_{r}_mod_pct"] = _r6(100.0 * float(cr["mod_captured"]))

    return out


# ---------------------------------------------------------------------------
# 3. r2w7_results.json (W7 empirical model, Scenario B, regret, exp-ctrl CIs)
# ---------------------------------------------------------------------------
def build_r2w7(w7: dict[str, Any], regret_flat: dict[str, int | float]) -> dict[str, int | float]:
    ec = w7["empirical_calibration"]
    es = ec["exposure_summary"]
    p_all = ec["primary_all_streets_logit"]
    p_pos = ec["sensitivity_assessed_ge1_logit"]
    p_clg = ec["sensitivity_cloglog_all_streets"]["B_emp_cloglog"]
    corrs = ec["probability_correlations"]
    meta = w7["metadata"]

    out: dict[str, int | float] = {
        "n_streets": int(meta["n_streets"]),
        "n_nbhd": int(meta["n_neighbourhoods"]),
        "n_boot_glm": int(meta["n_boot_empirical_glm"]),
        "emp_n_y_mod": int(es["n_streets_y_mod"]),
        "emp_y_mod_rate_share": _r6(es["y_mod_rate_all"]),
        "emp_y_mod_rate_pct": _r6(100.0 * float(es["y_mod_rate_all"])),
        "emp_n_assessed_eq0_n": int(es["n_streets_n_assessed_eq_0"]),
        "emp_n_assessed_ge1_n": int(es["n_streets_n_assessed_ge_1"]),
        "emp_y_mod_rate_ge1_share": _r6(es["y_mod_rate_assessed_ge_1"]),
        "emp_y_mod_rate_ge1_pct": _r6(100.0 * float(es["y_mod_rate_assessed_ge_1"])),
        "emp_median_n_assessed": _r6(es["district_median_n_assessed"]),
        "emp_median_n_assessed_ge1": _r6(es["assessed_ge1_median_n_assessed"]),
        "emp_mean_n_assessed": _r6(es["district_mean_n_assessed"]),
        # Probability correlations
        "corr_bemp_bke_rho": _r6(corrs["B_emp_vs_B_ke_spearman"]),
        "corr_bemp_bhaz_rho": _r6(corrs["B_emp_vs_B_haz_spearman"]),
        "corr_bemp_bmix_rho": _r6(corrs["B_emp_vs_B_mix_spearman"]),
        "corr_bemp_bemppos_rho": _r6(corrs["B_emp_vs_B_emp_assessed_spearman"]),
        "corr_bemp_cloglog_r": _r6(corrs["B_emp_vs_B_emp_cloglog_pearson"]),
        "corr_bemp_posmed_r": _r6(corrs["B_emp_vs_B_emp_at_posmed_pearson"]),
        # B_haz_mild calibration
        "bhaz_mild_scale": _r6(meta["b_haz_mild_scale_factor"]),
        "bhaz_mild_p_min": _r6(min(meta["b_haz_mild_unique_probs"])),
        "bhaz_mild_p_max": _r6(max(meta["b_haz_mild_unique_probs"])),
    }

    def _add_glm(prefix: str, block: dict[str, Any], has_cal: bool = True) -> None:
        out[f"{prefix}_n_fit"] = int(block["n_fit"])
        for cname, cslug in (
            ("intercept", "int"), ("pv", "pv"), ("Hpct", "hpct"), ("log_exp", "logexp")
        ):
            if cname in block["coefficients"]:
                cf = block["coefficients"][cname]
                out[f"{prefix}_b_{cslug}"] = _r6(cf["coef"])
                out[f"{prefix}_b_{cslug}_ci_lo"] = _r6(cf["ci_lo"])
                out[f"{prefix}_b_{cslug}_ci_hi"] = _r6(cf["ci_hi"])
                out[f"{prefix}_b_{cslug}_p_boot"] = _r6(cf["p_boot_two_sided"])
                out[f"{prefix}_{cslug}_excludes_zero"] = 1 if cf["ci_excludes_0"] else 0
                if cf["odds_ratio"] is not None:
                    out[f"{prefix}_or_{cslug}"] = _r6(cf["odds_ratio"])
        if "relative_weights" in block:
            rw = block["relative_weights"]
            out[f"{prefix}_rel_w_pv_share"] = _r6(rw["abs_weight_pv"])
            out[f"{prefix}_rel_w_pv_pct"] = _r6(100.0 * float(rw["abs_weight_pv"]))
            out[f"{prefix}_rel_w_hpct_share"] = _r6(rw["abs_weight_Hpct"])
            out[f"{prefix}_rel_w_hpct_pct"] = _r6(100.0 * float(rw["abs_weight_Hpct"]))
            out[f"{prefix}_rel_w_pv_ci_lo"] = _r6(rw["abs_weight_pv_ci_lo"])
            out[f"{prefix}_rel_w_pv_ci_hi"] = _r6(rw["abs_weight_pv_ci_hi"])
            if rw["ratio_pv_over_Hpct"] is not None:
                out[f"{prefix}_ratio_pv_over_hpct"] = _r6(rw["ratio_pv_over_Hpct"])
        if has_cal and "prediction_calibration" in block:
            cal = block["prediction_calibration"]
            out[f"{prefix}_p_raw_mean"] = _r6(cal["raw_mean"])
            out[f"{prefix}_p_min"] = _r6(cal["cal_min"])
            out[f"{prefix}_p_max"] = _r6(cal["cal_max"])
            out[f"{prefix}_p_sd"] = _r6(cal["cal_sd"])
            out[f"{prefix}_p_max_over_min"] = _r6(cal["cal_max_over_min"])

    _add_glm("emp", p_all["B_emp"], has_cal=True)
    _add_glm("emp_noh", p_all["B_emp_noH"], has_cal=True)
    _add_glm("emp_honly", p_all["B_emp_Honly"], has_cal=True)
    _add_glm("emp_clog", p_clg, has_cal=True)
    _add_glm("emp_pos", p_pos["B_emp_assessed"], has_cal=True)
    _add_glm("emp_pos_noh", p_pos["B_emp_noH_assessed"], has_cal=False)
    _add_glm("emp_pos_honly", p_pos["B_emp_Honly_assessed"], has_cal=False)

    # Exposure-controlled AUC bootstrap CIs (for fig_r2_damage)
    dmg_boot = w7["damage_exposure_ctrl_auc_boot"]["scores"]
    for raw_s, s in (
        ("pv", "pv"), ("pi", "pi"), ("composite", "composite"),
        ("twoaxis", "twoaxis"), ("pv_H", "pv_h"), ("twoaxis_H", "twoaxis_h"),
    ):
        ds = dmg_boot[raw_s]
        out[f"dmg_exp_auc_{s}"] = _r6(ds["exp_ctrl_auc"])
        out[f"dmg_exp_auc_{s}_ci_lo"] = _r6(ds["exp_ctrl_ci_lo"])
        out[f"dmg_exp_auc_{s}_ci_hi"] = _r6(ds["exp_ctrl_ci_hi"])

    # Scenario B results for all W7 models
    w7_pairs = [
        ("L1_twoaxis_vs_L2_composite", "l1_vs_l2"),
        ("L8_threeaxis_comp_vs_L2_composite", "l8_vs_l2"),
        ("L3_centrality_vs_L1_twoaxis", "l3_vs_l1"),
        ("L8_threeaxis_comp_vs_L3_centrality", "l8_vs_l3"),
        ("L7_haz_ca_vs_L1_twoaxis", "l7_vs_l1"),
        ("L1_twoaxis_vs_L4_vuln", "l1_vs_l4"),
    ]
    model_slugs = [
        ("B_emp", "b_emp"),
        ("B_haz_mild", "b_haz_mild"),
        ("B_emp_noH", "b_emp_noh"),
        ("B_emp_Honly", "b_emp_honly"),
        ("B_emp_assessed", "b_emp_pos"),
    ]
    for mname, mk in model_slugs:
        ms = w7["scenario_b"][mname]
        cal = ms["calibration"]
        out[f"{mk}_mc_n"] = int(cal["n_mc_runs"])
        out[f"{mk}_closures_mean"] = _r6(cal["realized_closures_mean"])
        out[f"{mk}_closures_pct"] = _r6(cal["realized_closures_pct"])

        sc = ms["scopes"]["district"]
        unp = sc["combined"]["unprotected_expected_loss"]
        out[f"{mk}_unprot_comb_cap_m"] = _r6(unp["capped10km_loss_m"]["mean"])
        out[f"{mk}_unprot_comb_disc_pop"] = _r6(unp["disc_pop"]["mean"])
        out[f"{mk}_unprot_comb_eff_pct"] = _r6(unp["eff_loss_pct"]["mean"])

        for k in (500, 1177):
            bk = sc["combined"]["by_k"][str(k)]
            ld = bk["lists"]
            for lname, ls in LIST_SHORT.items():
                out[f"{mk}_comb_k{k}_{ls}_cap_pct"] = _r6(ld[lname]["capped10km_loss_m"]["share_averted_pct"])
                out[f"{mk}_comb_k{k}_{ls}_eff_pct"] = _r6(ld[lname]["eff_loss_pct"]["share_averted_pct"])
                out[f"{mk}_comb_k{k}_{ls}_disc_pct"] = _r6(ld[lname]["disc_pop"]["share_averted_pct"])
                if lname == "L6_random":
                    out[f"{mk}_comb_k{k}_{ls}_cap_lo95_pct"] = _r6(ld[lname]["capped10km_loss_m"]["share_averted_p025"])
                    out[f"{mk}_comb_k{k}_{ls}_cap_hi95_pct"] = _r6(ld[lname]["capped10km_loss_m"]["share_averted_p975"])
            pc = bk["paired_comparisons"]
            for pkey, pslug in w7_pairs:
                c = pc[pkey]["capped10km_loss_m"]
                out[f"{mk}_comb_k{k}_{pslug}_delta_pp"] = _r6(c["delta_share_pp"])
                out[f"{mk}_comb_k{k}_{pslug}_ci_lo_pp"] = _r6(c["ci_lo_pp"])
                out[f"{mk}_comb_k{k}_{pslug}_ci_hi_pp"] = _r6(c["ci_hi_pp"])
                out[f"{mk}_comb_k{k}_{pslug}_p_boot"] = _r6(c["p_boot_two_sided"])

    # Merge flat minimax regret numbers over {B_ke, B_haz, B_mix, B_emp}
    for k, v in regret_flat.items():
        assert k not in out, f"Duplicate macro key collision: {k}"
        out[k] = v

    return out


# ---------------------------------------------------------------------------
# Validation using make_macros.fmt_float / fmt_int
# ---------------------------------------------------------------------------
def validate_with_make_macros(prefix: str, data: dict[str, int | float]) -> dict[str, Any]:
    n_int, n_float, n_pct_auto = 0, 0, 0
    samples: list[tuple[str, str]] = []
    for k, v in data.items():
        if not isinstance(k, str) or not KEY_RE.match(k):
            raise ValueError(f"[{prefix}] Invalid macro key: {k!r}")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"[{prefix}] Non-numeric value for {k}: {type(v).__name__}")
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            raise ValueError(f"[{prefix}] Non-finite float for {k}: {v}")
        if k.endswith("_pct") and not (0.0 <= float(v) <= 100.0001):
            raise ValueError(f"[{prefix}] _pct key out of [0,100]: {k}={v}")
        if k.endswith("_share") and not (0.0 <= float(v) <= 1.0001):
            raise ValueError(f"[{prefix}] _share key out of [0,1]: {k}={v}")

        if isinstance(v, int):
            n_int += 1
            s = MM.fmt_int(v) if abs(v) >= 1000 and not re.search(r"seed|year|date|bootstrap_B|mc_M", k) else str(v)
        else:
            n_float += 1
            s = MM.fmt_float(k, v)
            if 0.0 <= v <= 1.0 and not re.search(r"p_boot|p_bh|p_naive|p_nbhd", k.lower()):
                assert len(f"{v * 100:.1f}") > 0
                n_pct_auto += 1
        assert isinstance(s, str) and len(s) > 0
        if len(samples) < 6:
            samples.append((f"{prefix}:{k}", s))

    return {
        "prefix": prefix,
        "n_keys": len(data),
        "n_int": n_int,
        "n_float": n_float,
        "n_auto_pct_macros": n_pct_auto,
        "samples": samples,
    }


def main() -> None:
    w4 = json.loads((OUT_REV2 / "w4_results.json").read_text(encoding="utf-8"))
    snap = json.loads((OUT_REV2 / "w4damage_results_snapshot.json").read_text(encoding="utf-8"))
    w7 = json.loads((OUT_REV2 / "w7_results.json").read_text(encoding="utf-8"))
    comb_curves = W7R.load_w4_w7_curves()
    _, regret_flat = W7R.compute_regret(comb_curves, W7R.MODELS)

    r2w4a = build_r2w4a(w4)
    r2w4d = build_r2w4d(snap)
    r2w7 = build_r2w7(w7, regret_flat)

    for prefix, payload, fname in (
        ("r2w4a", r2w4a, "r2w4a_results.json"),
        ("r2w4d", r2w4d, "r2w4d_results.json"),
        ("r2w7", r2w7, "r2w7_results.json"),
    ):
        summary = validate_with_make_macros(prefix, payload)
        path = OUT_REV2 / fname
        C.write_json(payload, path)
        print(
            f"Validated & wrote {fname}: {summary['n_keys']} keys "
            f"({summary['n_int']} int, {summary['n_float']} float, {summary['n_auto_pct_macros']} auto-@pct)"
        )
        for mk, mv in summary["samples"][:4]:
            print(f"    \\R{{{mk}}} -> {mv}")


if __name__ == "__main__":
    main()
