"""Rev2 W5 Part B -- Generate and validate flat macro JSON files (r2w1, r2w2, r2w5).

Reads the structured rev2 JSON outputs:
  - outputs/rev2/w1_results.json
  - outputs/rev2/w2_results.json
  - outputs/rev2/w5_results.json

Writes flat {key: number} macro dictionaries (all snake_case [a-z0-9_], no colons,
no nested objects, explicit consistent suffixes: '_pct' for 0..100 percentages,
'_share' for 0..1 proportions, '_len_km' for lengths in km, '_n' for integer counts):
  - outputs/rev2/r2w1_results.json
  - outputs/rev2/r2w2_results.json
  - outputs/rev2/r2w5_results.json

Also validates every single key against manuscript/src/make_macros.py formatting
logic (importing fmt_float and fmt_int directly, without modifying or writing to
manuscript/src/).

Run:
    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts\\rev2\\w5_macros.py
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
PAPER_DIR = SCRIPTS_DIR.parent
SRC_DIR = PAPER_DIR / "manuscript" / "src"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SRC_DIR))

import p03_common as C  # noqa: E402
import make_macros as MM  # noqa: E402

OUT_REV2 = PAPER_DIR / "outputs" / "rev2"
KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _r6(v: float) -> float:
    return round(float(v), 6)


def build_r2w1(w1: dict[str, Any]) -> dict[str, int | float]:
    """Flatten every number quoted in rev2_w1_reliability_log.md."""
    u = w1["universe"]
    b12 = w1["b1_b2_dependence"]
    prov = w1["provenance"]
    a7 = prov["a7_by_level"]
    a7_buf = prov["a7_street_30m_exposure"]
    ind_map = {item["indicator"]: item for item in prov["indicators_14"]}
    ic = w1["instability_comparison"]
    ph2b_v = w1["ph2b_consensus_under_variants"]

    out: dict[str, int | float] = {
        # Universe
        "n_buildings_district": int(u["n_buildings_district"]),
        "n_buildings_core": int(u["n_buildings_core"]),
        "n_buildings_belt": int(u["n_buildings_belt"]),
        "n_streets_district": int(u["n_streets_district"]),
        "n_streets_core": int(u["n_streets_core"]),
        "n_streets_belt": int(u["n_streets_belt"]),
        "adalet_excluded_buildings_n": int(u["adalet_excluded_buildings"]),
        "adalet_excluded_streets_n": int(u["adalet_excluded_streets"]),
        # V0 reproduction
        "v0_repro_max_abs_diff": _r6(w1["v0_reproduction"]["max_abs_diff_vs_ph1_gpkg"]),
        # B1 / B2 functional dependence
        "b1_b2_max_abs_diff_kaldirim_m": _r6(b12["formula_verification"]["max_abs_diff_kaldirim_m"]),
        "b1_b2_cont_spearman_rho": _r6(b12["continuous_dependence"]["spearman_rho"]),
        "b1_b2_cont_pearson_r": _r6(b12["continuous_dependence"]["pearson_r"]),
        "b1_b2_class_spearman_rho": _r6(b12["class_dependence_district"]["spearman_rho"]),
        "b1_b2_class_kendall_tau": _r6(b12["class_dependence_district"]["kendall_taub"]),
        "b1_b2_class_gk_gamma": _r6(b12["pairwise_ordering_district"]["goodman_kruskal_gamma"]),
        "b1_b2_discordant_pairs_n": int(b12["pairwise_ordering_district"]["discordant_pairs"]),
        "b1_b2_total_pairs_n": int(b12["pairwise_ordering_district"]["total_pairs"]),
        "b2_class2_pct": _r6(b12["class_dependence_district"]["share_b2_constant_class2_pct"]),
        "b1_eq_b2_pct": _r6(b12["class_dependence_district"]["share_exact_class_equal_pct"]),
        "b1_b2_abs_diff_le1_pct": _r6(b12["class_dependence_district"]["share_abs_diff_le_1_pct"]),
        "b1_weight_dim_b_pct": _r6(b12["weight_shares"]["b1_share_in_dim_B_pct"]),
        "b2_weight_dim_b_pct": _r6(b12["weight_shares"]["b2_share_in_dim_B_pct"]),
        "b1_b2_weight_dim_b_pct": _r6(b12["weight_shares"]["b1_plus_b2_share_in_dim_B_pct"]),
        "b1_b2_weight_street_ke_pct": _r6(b12["weight_shares"]["b1_plus_b2_effective_share_in_street_KE_pct"]),
        "b1_serit_imputed_pct": _r6(b12["by_level"]["district"]["share_serit_imputed_pct"]),
        "b6_blank_class1_pct": _r6(ind_map["B6"]["assumed_pct"]),
        # A7 provenance (district, core, belt)
        "a7_district_observed_n": int(a7["district"]["directly_observed_n"]),
        "a7_district_observed_pct": _r6(a7["district"]["directly_observed_share_pct"]),
        "a7_district_maks_pct": _r6(a7["district"]["sources"]["maks"]["share_pct"]),
        "a7_district_dask_pct": _r6(a7["district"]["sources"]["dask"]["share_pct"]),
        "a7_district_imputed_n": int(a7["district"]["imputed_n"]),
        "a7_district_imputed_pct": _r6(a7["district"]["imputed_share_pct"]),
        "a7_district_maks_est_pct": _r6(a7["district"]["sources"]["maks_tahmin"]["share_pct"]),
        "a7_district_missing_n": int(a7["district"]["missing_n"]),
        "a7_district_missing_pct": _r6(a7["district"]["missing_share_pct"]),
        "a7_core_observed_pct": _r6(a7["core"]["directly_observed_share_pct"]),
        "a7_core_imputed_pct": _r6(a7["core"]["imputed_share_pct"]),
        "a7_core_missing_pct": _r6(a7["core"]["missing_share_pct"]),
        "a7_belt_observed_pct": _r6(a7["belt"]["directly_observed_share_pct"]),
        "a7_belt_imputed_pct": _r6(a7["belt"]["imputed_share_pct"]),
        "a7_belt_missing_pct": _r6(a7["belt"]["missing_share_pct"]),
        # A7 30 m street buffer exposure
        "a7_buf30m_streets_with_bld_n": int(a7_buf["district"]["n_streets_with_buildings_30m"]),
        "a7_buf30m_zero_obs_n": int(a7_buf["district"]["n_streets_zero_observed_a7_in_30m"]),
        "a7_buf30m_zero_obs_pct": _r6(a7_buf["district"]["share_streets_zero_observed_a7_pct"]),
        "a7_buf30m_obs_share_median_pct": _r6(a7_buf["district"]["median_buffer_share_observed_a7_pct"]),
    }

    # Variant table (V0..V7 + V6_all_unobs, V7_all_unobs)
    for var_key in ("V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V6_all_unobs", "V7_all_unobs"):
        vk = var_key.lower()
        vb = w1["variants"][var_key]
        vs0 = vb["vs_V0"]
        ca = vb["ca_baseline_nach800"]
        a12 = vb["ca_all12_summary"]
        out[f"{vk}_rho"] = _r6(vs0["spearman_rho"])
        out[f"{vk}_chg_fixed_cls_pct"] = _r6(vs0["share_change_ke_class_fixed_pct"])
        out[f"{vk}_chg_median_pct"] = _r6(vs0["share_change_median_split_pct"])
        out[f"{vk}_ca_n"] = int(ca["ca_n"])
        out[f"{vk}_ca_jaccard"] = _r6(ca["jaccard"])
        out[f"{vk}_ca_kappa_bin"] = _r6(ca["kappa_binary"])
        out[f"{vk}_ca_kappa_4c"] = _r6(ca["kappa_4class"])
        out[f"{vk}_ca_retained"] = _r6(ca["retained"])
        out[f"{vk}_all12_retained_median"] = _r6(a12["retained_median"])
        out[f"{vk}_all12_retained_min"] = _r6(a12["retained_min"])
        out[f"{vk}_all12_retained_max"] = _r6(a12["retained_max"])

    # Instability comparisons & consensus
    v15 = ic["indicator_structural_V1_to_V5_vs_V0"]
    v67 = ic["indicator_imputation_bounds_V6_V7_vs_V0"]
    c11 = ic["centrality_11_alt_measures_vs_nach800"]
    cf = ic["centrality_family_split_ph2b"]
    wt = ic["weight_scenarios_ph2_context"]
    cv5 = ic["indicator_consensus_V0_to_V5"]
    cv7 = ic["indicator_consensus_V0_to_V7"]

    out.update({
        "v1_v5_ca_jaccard_min": _r6(v15["jaccard_min"]),
        "v1_v5_ca_jaccard_median": _r6(v15["jaccard_median"]),
        "v1_v5_ca_jaccard_max": _r6(v15["jaccard_max"]),
        "v1_v5_ca_retained_min": _r6(v15["retained_min"]),
        "v1_v5_ca_retained_median": _r6(v15["retained_median"]),
        "v1_v5_ca_retained_max": _r6(v15["retained_max"]),
        "v1_v5_ca_kappa_bin_min": _r6(v15["kappa_binary_min"]),
        "v1_v5_ca_kappa_bin_max": _r6(v15["kappa_binary_max"]),
        "v6_v7_ca_jaccard_min": _r6(v67["jaccard_min"]),
        "v6_v7_ca_jaccard_max": _r6(v67["jaccard_max"]),
        "v6_v7_ca_retained_min": _r6(v67["retained_min"]),
        "v6_v7_ca_retained_max": _r6(v67["retained_max"]),
        "v6_v7_ca_kappa_bin_min": _r6(v67["kappa_binary_min"]),
        "v6_v7_ca_kappa_bin_max": _r6(v67["kappa_binary_max"]),
        "cent11_ca_jaccard_min": _r6(c11["jaccard_min"]),
        "cent11_ca_jaccard_median": _r6(c11["jaccard_median"]),
        "cent11_ca_jaccard_max": _r6(c11["jaccard_max"]),
        "cent11_ca_retained_min": _r6(c11["retained_min"]),
        "cent11_ca_retained_median": _r6(c11["retained_median"]),
        "cent11_ca_retained_max": _r6(c11["retained_max"]),
        "cent11_ca_kappa_bin_min": _r6(c11["kappa_binary_min"]),
        "cent11_ca_kappa_bin_max": _r6(c11["kappa_binary_max"]),
        "cent_fam_jaccard": _r6(cf["ca_jaccard_families"]),
        "cent_fam_kappa": _r6(cf["ca_kappa_families"]),
        "cons_v0_v5_always_n": int(cv5["n_always_ca"]),
        "cons_v0_v5_ever_n": int(cv5["n_ever_ca"]),
        "cons_v0_v5_always_over_ever_share": _r6(cv5["always_over_ever_ratio"]),
        "cons_v0_v5_always_of_v0_ca_pct": _r6(cv5["always_share_of_V0_ca_pct"]),
        "cons_v0_v7_always_n": int(cv7["n_always_ca"]),
        "cons_v0_v7_ever_n": int(cv7["n_ever_ca"]),
        "cons_v0_v7_always_over_ever_share": _r6(cv7["always_over_ever_ratio"]),
        "cons_v0_v7_always_of_v0_ca_pct": _r6(cv7["always_share_of_V0_ca_pct"]),
        "cons_cent12_always_n": int(cf["n_all12_ca"]),
        "cons_cent12_ever_n": int(cf["n_ever_ca_across_12"]),
        "cons_cent12_always_over_ever_share": _r6(cf["all12_over_ever_ratio"]),
        "cons_cent12_always_of_v0_ca_pct": _r6(cf["all12_share_of_V0_ca_pct"]),
        "v0_both_majority_n": int(ph2b_v["V0"]["ca_both_majority_n"]),
        "v5_both_majority_n": int(ph2b_v["V5"]["ca_both_majority_n"]),
        "v5_both_majority_retained_pct": _r6(100.0 * float(ph2b_v["V5"]["ca_both_majority_retained"])),
        "v0_all12_n": int(ph2b_v["V0"]["ca_all12_n"]),
        "v5_all12_n": int(ph2b_v["V5"]["ca_all12_n"]),
        "v5_all12_retained_pct": _r6(100.0 * float(ph2b_v["V5"]["ca_all12_retained"])),
        "ph2_weight_retained_min": _r6(wt["retained_min"]),
        "ph2_weight_retained_max": _r6(wt["retained_max"]),
    })
    return out


def build_r2w2(w2: dict[str, Any]) -> dict[str, int | float]:
    """Flatten every number quoted in rev2_w2_hazard_log.md."""
    lay = w2["layers"]
    tbdy = lay["soil_tbdy_vs30"]
    liq = lay["soil_liquefaction"]
    lnd = lay["landslide_hazard_zones"]
    deb = lay["debris_flow_rockfall_zones"]
    hd = w2["h_distribution"]
    asc = w2["associations"]
    cfs = w2["ca_family_sets_vs_h"]
    ors = w2["ca_vs_hazard_or"]
    hcs = w2["hazard_conditioned_screening"]
    top_nbhd = {r["nbhd"]: r for r in w2["priority_ca_h3_neighbourhoods"]}

    tbdy_belt_zb_zc = (
        float(tbdy["class_length_by_level"]["belt"]["ZB"]["share_of_level_len_pct"])
        + float(tbdy["class_length_by_level"]["belt"]["ZC"]["share_of_level_len_pct"])
    )
    liq_uncov_km = (
        float(liq["coverage"]["district"]["total_len_km"])
        - float(liq["coverage"]["district"]["covered_len_km"])
    )

    out: dict[str, int | float] = {
        # Universe & layer coverage
        "n_streets": int(w2["n_streets"]),
        "total_len_km": _r6(w2["total_len_km"]),
        "core_len_km": _r6(hd["core"]["len_km"]),
        "belt_len_km": _r6(hd["belt"]["len_km"]),
        "tbdy_cov_len_pct": _r6(tbdy["coverage"]["district"]["coverage_len_pct"]),
        "tbdy_zb_len_pct": _r6(tbdy["class_length_by_level"]["district"]["ZB"]["share_of_level_len_pct"]),
        "tbdy_zc_len_pct": _r6(tbdy["class_length_by_level"]["district"]["ZC"]["share_of_level_len_pct"]),
        "tbdy_zd_len_pct": _r6(tbdy["class_length_by_level"]["district"]["ZD"]["share_of_level_len_pct"]),
        "tbdy_ze_len_pct": _r6(tbdy["class_length_by_level"]["district"]["ZE"]["share_of_level_len_pct"]),
        "tbdy_core_zd_len_pct": _r6(tbdy["class_length_by_level"]["core"]["ZD"]["share_of_level_len_pct"]),
        "tbdy_core_ze_len_pct": _r6(tbdy["class_length_by_level"]["core"]["ZE"]["share_of_level_len_pct"]),
        "tbdy_belt_zb_zc_len_pct": _r6(tbdy_belt_zb_zc),
        "liq_cov_len_pct": _r6(liq["coverage"]["district"]["coverage_len_pct"]),
        "liq_low_len_pct": _r6(liq["class_length_by_level"]["district"]["low"]["share_of_level_len_pct"]),
        "liq_high_len_pct": _r6(liq["class_length_by_level"]["district"]["high"]["share_of_level_len_pct"]),
        "liq_core_high_len_pct": _r6(liq["class_length_by_level"]["core"]["high"]["share_of_level_len_pct"]),
        "liq_belt_high_len_pct": _r6(liq["class_length_by_level"]["belt"]["high"]["share_of_level_len_pct"]),
        "liq_uncovered_len_km": _r6(liq_uncov_km),
        "landslide_polygons_konak_n": int(lnd["n_polygons_in_konak_bbox"]),
        "landslide_cov_len_pct": _r6(lnd["coverage"]["district"]["coverage_len_pct"]),
        "landslide_cov_len_km": _r6(lnd["coverage"]["district"]["covered_len_km"]),
        "landslide_belt_streets_n": int(hd["belt"]["slope_hazard_landslide"]["n"]),
        "landslide_belt_seg_len_km": _r6(hd["belt"]["slope_hazard_landslide"]["len_km"]),
        "landslide_core_streets_n": int(hd["core"]["slope_hazard_landslide"]["n"]),
        "debris_raw_cov_len_pct": _r6(deb["coverage"]["district"]["coverage_len_pct"]),
        "debris_self_overlap_km2": _r6(float(deb["self_overlap_in_bbox_m2"]) / 1e6),
        "tbdy_zc_liq_high_n": int(w2["tbdy_vs_liq_majority_crosstab"]["ZC"]["high"]),
        "tbdy_zd_liq_low_n": int(w2["tbdy_vs_liq_majority_crosstab"]["ZD"]["low"]),
        # H distribution
        "h1_district_n": int(hd["district"]["by_H"]["1"]["n"]),
        "h1_district_len_pct": _r6(hd["district"]["by_H"]["1"]["share_len_pct"]),
        "h2_district_n": int(hd["district"]["by_H"]["2"]["n"]),
        "h2_district_len_pct": _r6(hd["district"]["by_H"]["2"]["share_len_pct"]),
        "h3_district_n": int(hd["district"]["by_H"]["3"]["n"]),
        "h3_district_n_pct": _r6(hd["district"]["by_H"]["3"]["share_n_pct"]),
        "h3_district_len_pct": _r6(hd["district"]["by_H"]["3"]["share_len_pct"]),
        "h1_core_n": int(hd["core"]["by_H"]["1"]["n"]),
        "h2_core_n": int(hd["core"]["by_H"]["2"]["n"]),
        "h2_core_n_pct": _r6(hd["core"]["by_H"]["2"]["share_n_pct"]),
        "h3_core_n": int(hd["core"]["by_H"]["3"]["n"]),
        "h3_core_n_pct": _r6(hd["core"]["by_H"]["3"]["share_n_pct"]),
        "h3_core_len_pct": _r6(hd["core"]["by_H"]["3"]["share_len_pct"]),
        "h1_belt_n": int(hd["belt"]["by_H"]["1"]["n"]),
        "h1_belt_n_pct": _r6(hd["belt"]["by_H"]["1"]["share_n_pct"]),
        "h2_belt_n": int(hd["belt"]["by_H"]["2"]["n"]),
        "h2_belt_n_pct": _r6(hd["belt"]["by_H"]["2"]["share_n_pct"]),
        "h3_belt_n": int(hd["belt"]["by_H"]["3"]["n"]),
        "h3_belt_n_pct": _r6(hd["belt"]["by_H"]["3"]["share_n_pct"]),
        # Associations (KE_ni, B_ni, Vs30, n_ca_all)
        "rho_h_ke_district": _r6(asc["district"]["H_vs_KE_ni"]["rho"]),
        "rho_h_ke_district_ci_low": _r6(asc["district"]["H_vs_KE_ni"]["ci_low"]),
        "rho_h_ke_district_ci_high": _r6(asc["district"]["H_vs_KE_ni"]["ci_high"]),
        "rho_h_ke_district_p_boot": _r6(asc["district"]["H_vs_KE_ni"]["p_boot"]),
        "rho_h_b_district": _r6(asc["district"]["H_vs_B_ni"]["rho"]),
        "rho_vs30_ke_district": _r6(asc["district"]["vs30_lw_median_vs_KE_ni"]["rho"]),
        "rho_h_ke_core": _r6(asc["core"]["H_vs_KE_ni"]["rho"]),
        "rho_h_ke_core_ci_low": _r6(asc["core"]["H_vs_KE_ni"]["ci_low"]),
        "rho_h_ke_core_ci_high": _r6(asc["core"]["H_vs_KE_ni"]["ci_high"]),
        "rho_h_ke_core_p_boot": _r6(asc["core"]["H_vs_KE_ni"]["p_boot"]),
        "rho_h_ke_belt": _r6(asc["belt"]["H_vs_KE_ni"]["rho"]),
        "rho_h_ke_belt_ci_low": _r6(asc["belt"]["H_vs_KE_ni"]["ci_low"]),
        "rho_h_ke_belt_ci_high": _r6(asc["belt"]["H_vs_KE_ni"]["ci_high"]),
        "rho_h_ke_belt_p_boot": _r6(asc["belt"]["H_vs_KE_ni"]["p_boot"]),
        "rho_h_nca_district": _r6(asc["district"]["H_vs_n_ca_all"]["rho"]),
        "rho_h_nca_core": _r6(asc["core"]["H_vs_n_ca_all"]["rho"]),
        "rho_h_nca_belt": _r6(asc["belt"]["H_vs_n_ca_all"]["rho"]),
        # CA family sets vs H=3
        "ca_angular_maj_n": int(cfs["ca_angular_majority"]["n"]),
        "ca_angular_maj_h3_n": int(cfs["ca_angular_majority"]["h3_n"]),
        "ca_angular_maj_h3_pct": _r6(cfs["ca_angular_majority"]["h3_pct_n"]),
        "ca_density_maj_n": int(cfs["ca_density_majority"]["n"]),
        "ca_density_maj_h3_n": int(cfs["ca_density_majority"]["h3_n"]),
        "ca_density_maj_h3_pct": _r6(cfs["ca_density_majority"]["h3_pct_n"]),
        "ca_both_maj_n": int(cfs["ca_both_majority"]["n"]),
        "ca_both_maj_h3_n": int(cfs["ca_both_majority"]["h3_n"]),
        "ca_both_maj_h3_pct": _r6(cfs["ca_both_majority"]["h3_pct_n"]),
        "ca_all12_n": int(cfs["ca_all12"]["n"]),
        "ca_all12_h3_n": int(cfs["ca_all12"]["h3_n"]),
        "ca_all12_h3_pct": _r6(cfs["ca_all12"]["h3_pct_n"]),
        # Baseline CA vs H=3 & Odds Ratios
        "ca_district_n": int(ors["H_eq_3_high"]["district"]["n_ca"]),
        "ca_district_len_km": _r6(ors["H_eq_3_high"]["district"]["len_ca_km"]),
        "ca_h3_district_n": int(ors["H_eq_3_high"]["district"]["n_ca_and_haz"]),
        "ca_h3_district_n_pct": _r6(ors["H_eq_3_high"]["district"]["share_ca_n_pct"]),
        "ca_h3_district_len_km": _r6(ors["H_eq_3_high"]["district"]["len_ca_haz_km"]),
        "ca_h3_district_len_pct": _r6(ors["H_eq_3_high"]["district"]["share_ca_len_pct"]),
        "ca_h3_exact_union_ca_len_pct": _r6(ors["H_eq_3_high"]["district"]["exact_union_share_ca_len_pct"]),
        "ca_h3_exact_union_all_len_pct": _r6(ors["H_eq_3_high"]["district"]["exact_union_share_all_len_pct"]),
        "or_h3_district_count": _r6(ors["H_eq_3_high"]["district"]["or_count"]),
        "or_h3_district_count_ci_low": _r6(ors["H_eq_3_high"]["district"]["or_count_ci95_low"]),
        "or_h3_district_count_ci_high": _r6(ors["H_eq_3_high"]["district"]["or_count_ci95_high"]),
        "or_h3_district_count_boot_ci_low": _r6(ors["H_eq_3_high"]["district"]["or_count_boot_ci95_low"]),
        "or_h3_district_count_boot_ci_high": _r6(ors["H_eq_3_high"]["district"]["or_count_boot_ci95_high"]),
        "or_h3_district_p_naive": float(ors["H_eq_3_high"]["district"]["fisher_exact_p"]),
        "or_h3_district_len": _r6(ors["H_eq_3_high"]["district"]["or_length"]),
        "or_h3_district_len_boot_ci_low": _r6(ors["H_eq_3_high"]["district"]["or_length_boot_ci95_low"]),
        "or_h3_district_len_boot_ci_high": _r6(ors["H_eq_3_high"]["district"]["or_length_boot_ci95_high"]),
        "ca_core_n": int(ors["H_eq_3_high"]["core"]["n_ca"]),
        "ca_h3_core_n": int(ors["H_eq_3_high"]["core"]["n_ca_and_haz"]),
        "ca_h3_core_n_pct": _r6(ors["H_eq_3_high"]["core"]["share_ca_n_pct"]),
        "ca_h3_core_len_pct": _r6(ors["H_eq_3_high"]["core"]["share_ca_len_pct"]),
        "or_h3_core_count": _r6(ors["H_eq_3_high"]["core"]["or_count"]),
        "or_h3_core_count_ci_low": _r6(ors["H_eq_3_high"]["core"]["or_count_ci95_low"]),
        "or_h3_core_count_ci_high": _r6(ors["H_eq_3_high"]["core"]["or_count_ci95_high"]),
        "or_h3_core_count_boot_ci_low": _r6(ors["H_eq_3_high"]["core"]["or_count_boot_ci95_low"]),
        "or_h3_core_count_boot_ci_high": _r6(ors["H_eq_3_high"]["core"]["or_count_boot_ci95_high"]),
        "ca_belt_n": int(ors["H_eq_3_high"]["belt"]["n_ca"]),
        "ca_h3_belt_n": int(ors["H_eq_3_high"]["belt"]["n_ca_and_haz"]),
        "ca_h3_belt_n_pct": _r6(ors["H_eq_3_high"]["belt"]["share_ca_n_pct"]),
        "or_h3_belt_count": _r6(ors["H_eq_3_high"]["belt"]["or_count"]),
        # H>=2 & landslide sensitivities
        "ca_h23_district_n": int(ors["H_ge_2_mod_high"]["district"]["n_ca_and_haz"]),
        "ca_h23_district_len_km": _r6(ors["H_ge_2_mod_high"]["district"]["len_ca_haz_km"]),
        "ca_h23_district_n_pct": _r6(ors["H_ge_2_mod_high"]["district"]["share_ca_n_pct"]),
        "ca_h23_district_len_pct": _r6(ors["H_ge_2_mod_high"]["district"]["share_ca_len_pct"]),
        "h23_district_all_len_pct": _r6(ors["H_ge_2_mod_high"]["district"]["share_all_len_pct"]),
        "or_h23_district_count": _r6(ors["H_ge_2_mod_high"]["district"]["or_count"]),
        "or_h23_district_count_ci_low": _r6(ors["H_ge_2_mod_high"]["district"]["or_count_ci95_low"]),
        "or_h23_district_count_ci_high": _r6(ors["H_ge_2_mod_high"]["district"]["or_count_ci95_high"]),
        "or_h23_belt_count": _r6(ors["H_ge_2_mod_high"]["belt"]["or_count"]),
        "or_h23_belt_count_ci_low": _r6(ors["H_ge_2_mod_high"]["belt"]["or_count_ci95_low"]),
        "or_h23_belt_count_ci_high": _r6(ors["H_ge_2_mod_high"]["belt"]["or_count_ci95_high"]),
        "ca_h23_core_n": int(hcs["sensitivity_CA_and_H23"]["core"]["n_priority"]),
        "ca_h23_core_len_km": _r6(hcs["sensitivity_CA_and_H23"]["core"]["len_priority_km"]),
        "ca_h23_belt_n": int(hcs["sensitivity_CA_and_H23"]["belt"]["n_priority"]),
        "ca_h23_belt_len_km": _r6(hcs["sensitivity_CA_and_H23"]["belt"]["len_priority_km"]),
        "ca_h3_landslide_district_n": int(hcs["sensitivity_CA_and_H3_or_landslide"]["district"]["n_priority"]),
        "ca_h3_landslide_district_len_km": _r6(hcs["sensitivity_CA_and_H3_or_landslide"]["district"]["len_priority_km"]),
        "ca_h3_landslide_core_n": int(hcs["sensitivity_CA_and_H3_or_landslide"]["core"]["n_priority"]),
        "ca_h3_landslide_belt_n": int(hcs["sensitivity_CA_and_H3_or_landslide"]["belt"]["n_priority"]),
        "ca_h3_landslide_belt_len_km": _r6(hcs["sensitivity_CA_and_H3_or_landslide"]["belt"]["len_priority_km"]),
        # Hazard-conditioned primary tier
        "tier_ca_h3_retained_share": _r6(float(hcs["primary_CA_and_H3"]["district"]["retained_of_ca_n_pct"]) / 100.0),
        "tier_ca_h3_jaccard": _r6(hcs["primary_CA_and_H3"]["district"]["jaccard_vs_ca_n"]),
        "tier_ca_h3_core_share_pct": _r6(hcs["primary_CA_and_H3"]["core_share_of_tier_n_pct"]),
        # Top 5 neighbourhoods in CA AND H=3
        "top_nbhd_alsancak_n": int(top_nbhd["alsancak"]["n"]),
        "top_nbhd_alsancak_len_km": _r6(top_nbhd["alsancak"]["len_km"]),
        "top_nbhd_kahramanlar_n": int(top_nbhd["kahramanlar"]["n"]),
        "top_nbhd_kahramanlar_len_km": _r6(top_nbhd["kahramanlar"]["len_km"]),
        "top_nbhd_kultur_n": int(top_nbhd["kultur"]["n"]),
        "top_nbhd_kultur_len_km": _r6(top_nbhd["kultur"]["len_km"]),
        "top_nbhd_mimar_sinan_n": int(top_nbhd["mimar sinan"]["n"]),
        "top_nbhd_mimar_sinan_len_km": _r6(top_nbhd["mimar sinan"]["len_km"]),
        "top_nbhd_ismet_kaptan_n": int(top_nbhd["ismet kaptan"]["n"]),
        "top_nbhd_ismet_kaptan_len_km": _r6(top_nbhd["ismet kaptan"]["len_km"]),
    }
    return out


def build_r2w5(w5: dict[str, Any]) -> dict[str, int | float]:
    """Flatten every number quoted in the W5 uncertainty decomposition summary."""
    src_slugs = {
        "indicator provenance": "indicator_provenance",
        "expert weights": "expert_weights",
        "imputation bounds": "imputation_bounds",
        "centrality measure": "centrality_measure",
        "threshold scheme": "threshold_scheme",
    }
    out: dict[str, int | float] = {
        "n_streets": int(w5["baseline"]["n_streets"]),
        "baseline_ca_n": int(w5["baseline"]["baseline_ca_n"]),
        "baseline_ca_pct": _r6(w5["baseline"]["baseline_ca_share_pct"]),
        "n_sources": int(w5["n_sources"]),
        "n_perturbations_total": int(w5["n_perturbations_total"]),
    }

    for src, slug in src_slugs.items():
        s = w5["summary_by_source"][src]
        out[f"src_{slug}_n"] = int(s["n_perturbations"])
        for met, mslug in (
            ("retained", "retained"),
            ("jaccard", "jaccard"),
            ("kappa_binary", "kappa_bin"),
            ("kappa_4class", "kappa_4c"),
        ):
            out[f"src_{slug}_{mslug}_median"] = _r6(s[f"{met}_median"])
            out[f"src_{slug}_{mslug}_min"] = _r6(s[f"{met}_min"])
            out[f"src_{slug}_{mslug}_max"] = _r6(s[f"{met}_max"])

    # Sub-summaries: expert weights fixed-only (6), angular (5), density (6), MC details
    wtf = w5["sub_summaries"]["expert_weights_fixed_only_6"]
    out["src_expert_weights_fixed_n"] = int(wtf["n_perturbations"])
    for met, mslug in (("retained", "retained"), ("jaccard", "jaccard"), ("kappa_binary", "kappa_bin")):
        out[f"src_expert_weights_fixed_{mslug}_median"] = _r6(wtf[f"{met}_median"])
        out[f"src_expert_weights_fixed_{mslug}_min"] = _r6(wtf[f"{met}_min"])
        out[f"src_expert_weights_fixed_{mslug}_max"] = _r6(wtf[f"{met}_max"])

    for fam_key, slug in (("centrality_angular_5", "cent_angular"), ("centrality_density_6", "cent_density")):
        fs = w5["sub_summaries"][fam_key]
        out[f"{slug}_n"] = int(fs["n_perturbations"])
        out[f"{slug}_retained_median"] = _r6(fs["retained_median"])
        out[f"{slug}_retained_min"] = _r6(fs["retained_min"])
        out[f"{slug}_retained_max"] = _r6(fs["retained_max"])
        out[f"{slug}_jaccard_median"] = _r6(fs["jaccard_median"])

    for mc_key in ("mc30", "mc100"):
        mc = w5["monte_carlo_weight_details"][mc_key]
        out[f"{mc_key}_retained_median"] = _r6(mc["retained_median"])
        out[f"{mc_key}_retained_p05"] = _r6(mc["retained_p05"])
        out[f"{mc_key}_retained_p95"] = _r6(mc["retained_p95"])
        out[f"{mc_key}_jaccard_median"] = _r6(mc["jaccard_median"])
        out[f"{mc_key}_kappa_bin_median"] = _r6(mc["kappa_binary_median"])
        out[f"{mc_key}_ca_p80_share"] = _r6(mc["ca_p80_share_ph2"])
        out[f"{mc_key}_ca_p50_share"] = _r6(mc["ca_p50_share_ph2"])

    # Auxiliary all-unobserved bounds
    for vk in ("V6_all_unobs", "V7_all_unobs"):
        av = w5["auxiliary_all_unobs_bounds"][vk]
        slug = vk.lower()
        out[f"aux_{slug}_retained"] = _r6(av["retained"])
        out[f"aux_{slug}_jaccard"] = _r6(av["jaccard"])
        out[f"aux_{slug}_kappa_bin"] = _r6(av["kappa_binary"])

    # Key retained-median gaps
    gaps = w5["key_gaps_retained_median"]
    out["gap_indicator_minus_centrality_retained"] = _r6(gaps["indicator_provenance_minus_centrality"])
    out["gap_weights_minus_centrality_retained"] = _r6(gaps["expert_weights_minus_centrality"])
    out["gap_weights_fixed_minus_centrality_retained"] = _r6(gaps["expert_weights_fixed_minus_centrality"])
    out["gap_imputation_minus_centrality_retained"] = _r6(gaps["imputation_bounds_minus_centrality"])
    out["gap_indicator_minus_threshold_retained"] = _r6(gaps["indicator_provenance_minus_threshold"])

    # Individual perturbation retained & Jaccard for easy direct macro citation
    for p in w5["perturbations"]:
        pk = p["perturbation"].lower()
        out[f"pert_{pk}_ca_n"] = int(p["ca_n"])
        out[f"pert_{pk}_retained"] = _r6(p["retained"])
        out[f"pert_{pk}_jaccard"] = _r6(p["jaccard"])
        out[f"pert_{pk}_kappa_bin"] = _r6(p["kappa_binary"])

    return out


def validate_with_make_macros(prefix: str, data: dict[str, int | float]) -> dict[str, Any]:
    """Validate flat macro dict structure, key regex, suffixes, and make_macros formatting."""
    n_int = 0
    n_float = 0
    n_pct_auto = 0
    samples: list[tuple[str, str]] = []

    for k, v in data.items():
        if not isinstance(k, str) or not KEY_RE.match(k):
            raise ValueError(f"[{prefix}] Invalid macro key: {k!r} (must match {KEY_RE.pattern})")
        if ":" in k:
            raise ValueError(f"[{prefix}] Colon forbidden in key: {k!r}")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"[{prefix}] Non-numeric value for {k}: {type(v).__name__}")
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            raise ValueError(f"[{prefix}] Non-finite float for {k}: {v}")

        # Explicit share vs pct consistency check
        if k.endswith("_pct") and not (0.0 <= float(v) <= 100.0001):
            raise ValueError(f"[{prefix}] _pct key out of [0,100]: {k}={v}")
        if k.endswith("_share") and not (0.0 <= float(v) <= 1.0001):
            raise ValueError(f"[{prefix}] _share key out of [0,1]: {k}={v}")

        # Run make_macros formatting logic verbatim (without touching manuscript/src/)
        if isinstance(v, int):
            n_int += 1
            s = MM.fmt_int(v) if abs(v) >= 1000 and not re.search(r"seed|year|date|bootstrap_B|mc_M", k) else str(v)
        else:
            n_float += 1
            s = MM.fmt_float(k, v)
            if 0.0 <= v <= 1.0 and not re.search(r"p_boot|p_bh|p_naive|p_nbhd", k.lower()):
                _pct_str = f"{v * 100:.1f}"
                assert len(_pct_str) > 0
                n_pct_auto += 1
        assert isinstance(s, str) and len(s) > 0
        if len(samples) < 8:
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
    w1 = json.loads((OUT_REV2 / "w1_results.json").read_text(encoding="utf-8"))
    w2 = json.loads((OUT_REV2 / "w2_results.json").read_text(encoding="utf-8"))
    w5 = json.loads((OUT_REV2 / "w5_results.json").read_text(encoding="utf-8"))

    r2w1 = build_r2w1(w1)
    r2w2 = build_r2w2(w2)
    r2w5 = build_r2w5(w5)

    outputs = [
        ("r2w1", r2w1, OUT_REV2 / "r2w1_results.json"),
        ("r2w2", r2w2, OUT_REV2 / "r2w2_results.json"),
        ("r2w5", r2w5, OUT_REV2 / "r2w5_results.json"),
    ]

    for prefix, payload, path in outputs:
        summary = validate_with_make_macros(prefix, payload)
        C.write_json(payload, path)
        print(
            f"Validated & wrote {path.name}: {summary['n_keys']} keys "
            f"({summary['n_int']} int, {summary['n_float']} float, "
            f"{summary['n_auto_pct_macros']} auto-@pct)"
        )
        for mk, mv in summary["samples"][:4]:
            print(f"    \\R{{{mk}}} -> {mv}")


if __name__ == "__main__":
    main()
