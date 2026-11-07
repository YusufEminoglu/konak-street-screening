"""Konak (ve baska ilce/mahalle kumesi) icin bina+yol gosterge veritabani boru hatti.

Iki asama:
  ham       Agir isler: kaynaklari kesip birlestirir, ham (surekli) degerleri uretir
            (mesafe, sayi, egim, kot, yol agi mesafesi...). Alan veya kaynak degisince calistirilir.
  gosterge  Hafif: esik / sinif eslemelerini config.yaml'dan okuyup 1-5 Likert siniflarini yazar.
            Esik veya esleme degisince saniyeler icinde yeniden calistirilir.

Tum ayarlar config.yaml'dadir. Ham veriler (03_raw_data) degistirilmez.
Cikti: config.yaml -> cikti (GeoPackage): mahalle, bina_ham, yol_ham, bina, yol, _meta

TUBITAK 1001 — Proje No 324K214
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
import yaml
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely import STRtree
from shapely.ops import unary_union

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TR = str.maketrans({"İ": "I", "Ş": "S", "Ğ": "G", "Ü": "U", "Ö": "O", "Ç": "C"})
UPI_KOLONLAR = ["upi_zon_kod_2015", "nufus_2015", "otomobil_sayisi_2015", "otomobil_bin_kisi_oto_2015",
                "ortalama_hanehalki_geliri_2015", "nufus_2030", "otomobil_sayisi_2030",
                "otomobil_bin_kisi_oto_2030", "ortalama_hanehalki_geliri_2030"]


def norm(s) -> str:
    return re.sub(r"\s+", " ", str(s).upper().translate(TR)).strip()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_cfg(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def likert(values, esik, ters: bool) -> np.ndarray:
    """Surekli degeri 1-5 sinifa cevirir; NaN korunur. 4 esik -> 5 sinif."""
    v = np.asarray(values, dtype=float)
    out = np.full(v.shape, np.nan)
    ok = ~np.isnan(v)
    k = np.digitize(v[ok], esik) + 1
    if ters:
        k = 6 - k
    out[ok] = np.clip(k, 1, 5)
    return out


def orta_nokta(geoms) -> np.ndarray:
    """Cizgi (veya MultiLineString) orta noktasi; olmazsa temsil noktasi."""
    lm = shapely.line_merge(geoms)
    try:
        return shapely.line_interpolate_point(lm, 0.5, normalized=True)
    except Exception:  # noqa: BLE001
        out = []
        for gm in lm:
            try:
                out.append(shapely.line_interpolate_point(gm, 0.5, normalized=True))
            except Exception:  # noqa: BLE001
                out.append(gm.representative_point())
        return np.array(out)


def yol_genislik(df: pd.DataFrame, g: dict) -> tuple[pd.Series, pd.Series, pd.Series]:
    """B1/B2/A5 icin yol kesit genisligi.

    kaldirim = kaldirim_orani x serit x serit_genisligi  (raporda kabul edilen varsayim)
    genislik = serit x serit_genisligi + kaldirim
    Donus: (genislik_m, serit_imputed, kaldirim_m)
    """
    b1 = g["B1"]
    serit = pd.to_numeric(df["serit"], errors="coerce")
    imputed = serit.isna()
    if b1["serit_eksik"] == "diri_lanes" and "diri_lanes" in df:
        serit = serit.fillna(pd.to_numeric(df["diri_lanes"], errors="coerce"))
    serit = serit.fillna(1.0)
    carriage = serit * b1["serit_genisligi_m"]
    kaldirim = carriage * b1["kaldirim_orani"]
    return carriage + kaldirim, imputed, kaldirim


def en_yakin_mesafe(query_geoms, target_geoms) -> np.ndarray:
    """Her sorgu geometrisinin hedef geometrilere en kisa mesafesi (yoksa NaN)."""
    out = np.full(len(query_geoms), np.nan)
    tg = np.asarray([x for x in target_geoms if x is not None and not x.is_empty], dtype=object)
    if len(tg) == 0:
        return out
    tree = STRtree(tg)
    idx, dist = tree.query_nearest(query_geoms, return_distance=True, all_matches=False)
    out[idx[0]] = dist
    return out


def ag_en_yakin(pts, rg, rlen, hedef_pts, max_snap=300.0):
    """Yol agi uzerinde her noktadan en yakin hedefe (toplanma alani) mesafe ve hedef indeksi.

    Hedefler (ve noktalar) en yakin yol segmentine dik iz dusurulerek agaca baglanir;
    mesafe = baglanti + segment ici + aginin en kisa yolu (coklu kaynakli Dijkstra).
    Donus: (mesafe_m, hedef_idx, dugum_sayisi, bagli_olmayan_hedef_sayisi)
    """
    lm = shapely.line_merge(rg)
    tid = shapely.get_type_id(lm)
    is_ls = tid == 1
    L = np.where(is_ls, shapely.length(lm), rlen)

    keys: dict[tuple[float, float], int] = {}

    def nid(c) -> int:
        k = (round(c[0], 1), round(c[1], 1))
        i = keys.get(k)
        if i is None:
            i = keys[k] = len(keys)
        return i

    us = np.empty(len(rg), dtype=int)
    vs = np.empty(len(rg), dtype=int)
    for i, geom in enumerate(rg):
        if geom.geom_type == "MultiLineString":
            c0, c1 = geom.geoms[0].coords[0], geom.geoms[-1].coords[-1]
        else:
            cc = geom.coords
            c0, c1 = cc[0], cc[-1]
        us[i], vs[i] = nid(c0), nid(c1)
    n = len(keys)

    rtree = STRtree(rg)

    def snap(p):
        idx, d = rtree.query_nearest(p, return_distance=True, all_matches=False)
        r = np.full(len(p), -1)
        dist = np.full(len(p), np.inf)
        r[idx[0]], dist[idx[0]] = idx[1], d
        s = np.full(len(p), np.nan)
        ok = (r >= 0) & is_ls[np.maximum(r, 0)]
        s[ok] = shapely.line_locate_point(lm[r[ok]], p[ok])
        s = np.where(np.isnan(s) & (r >= 0), L[np.maximum(r, 0)] / 2.0, s)
        return r, dist, s

    # yol kenarlari (tekilles: ayni dugum cifti icin en kisa)
    e = pd.DataFrame({"a": np.minimum(us, vs), "b": np.maximum(us, vs), "w": rlen})
    e = e[e["a"] != e["b"]].groupby(["a", "b"], as_index=False)["w"].min()

    # hedefler (sanal dugumler)
    hr, hd, hs = snap(hedef_pts)
    ok = (hr >= 0) & (hd <= max_snap)
    hidx = np.where(ok)[0]
    m = len(hidx)
    va = np.repeat(n + np.arange(m), 2)
    vb = np.column_stack([us[hr[hidx]], vs[hr[hidx]]]).ravel()
    vw = np.column_stack([hd[hidx] + hs[hidx], hd[hidx] + (L[hr[hidx]] - hs[hidx])]).ravel()

    N = n + m
    A = np.concatenate([e["a"].values, va])
    B = np.concatenate([e["b"].values, vb])
    W = np.concatenate([e["w"].values, vw])
    G = csr_matrix((W + 1e-9, (A, B)), shape=(N, N))
    dist, _, src = dijkstra(G, directed=False, indices=np.arange(n, N), min_only=True, return_predecessors=True)

    pr, pdist, ps = snap(pts)
    ru, rv = us[np.maximum(pr, 0)], vs[np.maximum(pr, 0)]
    via_u = pdist + ps + dist[ru]
    via_v = pdist + (L[np.maximum(pr, 0)] - ps) + dist[rv]
    take_u = via_u <= via_v
    total = np.where(take_u, via_u, via_v)
    node = np.where(take_u, ru, rv)
    s_node = src[node]
    asm_local = np.where(s_node >= n, s_node - n, -1)
    asm_idx = np.where(asm_local >= 0, hidx[np.clip(asm_local, 0, max(m - 1, 0))], -1) if m else np.full(len(pts), -1)
    total = np.where(np.isfinite(total) & (pr >= 0) & (asm_idx >= 0), total, np.nan)
    return total, asm_idx, n, int((~ok).sum())


# ----------------------------------------------------------------------------
# ASAMA 1 — HAM
# ----------------------------------------------------------------------------
def stage_ham(cfg: dict) -> None:
    t0 = time.time()
    crs = cfg["crs"]
    A = ROOT / cfg["girdi"]["akilli_db"]
    D = ROOT / cfg["girdi"]["diri_dir"]
    out = ROOT / cfg["cikti"]
    out.parent.mkdir(parents=True, exist_ok=True)
    g = cfg["gostergeler"]
    tampon = float(cfg["alan"]["veri_tampon_m"])

    # --- Alan -------------------------------------------------------------
    log("Alan: ilce/mahalle siniri")
    il = gpd.read_file(A, layer="ILCEALANI").to_crs(crs)
    il["_n"] = il["ADINUMARASI"].map(norm)
    sel = il[il["_n"] == norm(cfg["alan"]["ilce"])]
    if sel.empty:
        raise SystemExit(f"Ilce bulunamadi: {cfg['alan']['ilce']}")
    ilce_poly = sel.geometry.union_all()

    mh = gpd.read_file(A, layer="MAHALLE", bbox=tuple(ilce_poly.bounds)).to_crs(crs)
    rp = mh.copy()
    rp["geometry"] = mh.geometry.representative_point()
    mh = mh[rp.geometry.within(ilce_poly).values].copy()
    if cfg["alan"].get("mahalle_filtre"):
        ok = {norm(x) for x in cfg["alan"]["mahalle_filtre"]}
        mh = mh[mh["ADINUMARASI"].map(norm).isin(ok)].copy()
        poly = mh.geometry.union_all()
    else:
        poly = ilce_poly
    mh = mh.rename(columns={"ADINUMARASI": "mahalle", "OBJECTID": "mahalle_id"})[["mahalle_id", "mahalle", "geometry"]]
    mh["ilce"] = norm(cfg["alan"]["ilce"])
    for ek in cfg["alan"].get("ek_mahalleler") or []:
        ek_poly = il[il["_n"] == norm(ek["ilce"])].geometry.union_all()
        cand = gpd.read_file(A, layer="MAHALLE", bbox=tuple(ek_poly.bounds)).to_crs(crs)
        cp = cand.copy()
        cp["geometry"] = cand.geometry.representative_point()
        ok_c = cp.geometry.within(ek_poly).values & (cand["ADINUMARASI"].map(norm) == norm(ek["mahalle"])).values
        cand = cand[ok_c].copy()
        if cand.empty:
            raise SystemExit(f"Ek mahalle bulunamadi: {ek}")
        cand = cand.rename(columns={"ADINUMARASI": "mahalle", "OBJECTID": "mahalle_id"})[["mahalle_id", "mahalle", "geometry"]]
        cand["ilce"] = norm(ek["ilce"])
        mh = pd.concat([mh, cand], ignore_index=True)
        poly = unary_union([poly, cand.geometry.union_all()])
        log(f"  ek mahalle: {ek['mahalle']} ({ek['ilce']})")
    mh = gpd.GeoDataFrame(mh, geometry="geometry", crs=crs)
    mh["alan_ha"] = (mh.geometry.area / 1e4).round(1)
    tp = poly.buffer(tampon)
    bbox = tuple(tp.bounds)
    log(f"  alan {poly.area/1e4:,.0f} ha, {len(mh)} mahalle, tampon {tampon:.0f} m")

    # --- UPI (C4) ----------------------------------------------------------
    log("UPI: mahalle bazli otomobil / nufus")
    upi = gpd.read_file(ROOT / cfg["girdi"]["upi"], columns=UPI_KOLONLAR).to_crs(crs)
    mrp = mh[["mahalle_id", "geometry"]].copy()
    mrp["geometry"] = mh.geometry.representative_point()
    uj = gpd.sjoin(mrp, upi[UPI_KOLONLAR + ["geometry"]], predicate="within", how="left").drop_duplicates("mahalle_id")
    uj = uj[["mahalle_id"] + UPI_KOLONLAR].rename(columns={c: (c if c.startswith("upi_") else f"upi_{c}") for c in UPI_KOLONLAR})
    mh = mh.merge(uj, on="mahalle_id", how="left")
    log(f"  UPI eslesen mahalle: {mh['upi_nufus_2015'].notna().sum()}/{len(mh)}")

    # --- Bina -------------------------------------------------------------
    log("Bina: KBS YAPI")
    y = gpd.read_file(A, layer="YAPI", bbox=bbox,
                      columns=["ID", "TIP", "DURUM", "ZEMINUSTUKATSAYISI", "ZEMINALTIKATSAYISI", "AD"])
    y = y.to_crs(crs)
    y = y[y.geometry.intersects(tp)].reset_index(drop=True)
    y = y.rename(columns={"ZEMINUSTUKATSAYISI": "kat_ust", "ZEMINALTIKATSAYISI": "kat_alt",
                          "TIP": "kbs_tip", "DURUM": "kbs_durum", "AD": "kbs_ad"})
    y["alan_m2"] = y.geometry.area
    log(f"  {len(y):,} bina (tampon dahil)")

    log("Bina: BAGIMSIZBOLUM kullanim turu sayimlari")
    bb = pyogrio.read_dataframe(A, layer="BAGIMSIZBOLUM", columns=["YAPIID", "KULLANIMTURU"], read_geometry=False)
    bb = bb[bb["YAPIID"].isin(set(y["ID"]))].copy()
    bb["k"] = bb["KULLANIMTURU"].astype(str).str.replace(r"\.0$", "", regex=True)
    ct = pd.crosstab(bb["YAPIID"], bb["k"]).add_prefix("bb_kod_")
    y = y.merge(ct, left_on="ID", right_index=True, how="left")
    kodcols = [c for c in y.columns if c.startswith("bb_kod_")]
    y[kodcols] = y[kodcols].fillna(0).astype(int)
    y["bb_toplam"] = y[kodcols].sum(axis=1)

    log("Bina: MAKS (DIRI) alanlari")
    mk = pd.read_parquet(D / cfg["girdi"]["maks"], columns=[
        "ID", "maks_yapi_tipi", "maks_yapi_durumu", "maks_konut_sayisi", "maks_ticari_sayisi",
        "maks_kamu_sayisi", "maks_toplam_bb", "yapim_yili", "yonetmelik_donemi", "tasiyici_sistem", "is_imputed"])
    mk = mk.drop_duplicates("ID").set_index("ID")
    y = y.merge(mk, left_on="ID", right_index=True, how="left")
    y["yil_gercek"] = (~y["is_imputed"].astype("boolean")).fillna(False)
    y = y.drop(columns=["is_imputed"])

    # --- Yol --------------------------------------------------------------
    log("Yol: KBS YOLORTAHATTI + DIRI zengin yol")
    r = gpd.read_file(A, layer="YOLORTAHATTI", bbox=bbox).to_crs(crs)
    r = r[r.geometry.intersects(tp)].reset_index(drop=True)
    r = r.rename(columns={"ADINUMARASI": "yol_adi", "KAPLAMA": "kaplama_kod", "YOLUNISLEVI": "islev_kod",
                          "SERITSAYISI": "serit", "YOLTIP": "yoltip"})
    r = r.drop(columns=[c for c in ["SHAPE_Length"] if c in r.columns])
    r["uzunluk_m"] = r.geometry.length
    bb4326 = gpd.GeoSeries([tp], crs=crs).to_crs(4326).total_bounds
    dcols = ["OBJECTID", "road_width_m", "lanes", "pavement", "hierarchy_rank", "upi_hierarchy",
             "slope_pct_mean_abs", "slope_pct_p95_abs", "slope_pct_max_abs", "slope_pct_net",
             "elevation_min_m", "elevation_max_m", "elevation_gain_m", "slope_status", "pts_vph", "pts_daily"]
    d = gpd.read_file(D / cfg["girdi"]["yol_zengin"], bbox=tuple(bb4326), columns=dcols[1:] + ["OBJECTID"])
    d = pd.DataFrame(d.drop(columns="geometry")).drop_duplicates("OBJECTID")
    d = d.rename(columns={c: f"diri_{c}" for c in d.columns if c != "OBJECTID"})
    r = r.merge(d, on="OBJECTID", how="left")
    log(f"  {len(r):,} yol segmenti (tampon dahil); DIRI eslesen: {r['diri_lanes'].notna().sum():,}")

    # --- Mahalle atama (yalnizca alan ici binalar) ------------------------
    y_pt = y.copy()
    y_pt["geometry"] = y.geometry.representative_point()
    inside_b = y_pt.geometry.within(poly).values
    y_in = gpd.sjoin(y_pt[inside_b][["ID", "geometry"]], mh[["mahalle_id", "mahalle", "ilce", "geometry"]],
                     predicate="within", how="left").drop_duplicates("ID").set_index("ID")[["mahalle_id", "mahalle", "ilce"]]
    y = y.merge(y_in, left_on="ID", right_index=True, how="left")

    # --- Ozellikler (tampon dahil tum bina/yol uzerinde) ------------------
    geoms = y.geometry.values
    cent = shapely.centroid(geoms)
    cx, cy = shapely.get_x(cent), shapely.get_y(cent)

    log("A2: grid TAKS")
    gm = float(g["A2"]["grid_m"])
    cell = pd.DataFrame({"row": np.floor(cy / gm).astype(int), "col": np.floor(cx / gm).astype(int),
                         "a": y["alan_m2"].values})
    y["taks_grid"] = (cell.groupby(["row", "col"])["a"].transform("sum") / (gm * gm)).clip(upper=1.0).values
    y["grid_hucre_bina_n"] = cell.groupby(["row", "col"])["a"].transform("size").values

    log("A4: komsuluk (5 m)")
    tree = STRtree(geoms)
    pi, pj = tree.query(geoms, predicate="dwithin", distance=5.0)
    m = pi != pj
    pi, pj = pi[m], pj[m]
    dd = shapely.distance(geoms[pi], geoms[pj])
    y["komsu_yakin_n"] = np.bincount(pi, minlength=len(y))
    y["komsu_bitisik_n"] = np.bincount(pi[dd < 0.5], minlength=len(y))

    log("Yol genisligi + A5: cekme")
    w, imp, kald = yol_genislik(r, g)
    r["yol_genislik_m"], r["serit_imputed"], r["kaldirim_m"] = w.values, imp.values, kald.values
    half = (w / 2).values
    rg = r.geometry.values
    rlen = r["uzunluk_m"].values
    rtree = STRtree(rg)
    qi, qj = rtree.query(cent, predicate="dwithin", distance=float(g["A5"]["arama_yaricapi_m"]))
    dist = shapely.distance(cent[qi], rg[qj])
    sb = pd.Series(dist - half[qj]).groupby(qi).min()
    cekme = np.full(len(y), 8.0)  # mevcut kodla ayni: yol yoksa 8 m
    cekme[sb.index.values] = np.maximum(sb.values, 0.0)
    y["cekme_m"] = cekme

    log("C5/C6: toplanma alanlari (Afet Isleri) + yol agi mesafesi")
    tpl = gpd.read_file(ROOT / cfg["girdi"]["toplanma"], encoding=cfg["girdi"]["toplanma_kodlama"]).to_crs(crs)
    tpl = tpl[tpl.geometry.notna() & tpl.geometry.intersects(tp)].reset_index(drop=True)
    tpl_alan = pd.to_numeric(tpl[cfg["girdi"]["toplanma_alan_kolon"]], errors="coerce").values
    tpl_ad = tpl.iloc[:, 2].astype(str).values
    tpl_pts = np.asarray(tpl.geometry.values, dtype=object)
    log(f"  toplanma alani (tampon dahil): {len(tpl)}, ort. alan {np.nanmean(tpl_alan):,.0f} m2")
    y["toplanma_oklid_m"] = en_yakin_mesafe(cent, tpl_pts)
    dnet, aidx, n_nodes, n_bagsiz = ag_en_yakin(cent, rg, rlen, tpl_pts)
    y["toplanma_ag_m"] = dnet
    y["toplanma_id"] = aidx
    y["toplanma_ad"] = np.where(aidx >= 0, tpl_ad[np.clip(aidx, 0, len(tpl_ad) - 1)], None)
    y["toplanma_alan_m2"] = np.where(aidx >= 0, tpl_alan[np.clip(aidx, 0, len(tpl_alan) - 1)], np.nan)
    log(f"  yol agi: {n_nodes:,} dugum; yola baglanamayan toplanma alani: {n_bagsiz}; "
        f"aga ulasilamayan bina: {int(np.isnan(dnet).sum())}")
    # C6: atanan toplanma alani basina hizmet verilen nufus
    popcol = "nufus_konut" if g["C6"]["nufus"] == "nufus_konut" else "nufus_tum_bb"
    hb = float(g["C1"]["hane_buyuklugu"])
    y["nufus_konut"] = y["maks_konut_sayisi"].astype(float) * hb
    y["nufus_tum_bb"] = y["bb_toplam"].astype(float) * hb
    R = float(g["C6"]["hizmet_yaricapi_m"])
    within = np.isfinite(dnet) & (dnet <= R) & (aidx >= 0)
    P = pd.Series(y[popcol].values[within]).groupby(aidx[within]).sum()
    oran = pd.Series(tpl_alan[P.index.values] / np.where(P.values > 0, P.values, np.nan), index=P.index).clip(upper=1e4)
    m2kisi = np.zeros(len(y))
    sel_idx = np.where(within)[0]
    m2kisi[sel_idx] = oran.reindex(aidx[sel_idx]).fillna(1e4).values   # nufus 0 ise sinirsiz kapasite
    y["toplanma_nufus_yuk"] = np.where(within, pd.Series(aidx).map(P).fillna(0).values, np.nan)
    y["toplanma_m2_kisi"] = m2kisi

    log("Eski AFAD (alansiz, karsilastirma) + park vekili")
    af = gpd.read_file(ROOT / cfg["girdi"]["afad_eski"], layer=cfg["girdi"]["afad_eski_katman"]).to_crs(crs)
    y["afad_eski_oklid_m"] = en_yakin_mesafe(cent, np.asarray(af.geometry.values, dtype=object))
    pk = gpd.read_file(ROOT / cfg["girdi"]["park"], layer=cfg["girdi"]["park_katman"]).to_crs(crs)
    pk = pk[pk.geometry.type.isin(["Polygon", "MultiPolygon"])]
    union = unary_union(pk.geometry.values)
    parts = np.array(list(union.geoms), dtype=object) if hasattr(union, "geoms") else np.array([union], dtype=object)
    ptree = STRtree(parts)
    bufs = shapely.buffer(cent, float(g["C6"]["park_tampon_m"]))
    bi, bj = ptree.query(bufs, predicate="intersects")
    area = shapely.area(shapely.intersection(bufs[bi], parts[bj]))
    pa = np.zeros(len(y))
    s = pd.Series(area).groupby(bi).sum()
    pa[s.index.values] = s.values
    y["park_alan_m2"] = pa

    log("Kot: DEM (5 m)")
    with rasterio.open(D / cfg["girdi"]["dem"]) as ds:
        tr = Transformer.from_crs(crs, ds.crs, always_xy=True)
        lon, lat = tr.transform(cx, cy)
        z = np.full(len(y), np.nan)
        rows, cols = rasterio.transform.rowcol(ds.transform, lon, lat)
        rows, cols = np.asarray(rows), np.asarray(cols)
        okk = (rows >= 0) & (rows < ds.height) & (cols >= 0) & (cols < ds.width)
        arr = ds.read(1)
        z[okk] = arr[rows[okk], cols[okk]]
        if ds.nodata is not None:
            z[z == ds.nodata] = np.nan
    y["kot_m"] = z

    log("C7: tehlike kaynaklarina mesafe (bina + yol)")
    haz: dict[str, np.ndarray] = {}
    gh = gpd.read_file(D / cfg["girdi"]["gaz_hat"]).to_crs(crs)
    haz["gaz_hat"] = np.asarray(gh.geometry.values, dtype=object)
    gi = gpd.read_file(D / cfg["girdi"]["gaz_istasyon"]).to_crs(crs)
    haz["gaz_istasyon"] = np.asarray(gi.geometry.values, dtype=object)
    os_ = gpd.read_file(ROOT / cfg["girdi"]["osm_sanayi"]).to_crs(crs)
    haz["osm_sanayi"] = np.asarray(os_.geometry.values, dtype=object)
    sanayi = y["bb_kod_1251"] > 0 if "bb_kod_1251" in y.columns else pd.Series(False, index=y.index)
    haz["bina_sanayi"] = np.asarray(y.geometry[sanayi].values, dtype=object)
    rmid = orta_nokta(rg)
    for k, tg in haz.items():
        y[f"c7_{k}_m"] = en_yakin_mesafe(cent, tg)
        r[f"c7_{k}_m"] = en_yakin_mesafe(rg, tg)
        log(f"  {k}: {len(tg):,} oge")
    gv = gpd.read_file(D / cfg["girdi"]["gaz_vana"]).to_crs(crs)
    vt = STRtree(np.asarray(gv.geometry.values, dtype=object))
    r["gaz_vana_mesafe_m"] = en_yakin_mesafe(rg, np.asarray(gv.geometry.values, dtype=object))
    vq, _ = vt.query(rg, predicate="dwithin", distance=100.0)
    r["gaz_vana_100m_n"] = np.bincount(vq, minlength=len(r))
    if "BASINC" in gh.columns:
        t = STRtree(haz["gaz_hat"])
        qi2, qj2 = t.query(rg, predicate="dwithin", distance=50.0)
        bas = pd.to_numeric(gh["BASINC"], errors="coerce").values[qj2]
        mx = pd.Series(bas).groupby(qi2).max()
        a = np.full(len(r), np.nan)
        a[mx.index.values] = mx.values
        r["gaz_basinc_max_50m"] = a

    log("Yol: cikmaz uclari")
    ends = []
    for geom in rg:
        if geom.geom_type == "MultiLineString":
            c0, c1 = list(geom.geoms[0].coords)[0], list(geom.geoms[-1].coords)[-1]
        else:
            cc = list(geom.coords)
            c0, c1 = cc[0], cc[-1]
        ends.append((round(c0[0], 1), round(c0[1], 1), round(c1[0], 1), round(c1[1], 1)))
    e = np.array(ends)
    deg = pd.Series(list(map(tuple, np.vstack([e[:, :2], e[:, 2:]])))).value_counts()
    d0 = np.array([deg.get((a_, b_), 0) == 1 for a_, b_ in map(tuple, e[:, :2])])
    d1 = np.array([deg.get((a_, b_), 0) == 1 for a_, b_ in map(tuple, e[:, 2:])])
    r["cikmaz_ucu_n"] = d0.astype(int) + d1.astype(int)

    # --- Morfoloji (bina, ada, parsel vekili) -----------------------------
    mcfg = cfg.get("morfoloji") or {}
    ada_layer = None
    if mcfg.get("etkin", False):
        import morfoloji as mf
        log("Morfoloji: bina sekli (alan ici)")
        ins_idx = np.where(inside_b)[0]
        sk = mf.sekil_metrikleri(geoms[ins_idx])
        for c in sk.columns:
            col = np.full(len(y), np.nan)
            col[ins_idx] = sk[c].values
            y[c] = col
        log("Morfoloji: sokak hizali cephe/derinlik, komsuluk, zarf")
        sh = mf.sokak_hizali(geoms, cent, rg, r["yol_genislik_m"].values, float(mcfg["sokak_arama_m"]))
        for c in sh.columns:
            y[c] = sh[c].values
        kn = mf.komsuluk_olculeri(geoms, float(mcfg["komsuluk_tolerans_m"]))
        for c in kn.columns:
            y[c] = kn[c].values
        # bina uzun ekseni ile sokak yonu arasindaki aci (0-90 derece)
        y["sokak_aci_farki_deg"] = np.abs(((y["bl_yonelim_deg"].values - y["yol_yonu_deg"].values + 90.0) % 180.0) - 90.0)
        kh = float(mcfg["kat_yuksekligi_m"])
        y["yukseklik_m"] = y["kat_ust"].astype(float) * kh
        y["kat_alani_m2"] = y["alan_m2"] * y["kat_ust"].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            y["dikeylik"] = y["yukseklik_m"] / y["alan_m2"]
            y["hw_orani"] = y["yukseklik_m"] / y["yakin_yol_genislik_m"]
        y["cephe_alani_m2"] = y["cephe_uzunluk_m"] * y["yukseklik_m"]
        y.loc[~(y["yakin_yol_genislik_m"] > 0), "hw_orani"] = np.nan
        log("Morfoloji: ada ve parsel vekili")
        ada_df, ada_polys, ada_tab = mf.ada_olcutleri(geoms, y["kat_ust"].values, rg, inside_b, mcfg)
        for c in ada_df.columns:
            y[c] = ada_df[c].values
        y.loc[~(y["parsel_vekil_alan_m2"] > 0), ["parsel_gar", "parsel_far"]] = np.nan
        used = np.unique(ada_df["ada_id"].values[inside_b & (ada_df["ada_id"].values >= 0)])
        ada_layer = gpd.GeoDataFrame(
            ada_tab.loc[used].reset_index().rename(columns={"ada": "ada_id"}),
            geometry=ada_polys[used], crs=crs)

    acfg = cfg.get("ag") or {}
    if acfg.get("etkin", False):
        import morfoloji as mf
        log("Ag olcutleri: acisal (NAIN/NACH) + metrik (betweenness, harmonic, reach, gravity)")
        kitle = {"nufus": y["nufus_konut"].fillna(0).values, "bina": np.ones(len(y))}
        if "kat_alani_m2" in y.columns:
            kitle["kat_alani"] = y["kat_alani_m2"].fillna(0).values
        net = mf.ag_olcutleri(rg, np.column_stack([cx, cy]), kitle, acfg)
        for c in net.columns:
            r[c] = net[c].values

    # --- Alan ici filtre ---------------------------------------------------
    r["alan_ici"] = gpd.GeoSeries(rmid, crs=crs).within(poly).values
    keep = r.geometry.intersects(poly).values
    r = r[keep].reset_index(drop=True)
    r_mid = orta_nokta(r.geometry.values)
    rj = gpd.GeoDataFrame({"_i": np.arange(len(r))}, geometry=r_mid, crs=crs)
    rm = gpd.sjoin(rj, mh[["mahalle_id", "mahalle", "ilce", "geometry"]], predicate="within", how="left") \
        .drop_duplicates("_i").set_index("_i")
    r["mahalle_id"] = rm["mahalle_id"].reindex(range(len(r))).values
    r["mahalle"] = rm["mahalle"].reindex(range(len(r))).values
    r["ilce"] = rm["ilce"].reindex(range(len(r))).values

    y_out = y[inside_b].reset_index(drop=True)
    upi_cols = [c for c in mh.columns if c.startswith("upi_")]
    y_out = y_out.merge(mh[["mahalle_id"] + upi_cols], on="mahalle_id", how="left")
    r = r.merge(mh[["mahalle_id"] + upi_cols], on="mahalle_id", how="left")
    log(f"  cikti: {len(y_out):,} bina, {len(r):,} yol segmenti")

    # --- Mahalle ozeti + TUIK nufus ---------------------------------------
    bs = y_out.groupby("mahalle_id").agg(bina_n=("ID", "size"), bb_toplam=("bb_toplam", "sum"),
                                         konut_bb=("maks_konut_sayisi", "sum"))
    ys = r[r["alan_ici"]].groupby("mahalle_id").agg(yol_n=("OBJECTID", "size"),
                                                     yol_km=("uzunluk_m", lambda s_: s_.sum() / 1000))
    mh = mh.merge(bs, left_on="mahalle_id", right_index=True, how="left").merge(ys, left_on="mahalle_id", right_index=True, how="left")
    try:
        pop = pyogrio.read_dataframe(D / cfg["girdi"]["nufus_tuik"], read_geometry=False,
                                     columns=["district_name", "mahalle_name", "pop_total", "pop_65_plus", "pop_0_14"])
        pop["_k"] = pop["district_name"].map(norm) + "|" + pop["mahalle_name"].map(norm)
        mh["_k"] = mh["ilce"] + "|" + mh["mahalle"].map(norm)
        mh = mh.merge(pop.drop_duplicates("_k")[["_k", "pop_total", "pop_65_plus", "pop_0_14"]]
                      .rename(columns={"pop_total": "nufus_tuik_2024"}), on="_k", how="left").drop(columns="_k")
        log(f"  TUIK nufus eslesen mahalle: {mh['nufus_tuik_2024'].notna().sum()}/{len(mh)}")
    except Exception as ex:  # noqa: BLE001
        log(f"  TUIK nufus birlestirilemedi: {ex}")

    # --- Yaz --------------------------------------------------------------
    if out.exists():
        out.unlink()
    katmanlar = [("mahalle", mh), ("bina_ham", y_out), ("yol_ham", r)]
    if ada_layer is not None:
        katmanlar.append(("ada", ada_layer))
    for name, gdf in katmanlar:
        gdf = gdf.copy()
        for c in gdf.columns:
            if str(gdf[c].dtype) == "boolean":
                gdf[c] = gdf[c].astype("float").fillna(0).astype(bool)
        gdf.to_file(out, layer=name, driver="GPKG", engine="pyogrio")
        log(f"  yazildi: {name} ({len(gdf):,})")

    meta = pd.DataFrame({
        "anahtar": ["surum", "tarih", "alan_ha", "mahalle_n", "bina_n", "yol_n", "ham_serit_genisligi",
                    "ham_kaldirim_orani", "ham_serit_eksik", "ham_tampon_m", "config"],
        "deger": [cfg["surum"], datetime.now().isoformat(timespec="seconds"), f"{poly.area/1e4:.0f}", str(len(mh)),
                  str(len(y_out)), str(len(r)), str(g["B1"]["serit_genisligi_m"]), str(g["B1"]["kaldirim_orani"]),
                  str(g["B1"]["serit_eksik"]), str(tampon), yaml.safe_dump(cfg, allow_unicode=True)],
    })
    pyogrio.write_dataframe(meta, out, layer="_meta", driver="GPKG")
    log(f"HAM tamam ({time.time()-t0:.0f} sn)")


# ----------------------------------------------------------------------------
# ASAMA 2 — GOSTERGE (sinifla)
# ----------------------------------------------------------------------------
def _a1(df: pd.DataFrame, cfg: dict) -> tuple[pd.Series, pd.Series, pd.Series]:
    s = cfg["siniflar"]
    kod_kat = {str(k): v for k, v in s["a1_kod_kategori"].items()}
    kat_sinif = s["a1_kategori_sinif"]
    kats = sorted(set(kod_kat.values()))
    cnt = pd.DataFrame(0, index=df.index, columns=kats)
    for kod, kat in kod_kat.items():
        c = f"bb_kod_{kod}"
        if c in df:
            cnt[kat] += df[c].fillna(0).astype(int)
    has = cnt.sum(axis=1) > 0
    baskin = cnt.idxmax(axis=1).where(has)
    if s["a1_birlestirme"] == "en_kirilgan":
        order = sorted(kats, key=lambda k: kat_sinif.get(k, 9))
        baskin = cnt[order].gt(0).idxmax(axis=1).where(has)
    tip_map = {"MESKEN": "konut", "İŞYERİ": "ticaret", "ISYERI": "ticaret", "KAMU": "kamu"}
    tip = df["maks_yapi_tipi"].astype("string").str.upper().map(tip_map)
    kaynak = pd.Series(np.where(has, "bagimsiz_bolum", np.where(tip.notna(), "yapi_tipi", "yok")), index=df.index)
    kat = baskin.where(has, tip)
    sinif = kat.map(kat_sinif).astype(float)
    return kat, sinif, kaynak


def _tehlike_min(df: pd.DataFrame, kaynaklar: list[str]) -> pd.Series:
    cols = [f"c7_{k}_m" for k in kaynaklar if f"c7_{k}_m" in df.columns]
    return df[cols].min(axis=1, skipna=True)


def _c4(df: pd.DataFrame, g: dict) -> pd.Series:
    yil = g["C4"]["upi_yil"]
    nufus = pd.to_numeric(df[f"upi_nufus_{yil}"], errors="coerce")
    oto = pd.to_numeric(df[f"upi_otomobil_sayisi_{yil}"], errors="coerce")
    hane = nufus / float(g["C4"]["hane_buyuklugu"])
    return (oto / hane).where(nufus > 0)


def dask_bagla(b: gpd.GeoDataFrame, cfg: dict) -> pd.DataFrame:
    """DASK poliçelerini (ilçe + ada + parsel) parsel üzerinden binalara bağlar.

    DASK UAVT'si MAKS/KBS bina kimliğiyle eşleşmediği için ada+parsel anahtarı kullanılır.
    Parselde birden fazla bina varsa hepsine aynı sınıf atanır; (ilçe, ada, parsel) çakışan parseller dışarıda bırakılır.
    """
    dd = ROOT / cfg["girdi"]["dask_dir"]
    cache = ROOT / "04_processed_data" / "konak" / "_cache" / "dask_all.parquet"
    parts = sorted(dd.glob("*Poli*Part*.xlsx"))
    if not cache.exists() or cache.stat().st_mtime < max(f.stat().st_mtime for f in parts):
        log(f"DASK: {len(parts)} dosya okunuyor")
        d = pd.concat([pd.read_excel(f, dtype=str) for f in parts], ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        d.to_parquet(cache)
    d = pd.read_parquet(cache)

    def key(ilce, ada, parsel):
        def num(x):
            v = pd.to_numeric(x, errors="coerce").astype("float64")
            v = v.where(np.isfinite(v) & (v.abs() < 1e12))
            return np.round(v).astype("Int64").astype(str)
        a = num(ada)
        p_ = num(parsel)
        return ilce.map(norm) + "|" + a + "|" + p_

    d["key"] = key(d["ILCE"], d["ADA"], d["PARSEL"])

    def mode(s_):
        s_ = s_.dropna()
        return s_.mode().iat[0] if len(s_) else None

    agg = d.groupby("key").agg(dask_insa=("BINAINSAYILI", mode), dask_tarz=("BINAYAPITARZI", mode),
                               dask_kat=("BINAKATSAYISI", mode), dask_police_n=("BINAINSAYILI", "size"))
    pr = gpd.read_file(ROOT / cfg["girdi"]["parsel_konak"]).to_crs(cfg["crs"])
    pr["key"] = key(pr["kaynak_ilce"].astype(str), pr["adano"], pr["parselno"])
    pr = pr[~pr["key"].duplicated(keep=False)]
    pt = gpd.GeoDataFrame({"_i": np.arange(len(b))}, geometry=b.geometry.representative_point().values, crs=cfg["crs"])
    j = gpd.sjoin(pt, pr[["key", "geometry"]], predicate="within", how="left").drop_duplicates("_i").set_index("_i")
    out = pd.DataFrame({"dask_parsel_key": j["key"].reindex(range(len(b))).values})
    out = out.merge(agg, left_on="dask_parsel_key", right_index=True, how="left")
    log(f"DASK: bina-parsel eşleşme %{out['dask_parsel_key'].notna().mean()*100:.1f}, "
        f"DASK sınıfı olan bina %{out['dask_insa'].notna().mean()*100:.1f}")
    return out


def a7_kademeli(b: gpd.GeoDataFrame, cfg: dict) -> gpd.GeoDataFrame:
    """A7 yapı yaşı: kademeli kaynak hiyerarşisi (config: siniflar.a7_kademe).

    maks      MAKS gerçek yapım yılı (belge/ruhsat); is_imputed=False
    dask      DASK poliçe bina inşa yılı sınıfı (parsel bazlı)
    ada_mod   aynı ada içindeki bilinen binaların (maks+dask) modu (tahmin; en az N bilinen komşu)
    maks_tahmin  MAKS'ın tahminli yönetmelik dönemi (son çare; varsayılan kapalı)
    """
    s_ = cfg["siniflar"]
    g_ = cfg["girdi"]
    kademe = list(s_["a7_kademe"])
    order = list(s_["a7_dask_sinif"].keys())          # yaşlıdan gence DASK sınıf etiketleri
    likert_of = {k: float(v) for k, v in s_["a7_dask_sinif"].items()}
    ds = dask_bagla(b, cfg) if "dask" in kademe or "ada_mod" in kademe else pd.DataFrame(index=range(len(b)))
    for c in ds.columns:
        b[c] = ds[c].values

    esik = s_["a7_yil_esik"]                          # [1975, 1998, 2007, 2018]
    yil = pd.to_numeric(b["yapim_yili"], errors="coerce").values
    a7_yil = likert(yil, esik, ters=False)

    def yil_to_dask(y):
        if np.isnan(y):
            return None
        return order[0] if y <= 1975 else order[1] if y <= 1999 else order[2] if y <= 2006 else order[3] if y <= 2019 else order[4]

    maks_c = pd.Series([yil_to_dask(v) if g else None for v, g in zip(yil, b["yil_gercek"].astype(bool).values)], index=b.index)
    dask_c = b["dask_insa"].where(b["dask_insa"].isin(order)) if "dask_insa" in b else pd.Series(None, index=b.index)

    n = len(b)
    a7 = np.full(n, np.nan)
    kaynak = np.array(["yok"] * n, dtype=object)
    sinif_lab = pd.Series([None] * n, index=b.index, dtype=object)
    # kademe 1: MAKS gerçek yıl
    if "maks" in kademe:
        m = maks_c.notna().values & ~np.isnan(a7_yil)
        a7[m], kaynak[m], sinif_lab[m] = a7_yil[m], "maks", maks_c[m]
    # kademe 2: DASK
    if "dask" in kademe:
        m = np.isnan(a7) & dask_c.notna().values
        a7[m] = dask_c[m].map(likert_of).values
        kaynak[m], sinif_lab[m] = "dask", dask_c[m]
    # kademe 3: ada modu (bilinen = maks_c veya dask_c)
    if "ada_mod" in kademe and "ada_id" in b:
        known = maks_c.where(maks_c.notna(), dask_c)
        ada = b["ada_id"].values
        mask_k = known.notna().values & (ada >= 0)
        cnt = pd.crosstab(ada[mask_k], known[mask_k]).reindex(columns=order, fill_value=0)
        nmin = int(s_["a7_ada_mod_min_bilinen"])
        todo = np.isnan(a7) & (ada >= 0) & np.isin(ada, cnt.index.values)
        if todo.any():
            c = cnt.loc[ada[todo]].values
            ok = c.sum(axis=1) >= nmin
            pred = np.array(order, dtype=object)[c.argmax(axis=1)]      # eşitlikte en yaşlı sınıf (temkinli)
            idx = np.where(todo)[0][ok]
            a7[idx] = pd.Series(pred[ok]).map(likert_of).values
            kaynak[idx], sinif_lab.iloc[idx] = "ada_mod", pred[ok]
    # kademe 4 (opsiyonel): MAKS tahmini
    if "maks_tahmin" in kademe:
        m = np.isnan(a7)
        don = b["yonetmelik_donemi"].map(s_["a7_donem_sinif"]).astype(float).values
        a7[m] = don[m]
        kaynak[m & ~np.isnan(don)] = "maks_tahmin"
    b["A7"] = a7
    b["A7_kaynak"] = kaynak
    b["A7_sinif_dask"] = sinif_lab.values
    b["A7_gercek"] = np.isin(kaynak, ["maks", "dask"])
    vc = pd.Series(kaynak).value_counts()
    log("A7 kaynak: " + ", ".join(f"{k}={v:,} (%{v/n*100:.1f})" for k, v in vc.items()))
    return b


def stage_gosterge(cfg: dict) -> None:
    t0 = time.time()
    out = ROOT / cfg["cikti"]
    g = cfg["gostergeler"]
    s = cfg["siniflar"]
    if not out.exists():
        raise SystemExit("Once --stage ham calistirin.")

    meta = pyogrio.read_dataframe(out, layer="_meta", read_geometry=False).set_index("anahtar")["deger"]
    cur = {"ham_serit_genisligi": str(g["B1"]["serit_genisligi_m"]), "ham_kaldirim_orani": str(g["B1"]["kaldirim_orani"]),
           "ham_serit_eksik": str(g["B1"]["serit_eksik"])}
    if any(meta.get(k) != v for k, v in cur.items()):
        log("UYARI: B1 parametreleri ham asamadakinden farkli; A5 (cekme) tutarsiz kalir -> --stage ham calistirin.")

    # Mahalle (C4)
    mh = gpd.read_file(out, layer="mahalle")
    mh["C4_oto_hane"] = _c4(mh, g)
    mh["C4"] = likert(mh["C4_oto_hane"], g["C4"]["esik"], g["C4"]["ters"])
    mh.to_file(out, layer="mahalle", driver="GPKG", engine="pyogrio")

    # Bina
    b = gpd.read_file(out, layer="bina_ham")
    log(f"bina: {len(b):,}")
    k, sf, kay = _a1(b, cfg)
    b["A1_kategori"], b["A1"], b["A1_kaynak"] = k, sf, kay
    b["A2"] = likert(b["taks_grid"], g["A2"]["esik"], g["A2"]["ters"])
    b["A3"] = likert(b["kat_ust"], g["A3"]["esik"], g["A3"]["ters"])
    near, touch = b["komsu_yakin_n"].values, b["komsu_bitisik_n"].values
    b["A4"] = np.where(near == 0, 4.0, np.where(touch >= near * 0.5, 1.0, np.where(touch > 0, 2.0, 3.0)))
    b["A5"] = likert(b["cekme_m"], g["A5"]["esik"], g["A5"]["ters"])
    b = a7_kademeli(b, cfg)
    b["C1_nufus"] = b["nufus_konut"] if g["C1"]["yontem"] == "konut_birimi" else b["nufus_tum_bb"]
    b["C1"] = likert(b["C1_nufus"], g["C1"]["esik"], g["C1"]["ters"])
    b["C4_oto_hane"] = _c4(b, g)
    b["C4"] = likert(b["C4_oto_hane"], g["C4"]["esik"], g["C4"]["ters"])
    c5 = b["toplanma_ag_m"] if g["C5"]["olcut"] == "ag" else b["toplanma_oklid_m"]
    c5 = c5.fillna(b["toplanma_oklid_m"] * 1.3) if g["C5"]["olcut"] == "ag" else c5   # aga ulasilamayanlar: oklid x 1,3
    b["C5_mesafe_m"] = c5
    b["C5"] = likert(c5, g["C5"]["esik"], g["C5"]["ters"])
    b["C6"] = likert(b["toplanma_m2_kisi"], g["C6"]["esik"], g["C6"]["ters"])
    b["C7_mesafe_m"] = _tehlike_min(b, g["C7"]["kaynaklar"])
    b["C7"] = likert(b["C7_mesafe_m"], g["C7"]["esik"], g["C7"]["ters"])
    b.to_file(out, layer="bina", driver="GPKG", engine="pyogrio")

    # Yol
    r = gpd.read_file(out, layer="yol_ham")
    log(f"yol: {len(r):,}")
    w, imp, kald = yol_genislik(r, g)
    r["yol_genislik_m"], r["serit_imputed"], r["kaldirim_m"] = w.values, imp.values, kald.values
    r["B1"] = likert(r["yol_genislik_m"], g["B1"]["esik"], g["B1"]["ters"])
    b2 = np.where(r["kaldirim_m"] <= 0, g["B2"]["yok_sinif"], np.digitize(r["kaldirim_m"], g["B2"]["esik"]) + 2).astype(float)
    r["B2"] = b2
    r["B3"] = r["yoltip"].map({k_: v for k_, v in s["b3_yoltip_sinif"].items() if k_ != "durum"}).astype(float)
    r["B4"] = likert(r["uzunluk_m"], g["B4"]["esik"], g["B4"]["ters"])
    egim = pd.to_numeric(r[f"diri_{g['B5']['olcut']}"], errors="coerce").abs()
    r["egim_pct"] = egim
    r["B5"] = likert(egim, g["B5"]["esik"], g["B5"]["ters"])
    r["B6"] = r["diri_pavement"].map({k_: v for k_, v in s["b6_kaplama_sinif"].items() if k_ != "durum"}).astype(float)
    r["B9"] = np.where(s["b9_yontem"] == "cikmaz", np.where(r["cikmaz_ucu_n"] > 0, 1.0, 5.0), np.nan)
    r["C4_oto_hane"] = _c4(r, g)
    r["C4"] = likert(r["C4_oto_hane"], g["C4"]["esik"], g["C4"]["ters"])
    r["C7_mesafe_m"] = _tehlike_min(r, g["C7"]["kaynaklar"])
    r["C7"] = likert(r["C7_mesafe_m"], g["C7"]["esik"], g["C7"]["ters"])
    r.to_file(out, layer="yol", driver="GPKG", engine="pyogrio")

    # Kolon + doluluk raporu
    rows = []
    for name, df in [("bina", b), ("yol", r)]:
        for c in [c for c in df.columns if c != "geometry"]:
            rows.append((name, c, str(df[c].dtype), round(df[c].notna().mean() * 100, 1)))
    rep = ["# Konak GPKG — Kolon ve doluluk raporu", "",
           f"Surum: {cfg['surum']}  |  Uretim: {datetime.now():%Y-%m-%d %H:%M}", ""]
    for lay in ("bina", "yol"):
        rep += [f"## {lay}", "", "| Kolon | Tip | Dolu % |", "|---|---|---|"]
        rep += [f"| {c} | {t} | {p} |" for n, c, t, p in rows if n == lay]
        rep.append("")
    (out.parent / "KOLONLAR.md").write_text("\n".join(rep), encoding="utf-8")

    log("Sinif dagilimi (1=en kirilgan .. 5=en direncli):")
    for lay, df, cols in [("bina", b, ["A1", "A2", "A3", "A4", "A5", "A7", "C1", "C4", "C5", "C6", "C7"]),
                          ("yol", r, ["B1", "B2", "B3", "B4", "B5", "B6", "B9", "C4", "C7"])]:
        for c in cols:
            vc = df[c].value_counts(dropna=False).sort_index()
            log(f"  {lay}.{c}: " + ", ".join(f"{'NaN' if pd.isna(i) else int(i)}={n}" for i, n in vc.items()))
    log(f"GOSTERGE tamam ({time.time()-t0:.0f} sn)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ham", "gosterge", "all"], default="all")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    a = ap.parse_args()
    cfg = load_cfg(Path(a.config))
    if a.stage in ("ham", "all"):
        stage_ham(cfg)
    if a.stage in ("gosterge", "all"):
        stage_gosterge(cfg)


if __name__ == "__main__":
    main()
