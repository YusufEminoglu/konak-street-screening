"""Task W4 (rev2) -- Fetch and deduplicate hospitals and fire stations from Overpass API.

Queries the public OpenStreetMap Overpass API for all nodes, ways, and relations
(``nwr``) tagged ``amenity=hospital``, ``healthcare=hospital``, or
``amenity=fire_station`` within the Konak district + 3 km buffer bounding box,
caches the raw Overpass response under ``outputs/rev2/w4_overpass_raw.json``,
filters strictly to the Konak + 3 km buffer polygon (EPSG:5253), deduplicates
same-name facilities within 150 m (preferring relation > way > node, or richer
tags), and writes ``outputs/rev2/w4_facilities.gpkg`` plus a summary JSON
``outputs/rev2/w4_facilities_summary.json``.

Run with::

    D:\\TubitakDeprem\\.venv\\Scripts\\python.exe scripts/rev2/w4_fetch_facilities.py

Use ``--force-fetch`` to bypass an existing raw Overpass cache.
If Overpass fails after 2 tries, the script exits with a non-zero status and
never invents facilities.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import requests

# Add P\scripts to sys.path so p03_common imports cleanly.
SCRIPT_DIR = Path(__file__).resolve().parent
P_SCRIPTS = SCRIPT_DIR.parent
if str(P_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(P_SCRIPTS))

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

import p03_common as common

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
OUT_REV2 = common.OUT / "rev2"
RAW_CACHE_JSON = OUT_REV2 / "w4_overpass_raw.json"
FACILITIES_GPKG = OUT_REV2 / "w4_facilities.gpkg"
FACILITIES_SUMMARY_JSON = OUT_REV2 / "w4_facilities_summary.json"

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "UrbanDisasterAccessibilityResearch/1.0"
OVERPASS_TIMEOUT_S = 60
MAX_TRIES = 2
RETRY_WAIT_S = 20.0

BUFFER_M = 3000.0
BBOX_PAD_DEG = 0.002
DEDUP_DIST_M = 150.0

# Turkish-aware normalization for facility name deduplication.
_NORM_TRANS = str.maketrans({
    "ı": "i", "ş": "s", "ğ": "g", "ü": "u", "ö": "o", "ç": "c",
})

# Non-hospital OSM tags that should never be kept as hospitals.
_EXCLUDE_AMENITIES = {"clinic", "pharmacy", "doctors", "dentist", "veterinary"}
_EXCLUDE_HEALTHCARE = {"clinic", "pharmacy", "doctor", "dentist", "laboratory", "psychotherapist"}


def normalize_facility_name(name: Any) -> str:
    """Fold Turkish letters, lowercase, strip punctuation and extra spaces."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    s = str(name).lower().replace("\u0307", "").translate(_NORM_TRANS)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def build_konak_and_buffer_polygons() -> tuple[Any, Any, tuple[float, float, float, float], str]:
    """Return (konak_poly, buffer_poly, query_bbox_swne_wgs84, crs_str)."""
    _, _, mahalle, _ = common.load_district()
    crs = mahalle.crs
    konak_poly = mahalle.geometry.union_all()
    buf_poly = konak_poly.buffer(BUFFER_M)

    buf_wgs84 = gpd.GeoSeries([buf_poly], crs=crs).to_crs(epsg=4326)
    minx, miny, maxx, maxy = [float(v) for v in buf_wgs84.total_bounds]
    south = round(miny - BBOX_PAD_DEG, 6)
    west = round(minx - BBOX_PAD_DEG, 6)
    north = round(maxy + BBOX_PAD_DEG, 6)
    east = round(maxx + BBOX_PAD_DEG, 6)
    return konak_poly, buf_poly, (south, west, north, east), str(crs)


def build_overpass_query(bbox_swne: tuple[float, float, float, float]) -> str:
    south, west, north, east = bbox_swne
    bbox_str = f"{south},{west},{north},{east}"
    return (
        f"[out:json][timeout:{OVERPASS_TIMEOUT_S}];\n"
        "(\n"
        f'  nwr["amenity"="hospital"]({bbox_str});\n'
        f'  nwr["healthcare"="hospital"]({bbox_str});\n'
        f'  nwr["amenity"="fire_station"]({bbox_str});\n'
        ");\n"
        "out center;\n"
    )


def fetch_overpass(query: str) -> dict[str, Any]:
    """Fetch Overpass JSON with up to MAX_TRIES attempts; raise RuntimeError on failure."""
    last_err: Exception | None = None
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    }
    for attempt in range(1, MAX_TRIES + 1):
        try:
            print(f"  Overpass request attempt {attempt}/{MAX_TRIES} (timeout={OVERPASS_TIMEOUT_S}s) ...")
            resp = requests.post(
                OVERPASS_URL,
                data={"data": query},
                headers=headers,
                timeout=(20, OVERPASS_TIMEOUT_S + 15),
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Overpass HTTP status {resp.status_code}: {resp.text[:200]}")
            payload = resp.json()
            if "elements" not in payload:
                raise RuntimeError("Overpass JSON missing 'elements' key")
            print(f"  Overpass returned {len(payload['elements'])} raw elements.")
            return payload
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_err = exc
            print(f"  Overpass attempt {attempt} failed: {exc}", file=sys.stderr)
            if attempt < MAX_TRIES:
                time.sleep(RETRY_WAIT_S)
    raise RuntimeError(f"Overpass API failed after {MAX_TRIES} tries: {last_err}")


def parse_overpass_elements(
    payload: dict[str, Any],
    konak_poly: Any,
    buf_poly: Any,
    crs_str: str,
    bbox_swne: tuple[float, float, float, float],
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Parse raw Overpass elements into projected points, classify, filter, and deduplicate."""
    records: list[dict[str, Any]] = []
    skipped_no_coord = 0
    skipped_excluded_tag = 0
    skipped_outside_buf = 0

    for el in payload.get("elements", []):
        osm_type = str(el.get("type", ""))
        osm_id = int(el.get("id", -1))
        tags = el.get("tags") or {}

        if osm_type == "node":
            lat, lon = el.get("lat"), el.get("lon")
        else:
            center = el.get("center") or {}
            lat, lon = center.get("lat"), center.get("lon")

        if lat is None or lon is None:
            skipped_no_coord += 1
            continue

        amenity = str(tags.get("amenity", "") or "").strip().lower()
        healthcare = str(tags.get("healthcare", "") or "").strip().lower()
        emergency = str(tags.get("emergency", "") or "").strip().lower()
        name = str(tags.get("name", "") or tags.get("official_name", "") or tags.get("alt_name", "") or "").strip()

        # Classify strictly: fire_station OR hospital (never clinics/pharmacies).
        if amenity == "fire_station":
            ftype = "fire_station"
        elif (amenity == "hospital" or healthcare == "hospital") and (
            amenity not in _EXCLUDE_AMENITIES and healthcare not in _EXCLUDE_HEALTHCARE
        ):
            ftype = "hospital"
        else:
            skipped_excluded_tag += 1
            continue

        emergency_yes = 1 if emergency == "yes" else 0
        # Geometry priority for deduplication: relation (2) > way (1) > node (0)
        geom_rank = {"relation": 2, "way": 1, "node": 0}.get(osm_type, 0)

        records.append({
            "facility_type": ftype,
            "osm_type": osm_type,
            "osm_id": osm_id,
            "osm_uid": f"{osm_type}/{osm_id}",
            "name": name,
            "name_norm": normalize_facility_name(name),
            "amenity": amenity,
            "healthcare": healthcare,
            "emergency": emergency,
            "emergency_yes": emergency_yes,
            "operator": str(tags.get("operator", "") or "").strip(),
            "lon": float(lon),
            "lat": float(lat),
            "geom_rank": geom_rank,
            "n_tags": len(tags),
            "source": "OSM Overpass API (nwr out center)",
            "query_bbox_wgs84": f"{bbox_swne[0]},{bbox_swne[1]},{bbox_swne[2]},{bbox_swne[3]}",
        })

    if not records:
        raise RuntimeError("No hospital or fire_station records parsed from Overpass response.")

    raw_df = pd.DataFrame(records)
    raw_gdf = gpd.GeoDataFrame(
        raw_df,
        geometry=[Point(xy) for xy in zip(raw_df["lon"], raw_df["lat"])],
        crs="EPSG:4326",
    ).to_crs(crs_str)

    # Distance to Konak polygon (0.0 if inside Konak) and strict 3 km buffer filter.
    raw_gdf["in_konak"] = raw_gdf.geometry.within(konak_poly).astype(int)
    raw_gdf["dist_to_konak_m"] = raw_gdf.geometry.distance(konak_poly).astype(float)
    in_buf = raw_gdf["dist_to_konak_m"] <= BUFFER_M + 1e-6
    skipped_outside_buf = int((~in_buf).sum())
    buf_gdf = raw_gdf[in_buf].copy().reset_index(drop=True)

    # Deduplicate same facility_type + same normalized non-empty name within 150 m.
    # Deterministic priority: emergency_yes desc, geom_rank desc (relation>way>node),
    # n_tags desc, osm_id asc.
    buf_gdf = buf_gdf.sort_values(
        by=["facility_type", "emergency_yes", "geom_rank", "n_tags", "osm_id"],
        ascending=[True, False, False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    keep_mask = np.ones(len(buf_gdf), dtype=bool)
    merged_records: list[dict[str, Any]] = []
    coords = np.column_stack([buf_gdf.geometry.x.to_numpy(), buf_gdf.geometry.y.to_numpy()])
    ftypes = buf_gdf["facility_type"].to_numpy()
    norms = buf_gdf["name_norm"].to_numpy()
    uids = buf_gdf["osm_uid"].to_numpy()
    names = buf_gdf["name"].to_numpy()

    for i in range(len(buf_gdf)):
        if not keep_mask[i]:
            continue
        if not norms[i]:
            continue
        for j in range(i + 1, len(buf_gdf)):
            if not keep_mask[j]:
                continue
            if ftypes[j] != ftypes[i]:
                continue
            if norms[j] != norms[i]:
                continue
            dist = float(np.hypot(coords[i, 0] - coords[j, 0], coords[i, 1] - coords[j, 1]))
            if dist <= DEDUP_DIST_M:
                keep_mask[j] = False
                # Propagate emergency_yes if duplicate carried it.
                if int(buf_gdf.loc[j, "emergency_yes"]) == 1:
                    buf_gdf.loc[i, "emergency_yes"] = 1
                merged_records.append({
                    "facility_type": str(ftypes[i]),
                    "kept_uid": str(uids[i]),
                    "dropped_uid": str(uids[j]),
                    "name": str(names[i]),
                    "dist_m": round(dist, 2),
                })

    dedup_gdf = buf_gdf[keep_mask].copy()
    dedup_gdf = dedup_gdf.sort_values(
        by=["facility_type", "in_konak", "dist_to_konak_m", "name", "osm_id"],
        ascending=[True, False, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    # Drop internal helper columns before export; keep clean source/audit fields.
    dedup_gdf["dist_to_konak_m"] = dedup_gdf["dist_to_konak_m"].round(2)
    export_cols = [
        "facility_type", "osm_type", "osm_id", "osm_uid", "name", "name_norm",
        "amenity", "healthcare", "emergency", "emergency_yes", "operator",
        "in_konak", "dist_to_konak_m", "lon", "lat", "source", "query_bbox_wgs84",
        "geometry",
    ]
    dedup_gdf = dedup_gdf[export_cols]

    def _summarize_type(ft: str) -> dict[str, Any]:
        sub = dedup_gdf[dedup_gdf["facility_type"] == ft]
        sub_k = sub[sub["in_konak"] == 1]
        sub_b = sub[sub["in_konak"] == 0]
        return {
            "total": int(len(sub)),
            "in_konak": int(len(sub_k)),
            "in_buffer_3km": int(len(sub_b)),
            "emergency_yes_count": int((sub["emergency_yes"] == 1).sum()),
            "unnamed_count": int((sub["name"] == "").sum()),
            "names_in_konak": [
                {
                    "name": r["name"] if r["name"] else f"(unnamed {r['osm_uid']})",
                    "osm_uid": r["osm_uid"],
                    "emergency_yes": int(r["emergency_yes"]),
                    "dist_to_konak_m": float(r["dist_to_konak_m"]),
                }
                for _, r in sub_k.iterrows()
            ],
            "names_in_buffer_3km": [
                {
                    "name": r["name"] if r["name"] else f"(unnamed {r['osm_uid']})",
                    "osm_uid": r["osm_uid"],
                    "emergency_yes": int(r["emergency_yes"]),
                    "dist_to_konak_m": float(r["dist_to_konak_m"]),
                }
                for _, r in sub_b.iterrows()
            ],
        }

    summary = {
        "overpass_url": OVERPASS_URL,
        "buffer_m": BUFFER_M,
        "dedup_dist_m": DEDUP_DIST_M,
        "query_bbox_swne_wgs84": list(bbox_swne),
        "raw_elements_total": int(len(payload.get("elements", []))),
        "skipped_no_coord": skipped_no_coord,
        "skipped_excluded_tag": skipped_excluded_tag,
        "skipped_outside_3km_buffer": skipped_outside_buf,
        "before_dedup_in_buffer": int(len(buf_gdf)),
        "duplicates_removed": int(len(merged_records)),
        "duplicate_pairs": merged_records,
        "after_dedup_total": int(len(dedup_gdf)),
        "hospital": _summarize_type("hospital"),
        "fire_station": _summarize_type("fire_station"),
    }
    return dedup_gdf, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch OSM hospitals and fire stations for Konak + 3 km buffer.")
    parser.add_argument("--force-fetch", action="store_true", help="Re-query Overpass even if cache exists.")
    args = parser.parse_args()

    OUT_REV2.mkdir(parents=True, exist_ok=True)
    print("=== Task W4 (rev2) -- Fetch OSM facilities (Konak + 3 km buffer) ===")

    konak_poly, buf_poly, bbox_swne, crs_str = build_konak_and_buffer_polygons()
    query = build_overpass_query(bbox_swne)
    print(f"  Query bbox (S,W,N,E WGS84): {bbox_swne}")

    if RAW_CACHE_JSON.exists() and not args.force_fetch:
        print(f"  Using cached Overpass response: {RAW_CACHE_JSON}")
        payload = json.loads(RAW_CACHE_JSON.read_text(encoding="utf-8"))
    else:
        payload = fetch_overpass(query)
        RAW_CACHE_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Cached raw Overpass response: {RAW_CACHE_JSON}")

    dedup_gdf, summary = parse_overpass_elements(payload, konak_poly, buf_poly, crs_str, bbox_swne)
    dedup_gdf.to_file(FACILITIES_GPKG, layer="facilities", driver="GPKG")
    common.write_json(summary, FACILITIES_SUMMARY_JSON)

    print(f"  Wrote: {FACILITIES_GPKG} ({len(dedup_gdf)} features)")
    print(f"  Wrote: {FACILITIES_SUMMARY_JSON}")
    for ft in ("hospital", "fire_station"):
        s = summary[ft]
        print(
            f"  [{ft}] total={s['total']} (Konak={s['in_konak']}, 3km buffer={s['in_buffer_3km']}, "
            f"emergency=yes: {s['emergency_yes_count']}, unnamed={s['unnamed_count']})"
        )
        for item in s["names_in_konak"]:
            em = " [emergency=yes]" if item["emergency_yes"] else ""
            print(f"    Konak : {item['name']} ({item['osm_uid']}){em}")
        for item in s["names_in_buffer_3km"]:
            em = " [emergency=yes]" if item["emergency_yes"] else ""
            print(f"    Buffer: {item['name']} ({item['osm_uid']}, {item['dist_to_konak_m']:.0f} m){em}")
    if summary["duplicate_pairs"]:
        print(f"  Deduplicated ({len(summary['duplicate_pairs'])} pairs within {DEDUP_DIST_M:.0f} m):")
        for dp in summary["duplicate_pairs"]:
            print(f"    {dp['facility_type']}: kept {dp['kept_uid']}, dropped {dp['dropped_uid']} ({dp['name']}, {dp['dist_m']} m)")


if __name__ == "__main__":
    main()
