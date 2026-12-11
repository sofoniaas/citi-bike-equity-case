# tract_station_proximity.py
# STEP 4 ONLY: measure each census tract's straight-line proximity to Citi Bike stations.
#   Main run:          2,341 installed NYC stations (GBFS, Oct 1, 2026)
#   Sensitivity check: stations renting at the snapshot
# These are GEOGRAPHIC PROXIMITY measures, not walking access.
# No need scores, low-income breakdowns, or site selection here.

from pathlib import Path

import pandas as pd
import geopandas as gpd

# --- Folder setup ---
PROJECT = Path(__file__).resolve().parent.parent      # the citibike-case folder
PROCESSED = PROJECT / "data" / "processed"
OUT = PROJECT / "outputs"
OUT.mkdir(exist_ok=True)

TRACT_FILE = PROCESSED / "nyc_tracts_acs2024.gpkg"
STATION_FILE = PROCESSED / "stations_nyc_20261001.gpkg"

CRS = "EPSG:2263"              # NY State Plane, units = US feet
RADIUS_FT = 400 * 3.28084      # 400 meters in feet (about 1,312 ft)

METHOD_NOTES = """STEP 4 METHOD NOTES
- Stations: GBFS roster, Oct 1, 2026 (~3:04-3:09 PM ET), NYC only (official borough boundaries).
- Main run uses stations with is_installed == 1. Sensitivity run uses is_renting == 1.
- Proximity = 400 m STRAIGHT-LINE distance from a station. This is geographic proximity,
  NOT walking access. Street-network walksheds will be smaller, especially in
  outer-borough street layouts.
- 'Share of tract area within 400 m' is a share of LAND AREA, not of residents.
- 'Estimated residents within 400 m' ASSUMES residents are spread uniformly across each
  tract (population x area share). This is an assumption, not a measured count. It is
  least reliable in tracts with large parks, cemeteries, rail yards or industrial land.
- Tract boundaries are NYC DCP 2020 tracts clipped to the shoreline, so circles over
  water or New Jersey add no area.
- Population: ACS 2020-2024 5-year estimate (B01003), which has a margin of error.
"""


def dissolve(geoseries):
    """Merge overlapping shapes into one (works on old and new GeoPandas)."""
    return geoseries.union_all() if hasattr(geoseries, "union_all") else geoseries.unary_union


# ======================================================================
# 1. Load tracts and stations
# ======================================================================
tracts = gpd.read_file(TRACT_FILE).to_crs(CRS)
tracts = tracts[["GEOID", "borough", "B01003_001E", "geometry"]].rename(
    columns={"B01003_001E": "population"})
tracts["tract_area_sqft"] = tracts.area
print(f"Tracts: {len(tracts)}  (with residents: {(tracts['population'] > 0).sum()})")

stations = gpd.read_file(STATION_FILE).to_crs(CRS)
is_installed = stations["is_installed"] == 1
is_renting = stations["is_renting"] == 1
print(f"NYC stations in file: {len(stations)}")
print(f"  installed: {is_installed.sum()}")
print(f"  renting at snapshot: {is_renting.sum()}")
print(f"  renting but NOT installed: {(is_renting & ~is_installed).sum()}   (expected 0)")
print(f"  installed but NOT renting: {(is_installed & ~is_renting).sum()}")

SCENARIOS = {
    "installed": stations[is_installed],
    "renting": stations[is_renting],
}


# ======================================================================
# 2. Proximity measures for one station list
# ======================================================================
def proximity(st, tag):
    out = pd.DataFrame({"GEOID": tracts["GEOID"]})

    # (a) Area of each tract within 400 m straight-line of any station.
    # Circles are merged first so overlapping circles are not double-counted.
    merged = dissolve(st.buffer(RADIUS_FT))
    parts = gpd.GeoDataFrame(geometry=[merged], crs=CRS).explode(index_parts=False)
    pieces = gpd.overlay(tracts[["GEOID", "geometry"]], parts, how="intersection")
    covered = pieces.assign(a=pieces.area).groupby("GEOID")["a"].sum()
    out[f"area_within_400m_sqft_{tag}"] = out["GEOID"].map(covered).fillna(0.0)

    # (b) Number of stations located inside each tract
    inside = gpd.sjoin(st[["geometry"]], tracts[["GEOID", "geometry"]], predicate="intersects")
    out[f"stations_in_tract_{tag}"] = (
        out["GEOID"].map(inside.groupby("GEOID").size()).fillna(0).astype(int))

    # (c) Straight-line distance from the tract edge to the nearest station (0 if inside)
    near = gpd.sjoin_nearest(tracts[["GEOID", "geometry"]], st[["geometry"]], distance_col="d")
    out[f"nearest_station_ft_{tag}"] = out["GEOID"].map(near.groupby("GEOID")["d"].min())
    return out


results = tracts.drop(columns="geometry").copy()
for tag, st in SCENARIOS.items():
    print(f"\nMeasuring proximity: {tag} ({len(st)} stations)...")
    results = results.merge(proximity(st, tag), on="GEOID", how="left")
    share = (results[f"area_within_400m_sqft_{tag}"] / results["tract_area_sqft"]).clip(0, 1)
    results[f"share_tract_area_within_400m_{tag}"] = share
    # ASSUMPTION: residents spread uniformly across the tract
    results[f"est_residents_within_400m_uniform_{tag}"] = share * results["population"]

# ======================================================================
# 3. Summary tables (citywide and by borough)
# ======================================================================
def summarize(df, scope):
    res = df[df["population"] > 0]
    row = {"scope": scope, "tracts": len(df), "tracts_with_residents": len(res),
           "population": res["population"].sum()}
    for tag in SCENARIOS:
        share = res[f"share_tract_area_within_400m_{tag}"]
        row[f"res_tracts_no_area_within_400m_{tag}"] = int((share == 0).sum())
        row[f"res_tracts_with_station_inside_{tag}"] = int((res[f"stations_in_tract_{tag}"] > 0).sum())
        est = res[f"est_residents_within_400m_uniform_{tag}"].sum()
        row[f"est_residents_within_400m_uniform_{tag}"] = round(est)
        row[f"est_share_residents_within_400m_uniform_{tag}"] = round(est / row["population"], 4)
    return row


summary = pd.DataFrame(
    [summarize(results, "NYC")] +
    [summarize(g, b) for b, g in results.groupby("borough")])

# ======================================================================
# 4. Sensitivity check: tracts whose result changes between the two runs
# ======================================================================
results["share_change_renting_minus_installed"] = (
    results["share_tract_area_within_400m_renting"] - results["share_tract_area_within_400m_installed"])
changed = results[results["share_change_renting_minus_installed"].abs() > 0.001].copy()
changed = changed[["GEOID", "borough", "population",
                   "share_tract_area_within_400m_installed", "share_tract_area_within_400m_renting",
                   "share_change_renting_minus_installed"]]

# ======================================================================
# 5. Save and print
# ======================================================================
tract_csv = OUT / "tract_station_proximity.csv"
results.to_csv(tract_csv, index=False)

tract_gpkg = PROCESSED / "tract_station_proximity.gpkg"
tracts[["GEOID", "geometry"]].merge(results, on="GEOID").to_file(tract_gpkg, driver="GPKG")

summary_csv = OUT / "proximity_summary.csv"
summary.to_csv(summary_csv, index=False)

sens_csv = OUT / "proximity_sensitivity_changes.csv"
changed.to_csv(sens_csv, index=False)

notes_txt = OUT / "step4_method_notes.txt"
notes_txt.write_text(METHOD_NOTES)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
print("\nSUMMARY (estimated residents assume uniform spread within each tract):")
print(summary.T.to_string(header=False))
print(f"\nSensitivity: tracts whose area share changes by more than 0.1 point: {len(changed)}")

print("\nSaved:")
for p in [tract_csv, tract_gpkg, summary_csv, sens_csv, notes_txt]:
    print(f"  {p}")