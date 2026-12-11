# join_stations_tracts.py
# STEP 3 ONLY: connect the Oct 1, 2026 GBFS station roster to the ACS tract map.
#   - joins station_information and station_status on GBFS station_id
#   - identifies NYC stations using official NYC borough boundaries
#   - assigns each NYC station to a census tract with a spatial join
#   - audits every unmatched or boundary case instead of dropping it silently
# No 400 m proximity, coverage, need scores, or site selection here.

from pathlib import Path
import json

import pandas as pd
import geopandas as gpd

# --- Folder setup ---
PROJECT = Path(__file__).resolve().parent.parent      # the citibike-case folder
EXTERNAL = PROJECT / "data" / "external"
PROCESSED = PROJECT / "data" / "processed"
GBFS_DIR = PROJECT / "data" / "gbfs" / "2026-10-01"
OUT = PROJECT / "outputs"
PROCESSED.mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)

INFO_FILE = GBFS_DIR / "station_information.json"
STATUS_FILE = GBFS_DIR / "station_status.json"
BORO_FILE = EXTERNAL / "nyc_borough_boundaries.geojson"
TRACT_FILE = PROCESSED / "nyc_tracts_acs2024.gpkg"

# Distances are measured in NY State Plane (Long Island), units = US feet
WORK_CRS = "EPSG:2263"
# A point outside every polygon but within this distance (about 50 m) is treated as a
# shoreline/pier edge case: it is assigned to the nearest polygon AND flagged for review.
TOLERANCE_FT = 164

audit_rows = []


def log(check, value, note=""):
    """Print a check and keep it for the audit file."""
    audit_rows.append({"check": check, "value": value, "note": note})
    print(f"{check}: {value}" + (f"   ({note})" if note else ""))


# Stop early with a clear message if an input file is missing
for path in [INFO_FILE, STATUS_FILE, BORO_FILE, TRACT_FILE]:
    if not path.exists():
        raise SystemExit(f"Missing input file: {path}")

# ======================================================================
# 1. Load and join the two GBFS files on station_id
# ======================================================================
with open(INFO_FILE) as f:
    info_json = json.load(f)
with open(STATUS_FILE) as f:
    status_json = json.load(f)

# Snapshot times (GBFS last_updated is seconds since 1970, UTC)
for label, js in [("station_information", info_json), ("station_status", status_json)]:
    ts = pd.to_datetime(js["last_updated"], unit="s", utc=True).tz_convert("America/New_York")
    log(f"{label} snapshot time (ET)", ts.strftime("%Y-%m-%d %H:%M:%S"))

info = pd.DataFrame(info_json["data"]["stations"])
status = pd.DataFrame(status_json["data"]["stations"])

# Keep only the fields we need (skip any a feed does not include)
info_cols = ["station_id", "short_name", "name", "lat", "lon", "capacity", "region_id"]
status_cols = ["station_id", "is_installed", "is_renting", "is_returning",
               "num_bikes_available", "num_ebikes_available", "num_bikes_disabled",
               "num_docks_available", "num_docks_disabled", "last_reported"]
info = info[[c for c in info_cols if c in info.columns]].copy()
status = status[[c for c in status_cols if c in status.columns]].copy()
info["station_id"] = info["station_id"].astype(str)
status["station_id"] = status["station_id"].astype(str)

log("station_information rows", len(info))
log("station_status rows", len(status))
log("Duplicate station_id in information", int(info["station_id"].duplicated().sum()))
log("Duplicate station_id in status", int(status["station_id"].duplicated().sum()))

# Outer join so stations present in only one file are kept and reported
stations = info.merge(status, on="station_id", how="outer", indicator="feed_match")
stations["feed_match"] = stations["feed_match"].map(
    {"both": "both", "left_only": "information_only", "right_only": "status_only"})
log("Stations in both feeds", int((stations["feed_match"] == "both").sum()))
log("Stations in information only", int((stations["feed_match"] == "information_only").sum()),
    "no status: availability unknown")
log("Stations in status only", int((stations["feed_match"] == "status_only").sum()),
    "no coordinates: cannot be mapped")

# last_reported -> readable time; very old values are placeholders, not real reports
stations["last_reported_et"] = (
    pd.to_datetime(stations["last_reported"], unit="s", utc=True, errors="coerce")
    .dt.tz_convert("America/New_York")
)
stations["last_reported_placeholder"] = stations["last_reported_et"] < pd.Timestamp(
    "2020-01-01", tz="America/New_York")

# Coordinates must be numeric
stations["lat"] = pd.to_numeric(stations["lat"], errors="coerce")
stations["lon"] = pd.to_numeric(stations["lon"], errors="coerce")
has_xy = stations["lat"].notna() & stations["lon"].notna()
log("Stations without usable coordinates", int((~has_xy).sum()))

# Points: GBFS coordinates are WGS84 lat/lon (EPSG:4326); reproject to feet for distances
pts = gpd.GeoDataFrame(
    stations.loc[has_xy, ["station_id"]].copy(),
    geometry=gpd.points_from_xy(stations.loc[has_xy, "lon"], stations.loc[has_xy, "lat"]),
    crs="EPSG:4326",
).to_crs(WORK_CRS)


# ======================================================================
# Helper: assign each point to a polygon layer, auditing every edge case
# ======================================================================
def assign(points, polys, key, prefix):
    """
    Returns one row per station_id with:
      {prefix}            assigned value (None if outside tolerance)
      {prefix}_method     inside | on_boundary | nearest_within_tolerance | outside
      {prefix}_candidates all polygons the point touches (only filled on boundaries)
      {prefix}_dist_ft    0 when inside; distance to nearest polygon otherwise
    """
    result = points[["station_id"]].copy()
    hits = gpd.sjoin(points[["station_id", "geometry"]], polys[[key, "geometry"]],
                     how="inner", predicate="intersects")
    n_hits = hits.groupby("station_id")[key].nunique()
    cand = hits.groupby("station_id")[key].agg(lambda s: ";".join(sorted(set(map(str, s)))))

    result["n"] = result["station_id"].map(n_hits).fillna(0).astype(int)
    result[f"{prefix}_candidates"] = result["station_id"].map(cand)
    # Boundary rule: a point touching 2+ polygons gets the first ID in sorted order, flagged
    result[prefix] = result[f"{prefix}_candidates"].str.split(";").str[0]
    result[f"{prefix}_method"] = "inside"
    result.loc[result["n"] > 1, f"{prefix}_method"] = "on_boundary"
    result[f"{prefix}_dist_ft"] = 0.0
    result.loc[result["n"] <= 1, f"{prefix}_candidates"] = None   # only keep for boundaries

    missing = result["n"] == 0
    if missing.any():
        missing_ids = result.loc[missing, "station_id"]
        near = gpd.sjoin_nearest(points.loc[points["station_id"].isin(missing_ids),
                                            ["station_id", "geometry"]],
                                 polys[[key, "geometry"]], how="left", distance_col="dist_ft")
        near = near.drop_duplicates("station_id").set_index("station_id")
        result.loc[missing, f"{prefix}_dist_ft"] = missing_ids.map(near["dist_ft"])
        close = missing & (result[f"{prefix}_dist_ft"] <= TOLERANCE_FT)
        result.loc[close, prefix] = result.loc[close, "station_id"].map(near[key]).astype(str)
        result.loc[close, f"{prefix}_method"] = "nearest_within_tolerance"
        far = missing & (result[f"{prefix}_dist_ft"] > TOLERANCE_FT)
        result.loc[far, prefix] = None
        result.loc[far, f"{prefix}_method"] = "outside"
    return result.drop(columns="n")


# ======================================================================
# 2. Borough assignment with official boundaries (removes New Jersey)
# ======================================================================
boros = gpd.read_file(BORO_FILE).to_crs(WORK_CRS)
name_col = next((c for c in boros.columns if "boro" in c.lower() and "name" in c.lower()), None)
if name_col is None:
    print("No borough-name column found. Borough file columns are:", list(boros.columns))
    raise SystemExit("Send me this column list so we can pick the right field.")
log("Borough polygons loaded", len(boros), f"name column: {name_col}")

boro_result = assign(pts, boros, name_col, "borough")
for method, n in boro_result["borough_method"].value_counts().items():
    log(f"Borough assignment: {method}", int(n))

# Secondary cross-check only (not used to decide): GBFS region_id vs boundary result
if "region_id" in stations.columns:
    xcheck = boro_result.merge(stations[["station_id", "region_id"]], on="station_id")
    print("\nCross-check, borough method by GBFS region_id (for review only):")
    print(pd.crosstab(xcheck["borough_method"], xcheck["region_id"].fillna("none")))
    print()

# ======================================================================
# 3. Tract assignment for stations inside NYC
# ======================================================================
tracts = gpd.read_file(TRACT_FILE)[["GEOID", "borough", "geometry"]].to_crs(WORK_CRS)
tracts = tracts.rename(columns={"borough": "tract_borough_acs"})

nyc_ids = boro_result.loc[boro_result["borough_method"] != "outside", "station_id"]
nyc_pts = pts[pts["station_id"].isin(nyc_ids)]
tract_result = assign(nyc_pts, tracts, "GEOID", "tract")
tract_result = tract_result.rename(columns={"tract": "GEOID"})
for method, n in tract_result["tract_method"].value_counts().items():
    log(f"Tract assignment: {method}", int(n))

# Add the borough of each assigned tract, for a consistency check
tract_result = tract_result.merge(tracts[["GEOID", "tract_borough_acs"]], on="GEOID", how="left")

# ======================================================================
# 4. Combine everything into one station table
# ======================================================================
allst = (stations
         .merge(boro_result, on="station_id", how="left")
         .merge(tract_result, on="station_id", how="left"))
no_xy = allst["lat"].isna() | allst["lon"].isna()
allst.loc[no_xy, "borough_method"] = "no_coordinates"

# Compare names like "Brooklyn" with ACS labels like "Brooklyn (Kings)"
acs_boro_short = allst["tract_borough_acs"].str.split(" (", regex=False).str[0].str.lower()
allst["borough_tract_mismatch"] = (
    allst["GEOID"].notna() & (allst["borough"].str.lower() != acs_boro_short))
log("Stations whose tract is in a different borough", int(allst["borough_tract_mismatch"].sum()))

nyc = allst[allst["borough_method"].isin(["inside", "on_boundary", "nearest_within_tolerance"])].copy()
log("NYC stations kept", len(nyc))
log("NYC stations without a tract", int(nyc["GEOID"].isna().sum()))
log("NYC stations with is_installed == 1", int((nyc["is_installed"] == 1).sum()))
log("NYC stations with is_renting == 1", int((nyc["is_renting"] == 1).sum()))
log("NYC stations with capacity == 0", int((nyc["capacity"] == 0).sum()),
    "listed in roster with no docks; review before treating as service")
log("NYC stations with placeholder last_reported", int(nyc["last_reported_placeholder"].sum()))
print("\nNYC stations by borough:")
print(nyc["borough"].value_counts().to_string())

# ======================================================================
# 5. Save outputs
# ======================================================================
out_cols = ["station_id", "short_name", "name", "lat", "lon", "borough", "borough_method",
            "borough_candidates", "borough_dist_ft", "GEOID", "tract_method",
            "tract_candidates", "tract_dist_ft", "borough_tract_mismatch", "capacity",
            "is_installed", "is_renting", "is_returning", "num_bikes_available",
            "num_ebikes_available", "num_bikes_disabled", "num_docks_available",
            "num_docks_disabled", "last_reported_et", "last_reported_placeholder",
            "region_id", "feed_match"]
out_cols = [c for c in out_cols if c in allst.columns]

# (a) NYC station table (CSV)
nyc_csv = OUT / "stations_nyc_20261001.csv"
nyc[out_cols].to_csv(nyc_csv, index=False)

# (b) NYC station map layer (GeoPackage, lat/lon). Times saved as text for compatibility.
nyc_map = nyc[out_cols].copy()
nyc_map["last_reported_et"] = nyc_map["last_reported_et"].astype(str)
nyc_gpkg = PROCESSED / "stations_nyc_20261001.gpkg"
gpd.GeoDataFrame(nyc_map, geometry=gpd.points_from_xy(nyc_map["lon"], nyc_map["lat"]),
                 crs="EPSG:4326").to_file(nyc_gpkg, driver="GPKG")

# (c) Exceptions: every station not cleanly inside one borough and one tract
exc = allst[
    (allst["borough_method"] != "inside")
    | (allst["tract_method"].fillna("none") != "inside")
    | (allst["feed_match"] != "both")
    | allst["borough_tract_mismatch"]
    | allst["last_reported_placeholder"].fillna(False).astype(bool)
].copy()
exc_csv = OUT / "station_join_exceptions.csv"
exc[out_cols].to_csv(exc_csv, index=False)
log("Stations listed in exceptions file", len(exc))

# (d) Concise audit summary
audit_csv = OUT / "station_join_audit.csv"
pd.DataFrame(audit_rows).to_csv(audit_csv, index=False)

print("\nSaved:")
print(f"  {nyc_csv}")
print(f"  {nyc_gpkg}")
print(f"  {exc_csv}")
print(f"  {audit_csv}")