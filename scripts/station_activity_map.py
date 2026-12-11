# station_activity_map.py
# Maps Citi Bike start stations for January, April and July 2026.
# Only TRIP STARTS are counted. Stations are grouped by start_station_id (never by name).
# Files are read one at a time and reduced to small count tables to save memory.
#
# Station-ID fix (same rules as station_ids_reliability.py):
#   - IDs that lost a trailing zero ("6098.1") are padded back ("6098.10"), so one
#     station is no longer split across two IDs
#   - a stray trailing underscore ("6517.08_") is removed
#   - Jersey City/Hoboken IDs (JC..., HB...) and depot/lab/test IDs are excluded
# This is an observed-use map: trips can only start where stations exist.

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import contextily as ctx

# --- Folder setup ---
PROJECT = Path(__file__).resolve().parent.parent   # the citibike-case folder
RAW = PROJECT / "data" / "raw"
OUT = PROJECT / "outputs"
OUT.mkdir(exist_ok=True)

MONTHS = {"January 2026": "202601", "April 2026": "202604", "July 2026": "202607"}
EXPECTED_FILES = {"January 2026": 2, "April 2026": 4, "July 2026": 5}
COLS = ["ride_id", "start_station_name", "start_station_id", "start_lat", "start_lng"]

# Broad NYC-area bounding box (inclusive)
LAT_MIN, LAT_MAX = 40.4, 41.1
LNG_MIN, LNG_MAX = -74.4, -73.5

SYSTEM_NAME_WORDS = r"charging|mechanic|loading dock|\bshop\b|\blab\b"


def clean_text(series):
    """Strip spaces and turn blank strings into missing values."""
    s = series.astype("string").str.strip()
    return s.mask(s == "")


def normalize_id(series):
    """Fix ID spelling: remove trailing underscore, pad a dropped trailing zero."""
    s = series.str.replace(r"_+$", "", regex=True)
    one_decimal = s.str.fullmatch(r"\d+\.\d").fillna(False)
    return s.where(~one_decimal, s + "0")


def id_kind(ids, names):
    """'nyc', 'nj' or 'system' for each station ID."""
    ids = ids.astype("string")
    kind = pd.Series("nyc", index=ids.index)
    kind[ids.str.match(r"^(JC|HB)", na=False)] = "nj"
    bad_format = ~ids.str.fullmatch(r"\d+\.\d+", na=False) | (ids == "1234.56")
    system_name = names.astype("string").str.contains(SYSTEM_NAME_WORDS, case=False,
                                                      regex=True, na=False)
    kind[(kind == "nyc") & (bad_format | system_name)] = "system"
    return kind


month_tables, audit_rows = [], []
files_found, rows_read, valid_starts = {}, {}, {}

# --- Process one month at a time, one file at a time ---
for month, folder in MONTHS.items():
    files = sorted((RAW / folder).glob("*.csv"))
    files_found[month] = len(files)
    if len(files) != EXPECTED_FILES[month]:
        print(f"WARNING: {month} expected {EXPECTED_FILES[month]} files but found {len(files)}")
    rows_read[month] = valid_starts[month] = 0
    file_tables = []

    for f in files:
        df = pd.read_csv(f, usecols=COLS, dtype=str)
        rows_read[month] += len(df)

        raw_id = clean_text(df["start_station_id"])
        df["ride_id"] = clean_text(df["ride_id"])
        df["station_id"] = normalize_id(raw_id)
        df["station_name"] = clean_text(df["start_station_name"]).fillna("")
        df["lat"] = pd.to_numeric(df["start_lat"], errors="coerce")
        df["lng"] = pd.to_numeric(df["start_lng"], errors="coerce")
        kind = id_kind(df["station_id"], df["station_name"])

        base_valid = (
            df["ride_id"].notna() & df["station_id"].notna()
            & df["lat"].notna() & df["lng"].notna()
            & df["lat"].between(LAT_MIN, LAT_MAX) & df["lng"].between(LNG_MIN, LNG_MAX)
        )
        is_valid = base_valid & (kind == "nyc")
        audit_rows.append({
            "month": month, "source_file": f.name, "rows_read": len(df),
            "valid_mapped_starts": int(is_valid.sum()),
            "excluded_nj_starts": int((base_valid & (kind == "nj")).sum()),
            "excluded_depot_test_starts": int((base_valid & (kind == "system")).sum()),
            "starts_with_respelled_id": int((raw_id.notna() & (raw_id != df["station_id"])).sum()),
        })
        df = df[is_valid]
        valid_starts[month] += len(df)

        counts = (df.groupby(["station_id", "station_name", "lat", "lng"], as_index=False)
                    .size().rename(columns={"size": "trip_starts"}))
        file_tables.append(counts)
        del df, counts

    if file_tables:
        month_tables.append(
            pd.concat(file_tables, ignore_index=True)
            .groupby(["station_id", "station_name", "lat", "lng"], as_index=False)["trip_starts"].sum())
    del file_tables

if not month_tables:
    raise SystemExit("No valid trip starts found. Check your data folders.")

# --- Combine the three months into one station-level table ---
all_counts = (pd.concat(month_tables, ignore_index=True)
              .groupby(["station_id", "station_name", "lat", "lng"], as_index=False)["trip_starts"].sum())
totals = all_counts.groupby("station_id", as_index=False)["trip_starts"].sum()

# Representative coordinates: the MOST FREQUENT coordinate pair for each station_id
# (ties broken by smaller lat, then smaller lng).
coord_counts = all_counts.groupby(["station_id", "lat", "lng"], as_index=False)["trip_starts"].sum()
coords = (coord_counts.sort_values(["station_id", "trip_starts", "lat", "lng"],
                                   ascending=[True, False, True, True])
          .drop_duplicates("station_id")[["station_id", "lat", "lng"]])

# Representative name: the most frequent nonblank name (a label only, never a key)
name_counts = (all_counts[all_counts["station_name"] != ""]
               .groupby(["station_id", "station_name"], as_index=False)["trip_starts"].sum())
names = (name_counts.sort_values(["station_id", "trip_starts", "station_name"],
                                 ascending=[True, False, True])
         .drop_duplicates("station_id")[["station_id", "station_name"]])

stations = (totals.merge(coords, on="station_id", how="left")
                  .merge(names, on="station_id", how="left"))
stations["station_name"] = stations["station_name"].fillna("")
stations = stations.rename(columns={"lat": "latitude", "lng": "longitude"})
stations = stations[["station_id", "station_name", "latitude", "longitude", "trip_starts"]]
stations = stations.sort_values("trip_starts", ascending=False).reset_index(drop=True)

csv_path = OUT / "station_activity_2026.csv"
stations.to_csv(csv_path, index=False)
audit_path = OUT / "station_activity_map_audit_2026.csv"
pd.DataFrame(audit_rows).to_csv(audit_path, index=False)

# --- Build the map ---
gdf = gpd.GeoDataFrame(stations, geometry=gpd.points_from_xy(stations["longitude"], stations["latitude"]),
                       crs="EPSG:4326").to_crs(epsg=3857)
gdf = gdf.sort_values("trip_starts").reset_index(drop=True)   # busy stations drawn on top

log_counts = np.log1p(gdf["trip_starts"].to_numpy())
norm_size = log_counts / log_counts.max() if log_counts.max() > 0 else log_counts
sizes = 6 + 90 * norm_size

fig, ax = plt.subplots(figsize=(11, 12))
points = ax.scatter(gdf.geometry.x, gdf.geometry.y, c=log_counts, s=sizes, cmap="plasma",
                    alpha=0.85, edgecolors="white", linewidths=0.3)
minx, miny, maxx, maxy = gdf.total_bounds
pad_x, pad_y = (maxx - minx) * 0.03, (maxy - miny) * 0.03
ax.set_xlim(minx - pad_x, maxx + pad_x)
ax.set_ylim(miny - pad_y, maxy + pad_y)
# Light-gray basemap that needs no API key (CartoDB tiles now require one).
# Credit on slides: "Basemap: Esri World Light Gray Canvas". Needs internet.
ctx.add_basemap(ax, source=ctx.providers.Esri.WorldGrayCanvas, crs=gdf.crs)
ax.set_axis_off()

cbar = fig.colorbar(points, ax=ax, shrink=0.6, pad=0.02)
max_count = gdf["trip_starts"].max()
tick_values = [v for v in [1, 10, 100, 1000, 10000, 100000, 1000000] if v <= max_count]
cbar.set_ticks(np.log1p(tick_values))
cbar.set_ticklabels([f"{v:,}" for v in tick_values])
cbar.set_label("Sampled trip starts (log scale)")

ax.set_title("Citi Bike Station Activity: Sampled Trip Starts (January, April, and July 2026)",
             fontsize=14, pad=12)
fig.text(0.5, 0.035,
         "Each point is a start station. Color and size reflect sampled trip starts.\n"
         "This is an observed-use visualization, not an equity or demand measure.\n"
         "Basemap: Esri World Light Gray Canvas.",
         ha="center", va="center", fontsize=9)
png_path = OUT / "station_activity_map_2026.png"
fig.savefig(png_path, dpi=200, bbox_inches="tight")
plt.close(fig)

# --- Print run summary ---
audit = pd.DataFrame(audit_rows).groupby("month", sort=False).sum(numeric_only=True)
print("\nPer month:")
print(audit.to_string())
print(f"\nTotal stations plotted: {len(gdf)}")
print("\nOutput paths:")
for p in [png_path, csv_path, audit_path]:
    print(f"  {p}")