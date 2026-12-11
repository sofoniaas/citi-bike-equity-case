# seasonal_summary.py
# Summarizes Citi Bike trips for January, April and July 2026, one month at a time.
# Uses only pandas and pathlib.
#
# Station-ID fix (same rules as station_ids_reliability.py):
#   - IDs that lost a trailing zero ("6098.1") are padded back ("6098.10")
#   - a stray trailing underscore ("6517.08_") is removed
#   - Jersey City/Hoboken IDs (JC..., HB...) and depot/lab/test IDs are not counted
#     as NYC active stations
# Trip counts, shares and missing-ID counts are NOT affected by the fix; only the
# active-station count is. The old count is kept as active_station_ids_raw.

from pathlib import Path
import pandas as pd

# --- Folder setup (works no matter where you run it from) ---
PROJECT = Path(__file__).resolve().parent.parent   # the citibike-case folder
RAW = PROJECT / "data" / "raw"
OUT = PROJECT / "outputs"
OUT.mkdir(exist_ok=True)

# month label -> (folder name, calendar days, expected number of files)
MONTHS = {
    "January 2026": ("202601", 31, 2),
    "April 2026":   ("202604", 30, 4),
    "July 2026":    ("202607", 31, 5),
}

COLS = ["ride_id", "started_at", "ended_at", "start_station_name", "start_station_id",
        "end_station_name", "end_station_id", "member_casual"]

# Words that mark depots, labs and test IDs in station names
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


def is_nyc_station(ids, names):
    """True for NYC public stations; False for NJ (JC/HB) and depot/lab/test IDs."""
    ids = ids.astype("string")
    nj = ids.str.match(r"^(JC|HB)", na=False)
    bad_format = ~ids.str.fullmatch(r"\d+\.\d+", na=False) | (ids == "1234.56")
    system_name = names.astype("string").str.contains(SYSTEM_NAME_WORDS, case=False,
                                                      regex=True, na=False)
    return ~nj & ~bad_format & ~system_name


summary_rows = []   # one row per month
audit_rows = []     # one row per file

for month, (folder, days, expected_files) in MONTHS.items():
    files = sorted((RAW / folder).glob("*.csv"))
    print(f"\n=== {month}: {len(files)} files found in {folder} ===")
    if len(files) != expected_files:
        print(f"WARNING: expected {expected_files} files but found {len(files)}")

    pieces = []
    for f in files:
        df = pd.read_csv(f, usecols=COLS, dtype=str)
        print(f"  {f.name}: {len(df)} rows")
        audit_rows.append({"month": month, "source_file": f.name, "rows_read": len(df)})
        pieces.append(df)
    data = pd.concat(pieces, ignore_index=True)
    del pieces

    # Clean text fields
    data["ride_id"] = clean_text(data["ride_id"])
    raw_start = clean_text(data["start_station_id"])
    raw_end = clean_text(data["end_station_id"])
    data["start_station_id"] = normalize_id(raw_start)
    data["end_station_id"] = normalize_id(raw_end)

    # Times (unreadable values become missing)
    start_raw = clean_text(data["started_at"])
    end_raw = clean_text(data["ended_at"])
    data["started_at"] = pd.to_datetime(start_raw, errors="coerce")
    data["ended_at"] = pd.to_datetime(end_raw, errors="coerce")
    bad_start = int((start_raw.notna() & data["started_at"].isna()).sum())
    bad_end = int((end_raw.notna() & data["ended_at"].isna()).sum())

    # --- Counts using ALL rows ---
    total_rows = len(data)
    unique_ride_ids = int(data["ride_id"].nunique())
    duplicate_ride_ids = int(data["ride_id"].notna().sum()) - unique_ride_ids
    missing_start_station = int(data["start_station_id"].isna().sum())
    missing_end_station = int(data["end_station_id"].isna().sum())

    # --- Valid trips ---
    is_valid = (
        data["ride_id"].notna()
        & data["started_at"].notna()
        & data["ended_at"].notna()
        & (data["ended_at"] >= data["started_at"])
    )
    valid = data[is_valid]
    valid_trips = len(valid)

    # --- Active stations among valid trips ---
    # Old method (kept for comparison): distinct raw IDs, no fixes or exclusions
    raw_ids = pd.concat([raw_start[is_valid], raw_end[is_valid]]).dropna()
    active_raw = int(raw_ids.nunique())

    # New method: fixed spellings, NYC public stations only
    ids = pd.concat([valid["start_station_id"], valid["end_station_id"]], ignore_index=True)
    names = pd.concat([valid["start_station_name"], valid["end_station_name"]], ignore_index=True)
    has_id = ids.notna()
    ids, names = ids[has_id], names[has_id]
    nyc = is_nyc_station(ids, names)
    active_stations = int(ids[nyc].nunique())
    nj_ids = int(ids[ids.str.match(r"^(JC|HB)", na=False)].nunique())
    excluded_other = int(ids[~nyc].nunique()) - nj_ids

    # --- Member / casual among valid trips ---
    rider_type = valid["member_casual"].astype("string").str.strip().str.lower()
    member_trips = int((rider_type == "member").sum())
    casual_trips = int((rider_type == "casual").sum())
    unknown_rider = valid_trips - member_trips - casual_trips
    member_share = member_trips / valid_trips if valid_trips else float("nan")
    casual_share = casual_trips / valid_trips if valid_trips else float("nan")

    summary_rows.append({
        "month": month,
        "total_rows": total_rows,
        "unique_ride_ids": unique_ride_ids,
        "duplicate_ride_id_count": duplicate_ride_ids,
        "valid_trips": valid_trips,
        "calendar_days": days,
        "trips_per_day": round(valid_trips / days, 2),
        "active_stations": active_stations,
        "member_trips": member_trips,
        "member_share": round(member_share, 4),
        "casual_trips": casual_trips,
        "casual_share": round(casual_share, 4),
        "unknown_rider_type_trips": unknown_rider,
        "missing_start_station_id": missing_start_station,
        "missing_end_station_id": missing_end_station,
        "unreadable_started_at": bad_start,
        "unreadable_ended_at": bad_end,
        # New audit columns for the ID fix
        "active_station_ids_raw": active_raw,
        "excluded_nj_station_ids": nj_ids,
        "excluded_depot_test_ids": excluded_other,
    })
    print(f"  Active stations: {active_stations} (raw distinct IDs: {active_raw}; "
          f"excluded NJ: {nj_ids}, depot/test: {excluded_other})")
    del data, valid

summary = pd.DataFrame(summary_rows)
summary.to_csv(OUT / "seasonal_summary_2026.csv", index=False)
pd.DataFrame(audit_rows).to_csv(OUT / "file_audit.csv", index=False)

print("\nActive stations, before vs. after the ID fix:")
print(summary[["month", "active_station_ids_raw", "active_stations",
               "excluded_nj_station_ids", "excluded_depot_test_ids"]].to_string(index=False))
print("\nDone. Saved:")
print("  outputs/seasonal_summary_2026.csv")
print("  outputs/file_audit.csv")