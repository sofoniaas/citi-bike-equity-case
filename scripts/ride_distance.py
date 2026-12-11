# ride_distance.py
# DATA LEAD: how far and how long a typical Citi Bike trip goes (Jan, Apr, Jul 2026).
# The brief says a "normal ride" distance should set how tightly stations cluster.
#
# Method
#   - Distance = STRAIGHT-LINE distance between the start and end STATION locations
#     (station coordinates from outputs/station_id_reconciliation.csv). Real riding
#     distance along streets is longer.
#   - Station IDs get the same spelling fix as station_ids_reliability.py.
#   - Excluded and counted: round trips (same start and end station), trips missing a
#     station ID or a known station location (e.g. e-bikes ended away from a dock),
#     Jersey City/Hoboken and depot/test IDs, and rows with unreadable times.
#   - Results are kept as small histograms (25 m and 0.1 minute bins), so all 11 files
#     never sit in memory at once. Percentiles are accurate to one bin.

from pathlib import Path

import numpy as np
import pandas as pd

# --- Folder setup ---
PROJECT = Path(__file__).resolve().parent.parent      # the citibike-case folder
RAW = PROJECT / "data" / "raw"
OUT = PROJECT / "outputs"
REC_FILE = OUT / "station_id_reconciliation.csv"       # from station_ids_reliability.py

MONTHS = {"January 2026": "202601", "April 2026": "202604", "July 2026": "202607"}
EXPECTED_FILES = {"January 2026": 2, "April 2026": 4, "July 2026": 5}
COLS = ["rideable_type", "started_at", "ended_at", "start_station_id",
        "end_station_id", "member_casual"]

BIN_M, MAX_M = 25, 25_000            # distance bins: 25 m wide, last bin = 25 km or more
BIN_MIN, MAX_MIN = 0.1, 180          # duration bins: 0.1 min wide, last bin = 180 min or more
N_D = MAX_M // BIN_M + 1
N_T = int(round(MAX_MIN / BIN_MIN)) + 1
PCTS = [10, 25, 50, 75, 90, 95]


def clean_text(series):
    s = series.astype("string").str.strip()
    return s.mask(s == "")


def normalize_id(series):
    """Same ID spelling fix as station_ids_reliability.py."""
    s = series.str.replace(r"_+$", "", regex=True)
    one_decimal = s.str.fullmatch(r"\d+\.\d").fillna(False)
    return s.where(~one_decimal, s + "0")


def dist_m(lat1, lon1, lat2, lon2):
    """Straight-line (great-circle) distance in meters."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371000 * np.arcsin(np.sqrt(a))


# --- Station locations (NYC stations only) ---
rec = pd.read_csv(REC_FILE, dtype=str)
rec = rec[rec["trip_station_id"].notna() & (rec["id_kind"].fillna("nyc") == "nyc")]
lat = pd.to_numeric(rec["trip_lat"], errors="coerce").groupby(rec["trip_station_id"]).first()
lng = pd.to_numeric(rec["trip_lng"], errors="coerce").groupby(rec["trip_station_id"]).first()
print(f"NYC station locations loaded: {lat.notna().sum()}")

# hist[(month, bike, rider)] = {"d": distance histogram, "t": duration histogram, "round": n}
hist = {}
audit = []

for month, folder in MONTHS.items():
    files = sorted((RAW / folder).glob("*.csv"))
    print(f"\n=== {month}: {len(files)} files ===")
    if len(files) != EXPECTED_FILES[month]:
        print(f"WARNING: expected {EXPECTED_FILES[month]} files, found {len(files)}")

    for f in files:
        df = pd.read_csv(f, usecols=COLS, dtype=str)
        s = normalize_id(clean_text(df["start_station_id"]))
        e = normalize_id(clean_text(df["end_station_id"]))
        t0 = pd.to_datetime(df["started_at"], errors="coerce")
        t1 = pd.to_datetime(df["ended_at"], errors="coerce")
        dur = (t1 - t0).dt.total_seconds() / 60
        bike = clean_text(df["rideable_type"]).str.lower().fillna("unknown")
        rider = clean_text(df["member_casual"]).str.lower().fillna("unknown")

        slat, slng, elat, elng = s.map(lat), s.map(lng), e.map(lat), e.map(lng)
        ok_time = t0.notna() & t1.notna() & (dur >= 0)
        located = ok_time & slat.notna() & elat.notna()
        round_trip = located & (s == e)
        use = (located & ~round_trip).to_numpy()

        d = dist_m(slat.to_numpy(float), slng.to_numpy(float),
                   elat.to_numpy(float), elng.to_numpy(float))
        d_bin = np.minimum(np.nan_to_num(d / BIN_M, nan=0).astype(int), N_D - 1)
        t_bin = np.minimum(np.nan_to_num(dur.to_numpy(float) / BIN_MIN, nan=0).astype(int), N_T - 1)

        b_arr, r_arr, rt_arr = bike.to_numpy(), rider.to_numpy(), round_trip.to_numpy()
        for b in np.unique(b_arr):
            for r in np.unique(r_arr):
                grp = (b_arr == b) & (r_arr == r)
                key = (month, b, r)
                h = hist.setdefault(key, {"d": np.zeros(N_D, np.int64),
                                          "t": np.zeros(N_T, np.int64), "round": 0})
                m = grp & use
                h["d"] += np.bincount(d_bin[m], minlength=N_D)
                h["t"] += np.bincount(t_bin[m], minlength=N_T)
                h["round"] += int((grp & rt_arr).sum())

        audit.append({"month": month, "file": f.name, "rows": len(df),
                      "unreadable_or_negative_time": int((~ok_time).sum()),
                      "missing_station_or_location": int((ok_time & ~located).sum()),
                      "round_trips": int(round_trip.sum()),
                      "trips_measured": int(use.sum())})
        print(f"  {f.name}: {len(df):,} rows, {int(use.sum()):,} measured")
        del df


# --- Turn histograms into summaries ---
def pct_from_hist(counts, width, q):
    """Value below which q% of trips fall (upper edge of the bin)."""
    total = counts.sum()
    if total == 0:
        return np.nan
    idx = int(np.searchsorted(np.cumsum(counts), total * q / 100))
    return (idx + 1) * width


def combine(pred):
    d, t, rnd = np.zeros(N_D, np.int64), np.zeros(N_T, np.int64), 0
    for k, h in hist.items():
        if pred(*k):
            d += h["d"]; t += h["t"]; rnd += h["round"]
    return d, t, rnd


groups = [("All months", "all", "all", lambda m, b, r: True)]
groups += [(m, "all", "all", lambda mm, b, r, m=m: mm == m) for m in MONTHS]
bikes = sorted({k[1] for k in hist})
riders = sorted({k[2] for k in hist})
groups += [("All months", b, "all", lambda m, bb, r, b=b: bb == b) for b in bikes]
groups += [("All months", "all", r, lambda m, b, rr, r=r: rr == r) for r in riders]
groups += [(m, b, "all", lambda mm, bb, r, m=m, b=b: mm == m and bb == b)
           for m in MONTHS for b in bikes]

rows, cdf_rows = [], []
for period, bike, rider, pred in groups:
    d, t, rnd = combine(pred)
    n = int(d.sum())
    row = {"period": period, "rideable_type": bike, "member_casual": rider,
           "trips_measured": n, "round_trips_excluded": rnd}
    for q in PCTS:
        row[f"distance_p{q}_m"] = pct_from_hist(d, BIN_M, q)
    for q in [25, 50, 75, 90]:
        row[f"duration_p{q}_min"] = round(pct_from_hist(t, BIN_MIN, q), 1)
    for km in [1, 2, 3, 5]:
        row[f"share_within_{km}km"] = round(d[: km * 1000 // BIN_M].sum() / n, 4) if n else np.nan
    row["share_25km_or_more"] = round(d[-1] / n, 5) if n else np.nan
    rows.append(row)

    if rider == "all":
        for thr in range(250, 5001, 250):
            cdf_rows.append({"period": period, "rideable_type": bike, "distance_m": thr,
                             "share_of_trips_within": round(d[: thr // BIN_M].sum() / n, 4) if n else np.nan})

summary = pd.DataFrame(rows)
summary_path = OUT / "ride_distance_summary.csv"
summary.to_csv(summary_path, index=False)
cdf_path = OUT / "ride_distance_cumulative.csv"
pd.DataFrame(cdf_rows).to_csv(cdf_path, index=False)
audit_path = OUT / "ride_distance_audit.csv"
pd.DataFrame(audit).to_csv(audit_path, index=False)

# --- Print ---
pd.set_option("display.width", 220)
a = pd.DataFrame(audit).groupby("month")[["rows", "unreadable_or_negative_time",
                                          "missing_station_or_location", "round_trips",
                                          "trips_measured"]].sum()
print("\nTrips measured per month (straight-line, station to station):")
print(a.to_string())
show = ["period", "rideable_type", "member_casual", "trips_measured", "distance_p25_m",
        "distance_p50_m", "distance_p75_m", "distance_p90_m", "duration_p50_min",
        "share_within_1km", "share_within_2km", "share_within_3km"]
print("\nRide distance and duration (distance in meters, straight-line):")
print(summary[show].to_string(index=False))

print("\nSaved:")
for p in [summary_path, cdf_path, audit_path]:
    print(f"  {p}")