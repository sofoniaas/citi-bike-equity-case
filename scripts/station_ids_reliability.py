# station_ids_reliability.py
# DATA LEAD, WEEK 3 -- tasks 1 and 2:
#   1. Compare station IDs in the Jan/Apr/Jul 2026 trip data with the Oct 1, 2026
#      GBFS roster: which IDs match, were renamed, moved, or are no longer listed.
#   2. Reliability proxy per station: weekday net flow around 8 AM (draining -> likely
#      empty) and by 6 PM (filling -> likely full), scaled by dock capacity.
# Task 3 (cross-reference with high-need tracts) waits for the need score; the output
# carries each station's tract GEOID so that join is a single step later.
#
# IMPORTANT LIMIT: trip data records trips, not bikes on hand. It excludes rebalancing
# moves, so these are PROJECTED IMBALANCE measures, not observed empty/full time.
#
# Uses only pandas, numpy and pathlib. Processes one month (and one file) at a time.

from pathlib import Path

import numpy as np
import pandas as pd

# --- Folder setup ---
PROJECT = Path(__file__).resolve().parent.parent      # the citibike-case folder
RAW = PROJECT / "data" / "raw"
OUT = PROJECT / "outputs"
OUT.mkdir(exist_ok=True)
ROSTER_FILE = OUT / "stations_nyc_20261001.csv"       # from Step 3

MONTHS = {"January 2026": "202601", "April 2026": "202604", "July 2026": "202607"}
EXPECTED_FILES = {"January 2026": 2, "April 2026": 4, "July 2026": 5}
COLS = ["started_at", "ended_at", "start_station_name", "start_station_id",
        "end_station_name", "end_station_id", "start_lat", "start_lng", "end_lat", "end_lng"]

# --- Settings (team choices; change here and rerun) ---
AM_START, AM_END = 6, 9      # "around 8 AM" window: 6:00-8:59 AM, weekdays
PM_START, PM_END = 6, 18     # "by 6 PM" window: 6:00 AM-5:59 PM cumulative, weekdays
THRESHOLD = 0.5              # flag when average weekday imbalance >= 50% of docks
USUALLY_MONTHS = 2           # "usually" = flagged in at least 2 of the 3 months
MOVED_M = 100                # same ID, location differs by more than this -> "moved"
NEAR_M = 50                  # unlisted ID with a roster station this close -> possible ID change
RELOC_M = 300                # unlisted ID with a same-prefix roster ID this close -> possibly relocated

# Station-ID cleanup found on the first run (see the audit print):
#  - some files drop a trailing zero ("6098.1" for "6098.10") -> padded back to 2 decimals
#  - a few IDs carry a stray trailing underscore ("6517.08_") -> removed
#  - JC/HB IDs are Jersey City/Hoboken stations (cross-Hudson trips) -> excluded from NYC
#  - SYS..., Lab, Shop, MTL, 1234.56 and similar are depots/labs/tests -> excluded
SYSTEM_NAME_WORDS = r"charging|mechanic|loading dock|\bshop\b|\blab\b"


def clean_text(series):
    """Strip spaces and turn blank strings into missing values."""
    s = series.astype("string").str.strip()
    return s.mask(s == "")


def normalize_id(series):
    """Fix ID spelling problems: trailing underscore, dropped trailing zero."""
    s = series.str.replace(r"_+$", "", regex=True)
    one_decimal = s.str.fullmatch(r"\d+\.\d").fillna(False)
    return s.where(~one_decimal, s + "0")


def id_kind(ids, names):
    """'nj', 'system' or 'nyc' for each station ID."""
    ids = ids.astype("string")
    kind = pd.Series("nyc", index=ids.index)
    kind[ids.str.match(r"^(JC|HB)", na=False)] = "nj"
    sys_id = ~ids.str.fullmatch(r"\d+\.\d+", na=False) | (ids == "1234.56")
    sys_name = names.astype("string").str.contains(SYSTEM_NAME_WORDS, case=False, regex=True, na=False)
    kind[(kind == "nyc") & (sys_id | sys_name)] = "system"
    return kind


def norm_name(series):
    """Lower-case, single-spaced station names (used only as a diagnostic, never as a key)."""
    return series.astype("string").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def dist_m(lat1, lon1, lat2, lon2):
    """Straight-line (great-circle) distance in meters."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371000 * np.arcsin(np.sqrt(a))


def has(x):
    """True for a real value (not None, NaN or empty)."""
    return x is not None and not (isinstance(x, float) and np.isnan(x)) and x != ""


def add(total, new):
    """Add two count Series, treating missing as zero."""
    return new if total is None else total.add(new, fill_value=0)


# ======================================================================
# 1. Read trip files one month at a time; keep only small summaries
# ======================================================================
name_tables, coord_tables, month_rows, respelled = [], [], [], []
flow_rows = []

for month, folder in MONTHS.items():
    files = sorted((RAW / folder).glob("*.csv"))
    print(f"\n=== {month}: {len(files)} files ===")
    if len(files) != EXPECTED_FILES[month]:
        print(f"WARNING: expected {EXPECTED_FILES[month]} files, found {len(files)}")

    year, mon = int(folder[:4]), int(folder[4:])
    days = pd.date_range(f"{year}-{mon:02d}-01", periods=pd.Period(f"{year}-{mon:02d}").days_in_month)
    weekdays = int((days.dayofweek < 5).sum())
    am_dep = am_arr = pm_dep = pm_arr = None
    rows = 0

    for f in files:
        df = pd.read_csv(f, usecols=COLS, dtype=str)
        rows += len(df)
        print(f"  {f.name}: {len(df):,} rows")

        for side, time_col in (("start", "started_at"), ("end", "ended_at")):
            raw_sid = clean_text(df[f"{side}_station_id"])
            sid = normalize_id(raw_sid)
            changed = raw_sid.notna() & (raw_sid != sid)
            respelled.append({"month": month, "side": side, "rows_respelled": int(changed.sum()),
                              "ids_respelled": int(raw_sid[changed].nunique())})
            name = clean_text(df[f"{side}_station_name"]).fillna("")
            lat = pd.to_numeric(df[f"{side}_lat"], errors="coerce").round(5)
            lng = pd.to_numeric(df[f"{side}_lng"], errors="coerce").round(5)
            t = pd.to_datetime(df[time_col], errors="coerce")
            has_id = sid.notna()

            # Names and coordinates seen for each ID (for task 1)
            name_tables.append(
                pd.DataFrame({"sid": sid, "name": name})[has_id]
                .groupby(["sid", "name"]).size().rename("n").reset_index().assign(month=month))
            ok_xy = has_id & lat.notna() & lng.notna()
            coord_tables.append(
                pd.DataFrame({"sid": sid, "lat": lat, "lng": lng})[ok_xy]
                .groupby(["sid", "lat", "lng"]).size().rename("n").reset_index())

            # Weekday departures (start side) and arrivals (end side) in each window (task 2)
            in_month = (t.dt.year == year) & (t.dt.month == mon) & (t.dt.dayofweek < 5)
            hr = t.dt.hour
            am = sid[has_id & in_month & (hr >= AM_START) & (hr < AM_END)].value_counts()
            pm = sid[has_id & in_month & (hr >= PM_START) & (hr < PM_END)].value_counts()
            if side == "start":
                am_dep, pm_dep = add(am_dep, am), add(pm_dep, pm)
            else:
                am_arr, pm_arr = add(am_arr, am), add(pm_arr, pm)
        del df

    month_rows.append({"month": month, "files": len(files), "rows_read": rows, "weekdays": weekdays})

    # Average weekday net flow per station for this month
    flows = pd.concat({"am_dep": am_dep, "am_arr": am_arr, "pm_dep": pm_dep, "pm_arr": pm_arr},
                      axis=1).fillna(0)
    flows["am_net_out_per_weekday"] = (flows["am_dep"] - flows["am_arr"]) / weekdays
    flows["pm_net_in_per_weekday"] = (flows["pm_arr"] - flows["pm_dep"]) / weekdays
    flows["month"] = month
    flows.index.name = "sid"
    flow_rows.append(flows.reset_index())

# ======================================================================
# 2. Summarize each trip-data station ID
# ======================================================================
names = pd.concat(name_tables).groupby(["sid", "name", "month"], as_index=False)["n"].sum()
trips_by_month = names.pivot_table(index="sid", columns="month", values="n",
                                   aggfunc="sum", fill_value=0)
trips_by_month = trips_by_month.reindex(columns=list(MONTHS), fill_value=0)

name_tot = names[names["name"] != ""].groupby(["sid", "name"], as_index=False)["n"].sum()
name_tot = name_tot.sort_values(["sid", "n", "name"], ascending=[True, False, True])
top_name = name_tot.drop_duplicates("sid").set_index("sid")["name"]
n_names = name_tot.groupby("sid")["name"].nunique()
all_names = name_tot.groupby("sid")["name"].agg(lambda s: " | ".join(s.head(3)))

coords = pd.concat(coord_tables).groupby(["sid", "lat", "lng"], as_index=False)["n"].sum()
# Most frequent coordinate pair per ID (ties -> smaller lat, then lng)
coords = coords.sort_values(["sid", "n", "lat", "lng"], ascending=[True, False, True, True])
top_xy = coords.drop_duplicates("sid").set_index("sid")[["lat", "lng"]]

trip_ids = pd.DataFrame(index=trips_by_month.index)
trip_ids["trip_name"] = top_name
trip_ids["trip_names_seen"] = n_names.reindex(trip_ids.index).fillna(0).astype(int)
trip_ids["trip_name_variants"] = all_names
trip_ids[["trip_lat", "trip_lng"]] = top_xy
for m in MONTHS:
    trip_ids[f"trips_{m.split()[0][:3].lower()}"] = trips_by_month[m].astype(int)
trip_ids["months_seen"] = (trips_by_month > 0).sum(axis=1)
trip_ids["id_kind"] = id_kind(pd.Series(trip_ids.index, index=trip_ids.index),
                              trip_ids["trip_name"].fillna(""))
trip_ids = trip_ids.reset_index().rename(columns={"sid": "trip_station_id"})

# ======================================================================
# 3. Compare with the Oct 1 roster (station ID = GBFS short_name)
# ======================================================================
roster = pd.read_csv(ROSTER_FILE, dtype={"short_name": str, "station_id": str, "GEOID": str})
roster = roster.rename(columns={"name": "roster_name", "lat": "roster_lat", "lon": "roster_lng"})
roster["roster_id_as_listed"] = roster["short_name"]
roster["short_name"] = normalize_id(clean_text(roster["short_name"]))   # same spelling fix as trip IDs
print(f"Roster IDs respelled: {int((roster['short_name'] != clean_text(roster['roster_id_as_listed'])).sum())}")
dup = roster["short_name"].duplicated(keep=False) & roster["short_name"].notna()
print(f"\nRoster stations: {len(roster)}  (missing short_name: {roster['short_name'].isna().sum()}, "
      f"duplicate short_name: {int(dup.sum())})")

# Roster entries that share one ID after the spelling fix (e.g. "5303.06" and "5303.06_",
# two dock banks at the same corner with separate GBFS records) are combined into one
# station: docks are added up, and it counts as installed/renting if any entry is.
if dup.any():
    print("Combining roster entries that share an ID:")
    print(roster.loc[dup, ["short_name", "roster_id_as_listed", "roster_name", "capacity"]].to_string(index=False))
    join_text = lambda s: ";".join(s.dropna().astype(str).unique())
    agg = {c: "first" for c in roster.columns if c != "short_name"}
    agg.update({"station_id": join_text, "roster_id_as_listed": join_text,
                "capacity": "sum", "is_installed": "max", "is_renting": "max"})
    roster = roster.groupby("short_name", as_index=False, sort=False).agg(agg)
    print(f"Roster stations after combining: {len(roster)}")

keep = ["station_id", "short_name", "roster_id_as_listed", "roster_name", "roster_lat", "roster_lng", "borough",
        "GEOID", "capacity", "is_installed", "is_renting"]
rec = trip_ids.merge(roster[keep], left_on="trip_station_id", right_on="short_name",
                     how="outer", indicator="in_which")
rec["in_which"] = rec["in_which"].map(
    {"both": "both", "left_only": "trip_data_only", "right_only": "roster_only"})

rec["name_same"] = norm_name(rec["trip_name"]) == norm_name(rec["roster_name"])
rec["distance_m"] = dist_m(rec["trip_lat"], rec["trip_lng"], rec["roster_lat"], rec["roster_lng"])

# For IDs missing from the roster: same name elsewhere in the roster? a station very close by?
roster_norm = norm_name(roster["roster_name"])
name_to_short = dict(zip(roster_norm, roster["short_name"]))
rec["roster_id_with_same_name"] = None
rec["nearest_roster_id"] = None
rec["nearest_roster_m"] = np.nan
rec["id_kind"] = rec["id_kind"].fillna("nyc")
rec["same_prefix_roster_id"] = None
rec["same_prefix_roster_m"] = np.nan
roster_prefix = roster["short_name"].str.split(".").str[0]
for i in rec.index[(rec["in_which"] == "trip_data_only") & (rec["id_kind"] == "nyc")]:
    nm = norm_name(pd.Series([rec.at[i, "trip_name"]])).iloc[0]
    if pd.notna(nm) and nm in name_to_short:
        rec.at[i, "roster_id_with_same_name"] = name_to_short[nm]
    if pd.notna(rec.at[i, "trip_lat"]):
        d = dist_m(rec.at[i, "trip_lat"], rec.at[i, "trip_lng"],
                   roster["roster_lat"].to_numpy(), roster["roster_lng"].to_numpy())
        j = int(np.nanargmin(d))
        rec.at[i, "nearest_roster_id"] = roster["short_name"].iloc[j]
        rec.at[i, "nearest_roster_m"] = round(float(d[j]), 1)
        # Nearest roster station sharing the ID prefix (the part before the dot)
        same = (roster_prefix == str(rec.at[i, "trip_station_id"]).split(".")[0]).to_numpy()
        if same.any():
            d_same = np.where(same, d, np.inf)
            k = int(np.argmin(d_same))
            rec.at[i, "same_prefix_roster_id"] = roster["short_name"].iloc[k]
            rec.at[i, "same_prefix_roster_m"] = round(float(d_same[k]), 1)


# Roster IDs that look like the new ID of an unlisted trip-data station
linked = {}
for _, r in rec[(rec["in_which"] == "trip_data_only") & (rec["id_kind"] == "nyc")].iterrows():
    target = r["roster_id_with_same_name"]
    if not has(target) and pd.notna(r["nearest_roster_m"]) and r["nearest_roster_m"] <= NEAR_M:
        target = r["nearest_roster_id"]
    if not has(target) and pd.notna(r["same_prefix_roster_m"]) and r["same_prefix_roster_m"] <= RELOC_M:
        target = r["same_prefix_roster_id"]
    if has(target):
        linked.setdefault(target, []).append(r["trip_station_id"])
rec["possible_old_trip_ids"] = rec["short_name"].map(
    lambda s: ";".join(linked[s]) if s in linked else None)


def status(r):
    if r["in_which"] == "both":
        moved = pd.notna(r["distance_m"]) and r["distance_m"] > MOVED_M
        renamed = not r["name_same"]
        if moved and renamed:
            return "moved and renamed"
        if moved:
            return f"moved (>{MOVED_M} m)"
        if renamed:
            return "renamed"
        return "match"
    if r["in_which"] == "trip_data_only":
        if r["id_kind"] == "nj":
            return "excluded: Jersey City/Hoboken station"
        if r["id_kind"] == "system":
            return "excluded: depot, lab or test ID"
        if has(r["roster_id_with_same_name"]):
            return "ID changed (same name under another roster ID)"
        if pd.notna(r["nearest_roster_m"]) and r["nearest_roster_m"] <= NEAR_M:
            return f"possible ID change (roster station within {NEAR_M} m)"
        if pd.notna(r["same_prefix_roster_m"]) and r["same_prefix_roster_m"] <= RELOC_M:
            return f"possibly relocated (same-prefix roster ID within {RELOC_M} m)"
        return "not in current roster (removed or relocated)"
    if has(r["possible_old_trip_ids"]):
        return "roster only: likely new or relocated ID for a trip-data station"
    if r["is_installed"] == 1:
        return "roster only: installed, no trips in sample (likely added after July)"
    return "roster only: not installed, no trips in sample"


rec["status"] = rec.apply(status, axis=1)
rec["renamed_within_sample"] = rec["trip_names_seen"].fillna(0) > 1

rec_path = OUT / "station_id_reconciliation.csv"
rec.to_csv(rec_path, index=False)
problems = rec[((rec["status"] != "match") | rec["renamed_within_sample"])
               & ~rec["status"].str.startswith("excluded")]
prob_path = OUT / "station_id_problems.csv"
problems.to_csv(prob_path, index=False)

# ======================================================================
# 4. Reliability proxy (projected imbalance) per station and month
# ======================================================================
flows = pd.concat(flow_rows, ignore_index=True).rename(columns={"sid": "trip_station_id"})
flows = flows.merge(roster[keep], left_on="trip_station_id", right_on="short_name", how="left")
cap = flows["capacity"].where(flows["capacity"] > 0)
flows["am_drain_share_of_docks"] = flows["am_net_out_per_weekday"] / cap
flows["pm_fill_share_of_docks"] = flows["pm_net_in_per_weekday"] / cap
flows["flag_empty_around_8am"] = flows["am_drain_share_of_docks"] >= THRESHOLD
flows["flag_full_by_6pm"] = flows["pm_fill_share_of_docks"] >= THRESHOLD
flow_path = OUT / "station_imbalance_by_month.csv"
flows.to_csv(flow_path, index=False)

# One row per roster station: in how many months was it flagged?
counts = flows.groupby("trip_station_id").agg(
    months_with_data=("month", "nunique"),
    months_flag_empty_8am=("flag_empty_around_8am", "sum"),
    months_flag_full_6pm=("flag_full_by_6pm", "sum"),
    max_am_drain_share=("am_drain_share_of_docks", "max"),
    max_pm_fill_share=("pm_fill_share_of_docks", "max"),
).reset_index()
rel = roster[keep].merge(counts, left_on="short_name", right_on="trip_station_id", how="left")
rel["usually_empty_around_8am"] = rel["months_flag_empty_8am"].fillna(0) >= USUALLY_MONTHS
rel["usually_full_by_6pm"] = rel["months_flag_full_6pm"].fillna(0) >= USUALLY_MONTHS
rel["reliability_candidate"] = rel["usually_empty_around_8am"] | rel["usually_full_by_6pm"]
rel_path = OUT / "station_reliability_flags.csv"
rel.to_csv(rel_path, index=False)

# ======================================================================
# 5. Print the audit
# ======================================================================
print("\nRows read per month:")
print(pd.DataFrame(month_rows).to_string(index=False))

print(f"\nDistinct station IDs in trip data: {len(trip_ids)}")
print("Station ID comparison (trip data vs Oct 1 roster):")
print(rec["status"].value_counts().to_string())
print(f"IDs with more than one name inside the sample: {int(rec['renamed_within_sample'].sum())}")
rs = pd.DataFrame(respelled).groupby("month")[["rows_respelled"]].sum()
print("\nTrip rows whose station ID spelling was fixed (dropped zero / underscore):")
print(rs.to_string())

print("\nThreshold sensitivity (installed roster stations, 'usually' rule unchanged):")
for thr in [0.25, 0.5, 0.75]:
    d = flows[flows["capacity"] > 0]
    e = d[d["am_drain_share_of_docks"] >= thr].groupby("trip_station_id")["month"].nunique()
    f_ = d[d["pm_fill_share_of_docks"] >= thr].groupby("trip_station_id")["month"].nunique()
    print(f"  {thr:.0%} of docks: usually empty ~8 AM {(e >= USUALLY_MONTHS).sum()}, "
          f"usually full by 6 PM {(f_ >= USUALLY_MONTHS).sum()}")

inst = rel["is_installed"] == 1
print(f"\nReliability proxy (weekdays; threshold = {THRESHOLD:.0%} of docks; "
      f"'usually' = {USUALLY_MONTHS}+ of 3 months):")
for m in MONTHS:
    fm = flows[flows["month"] == m]
    print(f"  {m}: drain flags {int(fm['flag_empty_around_8am'].sum())}, "
          f"fill flags {int(fm['flag_full_by_6pm'].sum())}")
print(f"  Installed roster stations usually empty around 8 AM: {int(rel.loc[inst, 'usually_empty_around_8am'].sum())}")
print(f"  Installed roster stations usually full by 6 PM: {int(rel.loc[inst, 'usually_full_by_6pm'].sum())}")
print(f"  Installed roster stations flagged either way: {int(rel.loc[inst, 'reliability_candidate'].sum())}")
print(f"  Installed stations with no capacity or no trips (cannot be scored): "
      f"{int((inst & rel['max_am_drain_share'].isna()).sum())}")

print("\nSaved:")
for p in [rec_path, prob_path, flow_path, rel_path]:
    print(f"  {p}")