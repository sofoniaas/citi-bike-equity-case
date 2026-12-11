# need_score.py  (version 3, Nov 7: transit time penalty replaces long transit share)
# Combines the team's need measures into one score per census tract.
#
#   1. Poverty      = share of residents below 200% of the poverty line
#                     (C17002_002..007 / C17002_001)
#   2. No car       = share of households with no vehicle (B08201_002 / B08201_001)
#   3. Transit time penalty = average transit commute minus average car commute, in minutes,
#                     for workers living in the tract (B08134 travel-time bins: transit 062-070,
#                     car/truck/van 012-020; bin midpoints, 60+ min valued at 75 = assumption).
#                     Tracts with fewer than MIN_CAR car commuters use the borough's median car
#                     time. Replaces v2's long_transit_share (kept in the output for reference).
#                     Idea: where transit is much slower than driving, a bike to a faster train
#                     line or straight to the destination can close the gap.
#   4. Transit gap  = share of the tract's area more than GAP_DISTANCE_M (straight-line)
#                     from a subway entrance. Needs data/external/subway_entrances.csv;
#                     if that file is missing, the score runs on measures 1-3 and says so.
#
# Method: each measure becomes a percentile rank (0-1) among ranked tracts; the ranks are
# averaged with WEIGHTS; the top TOP_SHARE is "high need". Median household income is a
# cross-check only. The script also reports:
#   - absolute benchmarks (what "high need" means in real numbers),
#   - how stable the high-need list is when each measure is dropped in turn,
#   - how strongly the measures agree with each other.
#
# Audit fixes in this version: tracts with no proximity data are labeled "no proximity data"
# (v1 wrongly called them "covered"); small denominators are flagged; join counts are printed.
#
# ALL TEAM CHOICES ARE IN THE SETTINGS BLOCK.

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd

# ===================== SETTINGS (team decisions) =====================
WEIGHTS = {                       # equal weights; set one to 0 to leave it out
    "poverty200_share": 1,
    "no_car_share": 1,
    "transit_penalty_min": 1,
    "transit_gap_share": 1,
}
TOP_SHARE = 0.20                  # top fifth = high need
OTHER_CUTOFFS = [0.10, 0.25, 0.33]
MIN_POPULATION = 100              # tracts with fewer residents are not ranked
MIN_BASE = 50                     # households / transit commuters below this get a warning flag
MIN_CAR = 30                      # fewer car commuters than this -> borough median car time
MIDPOINTS = [5, 12, 17, 22, 27, 32, 39.5, 52, 75]   # B08134 bin midpoints (minutes)
GAP_DISTANCE_M = 800              # "far from the subway" = more than ~10-minute walk, straight-line
# =====================================================================

PROJECT = Path(__file__).resolve().parent.parent
TRACTS = PROJECT / "data" / "processed" / "nyc_tracts_acs2024.gpkg"
POV_COMMUTE = PROJECT / "data" / "external" / "acs2024_5yr_nyc_tracts_commute_poverty_raw.csv"
SUBWAY = PROJECT / "data" / "external" / "subway_entrances.csv"
PROX_CANDIDATES = [PROJECT / "outputs" / "tract_station_proximity.csv",
                   PROJECT / "data" / "processed" / "tract_station_proximity.csv"]
OUT = PROJECT / "outputs"
OUT_DATA = PROJECT / "data" / "processed"
FT_PER_M = 3.28084


def num(series):
    """Text to number; Census codes below zero (e.g. -666666666) become missing."""
    s = pd.to_numeric(series, errors="coerce")
    return s.where(s >= 0)


def share(top, bottom):
    """top / bottom, missing when bottom is 0 or missing."""
    return (top / bottom).where(bottom > 0)


def find_col(df, start, label):
    hits = [c for c in df.columns if c.startswith(start)]
    if not hits:
        raise SystemExit(f"Could not find the {label} column (starting '{start}').\n"
                         f"Columns are: {list(df.columns)}")
    return hits[0]


def pick(df, words, label):
    """First column whose lower-case name contains any of `words`."""
    for c in df.columns:
        if any(w in c.lower() for w in words):
            return c
    raise SystemExit(f"Could not find a {label} column in the subway file. Columns are: {list(df.columns)}")


# --- Check inputs ---
for p in [TRACTS, POV_COMMUTE]:
    if not p.exists():
        raise SystemExit(f"Missing file: {p}")
prox_path = next((p for p in PROX_CANDIDATES if p.exists()), None)
if prox_path is None:
    raise SystemExit("Missing tract_station_proximity.csv (looked in outputs/ and data/processed/).")

tracts = gpd.read_file(TRACTS).to_crs(epsg=2263)          # NY State Plane, feet
tracts["GEOID"] = tracts["GEOID"].astype(str).str.zfill(11)
pc = pd.read_csv(POV_COMMUTE, dtype=str)
pc["GEOID"] = pc["GEOID"].str.zfill(11)
prox = pd.read_csv(prox_path, dtype={"GEOID": str})
prox["GEOID"] = prox["GEOID"].str.zfill(11)
print(f"Tracts: {len(tracts)} | poverty/commute rows: {len(pc)} | proximity rows: {len(prox)}")

# --- Measures 1-3 ---
df = tracts[["GEOID", "borough", "geometry"]].copy()
df["population"] = num(tracts["B01003_001E"])
df["median_income"] = num(tracts["B19013_001E"])
df["households"] = num(tracts["B08201_001E"])
df["no_car_share"] = share(num(tracts["B08201_002E"]), df["households"])

pcn = pd.DataFrame({"GEOID": pc["GEOID"]})
pcn["poverty_universe"] = num(pc["C17002_001E"])
below_200 = sum(num(pc[f"C17002_00{i}E"]) for i in range(2, 8))
pcn["poverty200_share"] = share(below_200, pcn["poverty_universe"])
pcn["transit_commuters"] = num(pc["B08134_061E"])
pcn["long_transit_share"] = share(num(pc["B08134_070E"]), pcn["transit_commuters"])


def avg_minutes(first, total_code):
    counts = pd.concat([num(pc[f"B08134_{first + i:03d}E"]) for i in range(9)], axis=1)
    total = num(pc[f"B08134_{total_code:03d}E"])
    return ((counts * MIDPOINTS).sum(axis=1, min_count=1) / total).where(total > 0), total


pcn["avg_transit_min"], _ = avg_minutes(62, 61)
pcn["avg_car_min"], pcn["car_commuters"] = avg_minutes(12, 11)
pcn["avg_car_min"] = pcn["avg_car_min"].where(pcn["car_commuters"] >= MIN_CAR)
df = df.merge(pcn, on="GEOID", how="left")
df["car_time_filled"] = df["avg_car_min"].isna()
df["avg_car_min"] = df["avg_car_min"].fillna(df.groupby("borough")["avg_car_min"].transform("median"))
df["transit_penalty_min"] = df["avg_transit_min"] - df["avg_car_min"]
# Tracts with no transit commuters have no penalty and are not ranked (same as v2).
print(f"Tracts using borough median car time (< {MIN_CAR} car commuters): {int(df['car_time_filled'].sum())}")
print(f"Tracts matched to poverty/commute data: {df['poverty_universe'].notna().sum()} of {len(df)}")

# --- Measure 4: transit gap (optional) ---
weights = dict(WEIGHTS)
if SUBWAY.exists() and weights.get("transit_gap_share", 0) > 0:
    sw = pd.read_csv(SUBWAY)
    lat_c, lon_c = pick(sw, ["latitude", "lat"], "latitude"), pick(sw, ["longitude", "lon"], "longitude")
    entry_c = next((c for c in sw.columns if "entry" in c.lower() and "allowed" in c.lower()), None)
    if entry_c:   # keep entrances where you can get IN
        sw = sw[sw[entry_c].astype(str).str.upper().str.startswith(("Y", "T", "1"))]
    sw = sw.dropna(subset=[lat_c, lon_c])
    ent = gpd.GeoDataFrame(sw, geometry=gpd.points_from_xy(sw[lon_c], sw[lat_c]), crs="EPSG:4326").to_crs(epsg=2263)
    zone = ent.buffer(GAP_DISTANCE_M * FT_PER_M)
    zone = zone.union_all() if hasattr(zone, "union_all") else zone.unary_union
    near = df.geometry.intersection(zone).area
    # round(3): area math leaves tiny leftovers like 0.0000000000000003, which would
    # otherwise rank some fully served tracts above others that are equally served
    df["transit_gap_share"] = (1 - near / df.geometry.area).clip(0, 1).round(3)
    print(f"Subway entrances used: {len(ent)} (gap = more than {GAP_DISTANCE_M} m straight-line)")
else:
    weights["transit_gap_share"] = 0
    df["transit_gap_share"] = np.nan
    print(f"NOTE: {SUBWAY.name} not found -> transit gap left out; score uses 3 measures.")
measures = [m for m, w in weights.items() if w > 0]

# --- Station proximity (from tract_station_proximity.py) ---
area_col = find_col(prox, "share_tract_area_within_400m_installed", "share of tract area near a station")
near_col = find_col(prox, "nearest_station_ft_installed", "nearest station distance")
df = df.merge(prox[["GEOID", area_col, near_col]].rename(
    columns={area_col: "share_area_within_400m", near_col: "nearest_station_ft"}), on="GEOID", how="left")
s = df["share_area_within_400m"]
df["station_access"] = np.select(
    [s.isna(), s == 0, s < 1], ["no proximity data", "uncovered", "partly covered"], default="covered")
print(f"Tracts matched to proximity data: {s.notna().sum()} of {len(df)}")

# --- Flags for shaky estimates (flagged, not dropped) ---
df["small_base_flag"] = (df["households"] < MIN_BASE) | (df["transit_commuters"] < MIN_BASE)

# --- Rank ---
ranked = (df["population"] >= MIN_POPULATION) & df[measures].notna().all(axis=1)
df["ranked"] = ranked


def score(cols):
    w = {m: weights[m] for m in cols}
    pct = {m: df.loc[ranked, m].rank(pct=True) for m in cols}
    sc = sum(pct[m] * w[m] for m in cols) / sum(w.values())
    return sc, pct


df["need_score"], pct = score(measures)
for m in measures:
    df[f"{m}_pctile"] = pct[m]
df["need_rank_pctile"] = df.loc[ranked, "need_score"].rank(pct=True)
df["high_need"] = df["need_rank_pctile"] > (1 - TOP_SHARE)
for c in OTHER_CUTOFFS:
    df[f"top_{round(c * 100)}pct"] = df["need_rank_pctile"] > (1 - c)

# Stability: drop each measure in turn; how often is the tract still high need?
variants = 0
df["times_high_need"] = df["high_need"].fillna(False).astype(int)
if len(measures) > 2:
    for drop in measures:
        sc, _ = score([m for m in measures if m != drop])
        df["times_high_need"] += (sc.rank(pct=True) > (1 - TOP_SHARE)).reindex(df.index, fill_value=False).astype(int)
        variants += 1
df["stable_high_need"] = df["times_high_need"] == variants + 1

# --- Save tract file ---
flags = ["high_need", "stable_high_need", "ranked", "small_base_flag", "car_time_filled"] + \
        [f"top_{round(c * 100)}pct" for c in OTHER_CUTOFFS]
keep = ["GEOID", "borough", "population", "households", "transit_commuters", "car_commuters", "median_income"] + \
       ["poverty200_share", "no_car_share", "transit_penalty_min", "transit_gap_share"] + \
       ["avg_transit_min", "avg_car_min", "long_transit_share"] + \
       [f"{m}_pctile" for m in measures] + \
       ["need_score", "need_rank_pctile", "times_high_need"] + flags + \
       ["share_area_within_400m", "nearest_station_ft", "station_access"]
out = gpd.GeoDataFrame(df[keep + ["geometry"]], geometry="geometry", crs=tracts.crs)
for c in flags:
    out[c] = out[c].fillna(False).astype(int)          # 1/0 is easiest to filter in QGIS
csv_path, gpkg_path = OUT_DATA / "tract_need_score.csv", OUT_DATA / "tract_need_score.gpkg"
out.drop(columns="geometry").to_csv(csv_path, index=False)
out.to_file(gpkg_path, driver="GPKG")

# --- Summaries ---
r, hn = df[ranked], df[ranked & df["high_need"]]
rows = []


def add(section, item, value):
    rows.append({"section": section, "item": item, "value": value})


add("setup", "measures used", ", ".join(measures))
add("tracts", "all tracts", len(df))
add("tracts", f"residential (population >= {MIN_POPULATION})", int((df["population"] >= MIN_POPULATION).sum()))
add("tracts", "ranked (all measures available)", int(ranked.sum()))
add("tracts", f"high need (top {TOP_SHARE:.0%})", len(hn))
add("tracts", "high need in every drop-one-measure variant (stable)", int((ranked & df["stable_high_need"]).sum()))
add("tracts", "high-need tracts with a small-base warning", int(hn["small_base_flag"].sum()))
add("residents", "residents in high-need tracts", int(hn["population"].sum()))

# Benchmarks: what high need means in real numbers (medians across tracts)
for m in measures:
    add("benchmark (median across tracts)", f"{m}: high-need tracts", round(hn[m].median(), 3))
    add("benchmark (median across tracts)", f"{m}: all ranked tracts", round(r[m].median(), 3))

for acc in ["uncovered", "partly covered", "covered", "no proximity data"]:
    sub = hn[hn["station_access"] == acc]
    add("high need by station access", f"{acc}: tracts", len(sub))
    add("high need by station access", f"{acc}: residents", int(sub["population"].sum()))

for b, sub in hn.groupby("borough"):
    unc = sub[sub["station_access"] == "uncovered"]
    add("high need by borough", f"{b}: tracts / uncovered tracts", f"{len(sub)} / {len(unc)}")
    add("high need by borough", f"{b}: residents in uncovered high-need tracts", int(unc["population"].sum()))

for c in OTHER_CUTOFFS + [TOP_SHARE]:
    sel = r[r["need_rank_pctile"] > (1 - c)]
    add("cutoff comparison", f"top {c:.0%}: tracts / uncovered", f"{len(sel)} / {(sel['station_access'] == 'uncovered').sum()}")

inc = r.dropna(subset=["median_income"])
add("income cross-check", "rank correlation, need score vs median income",
    round(inc["need_score"].rank().corr(inc["median_income"].rank()), 3))
add("income cross-check", "median tract income: high need / other ranked",
    f"{inc.loc[inc['high_need'], 'median_income'].median():,.0f} / {inc.loc[~inc['high_need'], 'median_income'].median():,.0f}")

corr = r[measures].rank().corr()
for i, a in enumerate(measures):
    for b in measures[i + 1:]:
        add("agreement between measures", f"rank correlation, {a} vs {b}", round(corr.loc[a, b], 3))

summary = pd.DataFrame(rows)
summary_path = OUT / "need_score_summary.csv"
summary.to_csv(summary_path, index=False)

notes = f"""need_score.py v3 method notes
Measures used: {measures}; weights {weights}.
poverty200_share = C17002_002E..007E / C17002_001E (residents for whom poverty status is known).
no_car_share = B08201_002E / B08201_001E (households).
transit_penalty_min = avg transit commute - avg car commute (minutes), from B08134 bins
  (transit 062-070 over 061; car/truck/van 012-020 over 011), bin midpoints {MIDPOINTS}; 60+ min valued at 75 (assumption).
  Car time uses the borough median where a tract has fewer than {MIN_CAR} car commuters.
  Drivers and transit riders from the same tract may commute to different places, so part of the gap reflects destinations.
  B08136 (aggregate minutes) was not used: suppressed for most NYC tracts.
long_transit_share (v2 measure, kept for reference only) = B08134_070E / B08134_061E.
transit_gap_share = share of tract area more than {GAP_DISTANCE_M} m straight-line from a subway entrance
  (MTA Subway Entrances and Exits: 2024, data.ny.gov i9wp-a4ja); straight-line, not walking distance.
Data: ACS 2020-2024 5-year estimates, 2020 tracts. Negative Census codes treated as missing.
Ranked: population >= {MIN_POPULATION} and every measure available. Percentile ranks, weighted average.
High need = top {TOP_SHARE:.0%}. Stable high need = high need in the full score and in every drop-one-measure score.
small_base_flag = fewer than {MIN_BASE} households or transit commuters (estimate may be unreliable; flagged, not dropped).
Margins of error not yet used. Median income is a cross-check only.
Tract values describe places, not individual riders (ecological inference).
"""
notes_path = OUT / "need_score_method_notes.txt"
notes_path.write_text(notes)

pd.set_option("display.width", 200, "display.max_colwidth", 90)
print("\n" + summary.to_string(index=False))
print("\nSaved:")
for p in [csv_path, gpkg_path, summary_path, notes_path]:
    print(f"  {p}")