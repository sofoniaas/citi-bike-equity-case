# compare_commute_measures.py
# Tests a new third need measure, the TRANSIT TIME PENALTY, against the current one.
#
#   Current measure : long_transit_share  = transit commuters taking 60+ min / all transit commuters
#   New measure     : transit_penalty_min = average transit commute (minutes, from B08134 bins)
#                                           - average car commute (minutes), for workers in the tract
#
# Idea: if driving from a neighborhood takes ~20 minutes but transit takes ~50, transit is the slow,
# unreliable option there, and that is the gap a bike (alone, or to reach a faster train) can close.
#
# This script does NOT change tract_need_score.csv. It only reports how the need score and our
# 35 sites would change if we swapped the measure, so the team can decide.
#
# Inputs (all in citibike-case):
#   data/processed/tract_need_score.gpkg                         (from need_score.py)
#   data/external/acs2024_5yr_nyc_tracts_commute_poverty_raw.csv (has B08134)
#   qgis/candidate_sites.csv                                     (export with X, Y columns)
# Run:  python scripts/compare_commute_measures.py

from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

PROJECT = Path(__file__).resolve().parent.parent
NS = PROJECT / "data" / "processed" / "tract_need_score.gpkg"
COMMUTE = PROJECT / "data" / "external" / "acs2024_5yr_nyc_tracts_commute_poverty_raw.csv"
TIME = PROJECT / "data" / "external" / "acs2024_5yr_nyc_tracts_travel_time_raw.csv"
SITES = PROJECT / "qgis" / "candidate_sites.csv"
OUT = PROJECT / "outputs"
TOP_SHARE = 0.20
MIN_CAR = 30          # fewer car commuters than this -> use the borough's median car time
WALK_M = 400

for p in [NS, COMMUTE]:
    if not p.exists():
        raise SystemExit(f"Missing file: {p}")


def num(s):
    s = pd.to_numeric(s, errors="coerce")
    return s.where(s >= 0)


t = gpd.read_file(NS).to_crs(epsg=2263)
t["GEOID"] = t["GEOID"].astype(str).str.zfill(11)
c = pd.read_csv(COMMUTE, dtype=str); c["GEOID"] = c["GEOID"].str.zfill(11)

# Average commute minutes per mode, from the B08134 travel-time bins (already downloaded).
# B08136 (aggregate minutes) is suppressed (-666666666) for most NYC tracts, so we use the
# bins instead: each bin's commuters x the bin midpoint. 60+ minutes is valued at 75 (assumption).
MIDPOINTS = [5, 12, 17, 22, 27, 32, 39.5, 52, 75]
def avg_minutes(first_code, total_code):
    codes = [f"B08134_{first_code + i:03d}E" for i in range(9)]
    counts = pd.concat([num(c[k]) for k in codes], axis=1)
    total = num(c[f"B08134_{total_code:03d}E"])
    minutes = (counts * MIDPOINTS).sum(axis=1, min_count=1)
    return (minutes / total).where(total > 0), total

avg_transit, transit_n = avg_minutes(62, 61)   # public transportation bins 062-070
avg_car, car_n = avg_minutes(12, 11)           # car, truck or van bins 012-020
x = pd.DataFrame({"GEOID": c["GEOID"], "transit_n": transit_n, "car_n": car_n,
                  "avg_transit_min": avg_transit, "avg_car_min": avg_car.where(car_n >= MIN_CAR)})
t = t.merge(x, on="GEOID", how="left")
boro_car = t.groupby("borough")["avg_car_min"].transform("median")
t["car_time_filled"] = t["avg_car_min"].isna()
t["avg_car_min"] = t["avg_car_min"].fillna(boro_car)
t["transit_penalty_min"] = t["avg_transit_min"] - t["avg_car_min"]
t["penalty_filled"] = t["transit_penalty_min"].isna()
t["transit_penalty_min"] = t["transit_penalty_min"].fillna(t.groupby("borough")["transit_penalty_min"].transform("median"))
t["transit_ratio"] = t["avg_transit_min"] / t["avg_car_min"]

ranked = (t["ranked"] == 1) & t["transit_penalty_min"].notna()
base = ["poverty200_share", "no_car_share", "transit_gap_share"]
base = [b for b in base if t[b].notna().any()]


def high_need(third):
    cols = base + [third]
    pct = sum(t.loc[ranked, col].rank(pct=True) for col in cols) / len(cols)
    return pct.rank(pct=True) > (1 - TOP_SHARE)


t["hn_current"] = high_need("long_transit_share").reindex(t.index, fill_value=False)
t["hn_penalty"] = high_need("transit_penalty_min").reindex(t.index, fill_value=False)

r = t[ranked]
rows = []
add = lambda s, i, v: rows.append({"section": s, "item": i, "value": v})
add("measure", "ranked tracts", int(ranked.sum()))
add("measure", "tracts using borough median car time (few car commuters)", int(r.car_time_filled.sum()))
add("measure", "tracts with no transit commuters (borough median penalty used)", int(r.penalty_filled.sum()))
add("measure", "median avg transit commute, min", round(r.avg_transit_min.median(), 1))
add("measure", "median avg car commute, min", round(r.avg_car_min.median(), 1))
add("measure", "median transit penalty, min", round(r.transit_penalty_min.median(), 1))
for b, g in r.groupby("borough"):
    add("median transit penalty by borough, min", b, round(g.transit_penalty_min.median(), 1))
corr = r[["poverty200_share", "no_car_share", "long_transit_share", "transit_gap_share",
          "transit_penalty_min"]].rank().corr()
for other in ["poverty200_share", "no_car_share", "transit_gap_share", "long_transit_share"]:
    add("rank correlation with transit penalty", other, round(corr.loc["transit_penalty_min", other], 3))
add("high-need list", "current list (60+ min share)", int(r.hn_current.sum()))
add("high-need list", "new list (transit penalty)", int(r.hn_penalty.sum()))
add("high-need list", "in both lists", int((r.hn_current & r.hn_penalty).sum()))
for b, g in r.groupby("borough"):
    add("high-need tracts by borough (current / new)", b, f"{int(g.hn_current.sum())} / {int(g.hn_penalty.sum())}")

# Sites: share of residents within 400 m of each site who live in high-need tracts
site_rows = []
if SITES.exists():
    s = pd.read_csv(SITES)
    lon = "X" if "X" in s.columns else "longitude"
    lat = "Y" if "Y" in s.columns else "latitude"
    s["site_id"] = s["site_id"].astype(str).str.upper()
    sg = gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s[lon], s[lat]), crs="EPSG:4326").to_crs(epsg=2263)
    t["area"] = t.geometry.area
    for _, site in sg.iterrows():
        circle = site.geometry.buffer(WALK_M * 3.28084)
        part = t[t.intersects(circle)].copy()
        part["res"] = part["population"].fillna(0) * part.geometry.intersection(circle).area / part["area"]
        tot = part.res.sum()
        site_rows.append({"site_id": site.site_id, "cluster": site.get("cluster", ""),
                          "residents_within_400m": round(tot),
                          "share_high_need_current": round(part.res[part.hn_current].sum() / tot, 2) if tot else 0,
                          "share_high_need_new": round(part.res[part.hn_penalty].sum() / tot, 2) if tot else 0})
    sites = pd.DataFrame(site_rows)
    sites.to_csv(OUT / "commute_measure_site_check.csv", index=False)
    for cl, g in sites.groupby("cluster"):
        add("sites: avg share of nearby residents in high-need tracts (current / new)", cl,
            f"{g.share_high_need_current.mean():.2f} / {g.share_high_need_new.mean():.2f}")
    add("sites", "sites below 50% high-need under new measure",
        ", ".join(sites.loc[sites.share_high_need_new < 0.5, "site_id"]))
else:
    add("sites", "note", f"{SITES} not found; site check skipped")

summary = pd.DataFrame(rows)
summary.to_csv(OUT / "commute_measure_comparison.csv", index=False)
t.drop(columns="geometry")[["GEOID", "borough", "population", "transit_n", "car_n", "avg_transit_min",
                            "avg_car_min", "car_time_filled", "transit_penalty_min", "transit_ratio",
                            "long_transit_share", "hn_current", "hn_penalty"]] \
    .to_csv(OUT / "tract_transit_penalty.csv", index=False)
pd.set_option("display.width", 200, "display.max_colwidth", 80)
print(summary.to_string(index=False))
print("\nSaved: outputs/commute_measure_comparison.csv, outputs/tract_transit_penalty.csv"
      + (", outputs/commute_measure_site_check.csv" if site_rows else ""))