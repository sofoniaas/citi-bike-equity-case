# fetch_acs_travel_time.py
# Downloads ACS 2020-2024 5-year table B08136 (aggregate travel time to work, in minutes,
# by means of transportation) for every NYC census tract.
#
# Used by need_score.py to compute the "transit time penalty":
#   average transit commute minutes - average car commute minutes, for workers in the tract.
#
# Needs your Census API key in the CENSUS_API_KEY environment variable (same as before).
# Run from the citibike-case folder:  python scripts/fetch_acs_travel_time.py

import csv
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "data" / "external" / "acs2024_5yr_nyc_tracts_travel_time_raw.csv"
LABELS = PROJECT / "outputs" / "acs_variable_labels_travel_time.csv"
YEAR = 2024
NYC_COUNTIES = "005,047,061,081,085"   # Bronx, Kings, New York, Queens, Richmond

key = os.environ.get("CENSUS_API_KEY", "").strip()
if not key:
    sys.exit("CENSUS_API_KEY is not set. In the terminal: export CENSUS_API_KEY=your_key")

base = f"https://api.census.gov/data/{YEAR}/acs/acs5"
params = {"get": "NAME,group(B08136)", "for": "tract:*",
          "in": ["state:36", f"county:{NYC_COUNTIES}"], "key": key}
url = base + "?" + urllib.parse.urlencode(params, doseq=True)

try:
    with urllib.request.urlopen(url, timeout=120) as r:
        rows = json.loads(r.read().decode())
except Exception as e:
    msg = str(e).replace(key, "***")          # never print the key
    sys.exit(f"Census API request failed: {msg}")

header, data = rows[0], rows[1:]
keep = [c for c in header if c == "NAME" or c in ("state", "county", "tract")
        or (c.startswith("B08136_") and c.endswith("E"))]
idx = [header.index(c) for c in keep]

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["GEOID"] + keep)
    for row in data:
        rec = [row[i] for i in idx]
        geoid = row[header.index("state")] + row[header.index("county")] + row[header.index("tract")]
        w.writerow([geoid] + rec)

# Variable labels, so the team can confirm what each code means
try:
    with urllib.request.urlopen(f"{base}/groups/B08136.json", timeout=60) as r:
        meta = json.loads(r.read().decode())["variables"]
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    with open(LABELS, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variable", "label"])
        for v in sorted(meta):
            if v.endswith("E"):
                w.writerow([v, meta[v]["label"]])
except Exception:
    print("(Could not download labels; data file is still fine.)")

print(f"Tracts downloaded: {len(data)}")
print(f"Saved: {OUT}")
print(f"Labels: {LABELS}")
