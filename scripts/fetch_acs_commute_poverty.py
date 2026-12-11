# fetch_acs_commute_poverty.py
# Downloads three more ACS 5-year tables for every NYC census tract and saves them raw:
#   B08303  Travel time to work (workers who did not work from home)
#   B08134  Means of transportation to work by travel time to work
#   C17002  Ratio of income to poverty level (for "below 200% of poverty")
# Every band, estimate (E) and margin of error (M) is kept.
# No shares, cutoffs or need scores are calculated here.
#
# Your Census API key is read from the CENSUS_API_KEY environment variable.
# It is never written to a file or printed.

from pathlib import Path
import json
import os
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

# --- Folder setup ---
PROJECT = Path(__file__).resolve().parent.parent      # the citibike-case folder
EXTERNAL = PROJECT / "data" / "external"
OUT = PROJECT / "outputs"
EXTERNAL.mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)

YEAR = 2024   # same ACS 5-year release as the first census download (2020-2024)

COUNTIES = {
    "005": "Bronx",
    "047": "Brooklyn (Kings)",
    "061": "Manhattan (New York)",
    "081": "Queens",
    "085": "Staten Island (Richmond)",
}

TABLES = {
    "B08303": "Travel time to work",
    "B08134": "Means of transportation to work by travel time to work",
    "C17002": "Ratio of income to poverty level in the past 12 months",
}


def get_json(url):
    """Download a URL and return the parsed JSON."""
    with urllib.request.urlopen(url, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch(url, what):
    """get_json with plain-language error messages."""
    try:
        return get_json(url)
    except urllib.error.HTTPError as err:
        raise SystemExit(f"Census API error for {what}: HTTP {err.code}. Check your key.")
    except urllib.error.URLError as err:
        raise SystemExit(
            f"Could not connect to the Census API: {err.reason}\n"
            "If this mentions CERTIFICATE_VERIFY_FAILED, run in this Terminal window:\n"
            "  export SSL_CERT_FILE=\"$(python3 -c 'import certifi; print(certifi.where())')\"")
    except ValueError:
        # An invalid key returns a web page instead of data
        raise SystemExit(f"Census API did not return data for {what}. Check your key.")


# --- 1. Read the API key from your environment ---
api_key = os.environ.get("CENSUS_API_KEY", "").strip()
if not api_key:
    raise SystemExit(
        "CENSUS_API_KEY is not set. In Terminal run:\n"
        '  export CENSUS_API_KEY="your_key_here"\n'
        "then run this script again from the same Terminal window.")

# --- 2. Save the official label of every variable in the three tables ---
label_rows = []
for table in TABLES:
    info = fetch(f"https://api.census.gov/data/{YEAR}/acs/acs5/groups/{table}.json",
                 f"the {table} label list")
    for var, meta in info["variables"].items():
        if var.startswith(table + "_") and var.endswith("E"):     # estimates only
            label_rows.append({"acs_year": YEAR, "table": table, "variable": var[:-1],
                               "label": meta.get("label", ""), "concept": meta.get("concept", "")})
labels = pd.DataFrame(label_rows).sort_values(["table", "variable"])
labels_path = OUT / "acs_variable_labels_commute_poverty.csv"
labels.to_csv(labels_path, index=False)
print(f"ACS 5-year {YEAR} labels saved for: " +
      ", ".join(f"{t} ({(labels['table'] == t).sum()} variables)" for t in TABLES))

# --- 3. Download each table for each borough, one request at a time ---
ID_COLS = ["state", "county", "tract"]
pieces = []
for county_code, county_name in COUNTIES.items():
    county_df = None
    for table in TABLES:
        params = {"get": f"group({table})", "for": "tract:*",
                  "in": f"state:36 county:{county_code}", "key": api_key}
        url = (f"https://api.census.gov/data/{YEAR}/acs/acs5?"
               + urllib.parse.urlencode(params, quote_via=urllib.parse.quote))
        rows = fetch(url, f"{table} in {county_name}")
        df = pd.DataFrame(rows[1:], columns=rows[0])
        # Keep estimates (E) and margins of error (M); drop annotation columns (EA, MA)
        value_cols = [c for c in df.columns
                      if c.startswith(table + "_") and (c.endswith("E") or c.endswith("M"))]
        df = df[ID_COLS + value_cols]
        county_df = df if county_df is None else county_df.merge(df, on=ID_COLS, how="outer")
    county_df["borough"] = county_name
    print(f"  {county_name}: {len(county_df)} tracts")
    pieces.append(county_df)

acs = pd.concat(pieces, ignore_index=True)
acs["GEOID"] = acs["state"] + acs["county"] + acs["tract"]

# --- 4. Convert numbers; Census uses large negative codes for "not available" ---
value_cols = [c for c in acs.columns if c.split("_")[0] in TABLES]
for col in value_cols:
    acs[col] = pd.to_numeric(acs[col], errors="coerce")
    acs.loc[acs[col] < 0, col] = pd.NA

acs = acs[["GEOID", "borough"] + ID_COLS + sorted(value_cols)]
raw_path = EXTERNAL / f"acs{YEAR}_5yr_nyc_tracts_commute_poverty_raw.csv"
acs.to_csv(raw_path, index=False)

# --- 5. Print checks (no analysis) ---
print(f"\nTotal tracts downloaded: {len(acs)}")
print(f"Duplicate GEOIDs: {acs['GEOID'].duplicated().sum()}")
print(f"Columns saved (estimates + margins of error): {len(value_cols)}")
print("\nMissing values in each table's total (_001E):")
for table in TABLES:
    col = f"{table}_001E"
    if col in acs.columns:
        print(f"  {col}: {acs[col].isna().sum()} missing, {(acs[col] == 0).sum()} zero")
    else:
        print(f"  {col}: NOT FOUND - check the labels file")

print("\nSaved:")
print(f"  {raw_path}")
print(f"  {labels_path}")