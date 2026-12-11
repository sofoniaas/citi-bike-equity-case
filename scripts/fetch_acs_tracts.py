# fetch_acs_tracts.py
# STEP 1 ONLY: download raw ACS 5-year estimates for every census tract in NYC's
# five boroughs, save them unchanged, and print basic checks.
# No shares, need scores, or station coverage are calculated here.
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

# --- Folder setup (works no matter where you run it from) ---
PROJECT = Path(__file__).resolve().parent.parent      # the citibike-case folder
EXTERNAL = PROJECT / "data" / "external"
OUT = PROJECT / "outputs"
EXTERNAL.mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)

# Try the newest ACS 5-year release first; fall back if it is not published.
YEARS_TO_TRY = [2024, 2023]

# NYC's five counties in New York State (state FIPS 36)
COUNTIES = {
    "005": "Bronx",
    "047": "Brooklyn (Kings)",
    "061": "Manhattan (New York)",
    "081": "Queens",
    "085": "Staten Island (Richmond)",
}

# Variable codes to download. Their official labels are saved to
# outputs/acs_variable_labels.csv -- check those labels before using any column.
VARIABLES = [
    "B01003_001",  # total population
    "B17001_001",  # poverty status universe
    "B17001_002",  # below poverty level
    "B19013_001",  # median household income
    "B08201_001",  # households (vehicle availability table)
    "B08201_002",  # households with no vehicle
    "B08301_001",  # workers 16+ (means of transportation to work)
    "B08301_010",  # public transportation (excluding taxicab)
    "B08301_018",  # bicycle
    "B08301_019",  # walked
    "B08301_021",  # worked from home
]


def get_json(url):
    """Download a URL and return the parsed JSON."""
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


# --- 1. Read the API key from your environment ---
api_key = os.environ.get("CENSUS_API_KEY", "").strip()
if not api_key:
    raise SystemExit(
        "CENSUS_API_KEY is not set. In Terminal run:\n"
        '  export CENSUS_API_KEY="your_key_here"\n'
        "then run this script again from the same Terminal window."
    )

# --- 2. Find the newest available ACS 5-year release ---
year = None
for y in YEARS_TO_TRY:
    try:
        # Estimate variables end in "E" (e.g. B01003_001E)
        get_json(f"https://api.census.gov/data/{y}/acs/acs5/variables/B01003_001E.json")
        year = y
        break
    except urllib.error.HTTPError as err:
        # The server answered, but this year is not available
        print(f"ACS 5-year {y} not available (HTTP {err.code}), trying an earlier year...")
    except urllib.error.URLError as err:
        # Could not connect at all (network or certificate problem)
        raise SystemExit(
            f"Could not connect to the Census API: {err.reason}\n"
            "If this mentions CERTIFICATE_VERIFY_FAILED, run in this Terminal window:\n"
            "  export SSL_CERT_FILE=\"$(python3 -c 'import certifi; print(certifi.where())')\""
        )
if year is None:
    raise SystemExit("No ACS 5-year release found in YEARS_TO_TRY.")
print(f"Using ACS 5-year release ending {year} (covers {year - 4}-{year}).")

# --- 3. Save the official label for every variable ---
label_rows = []
for var in VARIABLES:
    info = get_json(f"https://api.census.gov/data/{year}/acs/acs5/variables/{var}E.json")
    label_rows.append({
        "acs_year": year,
        "variable": var,
        "label": info.get("label", ""),
        "concept": info.get("concept", ""),
    })
labels = pd.DataFrame(label_rows)
labels_path = OUT / "acs_variable_labels.csv"
labels.to_csv(labels_path, index=False)

# --- 4. Download tract data one county at a time ---
# Each variable is requested twice: E = estimate, M = margin of error
columns = ["NAME"] + [v + suffix for v in VARIABLES for suffix in ("E", "M")]
base_url = f"https://api.census.gov/data/{year}/acs/acs5"

pieces = []
for county_code, county_name in COUNTIES.items():
    params = {
        "get": ",".join(columns),
        "for": "tract:*",
        "in": f"state:36 county:{county_code}",
        "key": api_key,
    }
    url = base_url + "?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
    try:
        rows = get_json(url)
    except urllib.error.HTTPError as err:
        raise SystemExit(f"Census API error for {county_name}: HTTP {err.code}. Check your key.")
    except ValueError:
        # An invalid key returns a web page instead of data
        raise SystemExit(f"Census API did not return data for {county_name}. Check your key.")

    # First row is the header; the rest are tracts
    county_df = pd.DataFrame(rows[1:], columns=rows[0])
    county_df["borough"] = county_name
    print(f"  {county_name}: {len(county_df)} tracts")
    pieces.append(county_df)

acs = pd.concat(pieces, ignore_index=True)

# --- 5. Build the 11-digit tract ID used by tract boundary files ---
acs["GEOID"] = acs["state"] + acs["county"] + acs["tract"]

# --- 6. Convert numbers; Census uses large negative codes for "not available" ---
# (e.g. -666666666 = estimate could not be computed). These become missing (NA).
number_cols = [c for c in columns if c != "NAME"]
for col in number_cols:
    acs[col] = pd.to_numeric(acs[col], errors="coerce")
    acs.loc[acs[col] < 0, col] = pd.NA

acs = acs[["GEOID", "borough", "NAME", "state", "county", "tract"] + number_cols]
raw_path = EXTERNAL / f"acs{year}_5yr_nyc_tracts_raw.csv"
acs.to_csv(raw_path, index=False)

# --- 7. Print checks (no analysis) ---
print(f"\nTotal tracts downloaded: {len(acs)}")
print(f"Duplicate GEOIDs: {acs['GEOID'].duplicated().sum()}")
print(f"Tracts with zero population (B01003_001E == 0): {(acs['B01003_001E'] == 0).sum()}")
print("\nMissing values per estimate column:")
for var in VARIABLES:
    print(f"  {var}E: {acs[var + 'E'].isna().sum()}")

print("\nSaved:")
print(f"  {raw_path}")
print(f"  {labels_path}")