# join_tracts_acs.py
# STEP 2 ONLY: join raw ACS tract data to NYC's official 2020 census tract
# boundaries (shoreline-clipped) and report how well they match.
# No shares, coverage, or need scores are calculated here.

from pathlib import Path

import pandas as pd
import geopandas as gpd

# --- Folder setup ---
PROJECT = Path(__file__).resolve().parent.parent      # the citibike-case folder
EXTERNAL = PROJECT / "data" / "external"
PROCESSED = PROJECT / "data" / "processed"
OUT = PROJECT / "outputs"
PROCESSED.mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)

ACS_FILE = EXTERNAL / "acs2024_5yr_nyc_tracts_raw.csv"
TRACTS_FILE = EXTERNAL / "nyct2020.geojson"

# --- 1. Load both files ---
# dtype=str keeps leading zeros in the tract IDs
acs = pd.read_csv(ACS_FILE, dtype={"GEOID": str, "state": str, "county": str, "tract": str})
tracts = gpd.read_file(TRACTS_FILE)
print(f"ACS rows: {len(acs)}")
print(f"Boundary shapes: {len(tracts)}")
print(f"Boundary coordinate system: {tracts.crs}")

# --- 2. Find the tract ID column in the boundary file ---
# We look for a column named GEOID (any capitalization) instead of assuming.
id_col = next((c for c in tracts.columns if c.lower() == "geoid"), None)
if id_col is None:
    print("\nNo GEOID column found. Boundary file columns are:")
    print(list(tracts.columns))
    raise SystemExit("Send me this column list so we can pick the right ID field.")
tracts["GEOID"] = tracts[id_col].astype(str).str.strip()
print(f"Using boundary ID column: {id_col}")

# --- 3. Basic boundary checks ---
print(f"\nDuplicate GEOIDs in boundaries: {tracts['GEOID'].duplicated().sum()}")
print(f"Boundary GEOIDs not 11 characters: {(tracts['GEOID'].str.len() != 11).sum()}")
print(f"Missing geometries: {tracts.geometry.isna().sum()}")
print(f"Invalid geometries: {(~tracts.geometry.is_valid).sum()}")

# --- 4. Compare IDs in each direction ---
acs_ids = set(acs["GEOID"])
tract_ids = set(tracts["GEOID"])
in_both = acs_ids & tract_ids
acs_only = acs[~acs["GEOID"].isin(tract_ids)]
tracts_only = tracts[~tracts["GEOID"].isin(acs_ids)]

print(f"\nMatched tracts: {len(in_both)}")
print(f"ACS tracts with no boundary shape: {len(acs_only)}")
print(f"Boundary shapes with no ACS row: {len(tracts_only)}")

# Show the unmatched ACS tracts and their population (water-only tracts should be 0)
if len(acs_only):
    print("\nACS tracts with no boundary (GEOID, borough, population):")
    for _, r in acs_only.iterrows():
        print(f"  {r['GEOID']}  {r['borough']}  pop={r['B01003_001E']}")
    print(f"Total population in these tracts: {acs_only['B01003_001E'].sum()}")

if len(tracts_only):
    print("\nBoundary shapes with no ACS row (GEOID):")
    for g in tracts_only["GEOID"]:
        print(f"  {g}")

# --- 5. Join and save (boundary shapes keep all ACS columns) ---
joined = tracts[["GEOID", "geometry"]].merge(acs, on="GEOID", how="left")
joined_path = PROCESSED / "nyc_tracts_acs2024.gpkg"
joined.to_file(joined_path, driver="GPKG")

# Save unmatched lists so they can be reviewed later
audit_path = OUT / "tract_join_audit.csv"
pd.concat([
    acs_only[["GEOID", "borough", "B01003_001E"]].assign(issue="ACS row, no boundary"),
    pd.DataFrame({"GEOID": tracts_only["GEOID"], "issue": "Boundary, no ACS row"}),
], ignore_index=True).to_csv(audit_path, index=False)

print("\nSaved:")
print(f"  {joined_path}")
print(f"  {audit_path}")