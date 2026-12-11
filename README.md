# Equity on Two Wheels: Citi Bike Expansion Analysis

**1st place, Equity on Two Wheels Case Competition (Citi), December 2026**, the only all-freshman team in the field.

The challenge: decide where Citi Bike should expand in New York City with a $3.5M budget, using an equity-first lens.

## Result

- **34 connected stations** across East New York (Brooklyn) and Soundview and Parkchester/Clason Point (Bronx), for **$3.05M** of the $3.5M budget
- **~162,900 residents** of high-need census tracts newly within a 400 m walk of a station
- **$380K reserved** to add 200 docks at 20 overcrowded existing stations, with the rest held as a contingency reserve

## My role

Data, Demographics, and GIS & Siting Lead on a six-person team. I built the data pipeline in this repo: trip analysis, the tract-level need score, station proximity, and the candidate-site maps used to place stations.

## Method

1. **Trips.** Analyzed ~10.7M Citi Bike trips (January, April and July 2026) for seasonality, bike type, trip duration, ride distance and station activity. Station IDs were reconciled against the October 1, 2026 GBFS station roster.
2. **Need score.** Built a 4-factor score for every NYC census tract from ACS 2020-2024 5-year estimates and MTA subway data:
   - poverty (share of residents below 200% of the poverty line)
   - households with no vehicle
   - transit time penalty (average transit commute minus average car commute)
   - transit gap (share of tract area more than 800 m from a subway entrance)

   Each measure is converted to a percentile rank and averaged with equal weights; the top 20% of tracts are flagged as high need (444 tracts). The script also tests how stable that list is when each measure is dropped in turn.
3. **Proximity.** Measured each tract's straight-line distance to the 2,341 installed NYC stations to find high-need tracts without nearby service.
4. **Siting.** Mapped candidate sites in QGIS and checked exact locations with satellite and Street View imagery around hydrants, driveways, tree pits and construction.

Full assumptions and caveats are in `outputs/need_score_method_notes.txt`.

## Repository layout

| Folder | Contents |
| --- | --- |
| `scripts/` | Python pipeline (pandas, GeoPandas, DuckDB) |
| `data/` | ACS tables, tract boundaries, GBFS station snapshot, processed GeoPackages |
| `outputs/` | Summary tables, audit files, method notes and maps |
| `qgis/` | QGIS project and candidate-site layers |

## Running it

Main steps, in order:

1. `fetch_acs_tracts.py`, `fetch_acs_commute_poverty.py`: download ACS tract data (needs a free Census API key in the `CENSUS_API_KEY` environment variable)
2. `join_tracts_acs.py`: join ACS data to 2020 tract boundaries
3. `join_station_tracts.py`: join the GBFS station roster to tracts
4. `tract_station_proximity.py`: tract-to-station proximity
5. `need_score.py`: build the need score

The trip-level scripts (`seasonal_summary.py`, `ride_distance.py`, `station_activity_map.py` and others) need the raw monthly trip files, which are too large for GitHub. Download the January, April and July 2026 files from [Citi Bike System Data](https://citibikenyc.com/system-data) and place them in `data/raw/`.

## Data sources

- Citi Bike trip data and GBFS station feed (Lyft / Citi Bike)
- U.S. Census Bureau, American Community Survey 2020-2024 5-year estimates
- NYC Department of City Planning: 2020 census tracts and borough boundaries
- MTA Subway Entrances and Exits: 2024 (data.ny.gov)

## Team

Built with my teammates Jhon Arizaga, Daniel Lipinski, Eyuel Amare, Seojun Moon, and Aron Workneh. Thank you to our Citi advisors for their guidance.
