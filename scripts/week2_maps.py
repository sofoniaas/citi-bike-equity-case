# week2_maps.py
# Makes three sanity-check maps (Demographics Lead and GIS Lead, Week 2):
#   1. Median household income by tract
#   2. Share of households with no vehicle by tract
#   3. Installed Citi Bike stations with 400 m straight-line circles (provisional)
# Maps only: no coverage statistics, need scores, or site selection.

from pathlib import Path

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.patches import Patch

# --- Folder setup ---
PROJECT = Path(__file__).resolve().parent.parent      # the citibike-case folder
PROCESSED = PROJECT / "data" / "processed"
OUT = PROJECT / "outputs"
OUT.mkdir(exist_ok=True)

TRACT_FILE = PROCESSED / "nyc_tracts_acs2024.gpkg"
STATION_FILE = PROCESSED / "stations_nyc_20261001.gpkg"

MAP_CRS = "EPSG:2263"          # NY State Plane, units = US feet
BUFFER_FT = 400 * 3.28084      # 400 meters in feet (about 1,312 ft)
MISSING_COLOR = "#d9d9d9"      # grey for tracts with no estimate

for path in [TRACT_FILE, STATION_FILE]:
    if not path.exists():
        raise SystemExit(f"Missing input file: {path}")

tracts = gpd.read_file(TRACT_FILE).to_crs(MAP_CRS)
print(f"Tracts loaded: {len(tracts)}")


def dissolve(geoseries):
    """Merge overlapping shapes into one (works on old and new GeoPandas)."""
    return geoseries.union_all() if hasattr(geoseries, "union_all") else geoseries.unary_union


def add_footnote(ax, text):
    """Place a footnote just under the map (avoids a large blank band at the bottom)."""
    ax.annotate(text, xy=(0.5, -0.01), xycoords="axes fraction", ha="center", va="top",
                fontsize=8, wrap=True)


def quintile_map(gdf, value_col, labels_fmt, title, legend_title, footnote, out_path):
    """Draw a 5-class (quintile) choropleth. Missing values are shown in grey."""
    has_value = gdf[value_col].notna()
    codes, bins = pd.qcut(gdf.loc[has_value, value_col], q=5, labels=False,
                          retbins=True, duplicates="drop")
    n_classes = len(bins) - 1
    colors = [colormaps["viridis"](i / max(n_classes - 1, 1)) for i in range(n_classes)]
    labels = [labels_fmt(bins[i], bins[i + 1]) for i in range(n_classes)]

    fig, ax = plt.subplots(figsize=(10, 11))
    gdf[~has_value].plot(ax=ax, color=MISSING_COLOR, edgecolor="white", linewidth=0.1)
    with_value = gdf[has_value]
    for i in range(n_classes):
        with_value[codes == i].plot(ax=ax, color=colors[i], edgecolor="white", linewidth=0.1)

    handles = [Patch(facecolor=colors[i], label=labels[i]) for i in range(n_classes)]
    handles.append(Patch(facecolor=MISSING_COLOR, label="No estimate"))
    ax.legend(handles=handles, title=legend_title, loc="upper left", fontsize=8)
    ax.set_title(title, fontsize=13)
    ax.set_axis_off()
    add_footnote(ax, footnote)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  tracts with a value: {int(has_value.sum())}, grey (no estimate): {int((~has_value).sum())}")
    print(f"  saved {out_path}")


# ======================================================================
# Map 1: Median household income
# ======================================================================
print("\nMap 1: median household income")
quintile_map(
    tracts, "B19013_001E",
    # "\\$" prints a real dollar sign (a plain "$" pair turns on matplotlib's math mode).
    # 250,001 is the Census top-code, meaning "$250,000 or more".
    labels_fmt=lambda lo, hi: (f"\\${lo:,.0f} – \\$250,000+" if hi >= 250001
                               else f"\\${lo:,.0f} – \\${hi:,.0f}"),
    title="Median Household Income by Census Tract, NYC (ACS 2020–2024)",
    legend_title="Quintiles (2024 dollars)",
    footnote=("Source: ACS 5-year 2020–2024, Table B19013; NYC DCP 2020 census tracts (shoreline-clipped). "
              "Grey = no published estimate (no residents or too few households). "
              "Census caps the highest incomes, so the top class is approximate."),
    out_path=OUT / "map_income_by_tract.png",
)

# ======================================================================
# Map 2: Share of households with no vehicle
# ======================================================================
print("\nMap 2: households with no vehicle")
households = tracts["B08201_001E"]
tracts["no_vehicle_share"] = (tracts["B08201_002E"] / households).where(households > 0)
quintile_map(
    tracts, "no_vehicle_share",
    labels_fmt=lambda lo, hi: f"{lo:.0%} – {hi:.0%}",
    title="Households With No Vehicle Available by Census Tract, NYC (ACS 2020–2024)",
    legend_title="Share of households (quintiles)",
    footnote=("Source: ACS 5-year 2020–2024, Table B08201 (no vehicle ÷ total households). "
              "Share of households, not people. Grey = no households. "
              "Tract estimates have margins of error."),
    out_path=OUT / "map_no_vehicle_by_tract.png",
)

# ======================================================================
# Map 3: Installed stations with provisional 400 m circles
# ======================================================================
print("\nMap 3: installed stations with 400 m circles")
stations = gpd.read_file(STATION_FILE).to_crs(MAP_CRS)
installed = stations[stations["is_installed"] == 1]
circles = gpd.GeoSeries([dissolve(installed.buffer(BUFFER_FT))], crs=MAP_CRS)

fig, ax = plt.subplots(figsize=(10, 11))
tracts.plot(ax=ax, color="#f2f2f2", edgecolor="#bdbdbd", linewidth=0.15)
circles.plot(ax=ax, color="#3182bd", alpha=0.35, edgecolor="none")
installed.plot(ax=ax, color="#08306b", markersize=0.6)
ax.legend(handles=[
    Patch(facecolor="#3182bd", alpha=0.35, label="Within 400 m straight-line of a station"),
    Patch(facecolor="#08306b", label="Installed station"),
], loc="upper left", fontsize=8)
ax.set_title("Citi Bike Station Proximity — First Pass, Provisional", fontsize=13)
ax.set_axis_off()
add_footnote(ax, (f"{len(installed):,} installed NYC stations, GBFS roster Oct 1, 2026. "
                  "Circles show 400 m straight-line proximity, NOT walking access; "
                  "a street-network walkshed will replace this. Tracts: NYC DCP 2020."))
out_path = OUT / "map_station_400m_provisional.png"
fig.savefig(out_path, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"  installed stations plotted: {len(installed)}")
print(f"  saved {out_path}")