# bike_type_and_duration_summary.py
#
# Summarizes bike type and trip duration for Citi Bike's January,
# April, and July 2026 trip-data sample.
#
# Outputs:
# - outputs/bike_type_summary_2026.csv
# - outputs/trip_duration_summary_2026.csv
# - outputs/trip_duration_by_bike_type_2026.csv
# - outputs/bike_type_duration_audit_2026.csv
#
# Valid-trip definition:
# - ride_id is nonblank
# - started_at and ended_at parse successfully
# - ended_at is not earlier than started_at
#
# Duration:
# - calculated as ended_at minus started_at, in minutes
# - no long-duration outliers are removed
# - mean, median, and 90th percentile are reported
#
# Important:
# - "electric_bike" and "classic_bike" are reported as supplied in
#   rideable_type. Other values, blanks, or unexpected categories are
#   retained and reported separately rather than silently dropped.

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parent.parent
RAW = PROJECT / "data" / "raw"
OUT = PROJECT / "outputs"
OUT.mkdir(exist_ok=True)

MONTHS = {
    "January 2026": "202601",
    "April 2026": "202604",
    "July 2026": "202607",
}

EXPECTED_FILES = {
    "January 2026": 2,
    "April 2026": 4,
    "July 2026": 5,
}

COLS = [
    "ride_id",
    "rideable_type",
    "started_at",
    "ended_at",
]

# Lower this if your laptop has limited memory; increase only if runs are stable.
CHUNK_SIZE = 250_000


def clean_text(series):
    """Strip whitespace and turn blank strings into missing values."""
    cleaned = series.astype("string").str.strip()
    return cleaned.mask(cleaned == "")


def standardize_bike_type(series):
    """Return clean rideable types while preserving unknown values."""
    cleaned = clean_text(series).fillna("missing_or_blank")
    return cleaned.str.lower()


def duration_summary_row(data, period, rideable_type="All bike types"):
    """Build one duration-summary row from compact valid-trip data."""
    duration = data["duration_minutes"]

    return {
        "period": period,
        "rideable_type": rideable_type,
        "valid_trips": int(len(data)),
        "average_duration_minutes": round(float(duration.mean()), 2),
        "median_duration_minutes": round(float(duration.median()), 2),
        "p90_duration_minutes": round(float(duration.quantile(0.90)), 2),
        "minimum_duration_minutes": round(float(duration.min()), 2),
        "maximum_duration_minutes": round(float(duration.max()), 2),
        "zero_minute_trips": int((duration == 0).sum()),
        "zero_minute_trip_percent": round(
            float(100 * (duration == 0).mean()),
            3,
        ),
    }


def bike_type_summary_table(data, period):
    """Return count and share by observed rideable_type for one period."""
    counts = (
        data.groupby("rideable_type", as_index=False, observed=True)
        .size()
        .rename(columns={"size": "trips"})
    )

    counts["percent_of_valid_trips"] = (
        100 * counts["trips"] / len(data)
    ).round(2)

    counts.insert(0, "period", period)

    return counts.sort_values(
        "trips",
        ascending=False,
    ).reset_index(drop=True)


def read_valid_compact_data(file_path):
    """
    Read one raw CSV in chunks and return only valid rideable_type and duration.
    The compact result is much smaller than retaining the raw four-column file.
    """
    compact_parts = []
    rows_read = 0
    valid_trips = 0

    for chunk in pd.read_csv(
        file_path,
        usecols=COLS,
        dtype=str,
        low_memory=False,
        chunksize=CHUNK_SIZE,
    ):
        rows_read += len(chunk)

        chunk["ride_id"] = clean_text(chunk["ride_id"])
        chunk["rideable_type"] = standardize_bike_type(
            chunk["rideable_type"]
        )

        chunk["started_at"] = pd.to_datetime(
            chunk["started_at"],
            errors="coerce",
        )
        chunk["ended_at"] = pd.to_datetime(
            chunk["ended_at"],
            errors="coerce",
        )

        valid_mask = (
            chunk["ride_id"].notna()
            & chunk["started_at"].notna()
            & chunk["ended_at"].notna()
            & (chunk["ended_at"] >= chunk["started_at"])
        )

        valid = chunk.loc[
            valid_mask,
            ["rideable_type", "started_at", "ended_at"],
        ].copy()

        valid["duration_minutes"] = (
            valid["ended_at"] - valid["started_at"]
        ).dt.total_seconds() / 60

        valid = valid[["rideable_type", "duration_minutes"]]

        valid_trips += len(valid)
        compact_parts.append(valid)

        del chunk, valid

    if compact_parts:
        compact_data = pd.concat(compact_parts, ignore_index=True)
    else:
        compact_data = pd.DataFrame(
            columns=["rideable_type", "duration_minutes"]
        )

    return compact_data, rows_read, valid_trips


month_duration_rows = []
month_bike_type_tables = []
month_duration_by_type_rows = []
audit_rows = []

# This holds only two columns per valid trip, which is considerably smaller
# than storing complete raw CSVs. It enables exact combined median/p90 results.
combined_compact_parts = []


for month, folder in MONTHS.items():
    files = sorted((RAW / folder).glob("*.csv"))

    print(f"\n=== {month}: {len(files)} CSV files found ===")

    if not files:
        raise FileNotFoundError(
            f"No CSV files found in: {RAW / folder}\n"
            "Check that the Citi Bike source files are extracted into this folder."
        )

    expected = EXPECTED_FILES[month]
    if len(files) != expected:
        print(
            f"WARNING: Expected {expected} files for {month}, "
            f"but found {len(files)}."
        )

    month_file_parts = []

    for file_path in files:
        compact_data, rows_read, valid_trips = read_valid_compact_data(
            file_path
        )

        print(
            f"  {file_path.name}: {rows_read:,} rows read | "
            f"{valid_trips:,} valid trips"
        )

        audit_rows.append(
            {
                "month": month,
                "source_file": file_path.name,
                "rows_read": rows_read,
                "valid_trips": valid_trips,
            }
        )

        month_file_parts.append(compact_data)

    month_data = pd.concat(month_file_parts, ignore_index=True)
    del month_file_parts

    if month_data.empty:
        raise SystemExit(
            f"No valid trips remained in {month}; cannot create summary."
        )

    month_duration_rows.append(
        duration_summary_row(month_data, month)
    )

    month_bike_type_tables.append(
        bike_type_summary_table(month_data, month)
    )

    for bike_type, group in month_data.groupby(
        "rideable_type",
        observed=True,
    ):
        month_duration_by_type_rows.append(
            duration_summary_row(
                group,
                period=month,
                rideable_type=bike_type,
            )
        )

    combined_compact_parts.append(month_data)

    print(
        f"  {month} summary: {len(month_data):,} valid trips | "
        f"mean {month_data['duration_minutes'].mean():.2f} min | "
        f"median {month_data['duration_minutes'].median():.2f} min"
    )


# Exact combined statistics across all three sampled months.
combined_data = pd.concat(combined_compact_parts, ignore_index=True)
del combined_compact_parts

combined_period = "Combined Jan + Apr + Jul 2026"

duration_summary = pd.DataFrame(
    month_duration_rows
    + [
        duration_summary_row(
            combined_data,
            period=combined_period,
        )
    ]
)

bike_type_summary = pd.concat(
    month_bike_type_tables
    + [
        bike_type_summary_table(
            combined_data,
            period=combined_period,
        )
    ],
    ignore_index=True,
)

for bike_type, group in combined_data.groupby(
    "rideable_type",
    observed=True,
):
    month_duration_by_type_rows.append(
        duration_summary_row(
            group,
            period=combined_period,
            rideable_type=bike_type,
        )
    )

duration_by_type_summary = (
    pd.DataFrame(month_duration_by_type_rows)
    .sort_values(
        ["period", "valid_trips"],
        ascending=[True, False],
    )
    .reset_index(drop=True)
)

audit = pd.DataFrame(audit_rows)


# Save outputs.
bike_type_path = OUT / "bike_type_summary_2026.csv"
duration_path = OUT / "trip_duration_summary_2026.csv"
duration_by_type_path = OUT / "trip_duration_by_bike_type_2026.csv"
audit_path = OUT / "bike_type_duration_audit_2026.csv"

bike_type_summary.to_csv(bike_type_path, index=False)
duration_summary.to_csv(duration_path, index=False)
duration_by_type_summary.to_csv(duration_by_type_path, index=False)
audit.to_csv(audit_path, index=False)


# Print presentation-ready results.
print("\n=== Bike type usage ===")
print(bike_type_summary.to_string(index=False))

print("\n=== Overall trip duration ===")
print(duration_summary.to_string(index=False))

print("\n=== Duration by bike type ===")
print(duration_by_type_summary.to_string(index=False))

print("\n=== Saved files ===")
print(f"  {bike_type_path}")
print(f"  {duration_path}")
print(f"  {duration_by_type_path}")
print(f"  {audit_path}")