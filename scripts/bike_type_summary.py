from pathlib import Path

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

COLS = [
    "ride_id",
    "rideable_type",
    "started_at",
    "ended_at",
]


def clean_text(series):
    cleaned = series.astype("string").str.strip()
    return cleaned.mask(cleaned == "")


results = []
overall_parts = []

for month, folder in MONTHS.items():
    month_parts = []
    month_rows_read = 0
    month_valid_trips = 0

    for file in sorted((RAW / folder).glob("*.csv")):
        trips = pd.read_csv(
            file,
            usecols=COLS,
            dtype=str,
            low_memory=False,
        )

        month_rows_read += len(trips)

        trips["ride_id"] = clean_text(trips["ride_id"])
        trips["rideable_type"] = clean_text(trips["rideable_type"]).fillna(
            "missing_or_blank"
        )

        trips["started_at"] = pd.to_datetime(
            trips["started_at"],
            errors="coerce",
        )
        trips["ended_at"] = pd.to_datetime(
            trips["ended_at"],
            errors="coerce",
        )

        valid = trips[
            trips["ride_id"].notna()
            & trips["started_at"].notna()
            & trips["ended_at"].notna()
            & (trips["ended_at"] >= trips["started_at"])
        ].copy()

        month_valid_trips += len(valid)

        counts = (
            valid.groupby("rideable_type", as_index=False)
            .size()
            .rename(columns={"size": "trips"})
        )

        month_parts.append(counts)
        overall_parts.append(counts)

        del trips, valid, counts

    month_counts = (
        pd.concat(month_parts, ignore_index=True)
        .groupby("rideable_type", as_index=False)["trips"]
        .sum()
    )

    month_total = month_counts["trips"].sum()

    for _, row in month_counts.iterrows():
        results.append(
            {
                "period": month,
                "rideable_type": row["rideable_type"],
                "trips": int(row["trips"]),
                "percent_of_valid_trips": round(
                    100 * row["trips"] / month_total,
                    2,
                ),
            }
        )

    print(
        f"{month}: {month_rows_read:,} rows read | "
        f"{month_valid_trips:,} valid trips"
    )


overall_counts = (
    pd.concat(overall_parts, ignore_index=True)
    .groupby("rideable_type", as_index=False)["trips"]
    .sum()
)

overall_total = overall_counts["trips"].sum()

for _, row in overall_counts.iterrows():
    results.append(
        {
            "period": "Combined Jan + Apr + Jul 2026",
            "rideable_type": row["rideable_type"],
            "trips": int(row["trips"]),
            "percent_of_valid_trips": round(
                100 * row["trips"] / overall_total,
                2,
            ),
        }
    )


summary = pd.DataFrame(results).sort_values(
    ["period", "trips"],
    ascending=[True, False],
)

output_path = OUT / "bike_type_summary_2026.csv"
summary.to_csv(output_path, index=False)

print("\nBike-type summary:")
print(summary.to_string(index=False))

print(f"\nSaved: {output_path}")