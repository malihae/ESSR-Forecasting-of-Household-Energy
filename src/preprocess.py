"""Clean a raw HEMS export into the project's monthly MJ table.

Expected raw columns: household_id, month, pv (kWh), elec (kWh), gas (m3).
That is the shape of the private HEMS export used in the paper; adjust the
column names with the flags if yours differ.

    python -m src.preprocess raw/hems.csv --out data/households.csv
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from .utils import TARGETS, load_config, project_path


def clean(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    frame = raw.copy()
    frame["month"] = pd.to_datetime(frame["month"], errors="coerce")
    for column in TARGETS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame["pv"] = frame["pv"] * float(cfg["mj_per_kwh"])
    frame["elec"] = frame["elec"] * float(cfg["mj_per_kwh"])
    frame["gas"] = frame["gas"] * float(cfg["mj_per_m3_gas"])

    frame = frame.sort_values(["household_id", "month"])
    counts = frame.groupby("household_id")["month"].transform("count")
    frame = frame[counts == counts.max()]
    frame = frame.dropna(subset=list(TARGETS))
    frame = frame[(frame[list(TARGETS)] >= 0).all(axis=1)]
    frame = frame.drop_duplicates(["household_id", "month"])
    return frame.reset_index(drop=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_csv")
    parser.add_argument("--out", default="data/households.csv")
    parser.add_argument("--id", default="household_id", help="raw id column name")
    parser.add_argument("--month", default="month", help="raw month column name")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    raw = pd.read_csv(project_path(args.raw_csv)).rename(
        columns={args.id: "household_id", args.month: "month"}
    )
    missing = [column for column in ("household_id", "month", *TARGETS) if column not in raw.columns]
    if missing:
        print(f"error: raw file is missing {', '.join(missing)}", file=sys.stderr)
        return 1

    cleaned = clean(raw, cfg)
    destination = project_path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(destination, index=False)
    print(
        f"wrote {destination}: {cleaned['household_id'].nunique()} households, "
        f"{len(cleaned):,} rows, {cleaned['month'].min():%Y-%m} to {cleaned['month'].max():%Y-%m}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
