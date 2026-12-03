"""Build a monthly household table from a public dataset URL.

The dataset is never committed. Point this script at a download link and it
fetches, aggregates and writes a normalised CSV. The default link is a
self-hosted copy of the Ausgrid Solar Home Electricity Data (300 homes,
half-hourly, July 2010 to June 2013), published under CC BY 3.0 Australia.
Ausgrid no longer hosts the files on its own site.

Ausgrid has no gas meter, so the written table sets gas = 0 and the ESSR
reduces to PV / electricity. That is a documented deviation, not an accident.

Usage
-----
    python -m src.fetch_public_data
    python -m src.fetch_public_data --url <csv-or-zip-url>
    python -m src.fetch_public_data --zip raw/ausgrid.zip --n 39
    python -m src.fetch_public_data --csv raw/halfhourly.csv --n 39

The script prints the detected columns before it aggregates, and refuses to
guess silently when it cannot find a usable time, category and value column.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import ROOT, project_path

DEFAULT_URL = "https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip"
LICENCE = "Creative Commons Attribution 3.0 Australia"
DATASET_NAME = "Ausgrid Solar Home Electricity Data"

TIME_COLUMN = re.compile(r"^\d{1,2}:\d{2}$")
ID_CANDIDATES = ("customer", "customer id", "customer_id", "household_id", "id")
DATE_CANDIDATES = ("date", "consumption month", "datetime", "month", "timestamp")
CATEGORY_CANDIDATES = ("consumption category", "category", "type", "netwk bill rate type")
GENERATION_COLUMNS = ("gg", "gross_generation", "generation", "sgr", "pgr", "ogr")
CONSUMPTION_COLUMNS = ("gc", "general_consumption", "consumption", "sc", "pk", "op")


def _log(message: str) -> None:
    print(message, flush=True)


def download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        _log(f"using cached download: {destination} ({destination.stat().st_size / 1e6:.1f} MB)")
        return destination

    _log(f"downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "essr-forecasting/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, open(destination, "wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        read = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            read += len(chunk)
            if total:
                print(f"\r  {read / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    return destination


def _find(columns, candidates) -> str | None:
    lowered = {str(column).strip().lower(): column for column in columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def _open_member(path: Path, member: str | None):
    if member is None:
        return open(path, "rb")
    archive = zipfile.ZipFile(path)
    return archive.open(member, "r")


def _read_csv(path: Path, member: str | None = None) -> pd.DataFrame:
    """Read a CSV that may start with a free-text note row."""
    for skip in (1, 0):
        with _open_member(path, member) as handle:
            frame = pd.read_csv(handle, skiprows=skip, low_memory=False)
        columns = [str(column).strip() for column in frame.columns]
        if _find(columns, ID_CANDIDATES):
            frame.columns = columns
            return frame
    raise ValueError(f"could not find an id column in {member or path.name}; columns={columns}")


def _monthly_from_wide(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    id_column = _find(frame.columns, ID_CANDIDATES)
    date_column = _find(frame.columns, DATE_CANDIDATES)
    category_column = _find(frame.columns, CATEGORY_CANDIDATES)
    time_columns = [column for column in frame.columns if TIME_COLUMN.match(str(column).strip())]
    if not id_column or not date_column or not time_columns:
        raise ValueError(
            "wide layout needs an id, a date and half-hour columns "
            f"(id={id_column}, date={date_column}, time columns={len(time_columns)})"
        )

    frame = frame.copy()
    # Ausgrid writes 1-Jul-10. Try the known formats before the slow generic
    # parser so the behaviour does not depend on the machine's locale/version.
    parsed = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    for date_format in ("%d-%b-%y", "%d/%m/%Y", "%Y-%m-%d", "%d-%b-%Y"):
        missing = parsed.isna()
        if not missing.any():
            break
        parsed.loc[missing] = pd.to_datetime(
            frame.loc[missing, date_column], format=date_format, errors="coerce"
        )
    if parsed.isna().mean() > 0.05:
        parsed = pd.to_datetime(frame[date_column], dayfirst=True, errors="coerce")
    frame[date_column] = parsed
    if frame[date_column].isna().any():
        raise ValueError("some dates could not be parsed even after trying day-first and month-first")

    frame["_month"] = frame[date_column].dt.to_period("M").dt.to_timestamp()
    values = frame[time_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    frame["_energy"] = values.sum(axis=1)

    if category_column is None:
        raise ValueError(
            "wide layout has no category column; cannot separate generation from consumption"
        )

    frame["_category"] = frame[category_column].astype(str).str.strip().str.upper()
    grouped = frame.groupby([id_column, "_month", "_category"], as_index=False)["_energy"].sum()

    generations = set(GENERATION_COLUMNS)
    consumptions = set(CONSUMPTION_COLUMNS)
    pivot = grouped.pivot_table(index=[id_column, "_month"], columns="_category", values="_energy", aggfunc="sum")
    pivot.columns = [str(column).strip().upper() for column in pivot.columns]

    generation_columns = [column for column in pivot.columns if column.lower() in generations]
    consumption_columns = [column for column in pivot.columns if column.lower() in consumptions]
    if not generation_columns or not consumption_columns:
        raise ValueError(f"categories {list(pivot.columns)} do not contain both generation and consumption")
    if len(generation_columns) > 1 or len(consumption_columns) > 1:
        _log(
            "  several candidate categories found; using "
            f"{generation_columns[0]} for PV and {consumption_columns[0]} for electricity"
        )

    output = pd.DataFrame(
        {
            "pv": pivot[generation_columns[0]].fillna(0.0),
            "elec": pivot[consumption_columns[0]].fillna(0.0),
        }
    ).reset_index()
    output = output.rename(columns={id_column: "source_id", "_month": "month"})
    return output, {"layout": "wide-half-hourly", "categories": list(pivot.columns)}


def _monthly_from_long(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    id_column = _find(frame.columns, ID_CANDIDATES)
    date_column = _find(frame.columns, DATE_CANDIDATES)
    category_column = _find(frame.columns, CATEGORY_CANDIDATES)
    value_column = _find(frame.columns, ("sum", "value", "energy", "kwh"))
    if not id_column or not date_column or not value_column:
        raise ValueError("long layout needs id, date and value columns")

    frame = frame.copy()
    frame["_energy"] = pd.to_numeric(frame[value_column], errors="coerce").fillna(0.0)
    frame["_month"] = pd.to_datetime(frame[date_column], dayfirst=True, errors="coerce").dt.to_period("M").dt.to_timestamp()
    if frame["_month"].isna().any():
        raise ValueError("some months could not be parsed in the long layout")

    if category_column:
        frame["_category"] = frame[category_column].astype(str).str.strip().str.upper()
        pivot = frame.pivot_table(index=[id_column, "_month"], columns="_category", values="_energy", aggfunc="sum")
        generation = [c for c in pivot.columns if str(c).lower() in GENERATION_COLUMNS]
        consumption = [c for c in pivot.columns if str(c).lower() in CONSUMPTION_COLUMNS]
        if not generation or not consumption:
            raise ValueError(f"categories {list(pivot.columns)} do not separate PV from electricity")
        output = pd.DataFrame({"pv": pivot[generation[0]].fillna(0.0), "elec": pivot[consumption[0]].fillna(0.0)}).reset_index()
    else:
        output = frame.groupby([id_column, "_month"], as_index=False)["_energy"].sum()
        output = output.rename(columns={"_energy": "elec"})
        output["pv"] = 0.0

    output = output.rename(columns={id_column: "source_id", "_month": "month"})
    return output, {"layout": "long", "value_column": value_column}


def _dataset_members(path: Path) -> list[str]:
    if path.suffix.lower() != ".zip":
        return [None]
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
    csvs = [name for name in names if name.lower().endswith(".csv") and not name.startswith("__MACOSX")]
    if not csvs:
        raise ValueError(f"no CSV members inside {path}")
    return sorted(csvs)


def build(args) -> Path:
    source = project_path(args.zip or args.csv) if (args.zip or args.csv) else None
    if source is None:
        source = download(args.url, project_path(args.download_dir) / "ausgrid_solar_home.zip")
    if not source.exists():
        raise FileNotFoundError(source)

    frames, layouts = [], []
    for member in _dataset_members(source):
        name = member or source.name
        if "monthly" in name.lower():
            _log(f"  skipping {name} (billing-format monthly file; half-hourly files are cleaner)")
            continue
        _log(f"  reading {name}")
        raw = _read_csv(source, member)
        columns = list(raw.columns)
        _log(f"    {len(raw):,} rows; columns: {', '.join(map(str, columns[:8]))} ...")
        if any(TIME_COLUMN.match(str(column).strip()) for column in columns):
            monthly, layout = _monthly_from_wide(raw)
        else:
            monthly, layout = _monthly_from_long(raw)
        _log(f"    aggregated {monthly['source_id'].nunique()} households, layout={layout['layout']}")
        frames.append(monthly)
        layouts.append(layout)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.groupby(["source_id", "month"], as_index=False)[["pv", "elec"]].sum()
    combined["source_id"] = combined["source_id"].astype(str)

    # Unit conversion: the meter data is kWh per interval; the project works in MJ.
    combined[["pv", "elec"]] = combined[["pv", "elec"]] * float(args.mj_per_kwh)
    combined["gas"] = 0.0

    months = pd.DatetimeIndex(sorted(combined["month"].unique()))
    if len(months) < args.min_months:
        raise ValueError(f"only {len(months)} months available; need {args.min_months}")

    # Use the most recent window that is long enough, so the test year is the
    # latest complete year in the file.
    window = months[-int(args.min_months) :]
    subset = combined[combined["month"].isin(window)]

    counts = subset.groupby("source_id")["month"].nunique()
    complete_ids = counts[counts == len(window)].index
    subset = subset[subset["source_id"].isin(complete_ids)]
    pivoted = subset.pivot_table(index="source_id", columns="month", values=["pv", "elec"], aggfunc="sum")

    usable = []
    for source_id in pivoted.index:
        pv = pivoted.loc[source_id, ("pv", slice(None))].to_numpy(dtype=float)
        elec = pivoted.loc[source_id, ("elec", slice(None))].to_numpy(dtype=float)
        if pv.size != len(window):
            continue
        if not np.isfinite(pv).all() or not np.isfinite(elec).all():
            continue
        if np.nansum(pv) <= 0 or np.nansum(elec) <= 0:
            continue
        usable.append(source_id)

    if len(usable) < args.n:
        raise ValueError(f"only {len(usable)} complete households; requested {args.n}")

    # Evenly spaced through the sorted id list: deterministic and not biased to
    # the first or last block of the utility's customer numbering.
    usable = sorted(usable, key=lambda value: (len(value), value.zfill(8)))
    picks = sorted({usable[int(round(i))] for i in np.linspace(0, len(usable) - 1, int(args.n))})

    rows = []
    for index, source_id in enumerate(picks, start=1):
        pv = pivoted.loc[source_id, ("pv", slice(None))].to_numpy(dtype=float)
        elec = pivoted.loc[source_id, ("elec", slice(None))].to_numpy(dtype=float)
        for month, pv_value, elec_value in zip(window, pv, elec):
            rows.append(
                {
                    "household_id": f"A{index:03d}",
                    "month": month,
                    "pv": round(float(pv_value), 4),
                    "elec": round(float(elec_value), 4),
                    "gas": 0.0,
                }
            )

    output_frame = pd.DataFrame(rows).sort_values(["household_id", "month"])
    destination = project_path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output_frame.to_csv(destination, index=False)

    meta = {
        "name": DATASET_NAME,
        "short": f"Ausgrid, {len(picks)} homes",
        # Only a public link belongs in the payload; a local file path would
        # leak the machine layout into the exported dashboard data.
        "url": args.url if not (args.zip or args.csv) else "",
        "licence": LICENCE,
        "real": True,
        "note": (
            "Half-hourly gross solar generation (GG) and general consumption (GC) "
            "aggregated to monthly totals and converted from kWh to MJ. Ausgrid has "
            "no gas channel, so gas = 0 and ESSR reduces to PV / electricity."
        ),
        "households": int(len(picks)),
        "months": int(len(window)),
        "first_month": window.min().strftime("%Y-%m"),
        "last_month": window.max().strftime("%Y-%m"),
        "units": "MJ/month",
        "selection": "Evenly spaced through the sorted customer ids with complete monthly coverage",
        "source_files": [member or source.name for member in _dataset_members(source)],
        "layouts": layouts,
        "mj_per_kwh": float(args.mj_per_kwh),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path = destination.with_suffix(".meta.json")
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    summary = output_frame.groupby("household_id")[["pv", "elec"]].sum()
    _log("")
    _log(f"wrote {destination.relative_to(ROOT)}: {len(picks)} households x {len(window)} months")
    _log(f"  span {window.min():%Y-%m} to {window.max():%Y-%m}, units MJ/month")
    years = max(len(window) / 12.0, 1.0)
    _log(
        "  per household per year: PV %.0f MJ, electricity %.0f MJ, mean PV/electricity %.2f"
        % (summary["pv"].mean() / years, summary["elec"].mean() / years, (summary["pv"] / summary["elec"]).mean())
    )
    _log(f"  provenance: {meta_path.relative_to(ROOT)}")
    return destination


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=DEFAULT_URL, help="dataset zip or csv URL")
    parser.add_argument("--zip", help="use a local zip instead of downloading")
    parser.add_argument("--csv", help="use a local csv instead of downloading")
    parser.add_argument("--out", default="data/households.csv")
    parser.add_argument("--download-dir", default="_datawork")
    parser.add_argument("--n", type=int, default=39, help="number of households to keep")
    parser.add_argument("--min-months", type=int, default=36, help="months of history required")
    parser.add_argument("--mj-per-kwh", type=float, default=3.6)
    args = parser.parse_args(argv)
    if args.zip and args.csv:
        parser.error("pass --zip or --csv, not both")
    try:
        build(args)
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
