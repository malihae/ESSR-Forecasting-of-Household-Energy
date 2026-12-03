"""Generate synthetic monthly household data for smoke tests.

39 households, January 2021 to March 2024, monthly PV, electricity and gas in
MJ. The generator adds a yearly solar cycle, a winter gas peak, household
scale variation and noise. It is not meant to look like any particular real
dataset; it exists so the pipeline can be exercised end to end in seconds and
so the demo has a fallback when no dataset has been fetched.

    python -m src.generate_mock_data --out data/mock_households.csv
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .utils import ROOT, project_path


def generate(seed: int = 0, households: int = 39) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = pd.date_range("2021-01-01", "2024-03-01", freq="MS")
    calendar_month = months.month.to_numpy()
    rows = []

    for index in range(1, households + 1):
        pv_scale = rng.uniform(900, 1800)
        elec_scale = rng.uniform(1200, 2200)
        gas_scale = rng.uniform(600, 2500)

        sunlight = 1 + 0.45 * np.sin(2 * np.pi * (calendar_month - 3) / 12)
        cold = 1 + 0.8 * np.cos(2 * np.pi * (calendar_month - 1) / 12)
        cloud = rng.normal(0, 0.12, len(months))

        pv = np.clip(pv_scale * sunlight * (1 + cloud), 0, None)
        elec = np.clip(
            elec_scale
            * (1 + 0.25 * np.cos(2 * np.pi * (calendar_month - 1) / 12) + 0.15 * np.cos(2 * np.pi * (calendar_month - 8) / 12))
            * (1 + rng.normal(0, 0.08, len(months)) - 0.3 * cloud),
            0,
            None,
        )
        gas = np.clip(gas_scale * cold * (1 + rng.normal(0, 0.18, len(months))), 0, None)
        temperature = 16 - 11 * np.cos(2 * np.pi * (calendar_month - 1) / 12) + rng.normal(0, 1.5, len(months))

        for position, month in enumerate(months):
            rows.append(
                {
                    "household_id": f"H{index:02d}",
                    "month": month,
                    "pv": round(float(pv[position]), 4),
                    "elec": round(float(elec[position]), 4),
                    "gas": round(float(gas[position]), 4),
                    "temp": round(float(temperature[position]), 3),
                }
            )

    return pd.DataFrame(rows).sort_values(["household_id", "month"]).reset_index(drop=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/mock_households.csv")
    parser.add_argument("--households", type=int, default=39)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    frame = generate(args.seed, args.households)
    destination = project_path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)

    meta = {
        "name": "Synthetic HEMS smoke-test set",
        "short": f"Synthetic, {args.households} homes",
        "url": "",
        "licence": "",
        "real": False,
        "note": (
            "Synthetic monthly PV, electricity and gas in MJ. Generated for smoke "
            "tests only; results on this data say nothing about the paper's dataset."
        ),
        "households": int(frame["household_id"].nunique()),
        "months": int(frame["month"].nunique()),
        "first_month": frame["month"].min().strftime("%Y-%m"),
        "last_month": frame["month"].max().strftime("%Y-%m"),
        "units": "MJ/month",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(destination.with_suffix(".meta.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    print(f"wrote {destination.relative_to(ROOT)} ({len(frame):,} rows, {args.households} households)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
