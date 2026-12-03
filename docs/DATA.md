# Data

## Source

**Ausgrid Solar Home Electricity Data** — 300 homes with rooftop solar in the
Ausgrid distribution area (Sydney and surrounds), 1 July 2010 to 30 June 2013.

- Original publisher: Ausgrid, New South Wales.
- Licence: Creative Commons Attribution 3.0 Australia.
- Ausgrid no longer serves the files from its own website. The copy used here is
  the self-hosted archive published at
  <https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip>, linked from the
  analysis repository `pierre-haessig/ausgrid-solar-data`.
- Metadata record: <https://data.gov.au/data/en/dataset/nsw-solar-home-electricty-data>.

The archive contains three half-hourly CSVs (one per year), the original PDF
notes, and a separate monthly billing-format file. This project uses the
half-hourly files, which are complete and unambiguous. The billing file mixes
consumption and generation rate codes and is not used.

## What was done

`src/fetch_public_data.py` downloads the archive (or accepts `--zip`/`--csv`),
reads each yearly CSV directly from the zip, and aggregates:

1. Keep the `GG` (gross solar generation) and `GC` (general consumption) rows.
   `CL` (controlled load) is excluded, matching the paper's electricity demand.
2. Sum the 48 half-hourly columns per customer and day.
3. Sum days into calendar months.
4. Convert kWh to MJ (1 kWh = 3.6 MJ).
5. Keep households with all 36 months present and non-zero annual PV and
   electricity.
6. Select 39 households evenly spaced through the sorted customer ids. The
   selection is deterministic and avoids taking the first block of ids.

Gas is not recorded by Ausgrid, so `gas = 0`. ESSR therefore reduces to
PV ÷ electricity. This is the largest single difference from the paper.

## Resulting file

`data/households.csv`, 1,404 rows:

| Column | Meaning |
| --- | --- |
| `household_id` | `A001` … `A039`, assigned in the pipeline |
| `month` | First day of the month, 2010-07 to 2013-06 |
| `pv` | Monthly solar generation, MJ |
| `elec` | Monthly general consumption, MJ |
| `gas` | Always 0.0 |

Summary over the 39 households:

| Statistic | Mean | Median | Min | Max |
| --- | --- | --- | --- | --- |
| Annual PV (kWh, three-year mean) | 2,124 | 2,026 | 1,082 | 4,903 |
| Annual electricity (kWh, three-year mean) | 5,939 | 5,112 | 3,169 | 12,947 |
| Three-year ESSR | 0.395 | 0.339 | 0.108 | 0.889 |

Four monthly PV values are zero, consistent with meter gaps in the source.
They are left in place rather than interpolated; the models handle zero
generation without special casing.

`data/households.meta.json` records the URL, licence, span, selection rule and
counts. The pipeline reads it and puts it on the dashboard, so the page always
describes the file that was actually loaded.

## Rebuilding

```bash
python -m src.fetch_public_data                     # download + convert
python -m src.fetch_public_data --zip raw/ausgrid.zip
python -m src.fetch_public_data --n 60 --min-months 36
```

The script prints detected columns and refuses to guess when it cannot find a
time, category and value column. If Ausgrid publishes a new release with
different headers, inspect the printed columns and adjust the candidate lists at
the top of the module.

## Known limitations of the dataset

- 300 homes chosen by Ausgrid with high and low consumption/generation extremes
  removed in the first year. It is not a random sample of all households.
- Rooftop systems are small by current standards (1–2 kW typical).
- Three years, so the training window is shorter than the paper's.
- Gross metering: generation is measured in full, not just the self-consumed
  part. The ESSR definition in the paper uses the same gross quantities.
- No gas, no weather station, no battery, no tariff data.
- Australian households in 2010–2013; results do not transfer directly to other
  markets or to contemporary systems.
