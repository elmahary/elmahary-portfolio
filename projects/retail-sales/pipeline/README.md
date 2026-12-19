# Monthly sales reporting pipeline

Independent personal project. Automates the workflow in `US_Retail_Sales_Quant_Portfolio.xlsx`:
ingest → clean → validate → reconcile → forecast (with out-of-sample test) → report → log.

## Data
`source_retail_sales.csv` is real public data: U.S. Census Bureau, Advance Monthly Retail Trade Survey,
retail trade and food services sales, not seasonally adjusted, $ millions, Jan-2019 to Oct-2026.
Distributed by FRED (Federal Reserve Bank of St. Louis) as series RSAFSNA, retrieved 14–15 December 2026
from https://fred.stlouisfed.org/series/RSAFSNA. Latest months are advance estimates and get revised.
Check any value against FRED before publishing.

`demo_messy_extract.csv` is a deliberately corrupted copy of that series (12 injected defects, seeded) used to
demonstrate the cleaning rules. `source_controls.csv` holds the control totals taken from the real extract.

## Files
- `retail_pipeline.py`: the pipeline (pandas, numpy, openpyxl)
- `source_retail_sales.csv`, `demo_messy_extract.csv`, `source_controls.csv`: inputs
- `sample_output/`: result of one run on the messy extract (Excel report, cleaned series, issue log, run log)

## Run
    pip install pandas numpy openpyxl
    python retail_pipeline.py --raw demo_messy_extract.csv --controls source_controls.csv --out reports

Exit codes: 0 = all checks passed · 2 = validation or reconciliation break (report still written) · 1 = unexpected error.

## Schedule (cron, 07:00 on the 20th of each month)
    0 7 20 * * cd /path/to/pipeline && python retail_pipeline.py --raw incoming/extract.csv --controls incoming/controls.csv --out reports

Alert on any non-zero exit code. A `notify()` hook is marked in `main()`.

## Cleaning rules (applied in this order)
1. Convert formatted text such as "$612,791" to numbers.
2. Parse non-ISO dates (dd/mm/yyyy, Mon-yyyy) and snap to month-end.
3. Flip negative sales to positive.
4. Drop duplicate months, keeping the first.
5. Correct decimal shifts: a value more than 3x or less than 1/3 of its 7-month local median is divided or multiplied by the matching power of 10.
Anything else it cannot fix (unknown value format, unparseable date) stops the run with exit code 1.
