#!/usr/bin/env python3
"""
Monthly sales reporting pipeline
================================
ingest -> clean -> validate -> reconcile -> forecast (with backtest) -> report -> log

Data: U.S. Census Bureau, Advance Monthly Retail Trade Survey, retail and food services sales,
not seasonally adjusted, $ millions (FRED series RSAFSNA). Any monthly series in the same layout works.

Usage
-----
    python retail_pipeline.py --raw demo_messy_extract.csv --controls source_controls.csv --out reports

Input files
-----------
    --raw        CSV with columns Date, Sales   (read as text so defects are not hidden)
    --controls   CSV with columns metric,value  (record_count, total_sales)

Exit codes
----------
    0  all validation tests passed and the data reconciles to the control totals
    2  validation or reconciliation break (report is still written and flagged BREAK)
    1  unexpected error (unreadable file, unparseable date or value, ...)
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%b-%Y", "%Y-%m"]
ISSUE_ORDER = ["Duplicate row", "Non-standard date format", "Sales stored as formatted text",
               "Negative sales (sign error)", "Decimal-shift error"]
PLAUSIBLE_MIN, PLAUSIBLE_MAX = 300_000, 1_200_000   # $M per month, plausibility band for this series
MOM_LIMIT = 0.40                                     # month-on-month move that triggers a review flag
SHIFT_RATIO = 3.0                                    # value / local median beyond 3x or 1/3x = decimal shift
Z_90 = 1.645
TRAIN_YEARS = 4                                      # training window = last 4 full calendar years


# --------------------------------------------------------------------------- 1. clean
def _month_end(ts: pd.Timestamp) -> pd.Timestamp:
    return (pd.Timestamp(ts) + pd.offsets.MonthEnd(0)).normalize()


def _parse_date(s: str) -> tuple[pd.Timestamp, bool]:
    s = str(s).strip()
    for k, fmt in enumerate(DATE_FORMATS):
        try:
            return _month_end(pd.Timestamp(dt.datetime.strptime(s, fmt))), k == 0
        except ValueError:
            continue
    raise ValueError(f"Unparseable date: {s!r}")


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean_df[Date, Sales], issue_log). Raises ValueError on anything it cannot fix by rule."""
    df = raw.copy().reset_index(drop=True)
    df["RawRow"] = df.index + 2                            # row number in the source sheet (header = row 1)
    issues: list[dict] = []

    def log(typ, row, month, raw_v, new_v, rule, impact=0.0, rows=0):
        issues.append(dict(Type=typ, RawRow=int(row), Month=month, RawValue=raw_v, CleanedValue=new_v,
                           SalesImpact=round(float(impact), 2), RowImpact=int(rows), Rule=rule))

    # values: plain numbers kept; formatted text ("$612,791") converted
    plain = pd.to_numeric(df["Sales"], errors="coerce")
    vals = plain.copy()
    for i in df.index[plain.isna()]:
        txt = str(df.at[i, "Sales"]).replace("$", "").replace(",", "").strip()
        try:
            vals[i] = float(txt)
        except ValueError:
            raise ValueError(f"Unparseable sales value in raw row {df.at[i, 'RawRow']}: {df.at[i, 'Sales']!r}")
    df["_v"] = vals
    df["_plain"] = plain.notna()

    # dates
    parsed = [_parse_date(s) for s in df["Date"]]
    df["_d"] = [p[0] for p in parsed]
    df["_iso"] = [p[1] for p in parsed]

    for i in df.index[~df["_plain"]]:
        log("Sales stored as formatted text", df.at[i, "RawRow"], df.at[i, "_d"].strftime("%Y-%m"),
            f"'{df.at[i, 'Sales']}'", f"{df.at[i, '_v']:,.0f}", "Strip $ and thousands separators, convert to number",
            impact=df.at[i, "_v"])
    for i in df.index[~df["_iso"]]:
        log("Non-standard date format", df.at[i, "RawRow"], df.at[i, "_d"].strftime("%Y-%m"),
            f"'{df.at[i, 'Date']}'", df.at[i, "_d"].strftime("%Y-%m-%d"), "Parse dd/mm/yyyy or Mon-yyyy, snap to month-end")

    # sign errors
    neg = df["_v"] < 0
    for i in df.index[neg]:
        v = df.at[i, "_v"]
        log("Negative sales (sign error)", df.at[i, "RawRow"], df.at[i, "_d"].strftime("%Y-%m"),
            f"{v:,.0f}", f"{abs(v):,.0f}", "Sales cannot be negative - flip sign", impact=abs(v) - v)
    df.loc[neg, "_v"] = df.loc[neg, "_v"].abs()

    # duplicate months - keep first occurrence
    dup = df.duplicated(subset="_d", keep="first")
    for i in df.index[dup]:
        log("Duplicate row", df.at[i, "RawRow"], df.at[i, "_d"].strftime("%Y-%m"),
            f"{df.at[i, '_v']:,.0f}", "Removed", "Month already present - keep first occurrence",
            impact=-df.at[i, "_v"], rows=-1)
    df = df[~dup].sort_values("_d").reset_index(drop=True)

    # decimal-shift errors: value far from the local median (7-month centred window)
    med = df["_v"].rolling(7, center=True, min_periods=3).median()
    ratio = df["_v"] / med
    bad = (ratio > SHIFT_RATIO) | (ratio < 1 / SHIFT_RATIO)
    for i in df.index[bad]:
        k = int(round(np.log10(ratio[i])))
        new = df.at[i, "_v"] / 10 ** k
        log("Decimal-shift error", df.at[i, "RawRow"], df.at[i, "_d"].strftime("%Y-%m"),
            f"{df.at[i, '_v']:,.0f}", f"{new:,.0f}", f"Value is {ratio[i]:.1f}x the local median - shift decimal by 10^{k}",
            impact=new - df.at[i, "_v"])
        df.at[i, "_v"] = new

    clean_df = pd.DataFrame({"Date": df["_d"], "Sales": df["_v"].astype(float)})
    issue_df = pd.DataFrame(issues)
    if len(issue_df):
        issue_df["o"] = issue_df.Type.map(ISSUE_ORDER.index)
        issue_df = issue_df.sort_values(["o", "RawRow"]).drop(columns="o").reset_index(drop=True)
    return clean_df, issue_df


# --------------------------------------------------------------------------- 2. validate
def validate(c: pd.DataFrame, controls: dict) -> pd.DataFrame:
    rows = []

    def add(name, val, exp):
        rows.append(dict(Check=name, Value=float(val), Expected=float(exp), Status="PASS" if abs(val - exp) < 1e-9 else "FAIL"))

    s = c.Sales
    add("Record count equals control", len(c), controls["record_count"])
    add("Months appearing more than once", c.Date.duplicated(keep=False).sum(), 0)
    add("Blank sales values", s.isna().sum(), 0)
    add("Non-positive sales values", (s <= 0).sum(), 0)
    add("Dates that are not month-end", ((c.Date + pd.Timedelta(days=1)).dt.day != 1).sum(), 0)
    add("Gaps in the monthly sequence", (c.Date.diff().dropna().dt.days.gt(31)).sum(), 0)
    add("Sales outside plausible range", ((s < PLAUSIBLE_MIN) | (s > PLAUSIBLE_MAX)).sum(), 0)
    add("Month-on-month moves above 40%", (s.pct_change().abs() > MOM_LIMIT).sum(), 0)
    add("Total sales minus control total ($M)", s.sum() - controls["total_sales"], 0)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 3. reconcile
def reconcile(raw: pd.DataFrame, clean_df: pd.DataFrame, issues: pd.DataFrame, controls: dict):
    plain = pd.to_numeric(raw["Sales"], errors="coerce")          # mirrors Excel SUM: text cells are ignored
    def imp(col, typ=None):
        if issues.empty:
            return 0.0
        s = issues if typ is None else issues[issues.Type == typ]
        return float(s[col].sum())
    steps = [("Raw extract (numeric cells only)", int(len(raw)), float(plain.sum()))]
    for lab, typ in [("Add: formatted-text values converted", "Sales stored as formatted text"),
                     ("Add: sign errors corrected", "Negative sales (sign error)"),
                     ("Add: decimal-shift errors corrected", "Decimal-shift error"),
                     ("Less: duplicate rows removed", "Duplicate row")]:
        steps.append((lab, imp("RowImpact", typ), imp("SalesImpact", typ)))
    adj = (sum(s[1] for s in steps), sum(s[2] for s in steps))
    steps.append(("Adjusted total (calculated)", *adj))
    cl = (len(clean_df), float(clean_df.Sales.sum()))
    steps.append(("Cleaned data total (actual)", *cl))
    steps.append(("Difference (adjusted - cleaned)", adj[0] - cl[0], adj[1] - cl[1]))
    ctl = (controls["record_count"], controls["total_sales"])
    steps.append(("Control total (source extract)", *ctl))
    var = (cl[0] - ctl[0], cl[1] - ctl[1])
    steps.append(("Variance (cleaned - control)", *var))
    bridge = pd.DataFrame(steps, columns=["Step", "Rows", "Sales ($M)"])
    ok = abs(var[0]) < 1e-9 and abs(var[1]) < 0.005 and abs(adj[1] - cl[1]) < 0.005
    return bridge, ok


# --------------------------------------------------------------------------- 4. annual + forecast
def annual(c: pd.DataFrame) -> pd.DataFrame:
    d = c.assign(Year=c.Date.dt.year, M=c.Date.dt.month)
    g = d.groupby("Year").agg(Months=("Sales", "size"), Sales=("Sales", "sum")).reset_index()
    last = d.Date.max()
    ytd = d[d.M <= last.month].groupby("Year").Sales.sum()
    g["YTD"] = g.Year.map(ytd)
    g["YoY"] = np.where((g.Months == 12) & (g.Months.shift() == 12), g.Sales / g.Sales.shift() - 1, np.nan)
    g["YTD_YoY"] = g.YTD / g.YTD.shift() - 1
    return g


def forecast(c: pd.DataFrame):
    """Linear trend x normalised seasonal index fitted on the last TRAIN_YEARS full calendar years;
    months after the training window are an out-of-sample test; forecast runs to Dec of the next year."""
    s = c.set_index("Date").Sales
    last_full = c.Date[c.Date.dt.month == 12].max().year
    tr_start = pd.Timestamp(last_full - TRAIN_YEARS + 1, 1, 31)
    tr_end = pd.Timestamp(last_full, 12, 31)
    train = s[(s.index >= tr_start) & (s.index <= tr_end)]
    test = s[s.index > tr_end]
    n = len(train)
    t = np.arange(1, n + 1, dtype=float)
    y = train.values
    mon = train.index.month.to_numpy()
    slope, intercept = np.polyfit(t, y, 1)
    ratio = y / (intercept + slope * t)
    raw_si = np.array([ratio[mon == k].mean() for k in range(1, 13)])
    si = raw_si / raw_si.mean()
    fit = (intercept + slope * t) * si[mon - 1]
    rmse_in = float(np.sqrt(np.mean((y - fit) ** 2)))
    data_year = int(c.Date.max().year)
    horizon_end = pd.Timestamp(data_year + 1, 12, 31)
    idx = pd.DatetimeIndex([tr_start + pd.offsets.MonthEnd(k) for k in range(0, (horizon_end.year - tr_start.year) * 12 + 12)])
    tt = np.arange(1, len(idx) + 1, dtype=float)
    model = (intercept + slope * tt) * si[idx.month.to_numpy() - 1]
    half = Z_90 * rmse_in
    out = pd.DataFrame({"Month": idx, "t": tt.astype(int), "Actual": s.reindex(idx).values, "Model": model})
    out["Lower90"] = np.where(out.Month > tr_end, out.Model - half, np.nan)
    out["Upper90"] = np.where(out.Month > tr_end, out.Model + half, np.nan)
    out["Naive"] = [s.get(m - pd.offsets.MonthEnd(12), np.nan) if m in test.index else np.nan for m in idx]
    mt = out.Month.isin(test.index)
    ape = (out.Actual - out.Model).abs() / out.Actual
    met = dict(
        slope=float(slope), intercept=float(intercept), rmse_in=rmse_in,
        mape_in=float(ape[out.Month <= tr_end].mean()),
        mape_oos=float(ape[mt].mean()),
        mape_naive=float(((out.Actual - out.Naive).abs() / out.Actual)[mt].mean()),
        coverage=float(((out.Actual >= out.Lower90) & (out.Actual <= out.Upper90))[mt].mean()),
        n_test=int(mt.sum()), si=si,
    )
    last_year = data_year
    ytd_actual = float(test.sum())
    fut = out[(out.Month > test.index.max())]
    met["est_current_year"] = ytd_actual + float(fut[fut.Month.dt.year == last_year].Model.sum())
    met["fc_next_year"] = float(out[out.Month.dt.year == horizon_end.year].Model.sum())
    return out, met


# --------------------------------------------------------------------------- 5. report
def write_report(path: Path, summary: dict, ann, fc, issues, bridge, tests):
    from openpyxl.styles import Font, PatternFill
    with pd.ExcelWriter(path, engine="openpyxl", datetime_format="yyyy-mm-dd") as xw:
        pd.DataFrame(list(summary.items()), columns=["Item", "Value"]).to_excel(xw, sheet_name="Summary", index=False)
        ann.to_excel(xw, sheet_name="Annual", index=False)
        fc.to_excel(xw, sheet_name="Forecast", index=False)
        tests.to_excel(xw, sheet_name="Validation", index=False)
        bridge.to_excel(xw, sheet_name="Reconciliation", index=False)
        (issues if len(issues) else pd.DataFrame({"Note": ["No issues found"]})).to_excel(xw, sheet_name="Issue_Log", index=False)
        for ws in xw.book.worksheets:
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF"); cell.fill = PatternFill("solid", fgColor="1F3864")
            for col in ws.columns:
                w = max((len(str(c.value)) if c.value is not None else 0) for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 60)
            ws.freeze_panes = "A2"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True); ap.add_argument("--controls", required=True); ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        raw = pd.read_csv(a.raw, dtype=str, keep_default_na=False)
        controls = pd.read_csv(a.controls).set_index("metric")["value"].astype(float).to_dict()
        clean_df, issues = clean(raw)
        tests = validate(clean_df, controls)
        bridge, recon_ok = reconcile(raw, clean_df, issues, controls)
        ann = annual(clean_df)
        fc, met = forecast(clean_df)
        tests_ok = bool((tests.Status == "PASS").all())
        status = "OK" if (tests_ok and recon_ok) else "BREAK"
        summary = {
            "Run timestamp": stamp, "Status": status, "Raw rows": len(raw), "Clean rows": len(clean_df),
            "Issues fixed": len(issues), "Validation tests passed": f"{int((tests.Status == 'PASS').sum())} / {len(tests)}",
            "Reconciled to control totals": "YES" if recon_ok else "NO",
            "Estimated current-year sales ($M)": round(met["est_current_year"], 0),
            "Next-year forecast ($M)": round(met["fc_next_year"], 0),
            "In-sample MAPE": round(met["mape_in"], 4), "Out-of-sample MAPE": round(met["mape_oos"], 4),
            "Naive benchmark MAPE": round(met["mape_naive"], 4), "90% band coverage (test months)": round(met["coverage"], 3),
        }
        write_report(out / f"sales_report_{stamp}.xlsx", summary, ann, fc, issues, bridge, tests)
        clean_df.to_csv(out / "cleaned_series.csv", index=False)
        issues.to_csv(out / "issue_log.csv", index=False)
        row = {k: summary[k] for k in ["Run timestamp", "Status", "Raw rows", "Clean rows", "Issues fixed",
                                        "Validation tests passed", "Reconciled to control totals", "Next-year forecast ($M)"]}
        row["Raw file"] = a.raw
        lp = out / "run_log.csv"
        pd.DataFrame([row]).to_csv(lp, mode="a", header=not lp.exists(), index=False)
        print(f"[{status}] {len(raw)} raw rows -> {len(clean_df)} clean; {len(issues)} issues fixed; "
              f"{summary['Validation tests passed']} tests passed; reconciled={summary['Reconciled to control totals']}")
        # notify(status, summary)  <- hook: send an email or chat message here when status != "OK"
        return 0 if status == "OK" else 2
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
