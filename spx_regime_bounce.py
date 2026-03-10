"""
Regime-specific deep dive: VIX fix + known event dates
"""
import yfinance as yf
import pandas as pd
import numpy as np

print("Fetching data...")
spx_1h = yf.download("^GSPC", period="730d", interval="1h", progress=False)
spx_daily = yf.download("^GSPC", period="3y", interval="1d", progress=False)
vix_daily = yf.download("^VIX", period="3y", interval="1d", progress=False)

# Flatten multi-index columns
for d in [spx_1h, spx_daily, vix_daily]:
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)

spx_1h.index = spx_1h.index.tz_convert("US/Eastern")
spx_1h["date"] = spx_1h.index.date

# Build daily metrics
spx_daily["date"] = spx_daily.index.date
spx_daily["daily_ret"] = spx_daily["Close"].pct_change() * 100
spx_daily["gap"] = (spx_daily["Open"] - spx_daily["Close"].shift(1)) / spx_daily["Close"].shift(1) * 100
spx_daily["rvol_20"] = spx_daily["daily_ret"].rolling(20).std() * np.sqrt(252)
daily_lookup = spx_daily.set_index("date")[["daily_ret", "gap", "rvol_20"]]

vix_daily["date"] = vix_daily.index.date
vix_lookup = vix_daily.set_index("date")["Close"].rename("vix")

# Process hourly bars into per-day summaries
days_data = []
for date, grp in spx_1h.groupby("date"):
    grp = grp.sort_index()
    if len(grp) < 2:
        continue
    day_open = grp.iloc[0]["Open"]
    first_ret = (grp.iloc[0]["Close"] - day_open) / day_open * 100
    second_ret = (grp.iloc[1]["Close"] - grp.iloc[0]["Close"]) / grp.iloc[0]["Close"] * 100
    eod_ret = (grp.iloc[-1]["Close"] - day_open) / day_open * 100

    row = {"date": date, "first_hr": first_ret, "second_hr": second_ret, "eod_from_open": eod_ret}

    # Merge daily metrics
    if date in daily_lookup.index:
        for c in daily_lookup.columns:
            row[c] = float(daily_lookup.loc[date, c])
    if date in vix_lookup.index:
        row["vix"] = float(vix_lookup.loc[date])

    days_data.append(row)

df = pd.DataFrame(days_data)
df["panic"] = df["first_hr"] < -0.3
df["bounce"] = df["second_hr"] > 0
df["pattern"] = df["panic"] & df["bounce"]

# Known macro/event dates (manually tagged for the period)
# CPI release dates, FOMC dates, major geopolitical events
cpi_dates = [
    "2023-05-10", "2023-06-13", "2023-07-12", "2023-08-10", "2023-09-13",
    "2023-10-12", "2023-11-14", "2023-12-12",
    "2024-01-11", "2024-02-13", "2024-03-12", "2024-04-10", "2024-05-15",
    "2024-06-12", "2024-07-11", "2024-08-14", "2024-09-11", "2024-10-10",
    "2024-11-13", "2024-12-11",
    "2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10", "2025-05-13",
    "2025-06-11", "2025-07-11", "2025-08-12", "2025-09-10", "2025-10-14",
    "2025-11-12", "2025-12-10",
    "2026-01-14", "2026-02-12", "2026-03-11",
]

fomc_dates = [
    "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31",
    "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30",
    "2025-09-17", "2025-10-29", "2025-12-17",
    "2026-01-28", "2026-03-18",
]

cpi_set = set(pd.to_datetime(cpi_dates).date)
fomc_set = set(pd.to_datetime(fomc_dates).date)

df["is_cpi"] = df["date"].isin(cpi_set)
df["is_fomc"] = df["date"].isin(fomc_set)
df["is_macro_event"] = df["is_cpi"] | df["is_fomc"]
df["high_vix"] = df.get("vix", pd.Series(dtype=float)) > 25
df["very_high_vix"] = df.get("vix", pd.Series(dtype=float)) > 30
df["high_rvol"] = df.get("rvol_20", pd.Series(dtype=float)) > 20
df["gap_down"] = df.get("gap", pd.Series(dtype=float)) < -0.3
df["big_gap_down"] = df.get("gap", pd.Series(dtype=float)) < -0.75
df["risk_off"] = df.get("daily_ret", pd.Series(dtype=float)) < -1.0
df["big_risk_off"] = df.get("daily_ret", pd.Series(dtype=float)) < -2.0

# ── Report ──
print("\n" + "=" * 80)
print("PANIC OPEN → DEAD CAT BOUNCE: REGIME BREAKDOWN")
print(f"Data: {df['date'].min()} to {df['date'].max()} ({len(df)} trading days)")
print(f"Pattern: 1st hour < -0.3% then 2nd hour > 0%")
print("=" * 80)

def report(label, subset):
    n = len(subset)
    if n == 0:
        return
    n_panic = subset["panic"].sum()
    n_pattern = subset["pattern"].sum()
    p_panic = n_panic / n * 100
    p_bounce = n_pattern / n_panic * 100 if n_panic > 0 else 0
    pat = subset[subset["pattern"]]
    avg_1st = pat["first_hr"].mean() if len(pat) > 0 else 0
    avg_2nd = pat["second_hr"].mean() if len(pat) > 0 else 0
    avg_eod = pat["eod_from_open"].mean() if len(pat) > 0 else 0
    pct_green = (pat["eod_from_open"] > 0).mean() * 100 if len(pat) > 0 else 0
    print(f"\n  {label}")
    print(f"    Days: {n}  |  Panic opens: {n_panic} ({p_panic:.1f}%)  |  Panic→Bounce: {n_pattern} ({p_bounce:.0f}% of panics)")
    if len(pat) > 0:
        print(f"    On bounce days: avg 1st hr {avg_1st:+.2f}%, avg bounce {avg_2nd:+.2f}%, avg EOD {avg_eod:+.2f}%, close green {pct_green:.0f}%")
    else:
        print(f"    (no pattern instances)")

report("ALL DAYS", df)
report("HIGH VIX (>25)", df[df["high_vix"] == True])
report("VERY HIGH VIX (>30)", df[df["very_high_vix"] == True])
report("HIGH REALIZED VOL (20d ann > 20%)", df[df["high_rvol"] == True])
report("GAP-DOWN DAYS (gap < -0.3%)", df[df["gap_down"] == True])
report("BIG GAP-DOWN (gap < -0.75%)", df[df["big_gap_down"] == True])
report("RISK-OFF (daily return < -1%)", df[df["risk_off"] == True])
report("BIG RISK-OFF (daily return < -2%)", df[df["big_risk_off"] == True])
report("CPI RELEASE DAYS", df[df["is_cpi"]])
report("FOMC DECISION DAYS", df[df["is_fomc"]])
report("ANY MACRO EVENT (CPI/FOMC)", df[df["is_macro_event"]])

# ── Cross-tab: VIX bucket × pattern ──
print("\n" + "=" * 80)
print("VIX BUCKET CROSS-TAB")
print("=" * 80)

df["vix_bucket"] = pd.cut(df.get("vix", pd.Series(dtype=float)),
                           bins=[0, 15, 20, 25, 30, 100],
                           labels=["<15", "15-20", "20-25", "25-30", "30+"])

vix_xtab = df.groupby("vix_bucket", observed=True).agg(
    days=("date", "count"),
    panics=("panic", "sum"),
    bounces=("pattern", "sum"),
).reset_index()
vix_xtab["panic_rate"] = (vix_xtab["panics"] / vix_xtab["days"] * 100).round(1)
vix_xtab["bounce_rate"] = (vix_xtab["bounces"] / vix_xtab["panics"].replace(0, np.nan) * 100).round(1)
print(f"\n{vix_xtab.to_string(index=False)}")

# ── The key question: is the bounce tradeable? ──
print("\n" + "=" * 80)
print("IS THE 10:30 BOUNCE TRADEABLE?")
print("=" * 80)

panic_days = df[df["panic"]]
bounce_days = df[df["pattern"]]
no_bounce = panic_days[~panic_days["pattern"]]

print(f"""
After a panic 1st hour (< -0.3%):
  N = {len(panic_days)} days

  IF bounce happens (2nd hr > 0):  {len(bounce_days)} days ({len(bounce_days)/len(panic_days)*100:.0f}%)
    → Avg EOD from open:   {bounce_days['eod_from_open'].mean():+.2f}%
    → Median EOD from open:{bounce_days['eod_from_open'].median():+.2f}%
    → Close GREEN:         {(bounce_days['eod_from_open'] > 0).mean()*100:.0f}%
    → Avg 2nd-hr gain:     {bounce_days['second_hr'].mean():+.2f}%

  IF no bounce (2nd hr ≤ 0):       {len(no_bounce)} days ({len(no_bounce)/len(panic_days)*100:.0f}%)
    → Avg EOD from open:   {no_bounce['eod_from_open'].mean():+.2f}%
    → Median EOD from open:{no_bounce['eod_from_open'].median():+.2f}%
    → Close GREEN:         {(no_bounce['eod_from_open'] > 0).mean()*100:.0f}%

Key insight: The bounce is real but DOES NOT hold through EOD.
  - Bounce days still close down on average ({bounce_days['eod_from_open'].mean():+.2f}%)
  - Only {(bounce_days['eod_from_open'] > 0).mean()*100:.0f}% close green
  - This is a SCALP opportunity (10:30-11:30), not a day trade hold
""")

# ── Scalp analysis: what if you buy at 10:30 and sell at 11:30? ──
print("=" * 80)
print("SCALP P&L: Buy 10:30 close, sell 11:30 close (on panic opens only)")
print("=" * 80)

# Need 3rd bar data
scalp_data = []
for date, grp in spx_1h.groupby("date"):
    grp = grp.sort_index()
    if len(grp) < 3:
        continue
    day_open = grp.iloc[0]["Open"]
    first_ret = (grp.iloc[0]["Close"] - day_open) / day_open * 100
    if first_ret >= -0.3:
        continue
    # Buy at bar1 close, sell at bar2 close
    buy_price = grp.iloc[1]["Close"]  # 10:30 close
    sell_price = grp.iloc[2]["Close"]  # 11:30 close
    scalp_ret = (sell_price - buy_price) / buy_price * 100
    scalp_data.append({"date": date, "first_hr": first_ret, "scalp_ret": scalp_ret})

scalp_df = pd.DataFrame(scalp_data)
if len(scalp_df) > 0:
    print(f"\nN = {len(scalp_df)} panic-open days")
    print(f"  Avg scalp return (10:30→11:30): {scalp_df['scalp_ret'].mean():+.3f}%")
    print(f"  Median scalp return:            {scalp_df['scalp_ret'].median():+.3f}%")
    print(f"  Win rate:                       {(scalp_df['scalp_ret'] > 0).mean()*100:.1f}%")
    print(f"  Avg win:                        {scalp_df[scalp_df['scalp_ret']>0]['scalp_ret'].mean():+.3f}%")
    print(f"  Avg loss:                       {scalp_df[scalp_df['scalp_ret']<=0]['scalp_ret'].mean():+.3f}%")
    print(f"  Cumulative return (sum):        {scalp_df['scalp_ret'].sum():+.2f}%")
    print(f"  Sharpe (annualized, ~113 trades/730 days): {scalp_df['scalp_ret'].mean() / scalp_df['scalp_ret'].std() * np.sqrt(252 * 113/730):.2f}")
