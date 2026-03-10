"""
SPX Intraday "9:30 Panic → 10:30 Dead Cat Bounce" Analysis

Pulls hourly SPX data and classifies days into regime buckets,
then measures the frequency and magnitude of the pattern:
  - Drop in the first hour (9:30-10:30)
  - Bounce in the second hour (10:30-11:30)
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json

# ── 1. Pull intraday data ──────────────────────────────────────────────
# yfinance allows 1h bars for up to ~730 days with period="max" on ^GSPC
# But the practical limit is often ~60 days for granular data.
# We'll pull the max available and also get daily data for regime classification.

print("=" * 70)
print("SPX INTRADAY HOURLY DATA AVAILABILITY & BOUNCE ANALYSIS")
print("=" * 70)

# Pull 1h data - yfinance max for intraday is 730 days
# For 1h interval, max period is 730 days
print("\n[1] Fetching 1h SPX data (max available)...")
spx_1h = yf.download("^GSPC", period="730d", interval="1h", progress=False)
print(f"    Got {len(spx_1h)} hourly bars")
if len(spx_1h) > 0:
    print(f"    Date range: {spx_1h.index.min()} to {spx_1h.index.max()}")

# Also pull daily data for a longer history to classify regimes
print("\n[2] Fetching daily SPX data (10 years)...")
spx_daily = yf.download("^GSPC", period="10y", interval="1d", progress=False)
print(f"    Got {len(spx_daily)} daily bars")

# Pull VIX for volatility regime classification
print("\n[3] Fetching VIX data...")
vix = yf.download("^VIX", period="10y", interval="1d", progress=False)
print(f"    Got {len(vix)} daily VIX bars")

# ── 2. Process hourly data ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("HOURLY DATA ANALYSIS")
print("=" * 70)

if len(spx_1h) == 0:
    print("No hourly data available. Exiting.")
    exit()

# Flatten multi-level columns if present
if isinstance(spx_1h.columns, pd.MultiIndex):
    spx_1h.columns = spx_1h.columns.get_level_values(0)
if isinstance(spx_daily.columns, pd.MultiIndex):
    spx_daily.columns = spx_daily.columns.get_level_values(0)
if isinstance(vix.columns, pd.MultiIndex):
    vix.columns = vix.columns.get_level_values(0)

# Convert to ET timezone for market hours
spx_1h.index = spx_1h.index.tz_convert("US/Eastern")

# Extract date and hour
spx_1h["date"] = spx_1h.index.date
spx_1h["hour"] = spx_1h.index.hour
spx_1h["minute"] = spx_1h.index.minute

# Group by trading day
days = spx_1h.groupby("date")

# For each day, compute returns by hour slot
daily_hourly = []
for date, group in days:
    group = group.sort_index()
    if len(group) < 2:
        continue

    # First bar typically starts at 9:30, covers 9:30-10:30
    # Second bar starts at 10:30, covers 10:30-11:30
    bars = group.reset_index()

    day_open = bars.iloc[0]["Open"]
    records = []
    for i, row in bars.iterrows():
        pct_from_open = (row["Close"] - day_open) / day_open * 100
        if i > 0:
            bar_return = (row["Close"] - bars.iloc[i-1]["Close"]) / bars.iloc[i-1]["Close"] * 100
        else:
            bar_return = (row["Close"] - row["Open"]) / row["Open"] * 100
        records.append({
            "date": date,
            "bar_idx": i,
            "hour": row["hour"],
            "minute": row["minute"],
            "open": row["Open"],
            "close": row["Close"],
            "high": row["High"],
            "low": row["Low"],
            "bar_return_pct": bar_return,
            "pct_from_open": pct_from_open,
        })

    daily_hourly.extend(records)

df = pd.DataFrame(daily_hourly)
df["date"] = pd.to_datetime(df["date"])

print(f"\nProcessed {df['date'].nunique()} trading days with hourly bars")
print(f"Hourly bars per day (typical): {df.groupby('date').size().median():.0f}")

# ── 3. Identify "panic open → bounce" pattern ─────────────────────────
print("\n" + "=" * 70)
print("PANIC OPEN → DEAD CAT BOUNCE PATTERN")
print("=" * 70)

# Pattern definition:
# - First hour (bar 0): return < threshold (e.g., -0.5%)
# - Second hour (bar 1): return > 0 (bounce)
PANIC_THRESHOLD = -0.3  # first hour drop threshold (%)
BOUNCE_THRESHOLD = 0.0   # second hour must be positive

pattern_days = []
all_days_data = []

for date, group in df.groupby("date"):
    group = group.sort_values("bar_idx")
    if len(group) < 2:
        continue

    first_bar = group[group["bar_idx"] == 0].iloc[0]
    second_bar = group[group["bar_idx"] == 1].iloc[0]

    # Get daily close for end-of-day outcome
    last_bar = group.iloc[-1]

    day_info = {
        "date": date,
        "first_hour_return": first_bar["bar_return_pct"],
        "second_hour_return": second_bar["bar_return_pct"],
        "day_return_from_open": last_bar["pct_from_open"],
        "is_panic_open": first_bar["bar_return_pct"] < PANIC_THRESHOLD,
        "is_bounce": second_bar["bar_return_pct"] > BOUNCE_THRESHOLD,
    }
    day_info["is_pattern"] = day_info["is_panic_open"] and day_info["is_bounce"]
    all_days_data.append(day_info)

    if day_info["is_pattern"]:
        pattern_days.append(day_info)

all_days_df = pd.DataFrame(all_days_data)
pattern_df = pd.DataFrame(pattern_days)

total_days = len(all_days_df)
panic_days = all_days_df["is_panic_open"].sum()
bounce_after_panic = len(pattern_df)

print(f"\nThresholds: First hour < {PANIC_THRESHOLD}%, Second hour > {BOUNCE_THRESHOLD}%")
print(f"\nTotal trading days analyzed: {total_days}")
print(f"Days with panic open (1st hr < {PANIC_THRESHOLD}%): {panic_days} ({panic_days/total_days*100:.1f}%)")
print(f"Days with panic → bounce pattern: {bounce_after_panic} ({bounce_after_panic/total_days*100:.1f}%)")
if panic_days > 0:
    print(f"P(bounce | panic open): {bounce_after_panic/panic_days*100:.1f}%")

# ── 4. Deeper thresholds ──────────────────────────────────────────────
print("\n--- Sensitivity to panic threshold ---")
for thresh in [-0.2, -0.3, -0.5, -0.75, -1.0, -1.5, -2.0]:
    panics = all_days_df[all_days_df["first_hour_return"] < thresh]
    bounces = panics[panics["second_hour_return"] > 0]
    n_panic = len(panics)
    n_bounce = len(bounces)
    if n_panic > 0:
        avg_bounce = bounces["second_hour_return"].mean() if len(bounces) > 0 else 0
        avg_day_end = panics["day_return_from_open"].mean()
        bounce_day_end = bounces["day_return_from_open"].mean() if len(bounces) > 0 else 0
        print(f"  1st hr < {thresh:+.1f}%: {n_panic:3d} days, "
              f"bounce rate {n_bounce/n_panic*100:5.1f}%, "
              f"avg bounce {avg_bounce:+.2f}%, "
              f"avg day-end {avg_day_end:+.2f}%, "
              f"bounce-day end {bounce_day_end:+.2f}%")

# ── 5. Regime classification using daily data ──────────────────────────
print("\n" + "=" * 70)
print("REGIME CLASSIFICATION (using daily + VIX data)")
print("=" * 70)

# Merge VIX with daily data
spx_daily["date"] = spx_daily.index.date if not isinstance(spx_daily.index, pd.DatetimeIndex) else spx_daily.index.normalize()
vix["date"] = vix.index.date if not isinstance(vix.index, pd.DatetimeIndex) else vix.index.normalize()

# Compute daily returns
spx_daily["daily_return"] = spx_daily["Close"].pct_change() * 100
spx_daily["prev_close"] = spx_daily["Close"].shift(1)
spx_daily["gap_pct"] = (spx_daily["Open"] - spx_daily["prev_close"]) / spx_daily["prev_close"] * 100
spx_daily["realized_vol_20d"] = spx_daily["daily_return"].rolling(20).std() * np.sqrt(252)

# Create regime flags on daily data
vix_series = vix.set_index("date")["Close"]

# For the hourly data date range
hourly_dates = all_days_df["date"].dt.date.unique()
print(f"\nHourly data covers {len(hourly_dates)} days: {min(hourly_dates)} to {max(hourly_dates)}")

# Build regime tags for each date
regime_data = []
for d in hourly_dates:
    d_ts = pd.Timestamp(d)
    row = {}
    row["date"] = d_ts

    # VIX level
    if d in vix_series.index:
        row["vix"] = float(vix_series.loc[d])
    else:
        row["vix"] = np.nan

    # Daily return & gap
    daily_mask = spx_daily.index.date == d if hasattr(spx_daily.index, 'date') else spx_daily["date"] == d_ts
    daily_row = spx_daily[daily_mask]
    if len(daily_row) > 0:
        daily_row = daily_row.iloc[0]
        row["daily_return"] = float(daily_row["daily_return"]) if not pd.isna(daily_row["daily_return"]) else np.nan
        row["gap_pct"] = float(daily_row["gap_pct"]) if not pd.isna(daily_row["gap_pct"]) else np.nan
        row["realized_vol_20d"] = float(daily_row["realized_vol_20d"]) if not pd.isna(daily_row["realized_vol_20d"]) else np.nan
    else:
        row["daily_return"] = np.nan
        row["gap_pct"] = np.nan
        row["realized_vol_20d"] = np.nan

    # Regime flags
    row["high_vix"] = row["vix"] > 25 if not np.isnan(row.get("vix", np.nan)) else False
    row["very_high_vix"] = row["vix"] > 30 if not np.isnan(row.get("vix", np.nan)) else False
    row["high_vol_env"] = row["realized_vol_20d"] > 20 if not np.isnan(row.get("realized_vol_20d", np.nan)) else False
    row["gap_down"] = row["gap_pct"] < -0.3 if not np.isnan(row.get("gap_pct", np.nan)) else False
    row["big_gap_down"] = row["gap_pct"] < -0.75 if not np.isnan(row.get("gap_pct", np.nan)) else False
    row["risk_off"] = (row["daily_return"] < -1.0 if not np.isnan(row.get("daily_return", np.nan)) else False)

    regime_data.append(row)

regime_df = pd.DataFrame(regime_data)
regime_df["date"] = pd.to_datetime(regime_df["date"])

# Merge regime info with hourly analysis
merged = all_days_df.merge(regime_df, on="date", how="left")

# ── 6. Pattern frequency by regime ────────────────────────────────────
print("\n" + "=" * 70)
print("PATTERN FREQUENCY BY REGIME")
print(f"(Panic = 1st hour < {PANIC_THRESHOLD}%, Bounce = 2nd hour > 0%)")
print("=" * 70)

regimes = {
    "All days": merged,
    "High VIX (>25)": merged[merged["high_vix"] == True],
    "Very High VIX (>30)": merged[merged["very_high_vix"] == True],
    "High realized vol (20d > 20%)": merged[merged["high_vol_env"] == True],
    "Gap-down days (< -0.3%)": merged[merged["gap_down"] == True],
    "Big gap-down (< -0.75%)": merged[merged["big_gap_down"] == True],
    "Risk-off days (daily < -1%)": merged[merged["risk_off"] == True],
}

print(f"\n{'Regime':<35} {'Days':>5} {'Panic':>6} {'P→B':>5} {'P(panic)':>9} {'P(B|P)':>8} {'Avg bounce':>11} {'Day-end(B)':>11}")
print("-" * 100)

for name, subset in regimes.items():
    n = len(subset)
    if n == 0:
        continue
    n_panic = subset["is_panic_open"].sum()
    n_pattern = subset["is_pattern"].sum()
    p_panic = n_panic / n * 100 if n > 0 else 0
    p_bounce_given_panic = n_pattern / n_panic * 100 if n_panic > 0 else 0
    pattern_subset = subset[subset["is_pattern"] == True]
    avg_bounce = pattern_subset["second_hour_return"].mean() if len(pattern_subset) > 0 else 0
    avg_day_end = pattern_subset["day_return_from_open"].mean() if len(pattern_subset) > 0 else 0
    print(f"{name:<35} {n:5d} {n_panic:6.0f} {n_pattern:5.0f} {p_panic:8.1f}% {p_bounce_given_panic:7.1f}% {avg_bounce:+10.2f}% {avg_day_end:+10.2f}%")

# ── 7. Detailed look at pattern days ───────────────────────────────────
print("\n" + "=" * 70)
print("SAMPLE PATTERN DAYS (strongest panic → bounce)")
print("=" * 70)

if len(pattern_df) > 0:
    pattern_merged = merged[merged["is_pattern"] == True].copy()
    pattern_merged["bounce_magnitude"] = pattern_merged["second_hour_return"]
    pattern_merged = pattern_merged.sort_values("first_hour_return")  # worst panic first

    cols = ["date", "first_hour_return", "second_hour_return", "day_return_from_open", "vix", "gap_pct"]
    available_cols = [c for c in cols if c in pattern_merged.columns]
    print(f"\nTop 20 worst panic opens that bounced:")
    display_df = pattern_merged[available_cols].head(20).copy()
    display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
    for col in ["first_hour_return", "second_hour_return", "day_return_from_open", "gap_pct"]:
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(lambda x: f"{x:+.2f}%" if not pd.isna(x) else "N/A")
    if "vix" in display_df.columns:
        display_df["vix"] = display_df["vix"].apply(lambda x: f"{x:.1f}" if not pd.isna(x) else "N/A")
    print(display_df.to_string(index=False))

# ── 8. Does the bounce hold? ──────────────────────────────────────────
print("\n" + "=" * 70)
print("DOES THE BOUNCE HOLD? (End-of-day outcome)")
print("=" * 70)

panic_subset = merged[merged["is_panic_open"] == True]
if len(panic_subset) > 0:
    bounce_days = panic_subset[panic_subset["is_pattern"] == True]
    no_bounce_days = panic_subset[panic_subset["is_pattern"] == False]

    print(f"\nPanic opens with bounce ({len(bounce_days)} days):")
    print(f"  Avg end-of-day return from open: {bounce_days['day_return_from_open'].mean():+.2f}%")
    print(f"  Median end-of-day return:        {bounce_days['day_return_from_open'].median():+.2f}%")
    print(f"  % that close green (from open):  {(bounce_days['day_return_from_open'] > 0).mean()*100:.1f}%")

    print(f"\nPanic opens WITHOUT bounce ({len(no_bounce_days)} days):")
    print(f"  Avg end-of-day return from open: {no_bounce_days['day_return_from_open'].mean():+.2f}%")
    print(f"  Median end-of-day return:        {no_bounce_days['day_return_from_open'].median():+.2f}%")
    print(f"  % that close green (from open):  {(no_bounce_days['day_return_from_open'] > 0).mean()*100:.1f}%")

# ── 9. Hour-by-hour average path on pattern days ──────────────────────
print("\n" + "=" * 70)
print("HOUR-BY-HOUR AVERAGE PATH ON PATTERN DAYS")
print("=" * 70)

if len(pattern_df) > 0:
    pattern_dates = set(pattern_df["date"].values)
    pattern_hourly = df[df["date"].isin(pattern_dates)]

    hourly_avg = pattern_hourly.groupby("bar_idx").agg(
        avg_return=("pct_from_open", "mean"),
        median_return=("pct_from_open", "median"),
        count=("pct_from_open", "count"),
    ).reset_index()

    print(f"\n{'Bar':>4} {'Avg % from open':>16} {'Median % from open':>19} {'Count':>6}")
    print("-" * 50)
    for _, row in hourly_avg.iterrows():
        bar_label = f"{int(9 + row['bar_idx'])}:30" if row["bar_idx"] < 7 else f"{int(9 + row['bar_idx'])-12+3}:30"
        # Better time label
        hour = 9 + int(row["bar_idx"])
        if hour >= 13:
            label = f"{hour-12}:30pm"
        elif hour == 12:
            label = "12:30pm"
        else:
            label = f"{hour}:30am"
        print(f"{label:>8} {row['avg_return']:>+14.3f}% {row['median_return']:>+17.3f}% {int(row['count']):>6}")

# ── 10. Summary statistics ────────────────────────────────────────────
print("\n" + "=" * 70)
print("SUMMARY & KEY TAKEAWAYS")
print("=" * 70)

print(f"""
Data window: {min(hourly_dates)} to {max(hourly_dates)} ({len(hourly_dates)} trading days)
Limitation: Yahoo Finance provides ~730 calendar days of 1h data.
            For longer history, you'd need: IBKR, Polygon.io, or FirstRate Data.

Pattern definition: 1st hour return < {PANIC_THRESHOLD}%, 2nd hour return > 0%
Total pattern occurrences: {len(pattern_df)} out of {total_days} days ({len(pattern_df)/total_days*100:.1f}%)
""")

if len(pattern_df) > 0:
    print(f"When the pattern occurs:")
    print(f"  Average 2nd-hour bounce: {pattern_df['second_hour_return'].mean():+.2f}%")
    print(f"  Average end-of-day from open: {pattern_df['day_return_from_open'].mean():+.2f}%")
    close_green = (pattern_df["day_return_from_open"] > 0).mean() * 100
    print(f"  Days closing green from open: {close_green:.1f}%")
