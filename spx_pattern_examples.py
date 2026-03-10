"""
Find and detail the most typical "9:30 Panic → 10:30 Dead Cat Bounce" days
with full hourly price paths and context.
"""
import yfinance as yf
import pandas as pd
import numpy as np

print("Fetching data...")
spx_1h = yf.download("^GSPC", period="730d", interval="1h", progress=False)
spx_daily = yf.download("^GSPC", period="3y", interval="1d", progress=False)
vix_daily = yf.download("^VIX", period="3y", interval="1d", progress=False)

for d in [spx_1h, spx_daily, vix_daily]:
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)

spx_1h.index = spx_1h.index.tz_convert("US/Eastern")
spx_1h["date"] = spx_1h.index.date

vix_lookup = vix_daily.set_index(vix_daily.index.date)["Close"].rename("vix")

spx_daily["prev_close"] = spx_daily["Close"].shift(1)
spx_daily["gap_pct"] = (spx_daily["Open"] - spx_daily["prev_close"]) / spx_daily["prev_close"] * 100
spx_daily["daily_ret"] = spx_daily["Close"].pct_change() * 100
gap_lookup = spx_daily.set_index(spx_daily.index.date)[["gap_pct", "daily_ret"]]

# Process each day
results = []
day_paths = {}

for date, grp in spx_1h.groupby("date"):
    grp = grp.sort_index()
    if len(grp) < 3:
        continue

    day_open = grp.iloc[0]["Open"]
    first_ret = (grp.iloc[0]["Close"] - day_open) / day_open * 100
    second_ret = (grp.iloc[1]["Close"] - grp.iloc[0]["Close"]) / grp.iloc[0]["Close"] * 100
    eod_ret = (grp.iloc[-1]["Close"] - day_open) / day_open * 100

    # Only panic opens
    if first_ret >= -0.3:
        continue

    is_bounce = second_ret > 0
    vix = float(vix_lookup.loc[date]) if date in vix_lookup.index else np.nan
    gap = float(gap_lookup.loc[date, "gap_pct"]) if date in gap_lookup.index else np.nan
    daily = float(gap_lookup.loc[date, "daily_ret"]) if date in gap_lookup.index else np.nan

    # Build hourly path
    path = []
    for i, (idx, row) in enumerate(grp.iterrows()):
        pct = (row["Close"] - day_open) / day_open * 100
        hour = idx.strftime("%H:%M")
        path.append({"time": hour, "price": row["Close"], "pct_from_open": pct})

    results.append({
        "date": date,
        "first_hr": first_ret,
        "second_hr": second_ret,
        "eod": eod_ret,
        "bounce": is_bounce,
        "vix": vix,
        "gap": gap,
        "daily_ret": daily,
    })
    day_paths[date] = path

df = pd.DataFrame(results)
bounce_df = df[df["bounce"]].copy()
bounce_df["bounce_strength"] = bounce_df["second_hr"] / bounce_df["first_hr"].abs()  # ratio

print(f"\nFound {len(df)} panic-open days, {len(bounce_df)} with dead cat bounce")

# ── Pick the most illustrative examples ──
print("\n" + "=" * 80)
print("TOP PATTERN DAYS: STRONGEST PANIC → BOUNCE")
print("(Ranked by bounce magnitude relative to panic)")
print("=" * 80)

# Sort by absolute bounce strength
top = bounce_df.sort_values("second_hr", ascending=False).head(15)

for _, row in top.iterrows():
    d = row["date"]
    path = day_paths[d]

    print(f"\n{'─' * 70}")
    print(f"  DATE: {d}")
    print(f"  Gap from prev close: {row['gap']:+.2f}%   |   VIX: {row['vix']:.1f}   |   Daily return: {row['daily_ret']:+.2f}%")
    print(f"  1st hour (9:30→10:30): {row['first_hr']:+.2f}%")
    print(f"  2nd hour (10:30→11:30): {row['second_hr']:+.2f}%  ← BOUNCE")
    print(f"  End of day from open:  {row['eod']:+.2f}%  {'(closed GREEN)' if row['eod'] > 0 else '(closed RED)'}")
    print(f"  Hourly path:")
    for bar in path:
        marker = ""
        if bar == path[0]:
            marker = " ← PANIC"
        elif bar == path[1]:
            marker = " ← BOUNCE"
        pct = bar["pct_from_open"]
        # Simple ASCII bar
        bar_len = int(abs(pct) * 20)
        if pct >= 0:
            ascii_bar = "█" * min(bar_len, 40)
        else:
            ascii_bar = "░" * min(bar_len, 40)
        print(f"    {bar['time']}  {bar['price']:>8.2f}  {pct:>+6.2f}%  {ascii_bar}{marker}")

# ── Also show worst panics that DID bounce ──
print("\n" + "=" * 80)
print("DEEPEST PANICS THAT BOUNCED")
print("(Ranked by worst 1st-hour drop)")
print("=" * 80)

worst = bounce_df.sort_values("first_hr").head(10)

for _, row in worst.iterrows():
    d = row["date"]
    path = day_paths[d]

    print(f"\n{'─' * 70}")
    print(f"  DATE: {d}")
    print(f"  Gap: {row['gap']:+.2f}%   |   VIX: {row['vix']:.1f}   |   Daily: {row['daily_ret']:+.2f}%")
    print(f"  1st hr: {row['first_hr']:+.2f}%   →   2nd hr: {row['second_hr']:+.2f}%   →   EOD: {row['eod']:+.2f}%")
    print(f"  Hourly path:")
    for bar in path:
        pct = bar["pct_from_open"]
        bar_len = int(abs(pct) * 15)
        ascii_bar = "█" * min(bar_len, 40) if pct >= 0 else "░" * min(bar_len, 40)
        print(f"    {bar['time']}  {bar['price']:>8.2f}  {pct:>+6.2f}%  {ascii_bar}")

# ── Classic "V-shape" days: big panic, big bounce, close green ──
print("\n" + "=" * 80)
print("CLASSIC V-SHAPE DAYS: Panic → Bounce → Close GREEN")
print("=" * 80)

vshape = bounce_df[(bounce_df["eod"] > 0) & (bounce_df["first_hr"] < -0.5)].sort_values("eod", ascending=False)

if len(vshape) == 0:
    vshape = bounce_df[bounce_df["eod"] > 0].sort_values("eod", ascending=False).head(10)

for _, row in vshape.iterrows():
    d = row["date"]
    path = day_paths[d]

    print(f"\n{'─' * 70}")
    print(f"  DATE: {d}")
    print(f"  Gap: {row['gap']:+.2f}%   |   VIX: {row['vix']:.1f}   |   Daily: {row['daily_ret']:+.2f}%")
    print(f"  1st hr: {row['first_hr']:+.2f}%   →   2nd hr: {row['second_hr']:+.2f}%   →   EOD: {row['eod']:+.2f}% ✓ GREEN")
    print(f"  Hourly path:")
    for bar in path:
        pct = bar["pct_from_open"]
        bar_len = int(abs(pct) * 15)
        ascii_bar = "█" * min(bar_len, 40) if pct >= 0 else "░" * min(bar_len, 40)
        print(f"    {bar['time']}  {bar['price']:>8.2f}  {pct:>+6.2f}%  {ascii_bar}")

# ── Summary table ──
print("\n" + "=" * 80)
print("SUMMARY TABLE: All panic → bounce days")
print("=" * 80)

display = bounce_df[["date", "gap", "vix", "first_hr", "second_hr", "eod", "daily_ret"]].copy()
display = display.sort_values("first_hr")
display.columns = ["Date", "Gap%", "VIX", "1st Hr%", "2nd Hr%", "EOD%", "Daily%"]
for c in ["Gap%", "1st Hr%", "2nd Hr%", "EOD%", "Daily%"]:
    display[c] = display[c].apply(lambda x: f"{x:+.2f}" if not pd.isna(x) else "N/A")
display["VIX"] = display["VIX"].apply(lambda x: f"{float(x):.1f}" if x != "N/A" and not pd.isna(float(x) if isinstance(x, str) == False else 0) else "N/A")
print(display.to_string(index=False))
