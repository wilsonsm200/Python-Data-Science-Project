"""
ELEC7082 - Artificial Intelligence in Finance
Full Market Analysis: Risk & Return across Global Indices
Data: Data2019-25_for_Project2026.xlsx
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 0. LOAD DATA
# ─────────────────────────────────────────────
FILE = "Data2019-25_for_Project2026 (2).xlsx"   # adjust path if needed

df = pd.read_excel(FILE, sheet_name="AllSeries", header=4, index_col=0, parse_dates=True)
df.index.name = "Date"
df = df.dropna(how="all")

# Rename columns for readability
col_map = {
    "AEX.AS":    "AEX (NL)",
    "AS51.GI":   "AS51 (AU)",
    "SENSEX.BO": "SENSEX (IN)",
    "FCHI.GI":   "CAC40 (FR)",
    "930050.CSI":"CSI A50 (CN)",
    "GDAXI.GI":  "DAX (DE)",
    "DJI.GI":    "DJI (US)",
    "FTSE.GI":   "FTSE (UK)",
    "HSI.HI":    "HSI (HK)",
    "IBEX.GI":   "IBEX (ES)",
    "N225.GI":   "N225 (JP)",
    "NDX.GI":    "NDX (US)",
    "SPX.GI":    "SPX (US)",
    "SSMI.SIX":  "SSMI (CH)",
    "STI.GI":    "STI (SG)",
    "GC.CMX":    "Gold",
    "B.IPE":     "Brent Oil",
}
df.rename(columns=col_map, inplace=True)
prices = df.copy()

print("Data loaded:", prices.shape)
print("Date range:", prices.index[0].date(), "to", prices.index[-1].date())
print("Columns:", list(prices.columns))

# ─────────────────────────────────────────────
# 1. LOG RETURNS
# ─────────────────────────────────────────────
log_ret = np.log(prices / prices.shift(1)).dropna()

# ─────────────────────────────────────────────
# 2. SUMMARY STATISTICS
# ─────────────────────────────────────────────
def annualised_return(r, trading_days=252):
    return r.mean() * trading_days

def annualised_vol(r, trading_days=252):
    return r.std() * np.sqrt(trading_days)

def sharpe(r, rf=0.02, trading_days=252):
    ann_r = annualised_return(r, trading_days)
    ann_v = annualised_vol(r, trading_days)
    return (ann_r - rf) / ann_v if ann_v != 0 else np.nan

def var_hist(r, alpha=0.05):
    """Historical VaR at confidence level (1-alpha)"""
    return np.percentile(r.dropna(), alpha * 100)

def cvar(r, alpha=0.05):
    """Expected Shortfall / CVaR"""
    v = var_hist(r, alpha)
    return r[r <= v].mean()

def max_drawdown(price_series):
    s = price_series.dropna()
    roll_max = s.cummax()
    dd = (s - roll_max) / roll_max
    return dd.min()

stats = pd.DataFrame({
    "Ann. Return":    log_ret.apply(annualised_return),
    "Ann. Volatility":log_ret.apply(annualised_vol),
    "Sharpe Ratio":   log_ret.apply(sharpe),
    "VaR (5%)":       log_ret.apply(var_hist),
    "CVaR (5%)":      log_ret.apply(cvar),
    "Max Drawdown":   prices.apply(max_drawdown),
    "Skewness":       log_ret.skew(),
    "Kurtosis":       log_ret.kurt(),
})
stats = stats.round(4)
print("\n=== SUMMARY STATISTICS ===")
print(stats.to_string())

# ─────────────────────────────────────────────
# 3. PERIOD COMPARISON: 2019-2023 vs 2024-2025
# ─────────────────────────────────────────────
r_early = log_ret[log_ret.index < "2024-01-01"]
r_late  = log_ret[log_ret.index >= "2024-01-01"]

period_comp = pd.DataFrame({
    "Vol 2019-23": r_early.apply(annualised_vol),
    "Vol 2024-25": r_late.apply(annualised_vol),
    "Ret 2019-23": r_early.apply(annualised_return),
    "Ret 2024-25": r_late.apply(annualised_return),
}).round(4)
print("\n=== PERIOD COMPARISON ===")
print(period_comp.to_string())

# ─────────────────────────────────────────────
# 4. CORRELATION MATRIX
# ─────────────────────────────────────────────
corr = log_ret.corr().round(3)
print("\n=== CORRELATION MATRIX ===")
print(corr.to_string())

# ─────────────────────────────────────────────
# 5. DIRECTIONAL CHANGE (DC) ANALYSIS
# ─────────────────────────────────────────────
def dc_analysis(price_series, theta=0.02):
    """
    Directional Change Event Detection.
    theta: threshold (e.g. 0.02 = 2%)
    Returns: NDC (number of DCs), avg_trend_duration, avg_tmv
    """
    prices_clean = price_series.dropna().values
    if len(prices_clean) < 10:
        return np.nan, np.nan, np.nan

    trend = 1   # 1 = uptrend, -1 = downtrend
    extreme = prices_clean[0]
    dc_count = 0
    trend_durations = []
    tmv_list = []
    trend_start_price = prices_clean[0]
    trend_start_idx = 0

    for i, p in enumerate(prices_clean[1:], 1):
        if trend == 1:
            if p > extreme:
                extreme = p
            elif (extreme - p) / extreme >= theta:
                dc_count += 1
                dur = i - trend_start_idx
                tmv = abs(p - trend_start_price) / trend_start_price
                trend_durations.append(dur)
                tmv_list.append(tmv)
                trend = -1
                extreme = p
                trend_start_price = p
                trend_start_idx = i
        else:
            if p < extreme:
                extreme = p
            elif (p - extreme) / extreme >= theta:
                dc_count += 1
                dur = i - trend_start_idx
                tmv = abs(p - trend_start_price) / trend_start_price
                trend_durations.append(dur)
                tmv_list.append(tmv)
                trend = 1
                extreme = p
                trend_start_price = p
                trend_start_idx = i

    avg_dur = np.mean(trend_durations) if trend_durations else np.nan
    avg_tmv = np.mean(tmv_list) if tmv_list else np.nan
    return dc_count, avg_dur, avg_tmv

dc_results = {}
for col in prices.columns:
    ndc, dur, tmv = dc_analysis(prices[col], theta=0.02)
    dc_results[col] = {"NDC (2%)": ndc, "Avg Trend Duration (days)": round(dur,1) if not np.isnan(dur) else np.nan,
                       "Avg TMV": round(tmv,4) if not np.isnan(tmv) else np.nan}

dc_df = pd.DataFrame(dc_results).T
print("\n=== DIRECTIONAL CHANGE ANALYSIS (theta=2%) ===")
print(dc_df.to_string())

# ─────────────────────────────────────────────
# 6. ROLLING VOLATILITY (Volatility Clustering)
# ─────────────────────────────────────────────
roll_vol = log_ret.rolling(30).std() * np.sqrt(252)

# ─────────────────────────────────────────────
# 7. CUMULATIVE RETURNS (Normalised to 100)
# ─────────────────────────────────────────────
cum_ret = (1 + log_ret).cumprod() * 100

# ─────────────────────────────────────────────
# 8. PLOTTING
# ─────────────────────────────────────────────

EQUITY = ["NDX (US)", "SPX (US)", "DJI (US)", "DAX (DE)", "SENSEX (IN)",
          "N225 (JP)", "HSI (HK)", "FTSE (UK)", "CAC40 (FR)", "AEX (NL)"]
COMMODITIES = ["Gold", "Brent Oil"]
ALL = EQUITY + COMMODITIES

colors = plt.cm.tab20.colors

# --- Figure 1: Cumulative Returns ---
fig, ax = plt.subplots(figsize=(16, 7))
for i, col in enumerate(ALL):
    if col in cum_ret.columns:
        ax.plot(cum_ret.index, cum_ret[col], label=col, color=colors[i % 20], linewidth=1.3)
ax.axvline(pd.Timestamp("2020-03-01"), color='red', linestyle='--', alpha=0.6, label='COVID crash')
ax.axvline(pd.Timestamp("2024-01-01"), color='black', linestyle=':', alpha=0.6, label='2024 start')
ax.set_title("Cumulative Returns (Base=100, Jan 2019)", fontsize=14, fontweight='bold')
ax.set_ylabel("Indexed Return")
ax.legend(loc='upper left', fontsize=7, ncol=3)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fig1_cumulative_returns.png", dpi=150)
plt.close()
print("Saved: fig1_cumulative_returns.png")

# --- Figure 2: Risk vs Return Scatter ---
fig, ax = plt.subplots(figsize=(10, 7))
for i, col in enumerate(stats.index):
    x = stats.loc[col, "Ann. Volatility"]
    y = stats.loc[col, "Ann. Return"]
    ax.scatter(x, y, color=colors[i % 20], s=100, zorder=5)
    ax.annotate(col, (x, y), textcoords="offset points", xytext=(5, 3), fontsize=8)
ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
ax.set_xlabel("Annualised Volatility (Risk)", fontsize=12)
ax.set_ylabel("Annualised Return", fontsize=12)
ax.set_title("Risk vs Return: All Markets (2019–2025)", fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fig2_risk_return_scatter.png", dpi=150)
plt.close()
print("Saved: fig2_risk_return_scatter.png")

# --- Figure 3: Sharpe Ratio Bar Chart ---
fig, ax = plt.subplots(figsize=(12, 6))
sharpe_sorted = stats["Sharpe Ratio"].sort_values(ascending=False)
bar_colors = ['green' if v > 0 else 'red' for v in sharpe_sorted]
ax.barh(sharpe_sorted.index, sharpe_sorted.values, color=bar_colors, edgecolor='black', linewidth=0.5)
ax.axvline(0, color='black', linewidth=1)
ax.set_xlabel("Sharpe Ratio", fontsize=12)
ax.set_title("Sharpe Ratio by Market (2019–2025)", fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig("fig3_sharpe_ratios.png", dpi=150)
plt.close()
print("Saved: fig3_sharpe_ratios.png")

# --- Figure 4: VaR and CVaR ---
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(stats))
width = 0.35
ax.bar(x - width/2, stats["VaR (5%)"] * 100, width, label='VaR 5%', color='steelblue', edgecolor='black', lw=0.5)
ax.bar(x + width/2, stats["CVaR (5%)"] * 100, width, label='CVaR 5%', color='tomato', edgecolor='black', lw=0.5)
ax.set_xticks(x)
ax.set_xticklabels(stats.index, rotation=45, ha='right', fontsize=8)
ax.set_ylabel("Daily Loss (%)")
ax.set_title("VaR and CVaR (5% significance) — Daily Log Returns", fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig("fig4_var_cvar.png", dpi=150)
plt.close()
print("Saved: fig4_var_cvar.png")

# --- Figure 5: Correlation Heatmap ---
fig, ax = plt.subplots(figsize=(13, 10))
im = ax.imshow(corr.values, cmap='RdYlGn', vmin=-1, vmax=1, aspect='auto')
plt.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.index)))
ax.set_xticklabels(corr.columns, rotation=45, ha='right', fontsize=8)
ax.set_yticklabels(corr.index, fontsize=8)
for i in range(len(corr)):
    for j in range(len(corr.columns)):
        ax.text(j, i, f"{corr.values[i,j]:.2f}", ha='center', va='center', fontsize=6,
                color='black' if abs(corr.values[i,j]) < 0.7 else 'white')
ax.set_title("Correlation Matrix of Log Returns (2019–2025)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("fig5_correlation_heatmap.png", dpi=150)
plt.close()
print("Saved: fig5_correlation_heatmap.png")

# --- Figure 6: Rolling Volatility (Key Markets) ---
key = ["NDX (US)", "SPX (US)", "HSI (HK)", "SENSEX (IN)", "Gold", "Brent Oil"]
fig, ax = plt.subplots(figsize=(16, 6))
for i, col in enumerate(key):
    if col in roll_vol.columns:
        ax.plot(roll_vol.index, roll_vol[col], label=col, color=colors[i], linewidth=1.2)
ax.axvline(pd.Timestamp("2020-03-01"), color='red', linestyle='--', alpha=0.7, label='COVID crash')
ax.axvline(pd.Timestamp("2022-02-01"), color='orange', linestyle='--', alpha=0.7, label='Ukraine war')
ax.axvline(pd.Timestamp("2024-01-01"), color='black', linestyle=':', alpha=0.7, label='2024 start')
ax.set_title("30-Day Rolling Volatility (Annualised) — Volatility Clustering", fontsize=14, fontweight='bold')
ax.set_ylabel("Annualised Volatility")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
plt.tight_layout()
plt.savefig("fig6_rolling_volatility.png", dpi=150)
plt.close()
print("Saved: fig6_rolling_volatility.png")

# --- Figure 7: Period Comparison (Vol) ---
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(period_comp))
width = 0.35
ax.bar(x - width/2, period_comp["Vol 2019-23"], width, label='2019-2023', color='steelblue', edgecolor='black', lw=0.5)
ax.bar(x + width/2, period_comp["Vol 2024-25"], width, label='2024-2025', color='darkorange', edgecolor='black', lw=0.5)
ax.set_xticks(x)
ax.set_xticklabels(period_comp.index, rotation=45, ha='right', fontsize=8)
ax.set_ylabel("Annualised Volatility")
ax.set_title("Volatility: 2019–2023 vs 2024–2025", fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig("fig7_period_volatility.png", dpi=150)
plt.close()
print("Saved: fig7_period_volatility.png")

# --- Figure 8: DC Analysis - NDC bar ---
fig, ax = plt.subplots(figsize=(12, 5))
dc_sorted = dc_df["NDC (2%)"].sort_values(ascending=False)
ax.bar(dc_sorted.index, dc_sorted.values, color='mediumpurple', edgecolor='black', lw=0.5)
ax.set_xticklabels(dc_sorted.index, rotation=45, ha='right', fontsize=8)
ax.set_ylabel("Number of Directional Changes")
ax.set_title("Directional Change Frequency (theta=2%) by Market", fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig("fig8_dc_frequency.png", dpi=150)
plt.close()
print("Saved: fig8_dc_frequency.png")

# ─────────────────────────────────────────────
# 9. SAVE TABLES TO EXCEL
# ─────────────────────────────────────────────
with pd.ExcelWriter("analysis_results.xlsx", engine="openpyxl") as writer:
    stats.to_excel(writer, sheet_name="Summary Stats")
    period_comp.to_excel(writer, sheet_name="Period Comparison")
    corr.to_excel(writer, sheet_name="Correlation Matrix")
    dc_df.to_excel(writer, sheet_name="DC Analysis")
    cum_ret.to_excel(writer, sheet_name="Cumulative Returns")

print("\nSaved: analysis_results.xlsx")
print("\n✅ All analysis complete. Files saved:")
print("  - fig1_cumulative_returns.png")
print("  - fig2_risk_return_scatter.png")
print("  - fig3_sharpe_ratios.png")
print("  - fig4_var_cvar.png")
print("  - fig5_correlation_heatmap.png")
print("  - fig6_rolling_volatility.png")
print("  - fig7_period_volatility.png")
print("  - fig8_dc_frequency.png")
print("  - analysis_results.xlsx")