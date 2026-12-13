# Stock Advisor — one-image equity research dashboard

Generates a single PNG dashboard (plus a JSON audit trail) for any Yahoo Finance
ticker, from prices + fundamentals. Built and tested on **PC Jeweller
(`PCJEWELLER.NS`)**.

```
python stock_advisor.py PCJEWELLER.NS --out pcjeweller_dashboard.png
python stock_advisor.py RELIANCE.NS --out reliance.png
python stock_advisor.py AAPL --benchmark ^GSPC
python stock_advisor.py PCJEWELLER.NS --peers TITAN.NS,KALYANKJIL.NS,TBZ.NS
python stock_advisor.py PCJEWELLER.NS --no-peers     # use static sector medians
python stock_advisor.py PCJEWELLER.NS --months 6 --sims 8000
```

Both images are written on every run: `<out>.png` and `<out>_forecast.png`.

Peer fundamentals are cached for the day in `.peers_cache.json`, so repeat runs
are ~1s instead of ~5s.

Outputs next to the image: `<name>.json` with every metric, sub-score, weight,
narrative line and data-quality warning.

## What the image contains

| Panel | Content |
|---|---|
| Header | ticker, company, sector, last close, day change, data timestamp |
| Price | 1y close, SMA 20/50/200, Bollinger(20,2), 52w high/low |
| Gauge | composite 0–100, letter rating, confidence |
| Risk snapshot | annualised vol, max drawdown, beta, Sharpe/Sortino, ATR % |
| Volume | 2y bars (green/red by day) + 20d average, 20d/60d participation ratio |
| At a glance | market cap, 52w range, distance from high, avg volume, 1y return |
| RSI / MACD | RSI-14 with 30/70 bands, MACD(12,26,9) with histogram |
| Fundamentals | PE, PB, EV/EBITDA (with sector reference), ROE, margins, D/E, current ratio, dividend, revenue growth |
| Signal breakdown | 7 sub-scores with the weight printed inside each bar |
| Returns | 1M/3M/6M/1Y/3Y CAGR vs benchmark (Nifty 50 for `.NS`, S&P 500 otherwise) |
| Why this rating | auto-generated, data-driven narrative (max 4 bullets) |

## Scoring model

Seven sub-scores, each 0–100, each built from clamped linear maps ("more is
better" bands), then a weighted average. Missing inputs are skipped and the
remaining weights are renormalised, so a stock with no analyst coverage is not
punished — it just gets lower confidence.

| Factor | Weight | Inputs |
|---|---|---|
| Trend | 18% | price vs SMA50/SMA200, SMA50 vs SMA200 |
| Momentum | 14% | 1M/6M/1Y returns, RSI zone (52–68 ideal) |
| Valuation | 18% | PE, PB, EV/EBITDA vs sector medians, PEG |
| Quality | 16% | ROE, operating/net margin, FCF sign, EPS growth |
| Balance sheet | 10% | debt/equity, current ratio, quick ratio |
| Analyst view | 12% | consensus recommendation (1–5), target upside |
| Risk | 12% | annualised vol, max drawdown, beta |

Composite → rating: ≥75 STRONG BUY, ≥62 BUY, ≥45 HOLD, ≥32 REDUCE, else SELL.

**Risk gate:** a BUY/STRONG BUY is downgraded to HOLD when `risk score < 35`
and annualised volatility > 45%. This is why PC Jeweller prints HOLD at 67.5.

Sub-scores are deliberately simple and inspectable. Swap `WEIGHTS`,
`SECTOR_MEDIANS` or the bands in `score_all()` and the whole dashboard follows.

## Two images per run

1. `<name>.png` — the analysis dashboard (1-year price window).
2. `<name>_forecast.png` — the 12-month forecast: projected price cone,
   analyst target ladder, sell-side consensus, Bear/Base/Bull scenarios,
   simulated return distribution and the modelling assumptions.

## Forecast model

Bootstrap Monte Carlo over `--months` (default 12) × 21 trading days, 4,000 paths:

- **Drift** = 50% of the realised 1-year log return, clipped to ±15%/yr. Full
  historical drift is a bad predictor; halving it and capping it keeps the cone
  honest. The printed drift is the one actually used.
- **Volatility** = realised 1-year annualised vol.
- **Shocks** are drawn with replacement from *demeaned* daily log returns, so
  fat tails, jumps and gaps survive — returns are not assumed normal.
- **Bands** are cross-sectional percentiles of the simulated paths (10/25/50/75/90),
  not a confidence interval around one forecast.
- **Analyst targets are shown but not blended in** — the two views are kept
  separate so you can see when the Street disagrees with the statistics.

Outputs: `P(price > today)`, 5% VaR, and Bear/Base/Bull = 10th/50th/90th
percentile terminal prices.

Analyst inputs come from Yahoo: consensus mean (1=strong buy … 5=sell),
target low/mean/high, analyst count, plus the recommendation distribution when
available. No coverage is not an error — the ladder falls back to the 52-week
range and the panel says so.

## Data quality guards

- Yahoo junk values are dropped before scoring (e.g. a forward PE of 0.68 was
  returned for PCJ); every drop is logged in the JSON `warnings`.
- `debtToEquity` is a percentage in Yahoo; converted to x for display/scoring.
- Beta is recomputed from daily returns vs the benchmark when possible; the
  vendor beta is only a fallback.
- Adjusted prices (`auto_adjust=True`), so splits/dividends don't distort trend.
- Benchmark is aligned on common dates before relative returns.

## Known gaps (next iteration)

1. **India-specific ownership**: promoter holding, pledge %, FII/DII flows,
   delivery % — not in Yahoo; needs NSE/BSE or Screener scraping.
2. **Sector medians are hard-coded** placeholder numbers, not live peer sets.
   Proper fix: compute medians from a peer basket per run.
3. **Earnings**: no quarterly surprise history or guidance; only TTM + growth.
4. **News/sentiment**: nothing yet — would need a news API and a sentiment pass.
5. **Point-in-time data**: yfinance is survivorship-biased and not restated;
   not suitable for backtesting, only for a "today" snapshot.
6. No valuation history percentile (PE band over 5 years) — worth adding,
   it is usually more informative than a sector median.

## Disclaimer

Educational tool. Mechanically generated scores cannot see news, regulation,
promoter actions or liquidity shocks. Not investment advice.
