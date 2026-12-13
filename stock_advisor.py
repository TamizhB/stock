#!/usr/bin/env python3
"""
Stock Advisor - single-ticker analysis dashboard.

Pulls ~5y of daily prices plus fundamentals, computes a transparent
multi-factor score (trend, momentum, valuation, quality, balance sheet,
analyst view, risk) and renders everything into one PNG dashboard.

Usage:
    python stock_advisor.py PCJEWELLER.NS
    python stock_advisor.py PCJEWELLER.NS --out pcj.png --period 5y
    python stock_advisor.py AAPL --benchmark ^GSPC

Outputs:
    <out>.png   the dashboard
    <out>.json  every metric used (audit trail)

Disclaimer: educational tool, NOT investment advice.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import math
import os
import re
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import requests
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Wedge

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    sys.exit("yfinance is required:  pip install yfinance")

# yfinance logs noisy 404s for delisted/renamed symbols; we handle them ourselves.
import logging
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

# --------------------------------------------------------------------------
# Theme
# --------------------------------------------------------------------------
C = {
    "bg": "#0d1117",
    "panel": "#161b22",
    "panel2": "#11161d",
    "grid": "#262c36",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "faint": "#5a626e",
    "up": "#2ecc8f",
    "down": "#f2555a",
    "accent": "#58a6ff",
    "gold": "#e8b339",
    "purple": "#b48ef0",
    "orange": "#f0883e",
    "cyan": "#39c5cf",
}

RATING_COLORS = {
    "STRONG BUY": "#00d18c",
    "BUY": "#2ecc8f",
    "HOLD": "#e8b339",
    "REDUCE": "#f0883e",
    "SELL": "#f2555a",
    "NO DATA": "#8b949e",
}

# Rough Indian sector medians (trailing PE, P/B, EV/EBITDA).
# Used only as valuation reference points; swap for a live peer set later.
SECTOR_MEDIANS = {
    "Technology": (30.0, 8.0, 22.0),
    "Financial Services": (18.0, 2.5, None),
    "Consumer Cyclical": (45.0, 7.0, 25.0),
    "Consumer Defensive": (50.0, 9.0, 28.0),
    "Industrials": (35.0, 6.0, 22.0),
    "Basic Materials": (22.0, 3.0, 14.0),
    "Healthcare": (35.0, 5.0, 20.0),
    "Energy": (12.0, 2.0, 8.0),
    "Utilities": (16.0, 2.5, 10.0),
    "Communication Services": (28.0, 4.0, 15.0),
    "Real Estate": (30.0, 3.0, 18.0),
}
DEFAULT_MEDIANS = (30.0, 5.0, 18.0)

# Curated India peer baskets. Industry-level baskets win over sector-level.
INDUSTRY_PEERS = {
    "Luxury Goods": ["TITAN.NS", "KALYANKJIL.NS", "SENCO.NS", "THANGAMAYL.NS", "TBZ.NS"],
}
SECTOR_PEERS = {
    "Consumer Cyclical": ["TITAN.NS", "KALYANKJIL.NS", "TRENT.NS", "VMART.NS", "SENCO.NS"],
    "Consumer Defensive": ["HINDUNILVR.NS", "ITC.NS", "NESTLEIND.NS", "BRITANNIA.NS", "DABUR.NS"],
    "Technology": ["TCS.NS", "INFY.NS", "HCLTECH.NS", "WIPRO.NS", "TECHM.NS"],
    "Financial Services": ["HDFCBANK.NS", "ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS"],
    "Energy": ["RELIANCE.NS", "ONGC.NS", "IOC.NS", "BPCL.NS", "GAIL.NS"],
    "Industrials": ["LT.NS", "SIEMENS.NS", "ABB.NS", "CUMMINSIND.NS", "BHEL.NS"],
    "Basic Materials": ["ULTRACEMCO.NS", "TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS", "GRASIM.NS"],
    "Healthcare": ["SUNPHARMA.NS", "DRREDDY.NS", "CIPLA.NS", "DIVISLAB.NS", "LUPIN.NS"],
    "Utilities": ["NTPC.NS", "POWERGRID.NS", "TATAPOWER.NS", "ADANIPOWER.NS"],
    "Communication Services": ["BHARTIARTL.NS", "IDEA.NS", "ZEEL.NS", "SUNTV.NS"],
    "Real Estate": ["DLF.NS", "GODREJPROP.NS", "OBEROIRLTY.NS", "PRESTIGE.NS"],
}
PEER_CACHE = Path(__file__).with_name(".peers_cache.json")

WEIGHTS = {
    "Trend": 0.18,
    "Momentum": 0.14,
    "Valuation": 0.18,
    "Quality": 0.16,
    "Balance sheet": 0.10,
    "Analyst view": 0.12,
    "Risk": 0.12,
}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def lin(x, x0, x1, y0=0.0, y1=100.0):
    """Clamped piecewise-linear map. Returns None if x is unusable."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    if x1 == x0:
        return float(y1)
    t = (x - x0) / (x1 - x0)
    lo, hi = min(y0, y1), max(y0, y1)
    return float(min(hi, max(lo, y0 + t * (y1 - y0))))


def wavg(pairs):
    """Weighted average of (value, weight) skipping unusable entries."""
    num = den = 0.0
    for v, w in pairs:
        if v is None or w is None or not math.isfinite(float(v)) or w <= 0:
            continue
        num += float(v) * w
        den += w
    return num / den if den else None


def pct(x, digits=1):
    if x is None:
        return "n/a"
    return f"{x:+.{digits}f}%"


def num(x, digits=1, suffix=""):
    if x is None:
        return "n/a"
    return f"{x:,.{digits}f}{suffix}"


def indian_group(value: float) -> str:
    """12345678 -> 1,23,45,678 (Indian digit grouping)."""
    neg = value < 0
    s = f"{abs(value):.0f}"
    if len(s) <= 3:
        out = s
    else:
        last3, rest = s[-3:], s[:-3]
        parts = []
        while len(rest) > 2:
            parts.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.insert(0, rest)
        out = ",".join(parts) + "," + last3
    return ("-" if neg else "") + out


def money(value, currency="INR"):
    """Format a price."""
    if value is None:
        return "n/a"
    if currency == "INR":
        return f"Rs {value:,.2f}"
    sym = "$" if currency == "USD" else f"{currency} "
    return f"{sym}{value:,.2f}"


def big_money(value, currency="INR"):
    """Format a large value (market cap) with local conventions."""
    if value is None:
        return "n/a"
    if currency == "INR":
        cr = value / 1e7
        if cr >= 1e5:
            return f"Rs {cr / 1e5:,.2f} lakh cr"
        return f"Rs {indian_group(cr)} cr"
    if value >= 1e12:
        return f"${value / 1e12:,.2f}T"
    if value >= 1e9:
        return f"${value / 1e9:,.1f}B"
    if value >= 1e6:
        return f"${value / 1e6:,.1f}M"
    return f"${value:,.0f}"


def safe_div(a, b):
    try:
        if a is None or b in (None, 0):
            return None
        return float(a) / float(b)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


# --------------------------------------------------------------------------
# Indicators (implemented locally; no TA-lib dependency)
# --------------------------------------------------------------------------
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(100.0).where(avg_loss.notna())


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig, line - sig


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / window, adjust=False).mean()


def drawdown_series(close: pd.Series) -> pd.Series:
    peak = close.cummax()
    return (close / peak - 1.0) * 100.0


def ann_vol(ret: pd.Series) -> float | None:
    r = ret.dropna()
    if len(r) < 30:
        return None
    return float(r.std() * math.sqrt(252) * 100)


def sharpe(ret: pd.Series, rf_annual=0.065) -> float | None:
    r = ret.dropna()
    if len(r) < 60 or r.std() == 0:
        return None
    excess = r - rf_annual / 252
    return float(excess.mean() / r.std() * math.sqrt(252))


def sortino(ret: pd.Series, rf_annual=0.065) -> float | None:
    r = ret.dropna()
    if len(r) < 60:
        return None
    excess = r - rf_annual / 252
    downside = excess[excess < 0]
    if len(downside) < 10 or downside.std() == 0:
        return None
    return float(excess.mean() / downside.std() * math.sqrt(252))


def beta_vs(asset_ret: pd.Series, bench_ret: pd.Series) -> float | None:
    joined = pd.concat([asset_ret, bench_ret], axis=1, join="inner").dropna()
    if len(joined) < 60:
        return None
    a, b = joined.iloc[:, 0], joined.iloc[:, 1]
    var = b.var()
    if var == 0:
        return None
    return float(a.cov(b) / var)


def period_return(close: pd.Series, days: int) -> float | None:
    if len(close) <= days:
        return None
    start, end = close.iloc[-days - 1], close.iloc[-1]
    if start <= 0:
        return None
    return (end / start - 1.0) * 100.0


def cagr(close: pd.Series, years: float) -> float | None:
    days = int(252 * years)
    if len(close) <= days:
        return None
    start, end = close.iloc[-days - 1], close.iloc[-1]
    if start <= 0 or end <= 0:
        return None
    return ((end / start) ** (1 / years) - 1) * 100


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------
@dataclass
class Analysis:
    ticker: str
    name: str = ""
    sector: str = ""
    industry: str = ""
    currency: str = "INR"
    prices: pd.DataFrame | None = None
    dividends: pd.Series | None = None
    info: dict = field(default_factory=dict)
    peers: dict = field(default_factory=dict)
    recommendations: pd.DataFrame | None = None
    upgrades: pd.DataFrame | None = None
    sim: dict = field(default_factory=dict)
    macro: pd.DataFrame | None = None
    news: list = field(default_factory=list)
    sentiment: dict = field(default_factory=dict)
    delivery: pd.DataFrame | None = None
    quarterly: dict = field(default_factory=dict)
    bench: pd.Series | None = None
    bench_name: str = ""
    scores: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    composite: float | None = None
    confidence: float = 0.0
    rating: str = "NO DATA"
    bullets: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def fetch(ticker: str, period: str, benchmark: str | None) -> Analysis:
    a = Analysis(ticker=ticker)

    tk = yf.Ticker(ticker)
    try:
        info = tk.get_info() or {}
    except Exception:
        info = {}
    a.info = info

    hist = None
    for _ in range(2):  # one retry: Yahoo occasionally 429s
        try:
            hist = tk.history(period=period, interval="1d", auto_adjust=True)
            if hist is not None and len(hist) > 250:
                break
        except Exception as exc:  # pragma: no cover
            a.warnings.append(f"price history error: {exc}")
        hist = None

    if hist is None or hist.empty:
        raise SystemExit(
            f"Could not download price history for {ticker}. "
            "Check the symbol (NSE tickers need the .NS suffix)."
        )

    hist = hist.dropna(subset=["Close"])
    a.prices = hist
    try:
        divs = tk.dividends
        if divs is not None and len(divs):
            a.dividends = divs
    except Exception:
        pass
    try:
        rec = tk.recommendations
        if rec is not None and len(rec):
            a.recommendations = rec
    except Exception:
        pass
    try:
        ud = tk.upgrades_downgrades
        if ud is not None and len(ud):
            a.upgrades = ud
    except Exception:
        pass
    a.name = info.get("longName") or info.get("shortName") or ticker
    a.sector = info.get("sector") or "Unknown"
    a.industry = info.get("industry") or ""
    a.currency = info.get("currency") or ("INR" if ticker.endswith(".NS") else "USD")

    if benchmark:
        try:
            b = yf.Ticker(benchmark).history(period=period, interval="1d", auto_adjust=True)
            if b is not None and len(b) > 100:
                a.bench = b["Close"].dropna()
                a.bench_name = {"^NSEI": "Nifty 50", "^GSPC": "S&P 500"}.get(
                    benchmark, benchmark
                )
        except Exception as exc:  # pragma: no cover
            a.warnings.append(f"benchmark error: {exc}")
    return a


# --------------------------------------------------------------------------
# Peer baskets
# --------------------------------------------------------------------------
def pick_peer_basket(a: Analysis) -> list[str] | None:
    """Industry basket first, then sector basket. India only for now."""
    if a.currency != "INR":
        return None
    basket = INDUSTRY_PEERS.get(a.industry) or SECTOR_PEERS.get(a.sector)
    if not basket:
        return None
    return [s for s in basket if s.upper() != a.ticker.upper()]


def _peer_snapshot(sym: str) -> dict | None:
    try:
        info = yf.Ticker(sym).get_info() or {}
    except Exception:
        return None
    return {
        "symbol": sym,
        "name": info.get("shortName") or sym,
        "pe": info.get("trailingPE"),
        "pb": info.get("priceToBook"),
        "ev": info.get("enterpriseToEbitda"),
        "mcap": info.get("marketCap"),
    }


def _median(values):
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if len(vals) < 2:
        return None
    return float(np.median(vals))


def fetch_peers(a: Analysis, symbols: list[str], use_cache=True):
    key = ",".join(symbols)
    today = datetime.now().date().isoformat()
    cache = {}
    if use_cache and PEER_CACHE.exists():
        try:
            cache = json.loads(PEER_CACHE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    rows = None
    if cache.get("date") == today:
        rows = (cache.get("baskets") or {}).get(key)
    if rows is None:
        rows = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {pool.submit(_peer_snapshot, s): s for s in symbols}
            for fut in as_completed(futs, timeout=40):
                snap = fut.result()
                if snap:
                    rows.append(snap)
        rows.sort(key=lambda r: -(r.get("mcap") or 0))
        # A 404 can come back as an empty dict; don't let it count as a peer.
        rows = [r for r in rows
                if any(r.get(k) is not None for k in ("pe", "pb", "ev"))]
        cache = {"date": today, "baskets": {**(cache.get("baskets") or {}), key: rows}}
        try:
            PEER_CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        except Exception:
            pass

    def _vals(field_name, lo, hi):
        return [r[field_name] for r in rows
                if r.get(field_name) is not None and lo < float(r[field_name]) < hi]

    a.peers = {
        "symbols": [r["symbol"] for r in rows],
        "rows": rows,
        "pe_median": _median(_vals("pe", 1, 300)),
        "pb_median": _median(_vals("pb", 0.05, 100)),
        "ev_median": _median(_vals("ev", 0.5, 120)),
        "count": len(rows),
    }
    if not a.peers["pe_median"] and not a.peers["pb_median"]:
        a.warnings.append("peer set returned no usable valuation data; falling back to sector medians")
        # fallback to hard‑coded sector medians so the rest of the pipeline still works
        base = SECTOR_MEDIANS.get(a.sector, DEFAULT_MEDIANS)
        a.peers["pe_median"] = base[0]
        a.peers["pb_median"] = base[1]
        a.peers["ev_median"] = base[2]
        a.metrics["reference"] = "sector median"


# --------------------------------------------------------------------------
# Flows: macro factors, delivery, news, business trend
# --------------------------------------------------------------------------
MACRO_FACTORS = [
    ("GC=F", "Gold (COMEX)", C["gold"]),
    ("USDINR=X", "USD / INR", C["orange"]),
    ("DX-Y.NYB", "Dollar index", C["purple"]),
    ("^TNX", "US 10Y yield", C["down"]),
    ("^NSEI", "Nifty 50", C["accent"]),
]

NEWS_POS = {
    "beat", "beats", "surge", "surges", "jump", "jumps", "rise", "rises", "gain",
    "gains", "profit", "profits", "upgrade", "upgraded", "record", "expansion",
    "order", "orders", "wins", "win", "dividend", "bonus", "strong", "growth",
    "rally", "rallies", "soar", "soars", "approval", "approved", "recovery",
    "turnaround", "buyback", "outperform", "higher", "top", "boost",
    "bonusissue", "stocksplit", "rightsissue", "qip", "preferential", "dividend",
    "interim", "final", "special", "merger", "demerger", "takeover",
}
NEWS_NEG = {
    "fall", "falls", "drop", "drops", "slump", "slumps", "plunge", "plunges",
    "loss", "losses", "probe", "fraud", "penalty", "fine", "default", "resign",
    "resigns", "downgrade", "downgraded", "weak", "cut", "cuts", "seizure",
    "raid", "raids", "insolvency", "pledge", "pledged", "decline", "declines",
    "slip", "slips", "slide", "slides", "warning", "worst", "crash", "selloff",
    "sell-off", "underperform", "lawsuit", "notice", "delay", "stake sale",
    "haircut", "escrow", "default", "restructuring", "going concern",
}
DELIVERY_CACHE = Path(__file__).with_name(".delivery_cache.json")


def _google_news(query: str, limit: int = 10) -> list[dict]:
    url = "https://news.google.com/rss/search?" + urlencode(
        {"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}
    )
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200:
            return []
        xml = r.content.decode("utf-8", "ignore")
    except Exception:
        return []

    out = []
    for item in re.findall(r"<item>(.*?)</item>", xml, re.S)[: limit * 2]:
        m = re.search(r"<title>(.*?)</title>", item, re.S)
        if not m:
            continue
        title = html.unescape(m.group(1))
        title = re.sub(r"<!\[CDATA\[|\]\]>", "", title).strip()
        if not title:
            continue
        pub = None
        pm = re.search(r"<pubDate>(.*?)</pubDate>", item, re.S)
        if pm:
            try:
                from email.utils import parsedate_to_datetime
                pub = parsedate_to_datetime(pm.group(1).strip())
            except Exception:
                pub = None
        src = ""
        sm = re.search(r"<source[^>]*>(.*?)</source>", item, re.S)
        if sm:
            src = html.unescape(sm.group(1)).strip()
        if not src and " - " in title:
            title, src = title.rsplit(" - ", 1)
        out.append({"title": title, "source": src, "published": pub})
        if len(out) >= limit:
            break
    return out


def _yf_news(tk, limit: int = 8) -> list[dict]:
    try:
        raw = tk.news or []
    except Exception:
        return []
    out = []
    for item in raw[:limit]:
        content = item.get("content") if isinstance(item.get("content"), dict) else item
        title = content.get("title") or item.get("title") or ""
        if not title:
            continue
        src = ""
        prov = content.get("provider") or {}
        if isinstance(prov, dict):
            src = prov.get("displayName") or ""
        src = src or item.get("publisher") or ""
        pub = None
        ts = content.get("pubDate") or item.get("providerPublishTime")
        if isinstance(ts, (int, float)):
            pub = datetime.fromtimestamp(ts)
        elif isinstance(ts, str):
            try:
                pub = datetime.fromisoformat(ts.replace("Z", "+00:00")).replace(tzinfo=None)
            except Exception:
                pub = None
        out.append({"title": title, "source": src, "published": pub})
    return out


def _nse_delivery(symbol: str, dates, workers: int = 8) -> list[dict]:
    def one(d):
        url = (f"https://nsearchives.nseindia.com/products/content/"
               f"sec_bhavdata_full_{d:%d%m%Y}.csv")
        try:
            r = requests.get(url, timeout=25, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200 or "SYMBOL" not in r.text[:200]:
                return None
            for line in r.text.splitlines():
                if not line.startswith(symbol):
                    continue
                f = [x.strip() for x in line.split(",")]
                if len(f) < 15 or f[1] != "EQ":
                    continue
                qty = float(f[10]) if f[10] else None
                dlv = float(f[13]) if f[13] not in ("-", "") else None
                pct = float(f[14]) if f[14] not in ("-", "") else None
                return {"date": d, "qty": qty, "deliv_qty": dlv, "deliv_pct": pct}
        except Exception:
            return None
        return None

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(one, dates):
            if res and res.get("qty"):
                rows.append(res)
    rows.sort(key=lambda r: r["date"])
    return rows


def _quarterly(tk) -> dict:
    try:
        q = tk.quarterly_income_stmt
    except Exception:
        return {}
    if q is None or q.empty:
        return {}
    q = q.loc[:, sorted(q.columns)][:, -6:]

    def row(*names):
        for n in names:
            if n in q.index:
                vals = q.loc[n]
                return [None if pd.isna(v) else float(v) for v in vals]
        return None

    rev = row("Operating Revenue", "Total Revenue")
    if rev is None:
        rev = row("Gross Profit")
    ni = row("Net Income", "Net Income Common Stockholders")
    return {
        "dates": [pd.Timestamp(c) for c in q.columns],
        "revenue": rev,
        "net_income": ni,
    }


def fetch_flows(a: Analysis, months: int = 12):
    # ---- macro factors ----
    series = {}
    for sym, label, _ in MACRO_FACTORS:
        try:
            h = yf.Ticker(sym).history(period="2y", interval="1d", auto_adjust=True)
            if h is not None and len(h) > 60:
                series[label] = h["Close"].dropna()
        except Exception:
            continue
    if series:
        macro = pd.DataFrame(series).sort_index().ffill()
        a.macro = macro

    # ---- news ----
    tk = yf.Ticker(a.ticker)
    news = _yf_news(tk, limit=8)
    if len(news) < 3:
        q = f'"{a.name}"' if a.name else a.ticker
        extra = _google_news(q, limit=10)
        if extra:
            seen = {n["title"].lower() for n in news}
            news += [n for n in extra if n["title"].lower() not in seen]
    news.sort(key=lambda n: n["published"] or datetime.min, reverse=True)
    a.news = news[:10]

    # ---- sentiment ----
    scored = []
    for n in a.news:
        words = re.findall(r"[a-z']+", n["title"].lower())
        raw = sum(1 for w in words if w in NEWS_POS) - sum(1 for w in words if w in NEWS_NEG)
        scored.append({"score": max(-2, min(2, raw))})
    if scored:
        avg = sum(s["score"] for s in scored) / len(scored)
        idx = max(0.0, min(100.0, 50 + 25 * avg))
        a.sentiment = {
            "index": idx,
            "n": len(scored),
            "pos": sum(1 for s in scored if s["score"] > 0),
            "neg": sum(1 for s in scored if s["score"] < 0),
            "neu": sum(1 for s in scored if s["score"] == 0),
        }

    # ---- NSE delivery ----
    if a.ticker.endswith(".NS"):
        symbol = a.ticker.split(".")[0]
        cache = {}
        if DELIVERY_CACHE.exists():
            try:
                cache = json.loads(DELIVERY_CACHE.read_text(encoding="utf-8"))
            except Exception:
                cache = {}
        entry = cache.get(symbol) or {}
        have = {r["date"]: r for r in entry.get("rows", [])}
        end = a.prices.index[-1].date()
        wanted = [d.date() for d in pd.bdate_range(end - pd.Timedelta(days=100), end)][-55:]
        missing = [d for d in wanted if d.isoformat() not in {k for k in have}]
        if missing:
            rows = _nse_delivery(symbol, missing[:45])
            for r in rows:
                have[r["date"].isoformat()] = {**r, "date": r["date"].isoformat()}
            DELIVERY_CACHE.write_text(
                json.dumps({**cache, symbol: {"updated": datetime.now().isoformat(),
                                              "rows": sorted(have.values(), key=lambda x: x["date"])}}),
                encoding="utf-8",
            )
        rows = sorted(have.values(), key=lambda x: x["date"])[-40:]
        if rows:
            df = pd.DataFrame(rows)
            df["date"] = pd.to_datetime(df["date"])
            df["qty"] = pd.to_numeric(df["qty"], errors="coerce")
            df["deliv_pct"] = pd.to_numeric(df["deliv_pct"], errors="coerce")
            a.delivery = df

    # ---- quarterly business trend ----
    a.quarterly = _quarterly(tk)

def g(info: dict, *keys, default=None):
    for k in keys:
        if k in info:
            v = info[k]
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                return v
    return default


def compute(a: Analysis) -> Analysis:
    df = a.prices
    close = df["Close"]
    info = a.info
    m = a.metrics

    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    bb_mid = sma20
    bb_std = close.rolling(20).std()
    bb_up, bb_lo = bb_mid + 2 * bb_std, bb_mid - 2 * bb_std
    rsi_s = rsi(close)
    macd_line, macd_sig, macd_hist = macd(close)
    atr_s = atr(df)
    vol_s = df["Volume"].astype(float)

    last = float(close.iloc[-1])
    prev = float(close.iloc[-2]) if len(close) > 1 else last
    m["last_price"] = last
    m["day_change_pct"] = (last / prev - 1) * 100 if prev else None
    m["sma20"] = float(sma20.iloc[-1]) if sma20.notna().iloc[-1] else None
    m["sma50"] = float(sma50.iloc[-1]) if sma50.notna().iloc[-1] else None
    m["sma200"] = float(sma200.iloc[-1]) if sma200.notna().iloc[-1] else None
    m["ema21"] = float(ema21.iloc[-1])
    m["rsi14"] = float(rsi_s.iloc[-1]) if rsi_s.notna().iloc[-1] else None
    m["macd"] = float(macd_line.iloc[-1])
    m["macd_signal"] = float(macd_sig.iloc[-1])
    m["macd_hist"] = float(macd_hist.iloc[-1])
    m["atr14"] = float(atr_s.iloc[-1]) if atr_s.notna().iloc[-1] else None
    m["atr_pct"] = safe_div(m["atr14"], last) * 100 if m["atr14"] else None

    if m["sma200"]:
        m["px_vs_sma200"] = (last / m["sma200"] - 1) * 100
    if m["sma50"]:
        m["px_vs_sma50"] = (last / m["sma50"] - 1) * 100
    if m["sma50"] and m["sma200"]:
        m["sma50_vs_sma200"] = (m["sma50"] / m["sma200"] - 1) * 100

    ret = close.pct_change()
    m["ann_vol"] = ann_vol(ret)
    m["sharpe"] = sharpe(ret)
    m["sortino"] = sortino(ret)
    dd = drawdown_series(close)
    m["max_drawdown"] = float(dd.min())
    m["current_drawdown"] = float(dd.iloc[-1])
    m["beta_info"] = g(info, "beta")

    # trailing window stats
    win = close.iloc[-252:] if len(close) >= 252 else close
    m["high_52w"] = float(win.max())
    m["low_52w"] = float(win.min())
    m["pos_52w"] = safe_div(last - m["low_52w"], m["high_52w"] - m["low_52w"])
    m["drawdown_from_high"] = (last / m["high_52w"] - 1) * 100 if m["high_52w"] else None

    m["ret_1m"] = period_return(close, 21)
    m["ret_3m"] = period_return(close, 63)
    m["ret_6m"] = period_return(close, 126)
    m["ret_1y"] = period_return(close, 252)
    m["ret_3y"] = cagr(close, 3)
    m["ret_5y"] = cagr(close, 5)

    m["vol_20d"] = float(vol_s.iloc[-20:].mean()) if len(vol_s) >= 20 else None
    m["vol_60d"] = float(vol_s.iloc[-60:].mean()) if len(vol_s) >= 60 else None
    m["vol_ratio"] = safe_div(m["vol_20d"], m["vol_60d"])
    m["avg_turnover"] = (
        float((close * vol_s).iloc[-20:].mean()) if len(vol_s) >= 20 else None
    )

    # benchmark comparison
    if a.bench is not None:
        bench_ret = a.bench.pct_change()
        m["beta"] = beta_vs(ret, bench_ret)
        joined = pd.concat([close, a.bench], axis=1, join="inner").dropna()
        if len(joined) > 260:
            ratio = joined.iloc[:, 0] / joined.iloc[:, 0].iloc[0]
            ratio_b = joined.iloc[:, 1] / joined.iloc[:, 1].iloc[0]
            m["rel_1y"] = period_return(close, 252)
            m["bench_ret_1m"] = period_return(joined.iloc[:, 1], 21)
            m["bench_ret_3m"] = period_return(joined.iloc[:, 1], 63)
            m["bench_ret_6m"] = period_return(joined.iloc[:, 1], 126)
            m["bench_ret_1y"] = period_return(joined.iloc[:, 1], 252)
            m["bench_ret_3y"] = cagr(a.bench, 3)
    if m.get("beta") is None:
        m["beta"] = m.get("beta_info")

    # fundamentals
    m["market_cap"] = g(info, "marketCap")
    m["pe"] = g(info, "trailingPE")
    m["fwd_pe"] = g(info, "forwardPE")
    m["pb"] = g(info, "priceToBook")
    m["ps"] = g(info, "priceToSalesTrailing12Months")
    m["ev_ebitda"] = g(info, "enterpriseToEbitda")
    m["ev_sales"] = g(info, "enterpriseToRevenue")
    m["peg"] = g(info, "trailingPegRatio", "pegRatio")
    m["roe"] = g(info, "returnOnEquity")
    m["roa"] = g(info, "returnOnAssets")
    m["op_margin"] = g(info, "operatingMargins")
    m["net_margin"] = g(info, "profitMargins")
    m["gross_margin"] = g(info, "grossMargins")
    m["de_ratio"] = g(info, "debtToEquity")
    m["current_ratio"] = g(info, "currentRatio")
    m["quick_ratio"] = g(info, "quickRatio")
    m["revenue"] = g(info, "totalRevenue")
    m["ebitda"] = g(info, "ebitda")
    m["fcf"] = g(info, "freeCashflow")
    m["total_cash"] = g(info, "totalCash")
    m["total_debt"] = g(info, "totalDebt")
    m["eps"] = g(info, "trailingEps")
    m["bvps"] = g(info, "bookValue")
    m["rev_growth"] = g(info, "revenueGrowth")
    m["eps_growth"] = g(info, "earningsGrowth")
    m["div_yield"] = g(info, "dividendYield")
    if m["div_yield"] is not None and m["div_yield"] > 1:
        m["div_yield"] = m["div_yield"] / 100
    # Yahoo has flip-flopped between decimal and percent for this field, so
    # prefer trailing-12m cash dividends from the actual dividend series.
    m["div_ttm"] = None
    if a.dividends is not None and len(a.dividends):
        cutoff = df.index[-1] - pd.Timedelta(days=365)
        div12 = float(a.dividends[a.dividends.index > cutoff].sum())
        if div12 > 0:
            m["div_ttm"] = div12
            m["div_yield"] = div12 / last if last else None
    if m["div_yield"] is not None and m["div_yield"] > 0.35:
        m["div_yield"] = None
        a.warnings.append("dividend yield implausible, dropped")
    m["payout"] = g(info, "payoutRatio")
    m["target_mean"] = g(info, "targetMeanPrice")
    m["target_high"] = g(info, "targetHighPrice")
    m["target_low"] = g(info, "targetLowPrice")
    m["rec_mean"] = g(info, "recommendationMean")
    m["rec_key"] = g(info, "recommendationKey")
    m["n_analysts"] = g(info, "numberOfAnalystOpinions")
    m["target_upside"] = (
        (m["target_mean"] / last - 1) * 100 if m["target_mean"] and last else None
    )
    m["shares_out"] = g(info, "sharesOutstanding")
    m["short_pct_float"] = g(info, "shortPercentOfFloat")
    m["next_earnings"] = g(info, "earningsTimestamp")

    m["earnings_date"] = None
    if m["next_earnings"]:
        try:
            m["earnings_date"] = datetime.fromtimestamp(m["next_earnings"]).strftime("%d %b %Y")
        except Exception:
            pass

    # valuation reference points from the live peer basket (if fetched)
    m["peer_pe"] = (a.peers or {}).get("pe_median")
    m["peer_pb"] = (a.peers or {}).get("pb_median")
    m["peer_ev"] = (a.peers or {}).get("ev_median")
    m["peer_count"] = (a.peers or {}).get("count")
    m["peer_symbols"] = ", ".join((a.peers or {}).get("symbols") or []) or None

    # Yahoo occasionally returns junk (e.g. forward PE of 0.68). Drop values
    # that cannot be real so they neither score nor render.
    for key, lo, hi in (
        ("pe", 0.5, 500.0),
        ("fwd_pe", 1.0, 500.0),
        ("pb", 0.01, 200.0),
        ("ps", 0.01, 200.0),
        ("ev_ebitda", 0.5, 200.0),
        ("current_ratio", 0.05, 50.0),
        ("quick_ratio", 0.02, 50.0),
        ("beta", -1.0, 4.0),
    ):
        v = m.get(key)
        if v is not None and not (lo <= float(v) <= hi):
            a.warnings.append(f"implausible {key}={v:.3g} dropped")
            m[key] = None

    a.scores = score_all(a)
    a.composite, a.rating, a.confidence = composite(a.scores)
    a.bullets = explain(a)

    # Risk gate: a mechanically cheap stock can still be untouchable when
    # realised volatility is extreme. Cap the top ratings at HOLD.
    if a.rating in ("STRONG BUY", "BUY"):
        risk = a.scores.get("Risk")
        vol = m.get("ann_vol")
        if risk is not None and risk < 35 and (vol or 0) > 45:
            a.rating = "HOLD"
            a.bullets.insert(
                0,
                f"Rating capped at HOLD: risk score {risk:.0f}/100 with {vol:.0f}% annualised "
                "volatility - the screen will not issue a BUY on this risk profile.",
            )
    return a


# --------------------------------------------------------------------------
# Scoring model
# --------------------------------------------------------------------------
def score_all(a: Analysis) -> dict:
    m = a.metrics
    s = {}

    trend = wavg(
        [
            (lin(m.get("px_vs_sma200"), -15, 15), 0.40),
            (lin(m.get("px_vs_sma50"), -10, 10), 0.30),
            (lin(m.get("sma50_vs_sma200"), -5, 5), 0.30),
        ]
    )
    s["Trend"] = trend

    r = m.get("rsi14")
    rsi_zone = None
    if r is not None:
        if 52 <= r <= 68:
            rsi_zone = 100.0
        elif r < 52:
            rsi_zone = lin(r, 25, 52, 15, 100)
        else:
            rsi_zone = lin(r, 68, 85, 100, 15)

    momentum = wavg(
        [
            (lin(m.get("ret_1m"), -15, 15), 0.20),
            (lin(m.get("ret_6m"), -35, 35), 0.35),
            (lin(m.get("ret_1y"), -40, 50), 0.25),
            (rsi_zone, 0.20),
        ]
    )
    s["Momentum"] = momentum

    pe, pb, ev = m.get("pe"), m.get("pb"), m.get("ev_ebitda")
    base = SECTOR_MEDIANS.get(a.sector, DEFAULT_MEDIANS)
    med = (
        m.get("peer_pe") or base[0],
        m.get("peer_pb") or base[1],
        m.get("peer_ev") or base[2],
    )
    m["median_pe"], m["median_pb"], m["median_ev"] = med
    m["reference"] = "peer set" if any(
        m.get(k) for k in ("peer_pe", "peer_pb", "peer_ev")
    ) else "sector median"

    parts = []
    if pe is not None:
        if pe <= 0:
            parts.append((10.0, 0.45))  # loss-making
        else:
            parts.append((lin(pe / med[0], 2.2, 0.5), 0.40))
    if pb is not None and pb > 0:
        parts.append((lin(pb / med[1], 2.5, 0.5), 0.30))
    if ev is not None:
        if ev <= 0:
            parts.append((15.0, 0.30))
        elif med[2]:
            parts.append((lin(ev / med[2], 2.2, 0.5), 0.30))
    if m.get("peg") is not None and m["peg"] > 0:
        parts.append((lin(m["peg"], 3.0, 0.8), 0.20))
    s["Valuation"] = wavg(parts)

    s["Quality"] = wavg(
        [
            (lin(m.get("roe"), -5, 25) if m.get("roe") is not None else None, 0.30),
            (lin(m.get("op_margin"), 0, 25) if m.get("op_margin") is not None else None, 0.20),
            (lin(m.get("net_margin"), -5, 18) if m.get("net_margin") is not None else None, 0.20),
            (100.0 if (m.get("fcf") or 0) > 0 else (10.0 if m.get("fcf") is not None else None), 0.15),
            (lin(m.get("eps_growth"), -20, 30) if m.get("eps_growth") is not None else None, 0.15),
        ]
    )

    de = m.get("de_ratio")
    s["Balance sheet"] = wavg(
        [
            (lin(de, 250, 20) if de is not None else None, 0.45),
            (lin(m.get("current_ratio"), 0.8, 2.2) if m.get("current_ratio") is not None else None, 0.35),
            (lin(m.get("quick_ratio"), 0.5, 1.5) if m.get("quick_ratio") is not None else None, 0.20),
        ]
    )

    ana = []
    if m.get("rec_mean") is not None:
        ana.append((lin(m["rec_mean"], 5.0, 1.0), 0.45))
    if m.get("target_upside") is not None:
        ana.append((lin(m["target_upside"], -25, 45), 0.55))
    if m.get("n_analysts") is not None and m["n_analysts"] < 3 and ana:
        ana = [(v, w * 0.7) for v, w in ana]  # thin coverage -> less confidence
    s["Analyst view"] = wavg(ana)

    s["Risk"] = wavg(
        [
            (lin(m.get("ann_vol"), 75, 18) if m.get("ann_vol") is not None else None, 0.40),
            (lin(m.get("max_drawdown"), -65, -12) if m.get("max_drawdown") is not None else None, 0.35),
            (lin(m.get("beta"), 2.0, 0.7) if m.get("beta") is not None else None, 0.25),
        ]
    )

    return {k: (round(v, 1) if v is not None else None) for k, v in s.items()}


def composite(scores: dict):
    pairs = [(v, WEIGHTS[k]) for k, v in scores.items() if v is not None]
    total = wavg(pairs)
    if total is None:
        return None, "NO DATA", 0.0

    if total >= 75:
        rating = "STRONG BUY"
    elif total >= 62:
        rating = "BUY"
    elif total >= 45:
        rating = "HOLD"
    elif total >= 32:
        rating = "REDUCE"
    else:
        rating = "SELL"

    coverage = len(pairs) / len(WEIGHTS)
    confidence = 0.55 * coverage + 0.45 * min(1.0, coverage + 0.15)
    return round(total, 1), rating, round(min(0.95, confidence), 2)


# --------------------------------------------------------------------------
# Narrative
# --------------------------------------------------------------------------
def explain(a: Analysis) -> list[str]:
    m, out = a.metrics, []

    v200 = m.get("px_vs_sma200")
    if v200 is not None:
        if v200 < -5:
            out.append(
                f"Price trades {abs(v200):.0f}% below its 200-day average - the primary trend is still corrective."
            )
        elif v200 > 5:
            out.append(
                f"Price holds {v200:.0f}% above its 200-day average - the primary trend is intact."
            )
        else:
            out.append("Price is pinned near its 200-day average - trend has no clear direction.")

    pe, med_pe = m.get("pe"), m.get("median_pe")
    if pe is not None and med_pe:
        ref = m.get("reference", "sector median")
        if pe <= 0:
            out.append("Company is loss-making on a TTM basis, so earnings-based valuation is not meaningful.")
        else:
            disc = (pe / med_pe - 1) * 100
            out.append(
                f"Trades at {pe:.1f}x TTM earnings vs ~{med_pe:.0f}x {ref} "
                f"({'discount' if disc < 0 else 'premium'} of {abs(disc):.0f}%)."
            )

    r = m.get("rsi14")
    if r is not None:
        if r >= 70:
            out.append(f"RSI {r:.0f} is overbought; near-term pullback risk is elevated.")
        elif r <= 35:
            out.append(f"RSI {r:.0f} is oversold; a technical bounce is possible but unconfirmed.")
        else:
            out.append(f"RSI {r:.0f} is neutral - no momentum extreme to fade.")

    roe = m.get("roe")
    if roe is not None:
        out.append(
            f"ROE of {roe * 100:.1f}% "
            + ("supports the quality case." if roe >= 0.15 else "is below the 15% quality bar.")
        )

    de = m.get("de_ratio")
    if de is not None:
        lev = de / 100
        out.append(
            f"Debt/equity of {lev:.2f}x "
            + ("is comfortable." if lev < 0.8 else "deserves monitoring for a retail balance sheet.")
        )

    up = m.get("target_upside")
    if up is not None:
        na = m.get("n_analysts")
        who = f"{int(na)} analysts" if na else "the consensus"
        out.append(f"{who.capitalize()} see {up:+.0f}% upside to a mean target of {money(m['target_mean'], a.currency)}.")

    vol = m.get("ann_vol")
    if vol is not None and vol > 45:
        out.append(f"Annualised volatility of {vol:.0f}% means position sizing matters more than the entry price.")

    if m.get("drawdown_from_high") is not None and m["drawdown_from_high"] < -25:
        out.append(f"Currently {abs(m['drawdown_from_high']):.0f}% off the 52-week high - recovery is unproven.")

    if m.get("vol_ratio") is not None and m["vol_ratio"] > 1.6:
        out.append(f"20-day volume is {m['vol_ratio']:.1f}x its 60-day average - participation is picking up.")

    return out[:7]


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def style_axes(ax, grid_axis="y"):
    ax.set_facecolor(C["panel"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C["grid"])
    ax.tick_params(colors=C["muted"], labelsize=8.5, length=3, width=0.6)
    ax.grid(True, axis=grid_axis, color=C["grid"], lw=0.6, alpha=0.55)
    ax.set_axisbelow(True)


def panel_title(ax, text, color=None):
    ax.set_title(
        text,
        loc="left",
        fontsize=9.5,
        fontweight="bold",
        color=color or C["muted"],
        pad=10,
    )


def now_ist() -> datetime:
    """Wall-clock time in IST, regardless of where the job runs."""
    try:
        return datetime.now(timezone(timedelta(hours=5, minutes=30)))
    except Exception:  # pragma: no cover
        return datetime.now()


def stamp(fig, when: datetime | None = None, y: float = 0.011,
          x: float = 0.974, ha: str = "right"):
    """Bold generation timestamp, bottom-right on every sheet."""
    when = when or now_ist()
    fig.text(
        x, y,
        f"GENERATED  {when:%d %b %Y  ·  %H:%M} IST",
        fontsize=7.6, fontweight="bold", color=C["muted"],
        ha=ha, va="bottom", family="DejaVu Sans",
    )


def _table_bbox(ax, nrows: int, fontsize: float):
    """Make tables only as tall as their rows actually need."""
    try:
        ax_h_in = ax.get_position().height * ax.figure.get_figheight()
    except Exception:
        ax_h_in = 2.0
    needed_in = nrows * (fontsize / 72.0) * 1.85
    h = min(1.0, max(0.12, needed_in / max(ax_h_in, 0.05)))
    return (0.0, 1.0 - h, 1.0, h)


def add_table(ax, rows, col_labels=None, col_widths=None, title=None,
              fontsize=8.2, value_align="right", highlight_last=False):
    ax.set_axis_off()
    if title:
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold",
                     color=C["muted"], pad=8)

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        colWidths=col_widths,
        cellLoc="left",
        loc="upper center",
        bbox=_table_bbox(ax, len(rows) + (1 if col_labels else 0), fontsize),
    )
    tbl = table
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)

    ncols = len(rows[0]) if rows else 1
    nrows = len(rows) + (1 if col_labels else 0)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor(C["grid"])
        cell.set_linewidth(0.5)
        cell.set_facecolor(C["panel"] if r % 2 else C["panel2"])
        cell.PAD = 0.022
        txt = cell.get_text()
        txt.set_fontfamily("DejaVu Sans")
        if col_labels and r == 0:
            txt.set_fontweight("bold")
            txt.set_color(C["muted"])
            txt.set_fontsize(fontsize * 0.92)
            cell.set_facecolor(C["panel2"])
            if c >= 1 and value_align == "right":
                txt.set_ha("right")
        else:
            txt.set_color(C["text"])
            if c == 0:
                txt.set_color(C["muted"])
            elif value_align == "right" and c >= 1:
                txt.set_ha("right")
                cell.PAD = 0.035
    return tbl


def render(a: Analysis, out_png: Path):
    df = a.prices
    close = df["Close"]
    m = a.metrics
    cur = a.currency

    plot_df = df.iloc[-252:] if len(df) > 252 else df
    px = plot_df["Close"]
    vol = plot_df["Volume"].astype(float)
    idx = plot_df.index

    LEFT, RIGHT = 0.082, 0.974
    fig = plt.figure(figsize=(17.2, 11.8), dpi=145, facecolor=C["bg"])
    gs = GridSpec(
        4, 12, figure=fig,
        height_ratios=[2.95, 1.12, 1.75, 1.58],
        left=LEFT, right=RIGHT, top=0.884, bottom=0.075,
        hspace=0.40, wspace=1.05,
    )

    # ---------------- header ----------------
    fig.text(LEFT, 0.958, a.ticker.replace(".NS", "  ·  NSE"), fontsize=25,
             fontweight="bold", color=C["text"], va="baseline")
    tw = fig.text(0.0, 0.0, a.ticker.replace(".NS", "  ·  NSE"), fontsize=25, fontweight="bold")
    fig.canvas.draw()
    tick_w = tw.get_window_extent().width / fig.dpi / fig.get_figwidth()
    tw.remove()
    fig.text(LEFT + tick_w + 0.014, 0.958, a.name.upper(),
             fontsize=12, color=C["muted"], va="baseline", fontweight="bold")

    sub = f"{a.sector}"
    if a.industry:
        sub += f"  ·  {a.industry}"
    sub += f"  ·  {cur}  ·  {len(df)} sessions of history"
    if a.peers.get("count"):
        sub += f"  ·  peers n={a.peers['count']}"
    fig.text(LEFT, 0.927, sub, fontsize=9.2, color=C["faint"], va="baseline")

    # price badge
    dchg = m.get("day_change_pct")
    chg_col = C["up"] if (dchg or 0) >= 0 else C["down"]
    fig.text(RIGHT, 0.958, money(m.get("last_price"), cur), fontsize=25,
             fontweight="bold", color=C["text"], ha="right", va="baseline")
    if dchg is not None:
        fig.text(RIGHT, 0.926, f"{dchg:+.2f}%  today", fontsize=11,
                 fontweight="bold", color=chg_col, ha="right", va="baseline")
    fig.text(RIGHT, 0.902, f"{df.index[-1].strftime('%d %b %Y')} close  ·  generated {datetime.now().strftime('%d %b %Y %H:%M')}",
             fontsize=7.8, color=C["faint"], ha="right", va="baseline")

    fig.patches.append(
        plt.Rectangle((0.0, 0.8915), 1.0, 0.0014, transform=fig.transFigure,
                      facecolor=C["grid"], edgecolor="none", zorder=5)
    )

    # ---------------- price panel ----------------
    ax = fig.add_subplot(gs[0, 0:9])
    style_axes(ax)

    sma20 = close.rolling(20).mean().reindex(idx)
    sma50 = close.rolling(50).mean().reindex(idx)
    sma200 = close.rolling(200).mean().reindex(idx)
    full20 = close.rolling(20).mean().reindex(idx)
    full_std = close.rolling(20).std().reindex(idx)

    ax.fill_between(idx, full20 - 2 * full_std, full20 + 2 * full_std,
                    color=C["accent"], alpha=0.07, lw=0, label="Bollinger 20,2")

    ax.plot(idx, px, color=C["text"], lw=1.35, label="Close", zorder=5)
    ax.plot(idx, sma20, color=C["orange"], lw=1.0, alpha=0.9, label="SMA 20")
    ax.plot(idx, sma50, color=C["accent"], lw=1.1, alpha=0.95, label="SMA 50")
    if sma200.notna().any():
        ax.plot(idx, sma200, color=C["purple"], lw=1.3, alpha=0.95, label="SMA 200")

    hi, lo = m.get("high_52w"), m.get("low_52w")
    for level, lbl, va, dy in ((hi, "52w high", "bottom", 5), (lo, "52w low", "top", -5)):
        if level:
            ax.axhline(level, color=C["gold"], lw=0.8, ls=(0, (5, 4)), alpha=0.5)
            ax.annotate(f"{lbl}  {money(level, cur)}", xy=(0.995, level),
                        xycoords=("axes fraction", "data"), xytext=(0, dy),
                        textcoords="offset points", va=va, ha="right",
                        fontsize=7.2, color=C["gold"],
                        bbox=dict(boxstyle="round,pad=0.18", fc=C["panel"],
                                  ec="none", alpha=0.75))

    last = float(close.iloc[-1])
    ax.scatter([idx[-1]], [last], s=34, color=C["text"], zorder=6,
               edgecolor=C["bg"], linewidth=1.2)

    ax.set_ylabel(f"Price ({cur})", color=C["muted"], fontsize=8.5)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.set_xlim(idx[0], idx[-1] + pd.Timedelta(days=12))
    panel_title(ax, "PRICE ACTION  ·  1Y DAILY, SPLIT/DIVIDEND ADJUSTED")

    leg = ax.legend(loc="upper left", frameon=False, fontsize=7.6, ncol=5,
                    handlelength=1.6, columnspacing=1.4, labelcolor=C["muted"])
    for t in leg.get_texts():
        t.set_color(C["muted"])

    # ---------------- gauge + risk snapshot ----------------
    right = gs[0, 9:12].subgridspec(2, 1, height_ratios=[2.1, 1.15], hspace=0.28)
    axg = fig.add_subplot(right[0])
    axg.set_facecolor(C["bg"])
    axg.set_xlim(-1.06, 1.06)
    axg.set_ylim(-0.52, 1.03)
    axg.set_aspect("equal")
    axg.axis("off")

    score = a.composite or 0.0
    r_out, r_in = 0.96, 0.66
    bands = [(0, 32, C["down"]), (32, 45, C["orange"]), (45, 62, C["gold"]),
             (62, 75, "#7ee2b0"), (75, 100, C["up"])]
    for s0, s1, col in bands:
        axg.add_patch(Wedge((0, 0), r_out, 180 - s1 * 1.8, 180 - s0 * 1.8,
                            width=r_out - r_in, facecolor=col, alpha=0.22,
                            edgecolor=C["bg"], lw=1.4, zorder=1))
    axg.add_patch(Wedge((0, 0), r_out, 0, 180 - score * 1.8,
                        width=r_out - r_in,
                        facecolor=RATING_COLORS.get(a.rating, C["muted"]),
                        alpha=0.92, edgecolor="none", zorder=2))

    ang = math.radians(180 - score * 1.8)
    ca, sa = math.cos(ang), math.sin(ang)
    axg.plot([0.58 * ca, 0.97 * ca], [0.58 * sa, 0.97 * sa],
             color=C["text"], lw=2.6, solid_capstyle="round", zorder=5)
    axg.scatter([0.58 * ca], [0.58 * sa], s=18, color=C["text"], zorder=6)

    axg.text(0, 0.30, f"{score:.0f}", ha="center", va="center", fontsize=30,
             fontweight="bold", color=RATING_COLORS.get(a.rating, C["text"]), zorder=7)
    axg.text(0, 0.10, "OUT OF 100", ha="center", va="center", fontsize=5.6,
             color=C["faint"], zorder=7)
    axg.text(0, -0.20, a.rating, ha="center", va="center", fontsize=9.5,
             fontweight="bold", color=RATING_COLORS.get(a.rating, C["text"]), zorder=8,
             bbox=dict(boxstyle="round,pad=0.42", facecolor=C["panel"],
                       edgecolor=RATING_COLORS.get(a.rating, C["grid"]), lw=0.9))
    axg.text(0, -0.44, f"confidence {a.confidence * 100:.0f}%", ha="center",
             va="center", fontsize=5.8, color=C["faint"], zorder=7)
    axg.text(-1.03, 0.03, "0", ha="center", va="bottom", fontsize=6.4, color=C["faint"])
    axg.text(1.03, 0.03, "100", ha="center", va="bottom", fontsize=6.4, color=C["faint"])

    axr2 = fig.add_subplot(right[1])
    risk = [
        ["Ann. volatility", pct(m.get("ann_vol"), 0)],
        ["Max drawdown", pct(m.get("max_drawdown"), 0)],
        ["Beta vs index", num(m.get("beta"), 2)],
        ["Sharpe / Sortino", f"{num(m.get('sharpe'), 2)} / {num(m.get('sortino'), 2)}"],
        ["ATR % of price", pct(m.get("atr_pct"), 1)],
    ]
    add_table(axr2, risk, col_labels=["RISK SNAPSHOT", ""], col_widths=[0.60, 0.40],
              fontsize=7.0)

    # ---------------- volume ----------------
    axv = fig.add_subplot(gs[1, 0:9])
    style_axes(axv)
    up_mask = plot_df["Close"] >= plot_df["Open"]
    colors = np.where(up_mask, C["up"], C["down"])
    axv.bar(idx, vol, width=1.0, color=colors, alpha=0.55, lw=0)
    vma = vol.rolling(20).mean()
    axv.plot(idx, vma, color=C["gold"], lw=1.0, alpha=0.9, label="20d avg")
    axv.set_ylabel("Volume", color=C["muted"], fontsize=8.5)
    axv.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: ("0" if v == 0 else
                      f"{v / 1e9:.1f}B" if v >= 1e9 else
                      f"{v / 1e6:.0f}M" if v >= 1e6 else f"{v / 1e3:.0f}K")
    ))
    axv.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axv.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    axv.set_xlim(idx[0], idx[-1] + pd.Timedelta(days=12))
    if m.get("vol_ratio"):
        panel_title(axv, f"VOLUME  ·  20D AVG / 60D AVG = {m['vol_ratio']:.2f}x")
    else:
        panel_title(axv, "VOLUME")

    # ---------------- at a glance ----------------
    axk = fig.add_subplot(gs[1, 9:12])
    glance = [
        ["Market cap", big_money(m.get("market_cap"), cur)],
        ["52w range", f"{m['low_52w']:,.1f} - {m['high_52w']:,.1f}" if m.get("high_52w") else "n/a"],
        ["From 52w high", pct(m.get("drawdown_from_high"))],
        ["Avg vol (20d)", f"{m['vol_20d'] / 1e6:,.1f}M sh" if m.get("vol_20d") else "n/a"],
    ]
    if m.get("target_mean"):
        glance.append(["Target (mean)", f"{m['target_mean']:,.0f}  {pct(m.get('target_upside'), 0)}"])
    else:
        glance.append(["1Y return", pct(m.get("ret_1y"))])
    add_table(axk, glance, col_labels=["AT A GLANCE", ""], col_widths=[0.55, 0.45],
              fontsize=7.5)

    # ---------------- RSI ----------------
    axr = fig.add_subplot(gs[2, 0:4])
    style_axes(axr)
    rsi_s = rsi(close).reindex(idx)
    axr.axhspan(30, 70, color=C["accent"], alpha=0.06, lw=0)
    axr.axhline(70, color=C["down"], lw=0.7, ls=(0, (4, 4)), alpha=0.6)
    axr.axhline(30, color=C["up"], lw=0.7, ls=(0, (4, 4)), alpha=0.6)
    axr.plot(idx, rsi_s, color=C["cyan"], lw=1.1)
    axr.fill_between(idx, 30, rsi_s.clip(30, 70), color=C["cyan"], alpha=0.10)
    axr.set_ylim(0, 100)
    axr.set_yticks([30, 50, 70])
    axr.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axr.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    axr.set_xlim(idx[0], idx[-1] + pd.Timedelta(days=40))
    panel_title(axr, f"RSI 14  ·  {m['rsi14']:.0f}" if m.get("rsi14") else "RSI 14")

    # ---------------- MACD ----------------
    axm = fig.add_subplot(gs[2, 4:8])
    style_axes(axm)
    ml, ms, mh = macd(close)
    ml, ms, mh = ml.reindex(idx), ms.reindex(idx), mh.reindex(idx)
    axm.bar(idx, mh, width=1.0,
            color=np.where(mh >= 0, C["up"], C["down"]), alpha=0.45, lw=0)
    axm.plot(idx, ml, color=C["accent"], lw=1.1, label="MACD")
    axm.plot(idx, ms, color=C["orange"], lw=1.0, label="Signal")
    axm.axhline(0, color=C["faint"], lw=0.7)
    axm.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axm.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    axm.set_xlim(idx[0], idx[-1] + pd.Timedelta(days=40))
    axm.tick_params(axis="y", labelsize=7.5)
    panel_title(axm, "MACD 12 26 9")
    lg = axm.legend(loc="upper left", frameon=False, fontsize=7.2,
                    handlelength=1.3, labelcolor=C["muted"])
    for t in lg.get_texts():
        t.set_color(C["muted"])

    # ---------------- fundamentals ----------------
    axf = fig.add_subplot(gs[2, 8:12])
    pe_txt = f"{m['pe']:.1f}x" if (m.get("pe") or 0) > 0 else ("loss now" if m.get("pe") is not None else "n/a")
    peer_pe, peer_pb, peer_ev = m.get("peer_pe"), m.get("peer_pb"), m.get("peer_ev")
    short = a.ticker.split(".")[0][:11]
    fund = [
        ["P/E (TTM)", pe_txt, f"{peer_pe:.0f}x" if peer_pe else "n/a"],
        ["P/B", f"{m['pb']:.2f}x" if m.get("pb") else "n/a",
         f"{peer_pb:.1f}x" if peer_pb else "n/a"],
        ["EV/EBITDA", f"{m['ev_ebitda']:.1f}x" if m.get("ev_ebitda") else "n/a",
         f"{peer_ev:.0f}x" if peer_ev else "n/a"],
        ["ROE", f"{m['roe'] * 100:.1f}%" if m.get("roe") is not None else "n/a", "-"],
        ["Operating margin", f"{m['op_margin'] * 100:.1f}%" if m.get("op_margin") is not None else "n/a", "-"],
        ["Net margin", f"{m['net_margin'] * 100:.1f}%" if m.get("net_margin") is not None else "n/a", "-"],
        ["Debt / equity", f"{m['de_ratio'] / 100:.2f}x" if m.get("de_ratio") is not None else "n/a", "-"],
        ["Current ratio", num(m.get("current_ratio"), 2), "-"],
        ["Dividend yield", f"{m['div_yield'] * 100:.2f}%" if m.get("div_yield") else "nil", "-"],
        ["Rev growth (YoY)", pct(m.get("rev_growth") * 100 if m.get("rev_growth") is not None else None), "-"],
    ]
    add_table(axf, fund, col_labels=["FUNDAMENTALS", short, "PEERS"],
              col_widths=[0.46, 0.28, 0.26], fontsize=7.6)

    # ---------------- score breakdown ----------------
    axs = fig.add_subplot(gs[3, 0:4])
    style_axes(axs, grid_axis="x")
    names = ["Trend", "Momentum", "Valuation", "Quality", "Balance", "Analyst", "Risk"]
    keys = ["Trend", "Momentum", "Valuation", "Quality", "Balance sheet", "Analyst view", "Risk"]
    vals = [a.scores.get(k) or 0 for k in keys]
    cols = []
    for v in vals:
        cols.append(C["up"] if v >= 62 else C["gold"] if v >= 45 else C["orange"] if v >= 32 else C["down"])
    ypos = np.arange(len(names))[::-1]
    axs.barh(ypos, vals, color=cols, alpha=0.85, height=0.62, lw=0)
    axs.set_yticks(ypos)
    axs.set_yticklabels(names, fontsize=8.2, color=C["muted"])
    axs.set_xlim(0, 100)
    axs.set_xticks([0, 25, 50, 75, 100])
    axs.tick_params(axis="x", labelsize=7.5)
    for y, v, k in zip(ypos, vals, keys):
        w = WEIGHTS[k] * 100
        axs.text(2.5, y, f"{w:.0f}%", va="center", ha="left", fontsize=7,
                 color=C["bg"], fontweight="bold")
        axs.text(min(v + 2, 92), y, f"{a.scores.get(k):.0f}" if a.scores.get(k) is not None else "n/a",
                 va="center", ha="left" if v < 88 else "right", fontsize=8,
                 color=C["text"], fontweight="bold")
    axs.spines["left"].set_visible(False)
    panel_title(axs, "SIGNAL BREAKDOWN  ·  WEIGHT IN BAR")

    # ---------------- returns table ----------------
    axrr = fig.add_subplot(gs[3, 4:8])
    rows = []
    labels = [("1M", "ret_1m"), ("3M", "ret_3m"), ("6M", "ret_6m"), ("1Y", "ret_1y")]
    for lbl, key in labels:
        own = m.get(key)
        bch = m.get(f"bench_ret_{lbl.lower()}")
        rel = own - bch if (own is not None and bch is not None) else None
        rows.append([lbl, pct(own), pct(bch), pct(rel)])
    rows.append(["3Y CAGR", pct(m.get("ret_3y")), pct(m.get("bench_ret_3y")),
                 pct(m["ret_3y"] - m["bench_ret_3y"])
                 if (m.get("ret_3y") is not None and m.get("bench_ret_3y") is not None) else None])
    add_table(
        axrr, rows,
        col_labels=["", a.ticker.split(".")[0], a.bench_name or "Bench", "Rel."],
        col_widths=[0.22, 0.26, 0.26, 0.26],
        fontsize=8.2, title="RETURNS  ·  ABSOLUTE vs RELATIVE",
    )

    # ---------------- verdict ----------------
    axb = fig.add_subplot(gs[3, 8:12])
    axb.set_axis_off()
    axb.set_title("WHY THIS RATING", loc="left", fontsize=9.5, fontweight="bold",
                  color=C["muted"], pad=8)
    body = "\n\n".join(textwrap.fill(b, 62) for b in a.bullets[:4])
    axb.text(0.0, 0.96, body, transform=axb.transAxes, va="top", ha="left",
             fontsize=7.9, color=C["text"], linespacing=1.55)

    # ---------------- footer ----------------
    if a.peers.get("count"):
        fig.text(LEFT, 0.045,
                 f"Peer set ({a.peers['count']}): " + ", ".join(a.peers["symbols"]),
                 fontsize=6.6, color=C["faint"], va="bottom")
    fig.text(
        LEFT, 0.024,
        "Educational multi-factor screen. Scores are mechanical and cannot see news, regulation or promoter actions. "
        "Not investment advice - verify independently before trading.",
        fontsize=6.8, color=C["faint"], va="bottom",
    )
    stamp(fig)
    # data-quality warnings are written to the JSON sidecar, not the image

    fig.savefig(out_png, facecolor=C["bg"], bbox_inches=None)
    plt.close(fig)


# --------------------------------------------------------------------------
# Forecast: bootstrap Monte Carlo + analyst view
# --------------------------------------------------------------------------
def simulate(a: Analysis, horizon: int = 252, sims: int = 4000, seed: int = 7,
             close: pd.Series | None = None, store: bool = True) -> dict:
    close = a.prices["Close"] if close is None else close
    logret = np.log(close / close.shift(1)).dropna().iloc[-252:]
    if len(logret) < 60:
        raise SystemExit("Not enough price history to run a forecast.")

    mu_raw = float(logret.mean() * 252)
    mu_used = float(np.clip(mu_raw * 0.5, -0.15, 0.15))
    vol = float(logret.std() * math.sqrt(252))
    start = float(close.iloc[-1])

    rng = np.random.default_rng(seed)
    centered = (logret - logret.mean()).to_numpy()
    draws = rng.choice(centered, size=(sims, horizon), replace=True)
    paths = start * np.exp(np.cumsum(draws + mu_used / 252.0, axis=1))
    terminal = paths[:, -1]

    def q(p):
        return np.percentile(paths, p, axis=0)

    stats = {
        "p05": float(np.percentile(terminal, 5)),
        "p10": float(np.percentile(terminal, 10)),
        "p25": float(np.percentile(terminal, 25)),
        "p50": float(np.percentile(terminal, 50)),
        "p75": float(np.percentile(terminal, 75)),
        "p90": float(np.percentile(terminal, 90)),
        "p95": float(np.percentile(terminal, 95)),
        "mean": float(terminal.mean()),
        "p_up": float((terminal > start).mean()),
        "var95": float(max(0.0, 1 - np.percentile(terminal, 5) / start)),
        "worst": float(terminal.min()),
    }

    # 2-month chunks (21 trading days per month)
    step = 42
    steps = []
    day = step
    while day <= horizon:
        snap = paths[:, day - 1]
        lo_m, hi_m = (day - step) // 21 + 1, day // 21
        steps.append({
            "label": f"M{lo_m}-{hi_m}",
            "day": day,
            "p10": float(np.percentile(snap, 10)),
            "p50": float(np.percentile(snap, 50)),
            "p90": float(np.percentile(snap, 90)),
            "p_up": float((snap > start).mean()),
            "ret": float(np.percentile(snap, 50) / start - 1),
        })
        day += step

    payload = {
        "start": start, "horizon": horizon, "sims": sims,
        "mu_raw": mu_raw, "mu_used": mu_used, "vol": vol,
        "dates": pd.bdate_range(close.index[-1] + pd.Timedelta(days=1), periods=horizon),
        "bands": {f"p{p}": q(p) for p in (10, 25, 50, 75, 90)},
        "terminal": terminal,
        "stats": stats,
        "steps": steps,
    }
    if store:
        a.sim = payload
    return payload


def render_forecast(a: Analysis, out_png: Path, horizon: int = 252, when: datetime | None = None):
    m = a.metrics
    sim = a.sim
    cur = a.currency
    close = a.prices["Close"]
    hist = close.iloc[-252:]
    st = sim["stats"]
    start = sim["start"]
    fdates = sim["dates"]
    bands = sim["bands"]

    fig = plt.figure(figsize=(17.2, 11.8), dpi=145, facecolor=C["bg"])
    LEFT, RIGHT = 0.082, 0.974
    gs = GridSpec(3, 12, figure=fig, height_ratios=[3.35, 1.75, 1.95],
                  left=LEFT, right=RIGHT, top=0.855, bottom=0.085,
                  hspace=0.55, wspace=1.0)

    # ---------------- header ----------------
    fig.text(LEFT, 0.952, a.ticker.replace(".NS", "  ·  NSE"), fontsize=24,
             fontweight="bold", color=C["text"], va="baseline")
    tw = fig.text(0.0, 0.0, a.ticker.replace(".NS", "  ·  NSE"), fontsize=24, fontweight="bold")
    fig.canvas.draw()
    tick_w = tw.get_window_extent().width / fig.dpi / fig.get_figwidth()
    tw.remove()
    fig.text(LEFT + tick_w + 0.014, 0.952, "12-MONTH OUTLOOK",
             fontsize=11, color=C["muted"], va="baseline", fontweight="bold")

    sub = (f"{a.name}  ·  {sim['sims']:,} bootstrap paths  ·  "
           f"drift {sim['mu_used'] * 100:+.1f}%/yr (shrunk)  ·  vol {sim['vol'] * 100:.0f}%/yr")
    fig.text(LEFT, 0.918, sub, fontsize=8.8, color=C["faint"], va="baseline")

    fig.text(RIGHT, 0.952, money(start, cur), fontsize=24, fontweight="bold",
             color=C["text"], ha="right", va="baseline")
    fig.text(RIGHT, 0.918, f"median 12m  {money(st['p50'], cur)}   ({pct((st['p50'] / start - 1) * 100)})",
             fontsize=10.5, color=C["gold"], ha="right", va="baseline", fontweight="bold")
    fig.patches.append(plt.Rectangle((0, 0.886), 1.0, 0.0014, transform=fig.transFigure,
                                     facecolor=C["grid"], edgecolor="none", zorder=5))

    # ---------------- fan chart ----------------
    ax = fig.add_subplot(gs[0, 0:12])
    style_axes(ax)
    ax.fill_between(fdates, bands["p10"], bands["p90"], color=C["accent"],
                    alpha=0.10, lw=0, label="80% band")
    ax.fill_between(fdates, bands["p25"], bands["p75"], color=C["accent"],
                    alpha=0.20, lw=0, label="50% band")
    ax.plot(fdates, bands["p50"], color=C["gold"], lw=1.4, ls=(0, (4, 3)),
            label="Median path")
    ax.plot(hist.index, hist.values, color=C["text"], lw=1.5, label="History (1y)")

    for s in sim.get("steps", []):
        d = fdates[s["day"] - 1]
        ax.axvline(d, color=C["faint"], lw=0.5, alpha=0.35, zorder=1)
        ax.scatter([d], [s["p50"]], s=22, color=C["gold"], zorder=6,
                   edgecolor=C["bg"], linewidth=0.8)

    lo = min(bands["p10"].min(), hist.min(), m.get("target_low") or 1e18) * 0.94
    hi = max(bands["p90"].max(), hist.max(), m.get("target_high") or 0) * 1.08
    ax.set_ylim(lo, hi)
    ax.set_xlim(hist.index[0], fdates[-1])

    ax.axvline(hist.index[-1], color=C["faint"], lw=0.8, ls=":")
    ax.annotate("today", xy=(hist.index[-1], 0.985), xycoords=("data", "axes fraction"),
                xytext=(4, -2), textcoords="offset points", fontsize=7.2,
                color=C["faint"], va="top")

    tgt = m.get("target_mean")
    if tgt:
        ax.axhline(tgt, color=C["up"], lw=1.0, ls=(0, (2, 3)), alpha=0.9)
        ax.annotate(f" analyst mean target  {money(tgt, cur)}  ({pct(m.get('target_upside'), 0)})",
                    xy=(0.006, tgt), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points", fontsize=7.4,
                    color=C["up"], va="bottom",
                    bbox=dict(boxstyle="round,pad=0.2", fc=C["panel"], ec="none", alpha=0.8))

    ax.set_ylabel(f"Price ({cur})", color=C["muted"], fontsize=8.5)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    panel_title(ax, "PROJECTED PRICE DISTRIBUTION  ·  80% / 50% CONFIDENCE BANDS")
    leg = ax.legend(loc="upper left", frameon=False, fontsize=7.6, ncol=4,
                    handlelength=1.6, columnspacing=1.5)
    for t in leg.get_texts():
        t.set_color(C["muted"])

    # ---------------- analyst ladder ----------------
    axl = fig.add_subplot(gs[1, 0:5])
    style_axes(axl, grid_axis="x")
    has_cov = bool(tgt)
    if has_cov:
        levels = [("low", m.get("target_low")), ("mean", tgt), ("high", m.get("target_high"))]
        levels = [(l, v) for l, v in levels if v]
        lo_v = min(v for _, v in levels)
        hi_v = max(v for _, v in levels)
        axl.set_xlim(min(lo_v, start) * 0.94, max(hi_v, start) * 1.06)
        axl.set_ylim(-0.62, 0.62)
        axl.hlines(0, lo_v, hi_v, color=C["muted"], lw=1.4, alpha=0.5)
        axl.scatter([v for _, v in levels], [0] * len(levels), s=55,
                    color=C["gold"], zorder=4)
        for lbl, v in levels:
            axl.annotate(f"{lbl}\n{money(v, cur)}", xy=(v, 0), xytext=(0, 16),
                         textcoords="offset points", ha="center", va="bottom",
                         fontsize=7.4, color=C["gold"], linespacing=1.3)
        axl.scatter([start], [0], s=70, color=C["text"], zorder=6,
                    edgecolor=C["bg"], linewidth=1.2)
        axl.annotate(f"price\n{money(start, cur)}", xy=(start, 0), xytext=(0, -30),
                     textcoords="offset points", ha="center", va="top",
                     fontsize=7.4, color=C["text"], linespacing=1.3)
        panel_title(axl, "ANALYST TARGET LADDER")
        axl.set_yticks([])
        axl.spines["left"].set_visible(False)
    else:
        lo_v, hi_v = m.get("low_52w"), m.get("high_52w")
        axl.set_xlim(lo_v * 0.94, hi_v * 1.06)
        axl.set_ylim(-0.62, 0.62)
        axl.hlines(0, lo_v, hi_v, color=C["muted"], lw=1.4, alpha=0.5)
        axl.scatter([lo_v, hi_v], [0, 0], s=50, color=C["faint"], zorder=4)
        for lbl, v in (("52w low", lo_v), ("52w high", hi_v)):
            axl.annotate(f"{lbl}\n{money(v, cur)}", xy=(v, 0), xytext=(0, 16),
                         textcoords="offset points", ha="center", va="bottom",
                         fontsize=7.4, color=C["faint"], linespacing=1.3)
        axl.scatter([start], [0], s=70, color=C["text"], zorder=6,
                    edgecolor=C["bg"], linewidth=1.2)
        axl.annotate(f"now\n{money(start, cur)}", xy=(start, 0), xytext=(0, -30),
                     textcoords="offset points", ha="center", va="top",
                     fontsize=7.4, color=C["text"], linespacing=1.3)
        panel_title(axl, "52-WEEK RANGE  ·  NO SELL-SIDE COVERAGE")
        axl.set_yticks([])
        axl.spines["left"].set_visible(False)

    # ---------------- analyst facts ----------------
    axa = fig.add_subplot(gs[1, 5:8])
    if has_cov:
        n = m.get("n_analysts")
        facts = [
            ["Consensus", f"{(m.get('rec_key') or '').replace('_', ' ').title()}  {m['rec_mean']:.1f}/5"
             if m.get("rec_mean") else "n/a"],
            ["Mean target", money(tgt, cur)],
            ["Target range", f"{money(m.get('target_low'), cur)} - {money(m.get('target_high'), cur)}"],
            ["Implied upside", pct(m.get("target_upside"), 0)],
            ["Coverage", f"{int(n)} analysts" if n else "n/a"],
        ]
        add_table(axa, facts, col_labels=["SELL-SIDE VIEW", ""], col_widths=[0.52, 0.48],
                  fontsize=7.6)
    else:
        facts = [
            ["Coverage", "none"],
            ["Earnings est.", "n/a"],
            ["Revenue growth", pct(m.get("rev_growth") * 100 if m.get("rev_growth") is not None else None)],
            ["EPS growth", pct(m.get("eps_growth") * 100 if m.get("eps_growth") is not None else None)],
        ]
        add_table(axa, facts, col_labels=["SELL-SIDE VIEW", ""], col_widths=[0.55, 0.45],
                  fontsize=7.6)

    # ---------------- 6 x 2-month ladder ----------------
    axs = fig.add_subplot(gs[1, 8:12])
    rows = []
    for s in sim.get("steps", []):
        rows.append([
            s["label"],
            f"{s['p50']:,.0f}",
            pct(s["ret"] * 100, 0),
            f"{s['p10']:,.0f} - {s['p90']:,.0f}",
            f"{s['p_up'] * 100:.0f}%",
        ])
    add_table(axs, rows,
              col_labels=["STEP", "BASE", "RET", "P10 - P90", "P(UP)"],
              col_widths=[0.17, 0.20, 0.17, 0.30, 0.16], fontsize=7.2,
              title="6 x 2-MONTH STEPS  ·  PRICE IN " + cur)

    # ---------------- terminal distribution ----------------
    axd = fig.add_subplot(gs[2, 0:7])
    style_axes(axd, grid_axis="y")
    term = sim["terminal"]
    lo_p, hi_p = np.percentile(term, [1, 99])
    axd.hist(term, bins=55, range=(lo_p, hi_p), color=C["accent"], alpha=0.55, lw=0)
    axd.hist(term[term < start], bins=55, range=(lo_p, hi_p), color=C["down"], alpha=0.45, lw=0)
    axd.axvline(start, color=C["text"], lw=1.2, ls=(0, (3, 3)))
    axd.axvline(st["p10"], color=C["muted"], lw=0.8, ls=":")
    axd.axvline(st["p50"], color=C["gold"], lw=1.2)
    axd.axvline(st["p90"], color=C["muted"], lw=0.8, ls=":")
    top = axd.get_ylim()[1]
    axd.set_ylim(0, top * 1.18)
    axd.annotate(f"now {start:,.0f}", xy=(start, top * 0.97), fontsize=7.2,
                 color=C["text"], ha="left", xytext=(4, 0), textcoords="offset points")
    axd.annotate(f"p50 {st['p50']:,.0f}", xy=(st["p50"], top * 0.84), fontsize=7.2,
                 color=C["gold"], ha="left", xytext=(4, 0), textcoords="offset points")
    axd.annotate(f"p10 {st['p10']:,.0f}", xy=(st["p10"], top * 1.02), fontsize=6.8,
                 color=C["muted"], ha="center", va="bottom")
    axd.annotate(f"p90 {st['p90']:,.0f}", xy=(st["p90"], top * 1.02), fontsize=6.8,
                 color=C["muted"], ha="center", va="bottom")
    axd.set_xlabel(f"Simulated price in 12 months ({cur})", color=C["muted"], fontsize=8)
    axd.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axd.tick_params(labelsize=7.5)
    panel_title(axd, f"TERMINAL DISTRIBUTION  ·  P(up) {st['p_up'] * 100:.0f}%  ·  "
                     f"5% VaR {st['var95'] * 100:.0f}%")

    # ---------------- methodology ----------------
    axm2 = fig.add_subplot(gs[2, 7:12])
    axm2.set_axis_off()
    axm2.set_title("HOW TO READ THIS", loc="left", fontsize=9.5, fontweight="bold",
                   color=C["muted"], pad=8)
    notes = [
        f"Drift is 50% of the realised 1y return, capped at +/-15%/yr (used {sim['mu_used'] * 100:+.1f}%).",
        f"Volatility is the realised 1y figure, {sim['vol'] * 100:.0f}% annualised.",
        "Paths resample demeaned daily log returns, so fat tails and gaps survive; returns are not assumed normal.",
        "Bands are percentiles of the simulated paths, not a promise - a single path can sit anywhere inside them.",
        "Analyst targets are drawn for reference and are NOT blended into the simulation.",
        "Model blind spots: news, results, regulation, promoter action, liquidity shocks.",
    ]
    body = "\n".join(textwrap.fill("-  " + n, 66) for n in notes[:5])
    axm2.text(0.0, 0.92, body, transform=axm2.transAxes, va="top", ha="left",
              fontsize=7.5, color=C["text"], linespacing=1.6)

    fig.text(LEFT, 0.018,
             f"Monte Carlo: {sim['sims']:,} paths x {sim['horizon']} trading days, seed 7. "
             "Statistical projection only - not investment advice.",
             fontsize=6.8, color=C["faint"], va="bottom")
    stamp(fig)
    fig.savefig(out_png, facecolor=C["bg"])
    plt.close(fig)


# --------------------------------------------------------------------------
# Daily ledger: what we projected, so tomorrow can judge it
# --------------------------------------------------------------------------
LEDGER = Path(__file__).with_name(".forecast_ledger.json")


def make_snapshot(a: Analysis) -> dict:
    m, sim = a.metrics, a.sim or {}
    macro = a.macro if a.macro is not None else pd.DataFrame()
    closes = {}
    if not macro.empty:
        for col in macro.columns:
            try:
                closes[col] = round(float(macro[col].dropna().iloc[-1]), 4)
            except Exception:
                pass
    asof = a.prices.index[-1]
    return {
        "run_at": now_ist().isoformat(timespec="seconds"),
        "asof": pd.Timestamp(asof).date().isoformat(),
        "price": round(float(a.prices["Close"].iloc[-1]), 4),
        "rating": a.rating,
        "composite": a.composite,
        "confidence": a.confidence,
        "target_mean": m.get("target_mean"),
        "drift": round(sim.get("mu_used", 0.0), 4),
        "vol": round(sim.get("vol", 0.0), 4),
        "p_up": (sim.get("stats") or {}).get("p_up"),
        "sentiment": (a.sentiment or {}).get("index"),
        "macro": closes,
        "steps": [
            {"label": s["label"], "day": s["day"], "p10": s["p10"],
             "p50": s["p50"], "p90": s["p90"], "p_up": s["p_up"]}
            for s in sim.get("steps", [])
        ],
    }


def load_ledger() -> dict:
    if LEDGER.exists():
        try:
            return json.loads(LEDGER.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_snapshot(a: Analysis, snap: dict):
    ledger = load_ledger()
    rows = [r for r in ledger.get(a.ticker, []) if r.get("asof") != snap["asof"]]
    rows.append(snap)
    rows.sort(key=lambda r: (r.get("asof") or "", r.get("run_at") or ""))
    ledger[a.ticker] = rows[-120:]
    LEDGER.write_text(json.dumps(ledger, indent=1), encoding="utf-8")


def prior_snapshot(a: Analysis):
    """Most recent *different-day* snapshot, else the same-day one."""
    rows = load_ledger().get(a.ticker, [])
    if not rows:
        return None
    today = pd.Timestamp(a.prices.index[-1]).date().isoformat()
    older = [r for r in rows if (r.get("asof") or "") < today]
    return (older or rows)[-1]


def replay_snapshot(a: Analysis, lookback: int = 42, sims: int = 2000):
    """Re-create what the model would have said `lookback` sessions ago.

    Used on the first run only, so the tracker has a real reference point
    instead of an empty chart. Clearly labelled as a replay in the image.
    """
    close = a.prices["Close"]
    if len(close) < lookback + 260:
        return None
    cut = close.iloc[:-lookback]
    try:
        old = simulate(a, horizon=252, sims=sims, close=cut, store=False)
    except SystemExit:
        return None
    macro = a.macro
    closes = {}
    if macro is not None and not macro.empty:
        sub = macro.loc[:cut.index[-1]]
        for col in sub.columns:
            try:
                closes[col] = round(float(sub[col].dropna().iloc[-1]), 4)
            except Exception:
                pass
    return {
        "run_at": f"{pd.Timestamp(cut.index[-1]):%Y-%m-%d}T15:30:00+05:30",
        "asof": pd.Timestamp(cut.index[-1]).date().isoformat(),
        "price": round(float(cut.iloc[-1]), 4),
        "rating": "REPLAY",
        "composite": None,
        "confidence": None,
        "target_mean": None,
        "drift": round(old.get("mu_used", 0.0), 4),
        "vol": round(old.get("vol", 0.0), 4),
        "p_up": (old.get("stats") or {}).get("p_up"),
        "sentiment": None,
        "macro": closes,
        "steps": [
            {"label": s["label"], "day": s["day"], "p10": s["p10"],
             "p50": s["p50"], "p90": s["p90"], "p_up": s["p_up"]}
            for s in old.get("steps", [])
        ],
    }


# --------------------------------------------------------------------------
# Sheet 3: flows, drivers, sentiment, delivery
# --------------------------------------------------------------------------
def render_flows(a: Analysis, out_png: Path, when: datetime | None = None):
    m = a.metrics
    cur = a.currency
    macro = a.macro if a.macro is not None else pd.DataFrame()
    sent = a.sentiment or {}
    deliv = a.delivery
    q = a.quarterly or {}

    fig = plt.figure(figsize=(17.2, 12.6), dpi=145, facecolor=C["bg"])
    LEFT, RIGHT = 0.082, 0.974
    gs = GridSpec(4, 12, figure=fig, height_ratios=[2.5, 2.2, 1.6, 1.9],
                  left=LEFT, right=RIGHT, top=0.856, bottom=0.062,
                  hspace=0.58, wspace=1.0)

    # ---------------- header ----------------
    tick = a.ticker.replace(".NS", "  ·  NSE")
    fig.text(LEFT, 0.952, tick, fontsize=24, fontweight="bold",
             color=C["text"], va="baseline")
    tw = fig.text(0.0, 0.0, tick, fontsize=24, fontweight="bold")
    fig.canvas.draw()
    tw_w = tw.get_window_extent().width / fig.dpi / fig.get_figwidth()
    tw.remove()
    fig.text(LEFT + tw_w + 0.014, 0.952, "FLOWS  &  DRIVERS",
             fontsize=11, color=C["muted"], va="baseline", fontweight="bold")
    fig.text(LEFT, 0.918,
             f"{a.name}  ·  what moves this stock outside its own P&L  ·  "
             f"1y window  ·  as of {a.prices.index[-1]:%d %b %Y}",
             fontsize=8.8, color=C["faint"], va="baseline")
    fig.text(RIGHT, 0.952, money(a.prices["Close"].iloc[-1], cur), fontsize=24,
             fontweight="bold", color=C["text"], ha="right", va="baseline")
    fig.text(RIGHT, 0.918,
             f"sentiment {sent.get('index', 50):.0f}/100  ·  "
             f"{sent.get('n', 0)} headlines",
             fontsize=10, color=C["gold"], ha="right", va="baseline",
             fontweight="bold")
    fig.patches.append(plt.Rectangle((0, 0.886), 1.0, 0.0014,
                                     transform=fig.transFigure,
                                     facecolor=C["grid"], edgecolor="none"))

    # ---------------- macro factor panel ----------------
    axm = fig.add_subplot(gs[0, 0:12])
    style_axes(axm)
    panel_title(axm, "INDIRECT DRIVERS  ·  1Y, REBASED TO 100  ·  GOLD, RUPEE, DOLLAR, US YIELDS")
    if not macro.empty:
        tail = macro.iloc[-252:]
        rebased = tail.divide(tail.iloc[0]).multiply(100)
        colors = {
            "Gold (COMEX)": C["gold"], "USD / INR": C["orange"],
            "Dollar index": C["purple"], "US 10Y yield": C["down"],
            "Nifty 50": C["accent"],
        }
        for i, col in enumerate(rebased.columns):
            series = rebased[col].dropna()
            if series.empty:
                continue
            axm.plot(series.index, series.values,
                     color=colors.get(col, C["cyan"]),
                     lw=1.25 if col != "Gold (COMEX)" else 1.6,
                     label=f"{col}  {series.iloc[-1] - 100:+.1f}%")
        axm.axhline(100, color=C["faint"], lw=0.7, ls=":")
        lo = float(rebased.min().min())
        hi = float(rebased.max().max())
        pad = max(2.0, (hi - lo) * 0.08)
        axm.set_ylim(lo - pad, hi + pad)
        axm.set_xlim(rebased.index[0], rebased.index[-1])
        axm.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        axm.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        leg = axm.legend(loc="upper left", frameon=False, fontsize=7.8, ncol=5,
                         handlelength=1.5, columnspacing=1.6)
        for t in leg.get_texts():
            t.set_color(C["muted"])
    else:
        axm.text(0.5, 0.5, "macro data unavailable", transform=axm.transAxes,
                 ha="center", color=C["faint"], fontsize=9)

    # ---------------- factor read-through table ----------------
    axr = fig.add_subplot(gs[1, 0:5])
    rows = []
    if not macro.empty and len(macro) > 21:
        for col in macro.columns:
            s = macro[col].dropna()
            if len(s) < 22:
                continue
            last = float(s.iloc[-1])
            m1 = float(s.iloc[-22])
            y1 = float(s.iloc[0])
            rows.append([
                col,
                f"{last:,.2f}",
                pct((last / m1 - 1) * 100, 1),
                pct((last / y1 - 1) * 100, 1),
                _read_through(col, (last / m1 - 1) * 100, a),
            ])
    if rows:
        add_table(axr, rows, col_labels=["DRIVER", "LAST", "1M", "1Y", "READ-THROUGH"],
                  col_widths=[0.30, 0.16, 0.13, 0.13, 0.28], fontsize=7.6,
                  title="DRIVER → IMPACT ON THIS BUSINESS")
    else:
        axr.set_axis_off()
        axr.text(0.0, 0.9, "no factor data", fontsize=9, color=C["faint"])

    # ---------------- delivery vs traded volume ----------------
    axd = fig.add_subplot(gs[1, 5:12])
    style_axes(axd)
    panel_title(axd, "DELIVERY VS TRADED VOLUME  ·  NSE CASH SEGMENT  ·  "
                     "HIGH DELIVERY = REAL BUYING, NOT INTRADAY")
    if deliv is not None and len(deliv) >= 5:
        d = deliv.tail(40)
        axd.bar(d["date"], d["qty"] / 1e6, color=C["grid"], width=0.75,
                label="Traded volume (M sh)")
        d2 = d.dropna(subset=["deliv_pct"])
        axd2 = axd.twinx()
        axd2.plot(d2["date"], d2["deliv_pct"], color=C["gold"], lw=1.4,
                  marker="o", ms=2.4, label="Delivery %")
        axd2.set_ylim(0, max(80, float(d2["deliv_pct"].max()) * 1.15))
        axd2.tick_params(colors=C["muted"], labelsize=7.5)
        axd2.set_ylabel("Delivery %", color=C["gold"], fontsize=8)
        for spine in ("top", "left"):
            axd2.spines[spine].set_visible(False)
        axd2.spines["right"].set_color(C["grid"])
        axd.set_ylabel("Volume (M sh)", color=C["muted"], fontsize=8)
        axd.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
        axd.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        axd.tick_params(labelsize=7.2)
        avg = float(d2["deliv_pct"].mean())
        axd2.axhline(avg, color=C["faint"], lw=0.7, ls=":")
        axd2.annotate(f"avg {avg:.0f}%", xy=(0.005, avg), xycoords=("axes fraction", "data"),
                      fontsize=7, color=C["faint"], xytext=(0, 3),
                      textcoords="offset points", va="bottom")
        axd.text(0.005, 0.94,
                 f"{len(d)} sessions  ·  median {d2['deliv_pct'].median():.0f}%  ·  "
                 f"latest {d2['deliv_pct'].iloc[-1]:.0f}%",
                 transform=axd.transAxes, fontsize=7.2, color=C["muted"], va="top")
    else:
        axd.set_axis_off()
        axd.text(0.0, 0.62, "NSE delivery data unavailable for this symbol.",
                 fontsize=9, color=C["faint"])
        axd.text(0.0, 0.48, "Delivery % separates positional buying from intraday churn - "
                           "it is the best free proxy for real accumulation.",
                 fontsize=8, color=C["faint"], wrap=True)

    # ---------------- news wire ----------------
    axn = fig.add_subplot(gs[2, 0:7])
    axn.set_axis_off()
    axn.set_title("NEWS WIRE  ·  HEADLINE SENTIMENT", loc="left", fontsize=9.5,
                  fontweight="bold", color=C["muted"], pad=8)
    if a.news:
        lines = []
        for n in a.news[:7]:
            when_s = f"{n['published']:%d %b}" if n.get("published") else "  -  "
            src = (n.get("source") or "")[:16]
            title = n["title"]
            if len(title) > 78:
                title = title[:75].rstrip() + "..."
            lines.append(f"{when_s}  {title}  [{src}]")
            lines.append("")
        axn.text(0.0, 0.95, "\n".join(lines).rstrip(), transform=axn.transAxes,
                 va="top", ha="left", fontsize=7.4, color=C["text"], linespacing=1.5)
    else:
        axn.text(0.0, 0.9, "No English-language headlines found for this symbol.\n"
                           "Sentiment index defaults to neutral 50.",
                 fontsize=8, color=C["faint"], va="top")

    # ---------------- sentiment gauge ----------------
    axg = fig.add_subplot(gs[2, 7:9])
    axg.set_axis_off()
    axg.set_title("SENTIMENT", loc="left", fontsize=9.5, fontweight="bold",
                  color=C["muted"], pad=8)
    idx = float(sent.get("index", 50))
    axg.add_patch(Wedge((0.5, 0.18), 0.46, 180, 360, width=0.14,
                        facecolor=C["grid"], edgecolor=C["bg"], lw=1))
    for lo_a, hi_a, col in ((180, 240, C["down"]), (240, 300, C["gold"]),
                            (300, 360, C["up"])):
        axg.add_patch(Wedge((0.5, 0.18), 0.46, lo_a, hi_a, width=0.14,
                            facecolor=col, alpha=0.28, edgecolor="none"))
    ang = 180 + 180 * idx / 100
    axg.add_patch(Wedge((0.5, 0.18), 0.46, 180, ang, width=0.14,
                        facecolor=C["accent"], alpha=0.9, edgecolor="none"))
    axg.text(0.5, 0.10, f"{idx:.0f}", ha="center", va="center", fontsize=26,
             fontweight="bold", color=C["text"], transform=axg.transAxes)
    axg.text(0.5, -0.02, "bearish        neutral        bullish", ha="center",
             va="center", fontsize=6.6, color=C["faint"], transform=axg.transAxes)
    axg.text(0.5, -0.13,
             f"{sent.get('pos', 0)} positive  ·  {sent.get('neg', 0)} negative  ·  "
             f"{sent.get('neu', 0)} neutral",
             ha="center", fontsize=6.8, color=C["muted"], transform=axg.transAxes)
    axg.set_xlim(0, 1)
    axg.set_ylim(-0.22, 0.62)

    # ---------------- quarterly business trend ----------------
    axq = fig.add_subplot(gs[3, 0:7])
    style_axes(axq, grid_axis="y")
    panel_title(axq, "BUSINESS TREND  ·  QUARTERLY REVENUE AND NET INCOME")
    rev, ni, dates = q.get("revenue"), q.get("net_income"), q.get("dates")
    if rev and dates:
        x = np.arange(len(dates))
        w = 0.38
        rv = [0 if v is None else v / 1e7 for v in rev]
        axq.bar(x - w / 2, rv, width=w, color=C["accent"], alpha=0.85,
                label=f"Revenue ({cur} cr)")
        if ni:
            nv = [0 if v is None else v / 1e7 for v in ni]
            axq.bar(x + w / 2, nv, width=w, color=C["up"], alpha=0.85,
                    label=f"Net income ({cur} cr)")
            for xi, v in zip(x + w / 2, nv):
                axq.annotate(f"{v:,.0f}", xy=(xi, v), xytext=(0, 3 if v >= 0 else -9),
                             textcoords="offset points", ha="center", fontsize=6.4,
                             color=C["up"] if v >= 0 else C["down"])
        axq.axhline(0, color=C["grid"], lw=0.8)
        axq.set_xticks(x)
        axq.set_xticklabels([f"{d:%b %y}" for d in dates], fontsize=7.4)
        axq.set_ylabel(f"{cur} crore", color=C["muted"], fontsize=8)
        axq.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        axq.tick_params(labelsize=7.6)
        leg = axq.legend(loc="upper left", frameon=False, fontsize=7.6, ncol=2)
        for t in leg.get_texts():
            t.set_color(C["muted"])
    else:
        axq.set_axis_off()
        axq.text(0.0, 0.6, "Quarterly financials unavailable from this source.",
                 fontsize=8.5, color=C["faint"])

    # ---------------- verdict ----------------
    axv = fig.add_subplot(gs[3, 7:12])
    axv.set_axis_off()
    axv.set_title("SO WHAT", loc="left", fontsize=9.5, fontweight="bold",
                  color=C["muted"], pad=8)
    notes = _flows_verdict(a)
    body = "\n".join(textwrap.fill("•  " + n, 62) for n in notes)
    axv.text(0.0, 0.95, body, transform=axv.transAxes, va="top", ha="left",
             fontsize=7.6, color=C["text"], linespacing=1.65)

    stamp(fig, when)
    fig.text(LEFT, 0.030,
             "Drivers are contextual, not causal: gold, the rupee and US yields move "
             "jewellery demand, margins and the cost of capital with a lag. "
             "Educational only - not investment advice.",
             fontsize=6.8, color=C["faint"], va="bottom")
    fig.savefig(out_png, facecolor=C["bg"])
    plt.close(fig)


def _read_through(col: str, chg_1m: float, a: Analysis) -> str:
    gold_like = any(k in a.sector for k in ("Luxury",)) or "Jewel" in (a.industry or "")
    if col.startswith("Gold"):
        if not gold_like:
            return "input cost / demand proxy"
        return "higher = margin squeeze" if chg_1m > 2 else "mild tailwind" if chg_1m < -2 else "neutral"
    if col.startswith("USD / INR"):
        return "rupee weak = import cost up" if chg_1m > 1 else "rupee firm = cost relief" if chg_1m < -1 else "stable"
    if col.startswith("Dollar index"):
        return "strong USD = gold pressure" if chg_1m > 1 else "soft USD = gold support" if chg_1m < -1 else "stable"
    if col.startswith("US 10Y"):
        return "yields up = valuation drag" if chg_1m > 5 else "yields down = multiple relief" if chg_1m < -5 else "range-bound"
    if col.startswith("Nifty"):
        return "beta / risk appetite" if abs(chg_1m) > 1 else "flat market"
    return "context"


def _flows_verdict(a: Analysis) -> list[str]:
    out, m = [], a.metrics
    macro = a.macro if a.macro is not None else pd.DataFrame()
    if not macro.empty and len(macro) > 21:
        def chg(col, days=21):
            if col not in macro.columns:
                return None
            s = macro[col].dropna()
            if len(s) <= days:
                return None
            return (float(s.iloc[-1]) / float(s.iloc[-1 - days]) - 1) * 100

        gold = chg("Gold (COMEX)")
        inr = chg("USD / INR")
        if gold is not None:
            out.append(
                f"Gold is {pct(gold)} over the last month; for a jeweller this is "
                + ("a margin and demand headwind (inventory repricing, elastic buyers)."
                   if gold > 2 else
                   "supportive for realisations and inventory value." if gold < -1
                   else "broadly neutral for the margin line.")
            )
        if inr is not None:
            out.append(
                f"USD/INR is {pct(inr)} m/m: "
                + ("a weaker rupee raises import-backed gold cost." if inr > 0.5
                   else "a firmer rupee cheapens gold imports." if inr < -0.5
                   else "currency is not adding cost pressure right now.")
            )
        nifty = chg("Nifty 50")
        if nifty is not None:
            out.append(f"Nifty is {pct(nifty)} m/m - risk appetite is "
                       + ("expanding." if nifty > 1 else "contracting." if nifty < -1 else "flat."))
    deliv = a.delivery
    if deliv is not None and len(deliv) >= 10:
        d = deliv.dropna(subset=["deliv_pct"])
        if len(d) >= 5:
            avg = float(d["deliv_pct"].tail(20).mean())
            out.append(
                f"Delivery averages {avg:.0f}% of traded volume - "
                + ("positional accumulation, not just intraday churn." if avg > 45
                   else "mostly trading flow; conviction is thin." if avg < 25
                   else "a mixed book with some positional interest.")
            )
    sent = (a.sentiment or {}).get("index")
    if sent is not None:
        out.append(
            f"Headline sentiment reads {sent:.0f}/100 - "
            + ("the tape is being talked up." if sent > 60
               else "coverage skews negative." if sent < 40
               else "news flow is broadly balanced.")
        )
    q = a.quarterly or {}
    rev, ni = q.get("revenue"), q.get("net_income")
    if rev and len(rev) >= 2 and rev[-2]:
        g = (rev[-1] / rev[-2] - 1) * 100
        out.append(f"Latest quarterly revenue is {pct(g)} q/q"
                   + (f", with net income of {ni[-1] / 1e7:,.0f} cr." if ni and ni[-1] is not None else "."))
    out.append("None of this changes the mechanical score - it explains the score.")
    return out[:5]


# --------------------------------------------------------------------------
# Sheet 4: did yesterday's projection survive?
# --------------------------------------------------------------------------
def render_tracking(a: Analysis, prior: dict, out_png: Path,
                    when: datetime | None = None, replay: bool = False):
    cur = a.currency
    today = a.prices["Close"].tz_localize(None)
    now_px = float(today.iloc[-1])
    prior_date = pd.Timestamp(prior["asof"]).replace(tzinfo=None)
    start_px = float(prior["price"])
    elapsed = today.loc[today.index > prior_date]
    days_elapsed = len(elapsed)

    fig = plt.figure(figsize=(17.2, 11.4), dpi=145, facecolor=C["bg"])
    LEFT, RIGHT = 0.082, 0.974
    gs = GridSpec(3, 12, figure=fig, height_ratios=[3.0, 1.75, 1.6],
                  left=LEFT, right=RIGHT, top=0.855, bottom=0.075,
                  hspace=0.55, wspace=1.0)

    tick = a.ticker.replace(".NS", "  ·  NSE")
    fig.text(LEFT, 0.952, tick, fontsize=24, fontweight="bold",
             color=C["text"], va="baseline")
    tw = fig.text(0.0, 0.0, tick, fontsize=24, fontweight="bold")
    fig.canvas.draw()
    tw_w = tw.get_window_extent().width / fig.dpi / fig.get_figwidth()
    tw.remove()
    fig.text(LEFT + tw_w + 0.014, 0.952, "FORECAST AUDIT", fontsize=11,
             color=C["muted"], va="baseline", fontweight="bold")

    mode = "MODEL REPLAY - seeded reference, not a published call" if replay else \
        f"vs call made {prior_date:%d %b %Y}"
    fig.text(LEFT, 0.918,
             f"{a.name}  ·  {mode}  ·  {days_elapsed} sessions elapsed",
             fontsize=8.8, color=C["faint"], va="baseline")
    fig.text(RIGHT, 0.952, money(now_px, cur), fontsize=24, fontweight="bold",
             color=C["text"], ha="right", va="baseline")
    drift_px = (now_px / start_px - 1) * 100
    fig.text(RIGHT, 0.918,
             f"{pct(drift_px)} since the call  ·  was {money(start_px, cur)}",
             fontsize=10, color=C["up"] if drift_px >= 0 else C["down"],
             ha="right", va="baseline", fontweight="bold")
    fig.patches.append(plt.Rectangle((0, 0.886), 1.0, 0.0014,
                                     transform=fig.transFigure,
                                     facecolor=C["grid"], edgecolor="none"))

    # ---------------- projection vs actual ----------------
    ax = fig.add_subplot(gs[0, 0:12])
    style_axes(ax)
    panel_title(ax, "PROJECTION VS ACTUAL  ·  SHADED = 80% BAND AT THE TIME OF THE CALL")
    hist = today.loc[today.index <= prior_date].iloc[-252:]
    ax.plot(hist.index, hist.values, color=C["text"], lw=1.2, label="History")
    fdates = pd.bdate_range(prior_date + pd.Timedelta(days=1),
                            periods=max(prior["steps"][-1]["day"] if prior["steps"] else 1, 252))
    step_dates = [fdates[min(s["day"] - 1, len(fdates) - 1)] for s in prior["steps"]]
    if prior["steps"]:
        ax.fill_between([prior_date] + step_dates,
                        [start_px] + [s["p10"] for s in prior["steps"]],
                        [start_px] + [s["p90"] for s in prior["steps"]],
                        color=C["accent"], alpha=0.13, lw=0, label="80% band")
        ax.plot([prior_date] + step_dates, [start_px] + [s["p50"] for s in prior["steps"]],
                color=C["gold"], lw=1.4, ls=(0, (4, 3)), marker="o", ms=3,
                label="Median projection")
    if len(elapsed):
        ax.plot(elapsed.index, elapsed.values, color=C["cyan"], lw=1.7,
                label="Actual since call")
        ax.scatter([elapsed.index[-1]], [elapsed.iloc[-1]], s=42,
                   color=C["cyan"], edgecolor=C["bg"], zorder=6)
    ax.axvline(prior_date, color=C["faint"], lw=0.8, ls=":")
    ax.annotate("call", xy=(prior_date, 0.985), xycoords=("data", "axes fraction"),
                xytext=(4, -2), textcoords="offset points", fontsize=7.2,
                color=C["faint"], va="top")
    lo = min([start_px] + [s["p10"] for s in prior["steps"]] +
             ([float(elapsed.min())] if len(elapsed) else [])) * 0.94
    hi = max([start_px] + [s["p90"] for s in prior["steps"]] +
             ([float(elapsed.max())] if len(elapsed) else [])) * 1.06
    ax.set_ylim(lo, hi)
    ax.set_xlim(hist.index[0], fdates[-1])
    ax.set_ylabel(f"Price ({cur})", color=C["muted"], fontsize=8.5)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    leg = ax.legend(loc="upper left", frameon=False, fontsize=7.8, ncol=4,
                    handlelength=1.6, columnspacing=1.6)
    for t in leg.get_texts():
        t.set_color(C["muted"])

    # ---------------- step-by-step scorecard ----------------
    axs = fig.add_subplot(gs[1, 0:7])
    rows = []
    for i, s in enumerate(prior["steps"][:6]):
        d = fdates[min(s["day"] - 1, len(fdates) - 1)]
        actual = None
        if d <= today.index[-1]:
            window = today.loc[:d]
            if len(window):
                actual = float(window.iloc[-1])
        if actual is None:
            rows.append([s["label"], f"{s['p50']:,.1f}", "-", "-", "-", "pending"])
        else:
            err = (actual / s["p50"] - 1) * 100
            inside = s["p10"] <= actual <= s["p90"]
            rows.append([
                s["label"], f"{s['p50']:,.1f}", f"{actual:,.1f}", pct(err, 1),
                f"{s['p10']:,.0f} - {s['p90']:,.0f}",
                "intact" if inside and abs(err) < 10 else "off-track",
            ])
    tbl = add_table(axs, rows,
                    col_labels=["STEP", "PROJECTED", "ACTUAL", "ERROR", "80% BAND", "VERDICT"],
                    col_widths=[0.11, 0.16, 0.15, 0.14, 0.23, 0.21], fontsize=7.8,
                    title="STEP-BY-STEP SCORECARD  ·  6 x 2 MONTHS")
    for i, row in enumerate(rows, start=1):
        cell = tbl.get_celld().get((i, 5))
        if cell:
            txt = cell.get_text().get_text()
            cell.get_text().set_color(
                C["up"] if txt == "intact" else C["down"] if txt == "off-track" else C["faint"]
            )

    # ---------------- what changed underneath ----------------
    axc = fig.add_subplot(gs[1, 7:12])
    rows = []
    rows.append(["Spot price", f"{start_px:,.1f}", f"{now_px:,.1f}", pct(drift_px)])
    if a.sim:
        rows.append(["Drift used", pct(prior.get("drift", 0) * 100, 1),
                     pct(a.sim["mu_used"] * 100, 1),
                     _delta_pp(prior.get("drift"), a.sim["mu_used"])])
        rows.append(["Volatility", pct(prior.get("vol", 0) * 100, 0),
                     pct(a.sim["vol"] * 100, 0),
                     _delta_pp(prior.get("vol"), a.sim["vol"])])
        rows.append(["P(up) 12m", pct((prior.get("p_up") or 0) * 100, 0),
                     pct(a.sim["stats"]["p_up"] * 100, 0),
                     _delta_pp(prior.get("p_up"), a.sim["stats"]["p_up"])])
    if a.metrics.get("target_mean") and prior.get("target_mean"):
        rows.append(["Analyst target", f"{prior['target_mean']:,.1f}",
                     f"{a.metrics['target_mean']:,.1f}",
                     pct((a.metrics["target_mean"] / prior["target_mean"] - 1) * 100, 1)])
    rows.append(["Rating", prior.get("rating") or "n/a", a.rating, ""])
    add_table(axc, rows, col_labels=["INPUT", "THEN", "NOW", "CHANGE"],
              col_widths=[0.36, 0.22, 0.22, 0.20], fontsize=7.8,
              title="WHAT CHANGED UNDER THE HOOD")

    # ---------------- why + trigger ----------------
    axw = fig.add_subplot(gs[2, 0:7])
    axw.set_axis_off()
    axw.set_title("WHY IT DEVIATED", loc="left", fontsize=9.5, fontweight="bold",
                  color=C["muted"], pad=8)
    why = _deviation_reasons(a, prior, drift_px, days_elapsed)
    axw.text(0.0, 0.95, "\n".join(textwrap.fill("•  " + w, 74) for w in why),
             transform=axw.transAxes, va="top", ha="left", fontsize=7.6,
             color=C["text"], linespacing=1.6)

    axn = fig.add_subplot(gs[2, 7:12])
    axn.set_axis_off()
    axn.set_title("WHAT WOULD PROVE THE CALL WRONG", loc="left", fontsize=9.5,
                  fontweight="bold", color=C["muted"], pad=8)
    trig = _invalidation_triggers(a, prior)
    axn.text(0.0, 0.95, "\n".join(textwrap.fill("•  " + t, 62) for t in trig),
             transform=axn.transAxes, va="top", ha="left", fontsize=7.6,
             color=C["text"], linespacing=1.6)

    stamp(fig, when)
    fig.text(LEFT, 0.028,
             "This sheet compares this run with the last stored snapshot in .forecast_ledger.json. "
             "Deviations are diagnostic, not a trading signal. Educational only.",
             fontsize=6.8, color=C["faint"], va="bottom")
    fig.savefig(out_png, facecolor=C["bg"])
    plt.close(fig)


def _delta_pp(old, new) -> str:
    if old is None or new is None:
        return ""
    return f"{(new - old) * 100:+.1f} pp"


def _deviation_reasons(a: Analysis, prior: dict, drift_px: float, days: int) -> list[str]:
    out = []
    if days <= 0:
        out.append("First snapshot for today - no elapsed sessions yet. "
                   "Tomorrow's run will score these projections against the tape.")
    else:
        out.append(f"In {days} sessions the stock moved {pct(drift_px)} against a "
                   f"projected median path that implied "
                   f"{pct(((prior['steps'][0]['p50'] / prior['price']) - 1) * 100, 1) if prior.get('steps') else 'n/a'} "
                   f"for the first 2-month step.")
    vol_now = a.sim["vol"] if a.sim else None
    if vol_now is not None and prior.get("vol"):
        dv = vol_now - prior["vol"]
        if abs(dv) > 0.05:
            out.append(f"Realised volatility moved {dv * 100:+.0f} pp to {vol_now * 100:.0f}% - "
                       + ("the band widening is the model admitting it knows less."
                          if dv > 0 else "the band tightened, so the cone is more decisive."))
    if a.metrics.get("target_mean") and prior.get("target_mean"):
        rev = (a.metrics["target_mean"] / prior["target_mean"] - 1) * 100
        if abs(rev) > 1:
            out.append(f"Street mean target was revised {pct(rev)} to "
                       f"{money(a.metrics['target_mean'], a.currency)}; "
                       + ("analysts are chasing the price up." if rev > 0
                          else "the sell-side is trimming expectations."))
    macro, old = a.macro, prior.get("macro") or {}
    if macro is not None and not macro.empty:
        for col, label in (("Gold (COMEX)", "gold"), ("USD / INR", "the rupee"),
                           ("US 10Y yield", "US 10-year yields")):
            if col in macro.columns and col in old:
                try:
                    now_v = float(macro[col].dropna().iloc[-1])
                    chg = (now_v / float(old[col]) - 1) * 100
                except Exception:
                    continue
                if abs(chg) > 1.5:
                    out.append(f"{label.capitalize()} moved {pct(chg)} since the call - "
                               + ("a cost and demand headwind for a jeweller."
                                  if col == "Gold (COMEX)" and chg > 0 else
                                  "a tailwind for inventory value."
                                  if col == "Gold (COMEX)" else
                                  "this feeds straight into the valuation multiple."
                                  if col == "US 10Y yield" else
                                  "import cost pressure."))
    if not a.scores:
        pass
    out.append("Residual error is the model's blind spot: news, results, promoter action "
               "and liquidity, none of which the bootstrap can see.")
    return out[:5]


def _invalidation_triggers(a: Analysis, prior: dict) -> list[str]:
    out, m = [], a.metrics
    if prior.get("steps"):
        s1 = prior["steps"][0]
        out.append(f"A close below {money(s1['p10'], a.currency)} before the first "
                   f"2-month step breaks the 80% band - the projection is then wrong, not early.")
    if m.get("target_low"):
        out.append(f"Street low target {money(m['target_low'], a.currency)}: losing it means "
                   "the sell-side case is gone too.")
    if a.sim:
        out.append(f"A move of more than {a.sim['vol'] / math.sqrt(12) * 100:.0f}% in a month "
                   "(one sigma) is a regime shift, not noise.")
    out.append("A rating migration (HOLD to SELL or HOLD to BUY) invalidates the whole sheet - "
               "re-read the dashboard, not this chart.")
    return out[:4]


def _forecast_payload(a: Analysis):
    sim = a.sim or {}
    st = sim.get("stats")
    if not st:
        return None
    p50 = sim["bands"]["p50"]
    step = max(1, len(p50) // 12)
    idx = list(range(0, len(p50), step)) + [len(p50) - 1]
    return {
        "assumptions": {
            "drift_used": round(sim["mu_used"], 4),
            "drift_raw": round(sim["mu_raw"], 4),
            "vol": round(sim["vol"], 4),
            "sims": sim["sims"],
            "horizon_days": sim["horizon"],
        },
        "terminal_percentiles": {k: round(v, 4) for k, v in st.items()},
        "prob_up": round(st["p_up"], 4),
        "var95": round(st["var95"], 4),
        "steps_2m": [
            {"label": s["label"], "day": s["day"], "p10": round(s["p10"], 3),
             "p50": round(s["p50"], 3), "p90": round(s["p90"], 3),
             "p_up": round(s["p_up"], 4), "ret": round(s["ret"], 4)}
            for s in sim.get("steps", [])
        ],
        "path_percentiles": {
            str(sim["dates"][i].date()): {k: round(float(v[i]), 3) for k, v in sim["bands"].items()}
            for i in sorted(set(idx))
        },
    }


def dump_json(a: Analysis, path: Path):
    payload = {
        "ticker": a.ticker,
        "name": a.name,
        "sector": a.sector,
        "industry": a.industry,
        "currency": a.currency,
        "generated": datetime.now().isoformat(timespec="seconds"),
        "last_session": str(a.prices.index[-1].date()),
        "rating": a.rating,
        "composite_score": a.composite,
        "confidence": a.confidence,
        "weights": WEIGHTS,
        "sub_scores": a.scores,
        "peers": {
            "symbols": a.peers.get("symbols"),
            "pe_median": a.peers.get("pe_median"),
            "pb_median": a.peers.get("pb_median"),
            "ev_median": a.peers.get("ev_median"),
            "rows": a.peers.get("rows"),
        },
        "metrics": {k: (None if v is None else round(v, 6) if isinstance(v, float) else v)
                    for k, v in a.metrics.items()},
        "narrative": a.bullets,
        "warnings": a.warnings,
        "analyst": {
            "mean_target": a.metrics.get("target_mean"),
            "high_target": a.metrics.get("target_high"),
            "low_target": a.metrics.get("target_low"),
            "upside_pct": a.metrics.get("target_upside"),
            "recommendation_mean": a.metrics.get("rec_mean"),
            "recommendation_key": a.metrics.get("rec_key"),
            "n_analysts": a.metrics.get("n_analysts"),
        },
        "forecast": _forecast_payload(a),
        "disclaimer": "Educational tool. Not investment advice.",
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def post_telegram(paths: list[Path], caption: str) -> bool:
    """Post the sheets to a Telegram channel. No-op when the env is unset."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("  telegram : skipped (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)")
        return False
    base = f"https://api.telegram.org/bot{token}"
    try:
        if len(paths) == 1:
            with paths[0].open("rb") as fh:
                r = requests.post(f"{base}/sendPhoto", timeout=60,
                                  data={"chat_id": chat, "caption": caption[:1024]},
                                  files={"photo": fh})
            ok = r.ok
        else:
            files, media = {}, []
            for i, p in enumerate(paths[:10]):
                key = f"p{i}"
                files[key] = (p.name, p.read_bytes(), "image/png")
                item = {"type": "photo", "media": f"attach://{key}"}
                if i == 0:
                    item["caption"] = caption[:1024]
                    item["parse_mode"] = "HTML"
                media.append(item)
            r = requests.post(f"{base}/sendMediaGroup", timeout=120,
                              data={"chat_id": chat,
                                    "media": json.dumps(media)},
                              files=files)
            ok = r.ok
        if not ok:
            print(f"  telegram : failed {r.status_code} {r.text[:160]}")
        else:
            print(f"  telegram : posted {len(paths)} image(s) to {chat}")
        return ok
    except Exception as exc:
        print(f"  telegram : error {exc}")
        return False


def main():
    ap = argparse.ArgumentParser(description="Generate a stock analysis dashboard image.")
    ap.add_argument("ticker", help="Yahoo Finance symbol, e.g. PCJEWELLER.NS")
    ap.add_argument("--out", default=None, help="Output PNG path")
    ap.add_argument("--period", default="5y", help="History window (default 5y)")
    ap.add_argument("--benchmark", default=None, help="Benchmark symbol, e.g. ^NSEI")
    ap.add_argument("--peers", default=None,
                    help="Comma-separated peer symbols; default is the curated sector basket")
    ap.add_argument("--no-peers", action="store_true", help="Skip peer fetching")
    ap.add_argument("--months", type=float, default=12.0, help="Forecast horizon in months")
    ap.add_argument("--sims", type=int, default=4000, help="Monte Carlo paths")
    ap.add_argument("--no-flows", action="store_true", help="Skip the flows/drivers sheet")
    ap.add_argument("--no-track", action="store_true", help="Skip the forecast audit sheet")
    ap.add_argument("--telegram", action="store_true",
                    help="Post the sheets to Telegram (needs TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID)")
    args = ap.parse_args()

    ticker = args.ticker.upper()
    bench = args.benchmark
    if bench is None:
        bench = "^NSEI" if ticker.endswith(".NS") else "^GSPC"

    out = Path(args.out) if args.out else Path(f"{ticker.replace('^', '').replace('.', '_')}_dashboard.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    stem = out.with_suffix("")
    when = now_ist()

    print(f"[1/6] downloading {ticker} ({args.period}) + benchmark {bench} ...")
    a = fetch(ticker, args.period, bench)

    if not args.no_peers:
        if args.peers:
            symbols = [s.strip().upper() for s in args.peers.split(",") if s.strip()]
        else:
            symbols = pick_peer_basket(a)
        if symbols:
            print(f"[2/4] fetching peer fundamentals: {', '.join(symbols)} ...")
            try:
                fetch_peers(a, symbols)
            except Exception as exc:
                a.warnings.append(f"peer fetch failed: {exc}")
        else:
            print("[2/6] no peer basket for this sector; using static medians")
    else:
        print("[2/6] peer comparison disabled")

    print(f"[3/6] computing metrics for {len(a.prices)} sessions ...")
    a = compute(a)

    if not args.no_flows:
        print("[4/6] fetching macro drivers, NSE delivery, news and quarterly trend ...")
        try:
            fetch_flows(a, months=int(round(args.months)))
        except Exception as exc:
            a.warnings.append(f"flows fetch failed: {exc}")
            print(f"      flows partially unavailable: {exc}")
    else:
        print("[4/6] flows sheet disabled")

    print(f"[5/6] simulating {args.sims} paths over {args.months:.0f} months ...")
    try:
        simulated = simulate(a, horizon=int(round(args.months * 21)), sims=args.sims)
        has_fc = bool(simulated.get("stats"))
    except SystemExit as exc:
        print(f"  forecast skipped: {exc}")
        has_fc = False

    print(f"[6/6] rendering ...")
    sheets = []
    render(a, out)
    sheets.append(out)
    print(f"      dashboard -> {out}")

    if has_fc:
        fc_out = out.with_name(f"{out.stem}_forecast{out.suffix or '.png'}")
        render_forecast(a, fc_out, horizon=int(round(args.months * 21)), when=when)
        sheets.append(fc_out)
        print(f"      forecast  -> {fc_out}")

    if not args.no_flows:
        fl_out = out.with_name(f"{out.stem}_flows{out.suffix or '.png'}")
        try:
            render_flows(a, fl_out, when=when)
            sheets.append(fl_out)
            print(f"      flows     -> {fl_out}")
        except Exception as exc:
            a.warnings.append(f"flows render failed: {exc}")
            print(f"      flows failed: {exc}")

    if has_fc and not args.no_track:
        prior = prior_snapshot(a)
        replay = False
        if prior is None:
            prior = replay_snapshot(a, lookback=42,
                                    sims=max(1500, args.sims // 2))
            replay = prior is not None
        if prior:
            tk_out = out.with_name(f"{out.stem}_tracker{out.suffix or '.png'}")
            try:
                render_tracking(a, prior, tk_out, when=when, replay=replay)
                sheets.append(tk_out)
                print(f"      tracker   -> {tk_out}"
                      + ("  (seeded replay)" if replay else
                         f"  (vs {prior['asof']})"))
            except Exception as exc:
                a.warnings.append(f"tracker render failed: {exc}")
                print(f"      tracker failed: {exc}")
        else:
            print("      tracker   : skipped (not enough history to seed a reference)")

    if not args.no_track and has_fc:
        save_snapshot(a, make_snapshot(a))

    dump_json(a, out.with_suffix(".json"))

    print(f"\n{a.name} ({a.ticker})")
    print(f"  last close : {a.metrics.get('last_price')}")
    print(f"  composite  : {a.composite}/100  ->  {a.rating}  (confidence {a.confidence:.0%})")
    print(f"  scores     : " + ", ".join(f"{k}={v}" for k, v in a.scores.items()))
    if a.peers.get("count"):
        print(f"  peers      : {a.peers['count']} names, PE {a.peers['pe_median']:.1f}, "
              f"PB {a.peers['pb_median']:.2f}, EV/EBITDA {a.peers['ev_median']:.1f}")
    if has_fc:
        st = a.sim["stats"]
        print(f"  forecast   : p10 {st['p10']:.1f} / p50 {st['p50']:.1f} / p90 {st['p90']:.1f}  "
              f"P(up) {st['p_up'] * 100:.0f}%")
    print(f"  images     : " + ", ".join(p.name for p in sheets))
    print(f"  data       : {out.with_suffix('.json')}")
    print(f"  stamp      : {when:%d %b %Y %H:%M} IST")

    if args.telegram and sheets:
        cap = (f"<b>{a.name} ({a.ticker})</b>\n"
               f"{a.rating} · composite {a.composite}/100 · {money(a.metrics.get('last_price'), a.currency)}\n"
               f"{when:%d %b %Y · %H:%M} IST\n"
               "Educational only — not investment advice.")
        post_telegram(sheets, cap)


if __name__ == "__main__":
    main()
