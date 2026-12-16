import asyncio
import base64
import html
import io
import json
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import aiohttp
import ccxt
import ccxt.async_support as ccxt_async
import numpy as np
import pandas as pd
from dotenv import load_dotenv

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.exceptions import TelegramRetryAfter
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

# ============================ 1. КОНФІГ ============================
ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

TELEGRAM_TOKEN = (os.getenv("TELEGRAM_TOKEN") or "").strip()
CHAT_ID = int(os.getenv("CHAT_ID") or 0)
ADMIN_IDS = {int(x) for x in (os.getenv("ADMIN_IDS") or "").replace(" ", "").split(",") if x.strip()}

GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
XAI_API_KEY = (os.getenv("XAI_API_KEY") or "").strip()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
XAI_MODEL = os.getenv("XAI_MODEL", "grok-2-vision-latest")

GEMINI_FALLBACKS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
]
GROQ_FALLBACKS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
]
XAI_FALLBACKS = ["grok-2-vision-latest", "grok-2-latest"]

GEMINI_DAILY_LIMIT = 200
GROQ_DAILY_LIMIT = 500
XAI_DAILY_LIMIT = 100

TIMEZONE = "Europe/Kyiv"
TZ = ZoneInfo(TIMEZONE)

TOP_N = 40
BINGX_TOP_N = 20
MIN_QUOTE_VOLUME = 20_000_000.0
AI_PER_HOUR = 2

TOKEN = TELEGRAM_TOKEN
KEYS = {"gemini": GEMINI_API_KEY, "groq": GROQ_API_KEY, "grok": XAI_API_KEY}
MODELS = {"gemini": GEMINI_MODEL, "groq": GROQ_MODEL, "grok": XAI_MODEL}
FALLBACKS = {"gemini": GEMINI_FALLBACKS, "groq": GROQ_FALLBACKS, "grok": XAI_FALLBACKS}
DAILY_LIMIT = {"gemini": GEMINI_DAILY_LIMIT, "groq": GROQ_DAILY_LIMIT, "grok": XAI_DAILY_LIMIT}
MIN_INTERVAL = {"gemini": 7.0, "groq": 30.0, "grok": 3.0}

# --- Топіки ---
# Сильні: OKX -> 2, BingX -> 4
# Скальпи (50/50) і слабкі: усі -> 1161
SCALP_THREAD = 1161

EXCHANGES = {
    "okx": {"label": "OKX", "signals": 2, "results": 2},
    "bingx": {"label": "BingX", "signals": 4, "results": 4},
}

BASE_COINS = ["BTC", "ETH", "SOL", "TON", "DOGE", "XRP", "ADA", "AVAX", "LINK", "DOT",
              "BNB", "SUI", "NEAR", "APT", "ARB", "OP", "LTC", "PEPE", "WIF", "INJ"]

SCAN_SEC = 60
TRACK_SEC = 20
MAX_AI_PER_CYCLE = 2
REANALYZE_SEC = 2700
ENTRY_TTL = 3 * 3600
ACTIVE_TTL = 24 * 3600
WEAK_TTL = 4 * 3600
SCALP_TTL = 45 * 60
SCALP_MIN_RR = 0.7
SCALP_MAX_SL_ATR = 1.0
SCALP_TP_MAX_ATR = 0.8

DAILY_HOUR = 23
MIN_RR_MAIN = 1.5
MIN_RR_TP1 = 0.8
MAX_SL_PCT = 3.5
FEE, SLIP = 0.0005, 0.0002

STRONG_OPEN = ("SELECT 1 FROM signals WHERE ex=? AND symbol=? AND closed IS NULL "
               "AND data NOT LIKE '%\"weak\": true%'")
ANY_OPEN = "SELECT 1 FROM signals WHERE ex=? AND symbol=? AND closed IS NULL"

TF_SEC = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400}
TF_BARS = {"5m": 400, "15m": 900, "30m": 600, "1h": 900, "4h": 700, "1d": 400}
COLS = ["ts", "open", "high", "low", "close", "volume"]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler(ROOT / "bot.log", encoding="utf-8")],
)
log = logging.getLogger("gg")


def safe_error(e: Exception) -> str:
    text = f"{type(e).__name__}: {e}"
    for secret in [TOKEN, *KEYS.values()]:
        if secret:
            text = text.replace(secret, "***")
    return text[:300]


# ============================ 2. БАЗА ДАНИХ ============================
class DB:
    def __init__(self, path):
        self.c = sqlite3.connect(path)
        self.c.row_factory = sqlite3.Row
        self.c.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS signals(
          id INTEGER PRIMARY KEY, created REAL, ex TEXT, symbol TEXT, side TEXT, kind TEXT,
          setup TEXT, status TEXT, entry_lo REAL, entry_hi REAL, sl REAL, tps TEXT, score INTEGER,
          data TEXT, entry_ts INTEGER, fill REAL, hits INTEGER DEFAULT 0, next_ts INTEGER,
          closed REAL, r REAL, threat INTEGER DEFAULT 0, threat_check REAL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE IF NOT EXISTS watch(coin TEXT PRIMARY KEY);
        """)

    def q(self, sql, *args):
        with self.c:
            return self.c.execute(sql, args).fetchall()

    def add(self, **row):
        with self.c:
            cur = self.c.execute(
                f"INSERT INTO signals({','.join(row)}) VALUES({','.join('?' * len(row))})",
                tuple(row.values()))
        return cur.lastrowid

    def save(self, sid, **row):
        self.q(f"UPDATE signals SET {','.join(k + '=?' for k in row)} WHERE id=?", *row.values(), sid)

    def get(self, key, default=""):
        rows = self.q("SELECT v FROM meta WHERE k=?", key)
        return rows[0]["v"] if rows else default

    def set(self, key, value):
        self.q("INSERT OR REPLACE INTO meta VALUES(?,?)", key, str(value))


# ============================ 3. РИНКОВІ ДАНІ ============================
class Market:
    def __init__(self, ex_id):
        self.id = ex_id
        opts = {"enableRateLimit": True, "timeout": 20000,
                "options": {"defaultType": "swap"}}
        if ex_id == "bingx":
            opts["rateLimit"] = 2000  # 1 запит / 2 сек
        self.ex = getattr(ccxt_async, ex_id)(opts)
        self.cache = {}
        self.sem = asyncio.Semaphore(1)
        self.cooldown_until = 0.0
        self.symbols, self.volumes, self.symbols_at = [], {}, 0
        # Жорсткий ліміт для BingX: 1 запит / 2 сек
        self.min_gap = 2.0 if ex_id == "bingx" else 0.0
        self._gate_lock = asyncio.Lock()
        self._last_call = 0.0

    async def _gate(self):
        """Гарантує, що між запитами >= min_gap секунд (для BingX)."""
        if self.min_gap <= 0:
            return
        async with self._gate_lock:
            wait = self.min_gap - (time.time() - self._last_call)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.time()

    def _backoff(self, attempt, err):
        headers = {str(k).lower(): v for k, v in (self.ex.last_response_headers or {}).items()}
        retry_after = headers.get("retry-after")
        try:
            wait = float(retry_after) if retry_after else 4.0 * (attempt + 1)
        except ValueError:
            wait = 4.0 * (attempt + 1)
        if self.id == "bingx":
            wait = max(wait, 6.0 * (attempt + 1))
        self.cooldown_until = max(self.cooldown_until, time.time() + wait)
        rl_headers = {k: v for k, v in headers.items() if "retry" in k or "limit" in k or "reset" in k}
        log.warning("%s пауза %.1f с (%s) · headers=%s", self.id, wait, safe_error(err), rl_headers or "немає")
        return wait

    async def call(self, fn, *args):
        for attempt in range(4):
            wait_cd = self.cooldown_until - time.time()
            if wait_cd > 0:
                await asyncio.sleep(wait_cd)
            await self._gate()
            try:
                async with self.sem:
                    return await fn(*args)
            except (ccxt.NetworkError, ccxt.RateLimitExceeded, ccxt.DDoSProtection) as e:
                if attempt == 3:
                    raise
                await asyncio.sleep(self._backoff(attempt, e))
            except ccxt.OperationFailed as e:
                msg = str(e).lower()
                if attempt == 3 or ("100410" not in msg and "too many requests" not in msg):
                    raise
                await asyncio.sleep(self._backoff(attempt, e))

    async def history(self, symbol, tf, since_ms):
        step, rows, cursor = TF_SEC[tf] * 1000, [], int(since_ms)
        limit = 1000 if self.id == "bingx" else 100
        for _ in range(40):
            batch = await self.call(self.ex.fetch_ohlcv, symbol, tf, cursor, limit)
            batch = [b for b in (batch or []) if b[0] >= cursor]
            if not batch:
                break
            rows += batch
            cursor = batch[-1][0] + step
            if cursor > time.time() * 1000:
                break
        return rows

    async def candles(self, symbol, tf, closed_only=False):
        step, n = TF_SEC[tf] * 1000, TF_BARS[tf]
        old = self.cache.get((symbol, tf))
        now_ms = time.time() * 1000
        cur_bar_ms = (int(now_ms) // step) * step
        if closed_only and old and old[-1][0] >= cur_bar_ms:
            data = old
        else:
            since = old[-1][0] if old else now_ms - (n + 2) * step
            rows = await self.history(symbol, tf, since)
            if not rows and not old:
                rows = await self.call(self.ex.fetch_ohlcv, symbol, tf, None, 300)
            merged = {r[0]: r for r in (old or []) + (rows or [])}
            data = [merged[k] for k in sorted(merged)][-n:]
        if not data:
            return None, None
        self.cache[(symbol, tf)] = data
        price = float(data[-1][4])
        df = pd.DataFrame(data, columns=COLS).astype(float)
        df = df[df.ts + step <= now_ms].reset_index(drop=True)
        if len(df) < 60:
            return None, price
        gaps = int((df.ts.diff().tail(200) > step).sum())
        df = indicators(df, tf)
        df.attrs["quality"] = 5 if len(df) >= 500 and not gaps else 3 if len(df) >= 210 and gaps < 3 else 1
        return df, price

    async def refresh_symbols(self, watch):
        if time.time() - self.symbols_at < 3600 and self.symbols:
            return
        await self.call(self.ex.load_markets)
        tickers = await self.call(self.ex.fetch_tickers)
        vols = {}
        for s, t in tickers.items():
            m = self.ex.markets.get(s, {})
            if m.get("swap") and m.get("linear") and m.get("quote") == "USDT" and m.get("active") is not False:
                vols[s] = float(t.get("quoteVolume") or (t.get("baseVolume") or 0) * (t.get("last") or 0))
        top_n = BINGX_TOP_N if self.id == "bingx" else TOP_N
        top = sorted((s for s in vols if vols[s] >= MIN_QUOTE_VOLUME), key=vols.get, reverse=True)[:top_n]
        extra = [f"{c}/USDT:USDT" for c in BASE_COINS + watch]
        self.symbols = list(dict.fromkeys(top + [s for s in extra if s in vols]))
        self.volumes, self.symbols_at = vols, time.time()


# ============================ 4. ІНДИКАТОРИ ============================
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rma(s, n=14):
    return s.ewm(alpha=1 / n, adjust=False).mean()


def indicators(df, tf):
    c, h, l, v = df.close, df.high, df.low, df.volume
    for n in (9, 21, 50, 100, 200):
        df[f"ema{n}"] = ema(c, n)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = rma(tr)
    d = c.diff()
    df["rsi"] = 100 - 100 / (1 + rma(d.clip(lower=0)) / rma(-d.clip(upper=0)).replace(0, 1e-12))
    up, down = h.diff(), -l.diff()
    pdi = 100 * rma(up.where((up > down) & (up > 0), 0.0)) / df.atr.replace(0, 1e-12)
    mdi = 100 * rma(down.where((down > up) & (down > 0), 0.0)) / df.atr.replace(0, 1e-12)
    df["adx"] = rma(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, 1e-12))
    macd = ema(c, 12) - ema(c, 26)
    df["macd_hist"] = macd - ema(macd, 9)
    rmin, rmax = df.rsi.rolling(14).min(), df.rsi.rolling(14).max()
    df["stoch_rsi"] = ((df.rsi - rmin) / (rmax - rmin).replace(0, 1e-12) * 100).rolling(3).mean()
    tp = (h + l + c) / 3
    mad = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    df["cci"] = (tp - tp.rolling(20).mean()) / (0.015 * mad.replace(0, 1e-12))
    df["roc"] = c.pct_change(10) * 100
    df["obv"] = (np.sign(d).fillna(0) * v).cumsum()
    df["rvol"] = v / v.rolling(20).mean().shift().replace(0, 1e-12)
    mid, std = c.rolling(20).mean(), c.rolling(20).std()
    df["bb_up"], df["bb_lo"] = mid + 2 * std, mid - 2 * std
    df["hvol"] = np.log(c / c.shift()).rolling(30).std() * 100
    if TF_SEC[tf] <= 3600:
        day = (df.ts // 86_400_000).astype(int)
        df["vwap"] = (tp * v).groupby(day).cumsum() / v.groupby(day).cumsum().replace(0, np.nan)
    else:
        df["vwap"] = np.nan
    atr10 = rma(tr, 10).to_numpy()
    hl2, close = ((h + l) / 2).to_numpy(), c.to_numpy()
    upper, lower = hl2 + 3 * atr10, hl2 - 3 * atr10
    direction = np.ones(len(df))
    for i in range(1, len(df)):
        if close[i - 1] <= upper[i - 1]:
            upper[i] = min(upper[i], upper[i - 1])
        if close[i - 1] >= lower[i - 1]:
            lower[i] = max(lower[i], lower[i - 1])
        direction[i] = 1 if close[i] > upper[i - 1] else -1 if close[i] < lower[i - 1] else direction[i - 1]
    df["supertrend"] = direction
    return df


# ============================ 5. СТРУКТУРА РИНКУ ============================
def structure(df, k=3):
    d = df.tail(300).reset_index(drop=True)
    h, l, c, a = d.high.to_numpy(), d.low.to_numpy(), d.close.to_numpy(), d.atr.to_numpy()
    n = len(d)
    swings, events, sweeps = [], [], []
    last = {"H": None, "L": None}
    broken = {"H": True, "L": True}
    trend = 0
    for j in range(n):
        i = j - k
        if i >= k:
            for kind, arr, sign in (("H", h, 1), ("L", l, -1)):
                win = arr[i - k:i + k + 1] * sign
                if win[k] > win[:k].max() and win[k] >= win[k + 1:].max():
                    prev = last[kind]
                    label = kind
                    if prev:
                        label = ("HH" if arr[i] > prev[1] else "LH") if kind == "H" else (
                            "HL" if arr[i] > prev[1] else "LL")
                    last[kind], broken[kind] = (i, float(arr[i])), False
                    swings.append((i, float(arr[i]), kind, label))
        for kind, s, wick in (("H", 1, h), ("L", -1, l)):
            if broken[kind] or not last[kind]:
                continue
            level = last[kind][1]
            if (c[j] - level) * s > 0.1 * a[j]:
                events.append((j, "CHoCH" if trend == -s else "BOS", s, level))
                trend, broken[kind] = s, True
            elif (wick[j] - level) * s > 0.1 * a[j] and (c[j] - level) * s < 0:
                sweeps.append((j, -s, level))
    atr = float(a[-1]) if not np.isnan(a[-1]) else 0.0
    if atr <= 0:
        atr = float(np.nanmean(a)) or 1e-9
    highs = [x for x in swings if x[2] == "H"]
    lows = [x for x in swings if x[2] == "L"]
    bias = 0
    if highs and lows:
        pair = (highs[-1][3], lows[-1][3])
        bias = 1 if pair == ("HH", "HL") else -1 if pair == ("LH", "LL") else 0
    if events and events[-1][0] >= n - 8:
        bias = events[-1][2]

    retest = None
    if events and n - 12 <= events[-1][0] < n - 1:
        j, _, s, level = events[-1]
        extreme = l[-1] if s == 1 else h[-1]
        if abs(extreme - level) <= 0.3 * atr and (c[-1] - level) * s > 0:
            retest = (s, level)

    fvg = []
    for i in range(max(2, n - 80), n):
        for s, bottom, top in ((1, h[i - 2], l[i]), (-1, h[i], l[i - 2])):
            if top - bottom < 0.2 * a[i]:
                continue
            after = l[i + 1:] if s == 1 else h[i + 1:]
            fill = 0.0
            if len(after):
                depth = top - after.min() if s == 1 else after.max() - bottom
                fill = float(np.clip(depth / (top - bottom), 0, 1))
            if fill < 1:
                fvg.append({"dir": s, "lo": float(bottom), "hi": float(top), "filled": round(fill * 100)})

    def equal(points):
        out = []
        for x, y in zip(points[-8:], points[-7:]):
            if abs(x[1] - y[1]) <= 0.15 * atr:
                out.append((x[1] + y[1]) / 2)
        return out[-2:]

    clusters = []
    for price in sorted(x[1] for x in swings[-30:]):
        if clusters and price - np.mean(clusters[-1]) <= 0.4 * atr:
            clusters[-1].append(price)
        else:
            clusters.append([price])

    return {"bias": bias, "swings": swings[-10:], "n": n,
            "events": [e for e in events if e[0] >= n - 12][-3:],
            "sweeps": [e for e in sweeps if e[0] >= n - 4][-2:],
            "retest": retest, "fvg": fvg[-4:], "eqh": equal(highs), "eql": equal(lows),
            "sr": [(float(np.mean(x)), len(x)) for x in clusters]}


NAMES = {1: "Bullish", -1: "Bearish", 0: "Neutral"}


def poc(df, bins=40):
    d = df.tail(200)
    hist, edges = np.histogram((d.high + d.low + d.close) / 3, bins=bins, weights=d.volume)
    i = int(hist.argmax())
    return float((edges[i] + edges[i + 1]) / 2)


def level_table(frames, structs, price):
    atr = float(frames["15m"].atr.iloc[-1])
    if np.isnan(atr) or atr <= 0:
        atr = float(frames["15m"].atr.dropna().iloc[-1]) if frames["15m"].atr.notna().any() else 1e-9
    raw = []
    for tf, weight in (("4h", 4), ("1h", 3), ("15m", 2)):
        if tf not in structs:
            continue
        s, row = structs[tf], frames[tf].iloc[-1]
        raw += [(p, f"{tf} S/R x{t}", weight + t) for p, t in s["sr"]]
        raw += [(p, f"{tf} equal highs", weight + 2) for p in s["eqh"]]
        raw += [(p, f"{tf} equal lows", weight + 2) for p in s["eql"]]
        raw += [((g["lo"] + g["hi"]) / 2, f"{tf} FVG", weight) for g in s["fvg"]]
        raw += [(float(row[e]), f"{tf} {e.upper()}", weight) for e in ("ema21", "ema50", "ema200")
                if not np.isnan(row[e])]
    last = frames["15m"].iloc[-1]
    if not np.isnan(last.vwap):
        raw.append((float(last.vwap), "VWAP", 3))
    raw.append((poc(frames["15m"]), "15m Volume POC", 3))
    if "1d" in frames:
        day = frames["1d"].iloc[-1]
        raw += [(float(day.high), "previous day high", 6), (float(day.low), "previous day low", 6)]

    merged = []
    for p, src, w in sorted(raw):
        if np.isnan(p) or abs(p - price) > 15 * atr:
            continue
        if merged and p - merged[-1][0] <= 0.25 * atr:
            if w > merged[-1][2]:
                merged[-1] = (p, src, w)
        else:
            merged.append((p, src, w))
    below = [x for x in merged if x[0] <= price][-14:]
    above = [x for x in merged if x[0] > price][:14]
    return {f"L{i}": {"price": p, "source": src} for i, (p, src, _) in enumerate(below + above, 1)}


# ============================ 6. ГРАФІКИ ============================
def render(df, st, title, plan=None):
    d = df.tail(120).reset_index(drop=True)
    offset = st["n"] - len(d)
    n = len(d)
    fig = Figure(figsize=(12, 7.5), dpi=100, facecolor="#0f1419")
    ax, vx = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [4, 1]})
    up, dn = "#26a69a", "#ef5350"
    for axis in (ax, vx):
        axis.set_facecolor("#0f1419")
        axis.tick_params(colors="#d1d4dc")
        axis.grid(color="#1f2630", lw=0.5)
    colors = np.where(d.close >= d.open, up, dn)
    ax.vlines(d.index, d.low, d.high, colors=colors, lw=0.8)
    ax.bar(d.index, (d.close - d.open).abs(), bottom=d[["open", "close"]].min(axis=1), color=colors, width=0.65)
    vx.bar(d.index, d.volume, color=colors, width=0.65)
    for col, color in (("ema9", "#ffffff"), ("ema21", "#ab47bc"), ("ema50", "#ffb74d"),
                       ("ema100", "#8d6e63"), ("ema200", "#64b5f6"), ("vwap", "#ffee58")):
        if d[col].notna().any():
            ax.plot(d.index, d[col], color=color, lw=0.9, label=col.upper())
    ax.plot(d.index, d.bb_up, color="#607d8b", lw=0.7, ls=":", label="BB")
    ax.plot(d.index, d.bb_lo, color="#607d8b", lw=0.7, ls=":")
    lo, hi = d.low.min(), d.high.max()
    pad = (hi - lo) * 0.15
    near = lambda p: lo - pad <= p <= hi + pad
    atr_last = float(d.atr.iloc[-1]) if not np.isnan(d.atr.iloc[-1]) else 0.0
    for p, touches in st["sr"]:
        if touches >= 2 and near(p):
            ax.axhline(p, color="#90a4ae", lw=0.6, alpha=0.6)
            ax.text(n + 1, p, f"S/R {p:g}", color="#90a4ae", fontsize=7, va="center")
    for p in st["eqh"] + st["eql"]:
        if near(p) and atr_last > 0:
            ax.axhspan(p - atr_last * 0.1, p + atr_last * 0.1, color="#ffd54f", alpha=0.12)
            ax.text(1, p, "liquidity", color="#ffd54f", fontsize=7)
    for g in st["fvg"]:
        if near(g["lo"]):
            ax.axhspan(g["lo"], g["hi"], color=up if g["dir"] == 1 else dn, alpha=0.10)
    for i, p, kind, label in st["swings"]:
        if i - offset >= 0:
            ax.annotate(label, (i - offset, p), color="#d1d4dc", fontsize=7, ha="center",
                        xytext=(0, 6 if kind == "H" else -11), textcoords="offset points")
    for j, name, s, level in st["events"]:
        if j - offset >= 0:
            ax.annotate(name, (j - offset, level), color=up if s == 1 else dn, fontsize=8, fontweight="bold")
    if plan:
        ax.axhspan(plan["entry_lo"], plan["entry_hi"], color="#ffffff", alpha=0.18)
        lines = [("SL", plan["sl"], dn)] + [(f"TP{i}", t, up) for i, t in enumerate(plan["tps"], 1)]
        for name, p, color in lines:
            ax.axhline(p, color=color, ls="--", lw=1.1)
            ax.text(n + 1, p, f"{name} {p:g}", color=color, fontsize=8, va="center")
    ax.set_xlim(-1, n + 14)
    ax.set_title(title, color="#d1d4dc", loc="left")
    ax.legend(loc="upper left", fontsize=7, ncol=4, facecolor="#0f1419", labelcolor="#d1d4dc")
    ticks = list(range(0, n, max(n // 7, 1)))
    vx.set_xticks(ticks)
    vx.set_xticklabels([datetime.fromtimestamp(d.ts[i] / 1000, TZ).strftime("%d.%m %H:%M") for i in ticks],
                       fontsize=8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="#0f1419")
    return buf.getvalue()


# ============================ 7. СКАНЕР ============================
def screen(df, st):
    x, n = df.iloc[-1], st["n"]
    hits = []
    for j, name, s, _ in st["events"]:
        if j >= n - 3:
            if name == "BOS" and x.rvol >= 1.2:
                hits.append((s, "BREAKOUT", 3))
            elif name == "CHoCH":
                hits.append((s, "REVERSAL", 3))
    hits += [(s, "SWEEP", 3) for _, s, _ in st["sweeps"]]
    if st["retest"]:
        hits.append((st["retest"][0], "RETEST", 3))
    recent = df.tail(4)
    if ((recent.low <= recent.ema21) & (recent.high >= recent.ema21)).any() and x.adx >= 18:
        if x.close > x.ema21 > x.ema50 > x.ema200 and x.close > x.open:
            hits.append((1, "TREND_PULLBACK", 2))
        if x.close < x.ema21 < x.ema50 < x.ema200 and x.close < x.open:
            hits.append((-1, "TREND_PULLBACK", 2))
    if not hits:
        return None
    side, setup, score = max(hits, key=lambda z: z[2])
    tags = ["BULLISH" if side == 1 else "BEARISH", setup]
    if x.rvol >= 2:
        tags.append("HIGH VOLUME")
    if x.adx >= 25:
        tags.append("TRENDING")
    return {"side": side, "setup": setup, "tags": tags,
            "priority": score + min(float(x.rvol), 3) + (1 if x.adx >= 25 else 0)}


# ============================ 8. ШІ ============================
PROMPT = """You are an independent crypto futures analyst. Signal-only service, no order execution.
Role: {role}
Decide LONG, SHORT or NO_TRADE for {symbol} from the data{images}. NO_TRADE is the right answer
when evidence is weak. The scanner flagged "{setup}" but you are free to disagree with its direction.
Countertrend ideas need stronger confirmation. Do not count correlated indicators as separate evidence.
You may use ONLY level IDs from LEVELS for entry/stop/targets. Never invent prices.
entry_type: MARKET (enter now, entry=null), PULLBACK or RETEST (wait at a level on the better side
of price), BREAKOUT (wait for a level beyond price to break).
stop = level whose loss invalidates the idea. targets = 1 to 3 levels in the trade direction, nearest
first; add a third only if justified. Main target R:R must be at least 1.5.
lean = the side you would pick for a quick scalp if forced, even when direction is NO_TRADE.
Write why, why_not_opposite and risks in Ukrainian, short (max 300 characters each).
Return JSON only:
{{"direction":"LONG|SHORT|NO_TRADE","lean":"LONG|SHORT","confidence":0-100,"entry_type":"MARKET|PULLBACK|BREAKOUT|RETEST",
"entry":"L1 or null","stop":"L1","targets":["L2"],"why":"","why_not_opposite":"","risks":""}}
DATA:
{data}"""

ROLES = {
    "gemini": "visual chart analyst: structure, formations, false breakouts, key levels.",
    "groq": "technical data analyst: check numbers, contradictions, entry/stop/target logic.",
    "grok": "independent reviewer: look for the alternative scenario and hidden risks.",
}


class AI:
    def __init__(self, db):
        self.db, self.session = db, None
        self.locks = {p: asyncio.Lock() for p in KEYS}
        self.last = dict.fromkeys(KEYS, 0.0)
        self.status = {p: "ще не викликався" if KEYS[p] else "немає ключа" for p in KEYS}

    def used(self, p):
        return int(self.db.get(f"ai:{datetime.now(TZ):%Y-%m-%d}:{p}", "0"))

    def available(self):
        return [p for p in KEYS if KEYS[p] and self.used(p) < DAILY_LIMIT[p]]

    def request(self, p, prompt, images, model=None):
        model = model or MODELS[p]
        if p == "gemini":
            parts = [{"inline_data": {"mime_type": "image/png", "data": base64.b64encode(i).decode()}}
                     for i in images]
            return (f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    {"x-goog-api-key": KEYS[p]},
                    {"contents": [{"parts": parts + [{"text": prompt}]}],
                     "generationConfig": {"responseMimeType": "application/json",
                                          "maxOutputTokens": 4096,
                                          "temperature": 0.2,
                                          "thinkingConfig": {"thinkingBudget": 0}}})
        content = prompt
        if p == "grok":
            content = [{"type": "text", "text": prompt}] + [
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64," + base64.b64encode(i).decode()}}
                for i in images]
        body = {"model": model, "messages": [{"role": "user", "content": content}],
                "response_format": {"type": "json_object"}}
        if p == "groq":
            body |= {"max_completion_tokens": 3000}
        url = ("https://api.groq.com/openai/v1/chat/completions" if p == "groq"
               else "https://api.x.ai/v1/chat/completions")
        return url, {"Authorization": f"Bearer {KEYS[p]}"}, body

    async def ask(self, p, prompt, images=()):
        candidates = list(dict.fromkeys(FALLBACKS.get(p, [MODELS[p]])))
        async with self.locks[p]:
            for idx, model in enumerate(candidates):
                if p not in self.available():
                    self.status[p] = "денний ліміт вичерпано"
                    return None
                await asyncio.sleep(max(0, MIN_INTERVAL[p] - (time.time() - self.last[p])))
                self.last[p] = time.time()
                try:
                    url, headers, body = self.request(p, prompt, images, model=model)
                    async with self.session.post(url, headers=headers, json=body,
                                                 timeout=aiohttp.ClientTimeout(total=60)) as r:
                        if r.status != 200:
                            self.status[p] = f"HTTP {r.status}"
                            err_text = await r.text()
                            log.warning("%s (%s) HTTP %s: %s", p, model, r.status, err_text[:200])
                            retry = (r.status in (429, 500, 502, 503) or
                                     (r.status == 400 and "json_validate_failed" in err_text))
                            if retry and idx < len(candidates) - 1:
                                await asyncio.sleep(5)
                                continue
                            return None
                        data = await r.json()
                    self.db.set(f"ai:{datetime.now(TZ):%Y-%m-%d}:{p}", self.used(p) + 1)
                    if p == "gemini":
                        parts = data["candidates"][0]["content"]["parts"]
                        text = "".join(x.get("text", "") for x in parts if not x.get("thought"))
                    else:
                        text = data["choices"][0]["message"]["content"]
                    obj = json.loads(text[text.index("{"):text.rindex("}") + 1])
                    self.status[p] = f"працює ({model})"
                    return obj
                except Exception as e:
                    self.status[p] = type(e).__name__
                    log.warning("%s (%s): %s", p, model, safe_error(e))
        return None


def parse_opinion(raw):
    if not isinstance(raw, dict) or raw.get("direction") not in ("LONG", "SHORT", "NO_TRADE"):
        return None
    try:
        conf = float(raw.get("confidence"))
    except (TypeError, ValueError):
        return None
    if not 0 <= conf <= 100:
        return None
    entry_type = str(raw.get("entry_type", "")).upper()
    if entry_type not in ("MARKET", "PULLBACK", "RETEST", "BREAKOUT"):
        entry_type = "MARKET"
    targets = raw.get("targets") if isinstance(raw.get("targets"), list) else []
    lean = raw["direction"] if raw["direction"] != "NO_TRADE" else raw.get("lean")
    return {"direction": raw["direction"], "confidence": int(conf),
            "lean": lean if lean in ("LONG", "SHORT") else None,
            "entry_type": entry_type, "entry": str(raw.get("entry")),
            "stop": str(raw.get("stop")), "targets": [str(t) for t in targets][:3],
            **{k: str(raw.get(k, ""))[:300] for k in ("why", "why_not_opposite", "risks")}}


# ============================ 9. ENTRY / SL / TP ============================
def build_plan(op, levels, price, atr):
    s = 1 if op["direction"] == "LONG" else -1
    kind = op["entry_type"]
    if kind == "MARKET":
        lo, hi = price - 0.15 * atr, price + 0.15 * atr
    elif kind in ("PULLBACK", "RETEST", "BREAKOUT") and op["entry"] in levels:
        p = levels[op["entry"]]["price"]
        side_of_price = (p - price) * s
        if kind == "BREAKOUT":
            if side_of_price < 0:
                return None, "пробій уже відбувся (запізно)"
            lo, hi = sorted((p + s * 0.05 * atr, p + s * 0.35 * atr))
        else:
            if side_of_price > 0.1 * atr:
                return None, "рівень відкату не з того боку ціни"
            lo, hi = p - 0.15 * atr, p + 0.15 * atr
        if abs(p - price) > 3 * atr:
            return None, "зона входу занадто далеко"
    else:
        return None, "некоректний тип або рівень входу"

    ref = hi if s == 1 else lo
    if op["stop"] not in levels:
        return None, "немає рівня інвалідації"
    sl = levels[op["stop"]]["price"] - s * 0.25 * atr
    edge = lo if s == 1 else hi
    risk = (ref - sl) * s
    if (edge - sl) * s <= 0 or risk < 0.8 * atr:
        return None, "Stop Loss занадто близько або всередині зони"
    if risk > 4 * atr or risk / ref * 100 > MAX_SL_PCT:
        return None, "Stop Loss занадто широкий"

    targets = {}
    for t in op["targets"]:
        if t in levels:
            tp = levels[t]["price"] - s * 0.05 * atr
            if (tp - ref) * s > 0:
                targets[tp] = levels[t]["source"]
    tps = sorted(targets, key=lambda x: x * s)[:3]
    if not tps:
        return None, "немає обґрунтованої цілі"
    rr = [round((t - ref) * s / risk, 2) for t in tps]
    if rr[0] < MIN_RR_TP1 or rr[min(1, len(rr) - 1)] < MIN_RR_MAIN:
        return None, f"слабкий R:R {rr}"
    return {"kind": kind, "entry_lo": lo, "entry_hi": hi, "sl": sl, "tps": tps, "rr": rr,
            "tp_src": [targets[t] for t in tps], "sl_src": levels[op["stop"]]["source"]}, None


# ============================ 10. КОНСЕНСУС І ОЦІНКА ============================
def consensus(opinions, levels, price, atr):
    if not opinions:
        return None, "жодна ШІ-модель не відповіла"
    strong = {o["direction"] for o in opinions.values()
              if o["direction"] != "NO_TRADE" and o["confidence"] >= 55}
    if len(strong) > 1:
        return None, "моделі суперечать: LONG проти SHORT"
    if not strong:
        return None, "немає впевненого напрямку"
    side = strong.pop()
    agree = {p: o for p, o in opinions.items() if o["direction"] == side}
    against = [o for o in opinions.values() if o["direction"] == "NO_TRADE" and o["confidence"] >= 70]
    if against and len(agree) < 2:
        return None, "друга модель впевнено радить NO TRADE"
    reason = ""
    for p, o in sorted(agree.items(), key=lambda kv: -kv[1]["confidence"]):
        plan, reason = build_plan(o, levels, price, atr)
        if plan:
            conf = sum(x["confidence"] for x in agree.values()) / len(agree)
            return {**plan, "side": side, "author": p, "agree": list(agree),
                    "ai_conf": conf, "no_trade": len(opinions) - len(agree),
                    "why": o["why"], "why_not": o["why_not_opposite"], "risks": o["risks"]}, None
    return None, reason


def weak_plan(opinions, levels, price, atr, scalp=False):
    leans = [(o["direction"] != "NO_TRADE", o["confidence"], p, o)
             for p, o in opinions.items() if o["lean"]]
    if not leans:
        return None
    _, conf, author, best = max(leans, key=lambda x: x[:2])
    side = best["lean"]
    s = 1 if side == "LONG" else -1
    lo, hi = price - 0.15 * atr, price + 0.15 * atr
    ref = hi if s == 1 else lo

    if scalp:
        stops = []
        for v in levels.values():
            sl = v["price"] - s * 0.15 * atr
            d = (ref - sl) * s
            if 0.5 * atr <= d <= SCALP_MAX_SL_ATR * atr:
                stops.append((d, sl, v["source"]))
        if not stops:
            sl = ref - s * 0.7 * atr
            stops = [(0.7 * atr, sl, "0.7 ATR")]
        risk, sl, sl_src = min(stops)
        min_gain = max(0.4 * atr, 4 * (FEE + SLIP) * ref)
        targets = []
        for v in levels.values():
            tp = v["price"] - s * 0.05 * atr
            d = (tp - ref) * s
            if min_gain <= d <= SCALP_TP_MAX_ATR * atr:
                targets.append((d, tp, v["source"]))
        if not targets:
            tp = ref + s * 0.6 * atr
            targets = [(0.6 * atr, tp, "0.6 ATR")]
        gain, tp, tp_src = min(targets)
        rr = gain / risk
        if rr < SCALP_MIN_RR:
            return None
        agree = [p for p, o in opinions.items() if o["lean"] == side]
        return {"kind": "MARKET", "entry_lo": lo, "entry_hi": hi, "sl": sl, "tps": [tp],
                "rr": [round(rr, 2)], "tp_src": [tp_src], "sl_src": sl_src, "side": side,
                "author": author, "agree": agree, "ai_conf": conf,
                "no_trade": len(opinions) - len(agree),
                "why": best["why"], "why_not": best["why_not_opposite"],
                "risks": best["risks"], "scalp": True}

    stops = []
    for v in levels.values():
        sl = v["price"] - s * 0.25 * atr
        if 0.8 * atr <= (ref - sl) * s <= 2 * atr:
            stops.append(((ref - sl) * s, sl, v["source"]))
    risk, sl, sl_src = min(stops) if stops else (1.5 * atr, ref - s * 1.5 * atr, "1.5 ATR")
    if risk / ref * 100 > MAX_SL_PCT:
        return None
    min_gain = max(0.6 * atr, 6 * (FEE + SLIP) * ref)
    targets = []
    for v in levels.values():
        tp = v["price"] - s * 0.05 * atr
        if min_gain <= (tp - ref) * s <= 1.5 * atr:
            targets.append(((tp - ref) * s, tp, v["source"]))
    gain, tp, tp_src = min(targets) if targets else (
        max(atr, min_gain), ref + s * max(atr, min_gain), "1 ATR")
    rr = gain / risk
    if rr < MIN_RR_TP1:
        return None
    agree = [p for p, o in opinions.items() if o["lean"] == side]
    return {"kind": "MARKET", "entry_lo": lo, "entry_hi": hi, "sl": sl, "tps": [tp],
            "rr": [round(rr, 2)], "tp_src": [tp_src], "sl_src": sl_src, "side": side,
            "author": author, "agree": agree, "ai_conf": conf,
            "no_trade": len(opinions) - len(agree),
            "why": best["why"], "why_not": best["why_not_opposite"], "risks": best["risks"]}


def quality(plan, frames, structs, btc_bias, cand):
    s = 1 if plan["side"] == "LONG" else -1
    x = frames["15m"].iloc[-1]
    biases = {tf: st["bias"] for tf, st in structs.items()}
    weights = {"30m": 2, "1h": 4, "4h": 3, "1d": 1}
    mtf = sum(w * (1 if biases.get(t) == s else 0.5 if biases.get(t, 0) == 0 else 0)
              for t, w in weights.items()) / sum(weights.values())
    reversal = cand["setup"] in ("REVERSAL", "SWEEP") and cand["side"] == s
    families = [
        (x.ema21 - x.ema50) * s > 0 or x.supertrend == s,
        (x.rsi - 50) * s > 0 or x.macd_hist * s > 0,
        x.adx >= 18]
    parts = {
        "Структура": 15 if biases["15m"] == s else 10 if reversal else 7 if biases["15m"] == 0 else 0,
        "Таймфрейми": round(15 * mtf),
        "Техніка": 5 * sum(bool(f) for f in families),
        "Обсяг": 10 if x.rvol >= 1.5 else 7 if x.rvol >= 1 else 4 if x.rvol >= 0.6 else 0,
        "Вхід": {"PULLBACK": 10, "RETEST": 10, "BREAKOUT": 8, "MARKET": 6}[plan["kind"]],
        "R:R": min(10, round(4 * plan["rr"][min(1, len(plan["rr"]) - 1)])),
        "ШІ": max(0, round(15 * plan["ai_conf"] / 100) - 3 * plan["no_trade"]),
        "BTC": 5 if btc_bias == s else 3 if btc_bias == 0 else 0,
        "Дані": min(frames[t].attrs["quality"] for t in ("15m", "1h")),
    }
    total = sum(parts.values())
    counter = biases.get("1h") == -s and biases.get("4h") == -s
    if parts["Обсяг"] == 0:
        return 0, parts, "замало обсягу", counter
    if parts["Дані"] < 3:
        return 0, parts, "неякісні дані", counter
    if counter and len(plan["agree"]) < 2 and plan["ai_conf"] < 75:
        return 0, parts, "контртренд без сильного підтвердження", counter
    if plan["rr"][0] < MIN_RR_TP1 and not plan.get("scalp"):
        return 0, parts, f"R:R TP1 {plan['rr'][0]} нижче мінімуму", counter
    return total, parts, None, counter


# ============================ 11. СУПРОВІД СИГНАЛІВ ============================
def result_r(sig, tps, hits, exit_price):
    s = 1 if sig["side"] == "LONG" else -1
    fill, risk = sig["fill"], abs(sig["fill"] - sig["sl"])
    gross = sum((t - fill) * s for t in tps[:hits]) + (len(tps) - hits) * (exit_price - fill) * s
    return round(gross / len(tps) / risk - 2 * (FEE + SLIP) * fill / risk, 3)


def advance(sig, candles):
    events = []
    s = 1 if sig["side"] == "LONG" else -1
    tps = json.loads(sig["tps"])
    d = json.loads(sig.get("data") or "{}")
    ttl = (SCALP_TTL if d.get("scalp")
           else WEAK_TTL if d.get("weak")
           else ACTIVE_TTL)

    def close(status, ts, r=None):
        sig.update(status=status, closed=ts / 1000, r=r)
        events.append(status)

    for ts, o, h, l, c, *_ in candles:
        if sig["closed"]:
            break
        sig["next_ts"] = int(ts) + 60_000
        worst, best = (l, h) if s == 1 else (h, l)
        if sig["entry_ts"] is None:
            if ts / 1000 - sig["created"] > ENTRY_TTL:
                close("EXPIRED", ts)
                continue
            if sig["kind"] == "BREAKOUT":
                trigger = sig["entry_lo"] if s == 1 else sig["entry_hi"]
                limit = sig["entry_hi"] if s == 1 else sig["entry_lo"]
                if (worst - sig["sl"]) * s <= 0:
                    close("INVALIDATED", ts)
                elif (c - trigger) * s >= 0 and (c - limit) * s <= 0:
                    sig.update(entry_ts=int(ts), fill=c, status="ACTIVE")
                    events.append("ENTRY")
                continue
            edge = sig["entry_hi"] if s == 1 else sig["entry_lo"]
            if (o - sig["sl"]) * s <= 0:
                close("INVALIDATED", ts)
            elif (worst - edge) * s <= 0:
                sig.update(entry_ts=int(ts), fill=min(o, edge) if s == 1 else max(o, edge),
                           status="ACTIVE")
                events.append("ENTRY")
                if (worst - sig["sl"]) * s <= 0:
                    close("SL", ts, result_r(sig, tps, 0, sig["sl"]))
            elif (best - tps[0]) * s >= 0:
                close("INVALIDATED", ts)
            continue
        if (ts - sig["entry_ts"]) / 1000 > ttl:
            close("EXPIRED", ts, result_r(sig, tps, sig["hits"], o))
            continue
        stopped = (worst - sig["sl"]) * s <= 0
        reached = sig["hits"] < len(tps) and (best - tps[sig["hits"]]) * s >= 0
        if stopped and reached:
            close("AMBIGUOUS", ts)
        elif stopped:
            close("SL", ts, result_r(sig, tps, sig["hits"], sig["sl"]))
        else:
            while sig["hits"] < len(tps) and (best - tps[sig["hits"]]) * s >= 0:
                sig["hits"] += 1
                sig["status"] = f"TP{sig['hits']}"
                events.append(sig["status"])
            if sig["hits"] == len(tps):
                sig.update(closed=ts / 1000, r=result_r(sig, tps, sig["hits"], tps[-1]))
    return events


def threat_score(df, st1h, sig):
    s = 1 if sig["side"] == "LONG" else -1
    x, p = df.iloc[-1], df.iloc[-2]
    atr = x.atr if not np.isnan(x.atr) else 0.0
    checks = [
        ((x.close - x.ema21) * s < 0 <= (p.close - p.ema21) * s, "ціна перетнула EMA21 проти позиції"),
        ((x.rsi - (50 + 5 * s)) * s < 0 <= (p.rsi - (50 + 5 * s)) * s, f"RSI {x.rsi:.0f} втратив імпульс"),
        ((x.ema21 - df.ema21.iloc[-3]) * s / max(atr, 1e-9) < -0.1, "EMA21 загинається проти позиції"),
        (st1h["bias"] != s, f"1h структура: {NAMES[st1h['bias']]}"),
        ((x.close - x.open) * s < 0 and x.rvol > 1.2, f"свічка проти позиції з обсягом {x.rvol:.1f}x"),
        ((x.close - sig["sl"]) * s < atr, "до SL менше 1 ATR")]
    details = [text for ok, text in checks if ok]
    return len(details), details


# ============================ 12. СТАТИСТИКА ============================
def stats_text(db):
    rows = db.q("SELECT * FROM signals")
    if not rows:
        return "📊 Сигналів ще немає."
    done = [r for r in rows if r["r"] is not None]

    def safe_data(r):
        try:
            return json.loads(r["data"] or "{}")
        except Exception:
            return {}

    def block(items):
        closed = [r for r in items if r["r"] is not None]
        if not closed:
            return f"{len(items)} шт., закритих угод немає"
        wins = sum(r["r"] > 0 for r in closed)
        return (f"{len(items)} шт. · WR {wins / len(closed) * 100:.0f}% · "
                f"сер. {np.mean([r['r'] for r in closed]):+.2f}R ({len(closed)})")

    def group(title, key):
        groups = {}
        for r in rows:
            for k in key(r):
                groups.setdefault(k, []).append(r)
        top = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:8]
        return f"\n<b>{title}</b>\n" + "\n".join(f"{k}: {block(v)}" for k, v in top)

    count = lambda status: sum(r["status"] == status for r in rows)
    text = ("📊 <b>Статистика</b>\n"
            f"Всього: {block(rows)}\n"
            f"TP1+/TP2+/TP3: {sum(r['hits'] >= 1 for r in rows)}/{sum(r['hits'] >= 2 for r in rows)}/"
            f"{sum(r['hits'] >= 3 for r in rows)}\n"
            f"SL {count('SL')} · скасовано {count('INVALIDATED')} · прострочено {count('EXPIRED')} · "
            f"неоднозначні {count('AMBIGUOUS')}\n"
            f"Сума: {sum(r['r'] for r in done):+.2f}R · середній Score {np.mean([r['score'] for r in rows]):.0f}\n")
    text += group("Тип", lambda r: [
        "Скальп" if safe_data(r).get("scalp")
        else "Слабкий" if safe_data(r).get("weak")
        else "Сильний"])
    text += group("LONG / SHORT", lambda r: [r["side"]])
    text += group("Сетапи", lambda r: [r["setup"]])
    text += group("Біржі", lambda r: [r["ex"]])
    text += group("ШІ, що підтримали", lambda r: safe_data(r).get("agree", []))
    text += group("Монети", lambda r: [r["symbol"].split("/")[0]])
    return text[:4000]


# ============================ 13. БОТ ============================
def kb(*rows):
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=t, callback_data=d) for t, d in row] for row in rows])


MENU = kb([("🟢 LONG", "m:long"), ("🔴 SHORT", "m:short")],
          [("⭐ Best", "m:best"), ("🌍 Ринок", "m:market")],
          [("⚡ Скальпи", "m:scalp"), ("🤖 AI", "m:ai")],
          [("👁 Watchlist", "m:watchlist"), ("🗂 Історія", "m:history")])


class App:
    def __init__(self):
        self.db = DB(ROOT / "gg.sqlite3")
        self.ai = AI(self.db)
        self.bot = Bot(TOKEN, default=DefaultBotProperties(parse_mode="HTML"))
        self.markets = {e: Market(e) for e in EXCHANGES}
        self.analyzed, self.scanner, self.btc = {}, {}, {}
        self.auto_calls = []
        self.cycle_at, self.errors = 0.0, 0
        self.chart_lock = asyncio.Lock()
        (ROOT / "charts").mkdir(exist_ok=True)

    # ---------- Telegram ----------
    async def send(self, text, thread=None, markup=None, photo=None, chat=None):
        chat = chat or CHAT_ID
        for _ in range(3):
            try:
                if photo:
                    await self.bot.send_photo(chat, BufferedInputFile(photo, "chart.png"),
                                              caption=text[:1000], message_thread_id=thread,
                                              reply_markup=markup)
                else:
                    await self.bot.send_message(chat, text, message_thread_id=thread,
                                                reply_markup=markup,
                                                disable_web_page_preview=True)
                return True
            except TelegramRetryAfter as e:
                await asyncio.sleep(e.retry_after + 1)
            except Exception as e:
                log.warning("Telegram: %s", safe_error(e))
                await asyncio.sleep(2)
        return False

    # ---------- Аналіз ----------
    async def load(self, market, symbol, tfs):
        frames, structs, price = {}, {}, None
        for tf, (df, p) in zip(tfs, await asyncio.gather(*(market.candles(symbol, t) for t in tfs))):
            price = price or p
            if df is not None:
                frames[tf], structs[tf] = df, structure(df)
        return frames, structs, price

    async def analyze(self, ex_id, symbol, cand=None, forced=False):
        market = self.markets[ex_id]
        frames, structs, price = await self.load(market, symbol,
                                                 ["5m", "15m", "30m", "1h", "4h", "1d"])
        if not {"15m", "1h", "4h"} <= frames.keys():
            return "Недостатньо даних для аналізу."
        if not self.ai.available():
            return "NO TRADE: немає доступної ШІ-моделі (ключі або ліміти)."
        cand = cand or screen(frames["15m"], structs["15m"]) or {
            "side": 0, "setup": "MANUAL", "tags": []}
        atr = float(frames["15m"].atr.iloc[-1])
        if np.isnan(atr) or atr <= 0:
            return "NO TRADE: некоректний ATR."
        levels = level_table(frames, structs, price)
        coin = symbol.split("/")[0]

        data = {"price": price, "btc_context": self.btc.get(ex_id), "timeframes": {}, "LEVELS": levels}
        keys = ["close", "ema9", "ema21", "ema50", "ema100", "ema200", "vwap", "rsi", "stoch_rsi",
                "cci", "roc", "macd_hist", "adx", "supertrend", "rvol", "obv", "atr", "hvol",
                "bb_up", "bb_lo"]
        for tf, df in frames.items():
            st, row = structs[tf], df.iloc[-1]
            data["timeframes"][tf] = {
                "structure": NAMES[st["bias"]],
                "events": [f"{n} {NAMES[s]} {lv:g}" for _, n, s, lv in st["events"]],
                "sweeps": [f"{NAMES[s]} after sweep of {lv:g}" for _, s, lv in st["sweeps"]],
                "swings": [f"{lab} {p:g}" for _, p, _, lab in st["swings"][-4:]],
                "fvg": st["fvg"][-2:],
                "indicators": {k: float(f"{row[k]:.6g}") for k in keys if not np.isnan(row[k])}}
        data["ohlcv_15m"] = frames["15m"][COLS[1:]].tail(30).values.tolist()
        data["ohlcv_1h"] = frames["1h"][COLS[1:]].tail(12).values.tolist()
        payload = json.dumps(data, separators=(",", ":"), default=float)

        images = []
        async with self.chart_lock:
            for tf in ("15m", "1h", "4h"):
                images.append(await asyncio.to_thread(
                    render, frames[tf], structs[tf],
                    f"{coin}/USDT  {EXCHANGES[ex_id]['label']}  {tf}"))

        compact = {**data, "ohlcv_15m": data["ohlcv_15m"][-12:], "ohlcv_1h": [],
                   "timeframes": {tf: {**v, "fvg": v["fvg"][-1:], "indicators": {
                       k: x for k, x in v["indicators"].items()
                       if k in ("close", "ema21", "ema50", "ema200", "vwap", "rsi",
                                "macd_hist", "adx", "rvol", "atr")}}
                       for tf, v in data["timeframes"].items()}}
        small = json.dumps(compact, separators=(",", ":"), default=float)

        providers = self.ai.available()
        prompts = {p: PROMPT.format(role=ROLES[p], symbol=coin, setup=cand["setup"],
                                    data=small if p == "groq" else payload,
                                    images="" if p == "groq" else " and the attached 15m, 1h, 4h charts")
                   for p in providers}
        answers = await asyncio.gather(*(self.ai.ask(p, prompts[p],
                                                     () if p == "groq" else images)
                                         for p in providers))
        opinions = {p: o for p, a in zip(providers, answers) if (o := parse_opinion(a))}
        views = "\n".join(f"{p}: {o['direction']} ({o['confidence']}) {html.escape(o['why'])}"
                          for p, o in opinions.items())

        plan, reason = consensus(opinions, levels, price, atr)
        if plan:
            score, parts, reason, counter = quality(plan, frames, structs,
                                                    self.btc.get(ex_id, {}).get("bias", 0), cand)
            if not reason and score < int(self.db.get("min_score", "70")):
                reason = f"Score {score} нижче порогу"
        weak_reason = None
        scalp = False
        if reason and self.db.get("weak", "1") == "1":
            alt = weak_plan(opinions, levels, price, atr, scalp=True)
            if alt:
                score, parts, _, counter = quality(alt, frames, structs,
                                                   self.btc.get(ex_id, {}).get("bias", 0), cand)
                if parts["Дані"] >= 3:
                    plan, weak_reason, reason = alt, reason, None
                    score = min(score, 69)
                    scalp = True
            if not plan:
                alt = weak_plan(opinions, levels, price, atr, scalp=False)
                if alt:
                    score, parts, _, counter = quality(alt, frames, structs,
                                                       self.btc.get(ex_id, {}).get("bias", 0), cand)
                    if parts["Дані"] >= 3:
                        plan, weak_reason, reason = alt, reason, None
                        score = min(score, 69)
        if reason:
            log.info("NO TRADE %s %s: %s", ex_id, coin, reason)
            return f"⚪ <b>NO TRADE · {coin}</b>\n{reason}\n\n{views}"[:4000]
        open_sql = ANY_OPEN if weak_reason else STRONG_OPEN
        if self.db.q(open_sql, ex_id, symbol):
            return f"По {coin} вже є відкритий сценарій.\n\n{views}"[:4000]
        if self.db.get("paused") == "1" and not forced:
            return "Публікацію зупинено (/resume)."

        _, live = await market.candles(symbol, "5m")
        s = 1 if plan["side"] == "LONG" else -1
        ref = plan["entry_hi"] if s == 1 else plan["entry_lo"]
        if (live - plan["sl"]) * s <= 0 or (live - ref) * s > 0.5 * (plan["tps"][0] - ref) * s:
            return f"⚪ NO TRADE · {coin}: поки тривав аналіз, ціна вже пішла."
        if plan["kind"] == "MARKET" and not plan["entry_lo"] <= live <= plan["entry_hi"]:
            return f"⚪ NO TRADE · {coin}: ціна вийшла із зони входу."

        market_now = plan["kind"] == "MARKET"
        fmt = lambda x: market.ex.price_to_precision(symbol, x)
        for key in ("entry_lo", "entry_hi", "sl"):
            plan[key] = float(fmt(plan[key]))
        plan["tps"] = [float(fmt(t)) for t in plan["tps"]]
        now = time.time()
        info = {**plan, "weak": bool(weak_reason), "weak_reason": weak_reason,
                "scalp": scalp, "parts": parts, "counter": counter,
                "opinions": opinions, "tags": cand["tags"],
                "tf": {t: NAMES[st["bias"]] for t, st in structs.items()}}
        if self.db.q(open_sql, ex_id, symbol):
            return f"По {coin} вже є відкритий сценарій."
        sid = self.db.add(
            created=now, ex=ex_id, symbol=symbol, side=plan["side"], kind=plan["kind"],
            setup=cand["setup"], status="ACTIVE" if market_now else "WAITING",
            entry_lo=plan["entry_lo"], entry_hi=plan["entry_hi"], sl=plan["sl"],
            tps=json.dumps(plan["tps"]), score=score,
            data=json.dumps(info, ensure_ascii=False),
            entry_ts=int(now * 1000) if market_now else None,
            fill=live if market_now else None,
            next_ts=(int(now // 60) + 1) * 60_000)

        async with self.chart_lock:
            for tf in ("15m", "1h", "4h"):
                png = await asyncio.to_thread(render, frames[tf], structs[tf],
                                              f"#{sid} {plan['side']} {coin} {tf}", plan)
                (ROOT / "charts" / f"{sid}_{tf}.png").write_bytes(png)

        # Скальпи і слабкі -> SCALP_THREAD (1161); сильні -> топік біржі
        if weak_reason or scalp:
            thread = SCALP_THREAD
        else:
            thread = EXCHANGES[ex_id]["signals"]
        photo = (ROOT / "charts" / f"{sid}_15m.png").read_bytes()
        mark = " · ⚡ 50/50" if scalp else (" · ⚠️ СЛАБКИЙ" if weak_reason else "")
        await self.send(f"{'🟢' if s == 1 else '🔴'} <b>{plan['side']} {coin}</b> · #{sid}{mark}",
                        thread, photo=photo)
        await self.send(self.card(sid), thread,
                        kb([("🔍 Деталі", f"d:{sid}"), ("📈 Графіки", f"c:{sid}")]))
        return f"✅ Опубліковано сигнал #{sid} {plan['side']} {coin} (топік {thread})"

    def card(self, sid):
        r = self.db.q("SELECT * FROM signals WHERE id=?", sid)[0]
        d = json.loads(r["data"])
        score = r["score"]
        grade = "Exceptional" if score >= 90 else "Strong" if score >= 80 else "Moderate"
        kind = "IMMEDIATE SETUP" if r["kind"] == "MARKET" else f"WAIT FOR ENTRY ({r['kind']})"
        tps = "\n".join(f"TP{i}: <code>{t:g}</code> (1:{rr}) · {src}"
                        for i, (t, rr, src) in enumerate(zip(d["tps"], d["rr"], d["tp_src"]), 1))
        ops = "\n".join(f"{p}: {o['direction']} {o['confidence']}"
                        for p, o in d["opinions"].items())
        weak = d.get("weak")
        scalp = d.get("scalp")
        if scalp:
            title = f"⚡ <b>ШВИДКА УГОДА #{sid}</b> · 50/50"
            grade = "Скальп"
            note = ("⚡ <b>Короткострокова угода 50/50</b>\n"
                    "Ціль — невеликий плюс (0.3–0.8%). Вихід на TP1. "
                    f"Не тримати довше {SCALP_TTL // 60} хв. "
                    "Ризик і прибуток приблизно рівні. "
                    "Ризикуйте сумою, яку готові втратити.\n\n")
        elif weak:
            title = f"⚠️ <b>СЛАБКИЙ СИГНАЛ #{sid}</b>"
            grade = "Слабкий"
            note = (f"❗ Чому слабкий: {html.escape(d['weak_reason'])}\n"
                    "⚡ Швидкий тейк: закрити всю позицію на TP1, SL ставити обов'язково. "
                    f"Тримати не довше {WEAK_TTL // 3600} год. Ризикуйте меншою сумою.\n\n")
        else:
            title = f"🚨 <b>AI MARKET SIGNAL #{sid}</b>"
            note = ""
        return (f"{title}\n"
                f"{r['symbol'].split(':')[0]} · {EXCHANGES[r['ex']]['label']} · <b>{r['side']}</b>\n"
                f"{datetime.fromtimestamp(r['created'], TZ):%d.%m.%Y %H:%M}\n\n{note}"
                f"Entry: <code>{r['entry_lo']:g} – {r['entry_hi']:g}</code>\n"
                f"Stop Loss: <code>{r['sl']:g}</code> · {d['sl_src']}\n{tps}\n\n"
                f"📊 {' | '.join(f'{k}: {v}' for k, v in d['tf'].items())}\n"
                f"{'⚠️ КОНТРТРЕНД' + chr(10) if d['counter'] else ''}"
                f"🤖 {ops}\n⭐ Score: <b>{score}/100</b> ({grade}), це не ймовірність успіху\n\n"
                f"⚠️ Скасування: ціна досягає SL"
                + ("" if r["kind"] == "MARKET" else
                   f"; або вхід не відбувся за {ENTRY_TTL // 3600} год чи ціна пішла до TP1 без входу")
                + f".\n📌 {kind}\n"
                f"<i>Аналітичний сценарій, не фінансова порада.</i>")

    def details(self, sid):
        rows = self.db.q("SELECT * FROM signals WHERE id=?", sid)
        if not rows:
            return "Сигнал не знайдено."
        d = json.loads(rows[0]["data"])
        e = html.escape
        ops = "\n\n".join(f"<b>{p}</b>: {o['direction']} {o['confidence']}\n{e(o['why'])}"
                          for p, o in d["opinions"].items())
        parts = ", ".join(f"{k} {v}" for k, v in d["parts"].items())
        return (f"<b>#{sid}</b> · статус {rows[0]['status']}\n\n"
                f"<b>Чому цей напрямок:</b> {e(d['why'])}\n\n"
                f"<b>Чому не протилежний:</b> {e(d['why_not'])}\n\n"
                f"<b>Ризики:</b> {e(d['risks'])}\n\n"
                f"{ops}\n\n<b>Складові оцінки:</b> {parts}")[:4000]

    # ---------- Цикли ----------
    async def scan_once(self):
        watch = [r["coin"] for r in self.db.q("SELECT coin FROM watch")]
        self.scanner.clear()
        queue = {}
        for ex_id, market in self.markets.items():
            try:
                await market.refresh_symbols(watch)
                _, structs, _ = await self.load(market, "BTC/USDT:USDT", ["15m", "1h", "4h"])
                frame, _ = await market.candles("BTC/USDT:USDT", "15m")
                move = float((frame.close.iloc[-1] - frame.close.iloc[-5]) / frame.atr.iloc[-1])
                self.btc[ex_id] = {
                    "bias": structs["1h"]["bias"],
                    "structure": {t: NAMES[s["bias"]] for t, s in structs.items()},
                    "move_1h_atr": round(move, 2),
                    "volatility": round(float(frame.hvol.iloc[-1]), 3),
                    "strong_move": abs(move) > 2.5,
                    "price": float(frame.close.iloc[-1])}
                if abs(move) > 2.5:
                    self.btc[ex_id]["bias"] = 1 if move > 0 else -1
            except Exception as e:
                self.errors += 1
                log.error("%s: %s", ex_id, safe_error(e))
                continue

            async def one(symbol, market=market, ex_id=ex_id):
                try:
                    df, _ = await market.candles(symbol, "15m", closed_only=True)
                    if df is None or len(df) < 210:
                        return
                    cand = screen(df, structure(df))
                    if cand:
                        cand["candle"] = float(df.ts.iloc[-1])
                        self.scanner[(ex_id, symbol)] = cand
                        age = time.time() - cand["candle"] / 1000 - 900
                        last = self.analyzed.get((ex_id, symbol), (0, 0))
                        busy = self.db.q(STRONG_OPEN, ex_id, symbol)
                        if age < 600 and not busy and last[1] != cand["candle"] and \
                                time.time() - last[0] > REANALYZE_SEC:
                            queue[(ex_id, symbol)] = (cand["priority"], ex_id, symbol, cand)
                except Exception as e:
                    self.errors += 1
                    log.warning("scan %s %s: %s", ex_id, symbol, safe_error(e))

            await asyncio.gather(*(one(s) for s in market.symbols))

        if self.db.get("paused") != "1" and self.ai.available():
            self.auto_calls = [t for t in self.auto_calls if time.time() - t < 3600]
            free = max(0, min(MAX_AI_PER_CYCLE, AI_PER_HOUR - len(self.auto_calls)))
            for _, ex_id, symbol, cand in sorted(queue.values(), key=lambda q: -q[0])[:free]:
                self.auto_calls.append(time.time())
                self.analyzed[(ex_id, symbol)] = (time.time(), cand["candle"])
                try:
                    await self.analyze(ex_id, symbol, cand)
                except Exception as e:
                    self.errors += 1
                    log.exception("analyze %s: %s", symbol, safe_error(e))
        self.cycle_at = time.time()
        log.info("Скан завершено: кандидатів %d", len(self.scanner))

    async def track_one(self, row):
        sig = dict(row)
        market = self.markets[sig["ex"]]
        rows = await market.history(sig["symbol"], "1m", sig["next_ts"])
        closed = [c for c in rows if c[0] + 60_000 <= time.time() * 1000]
        events = advance(sig, closed)
        self.db.save(sig["id"], **{k: sig[k] for k in
                                   ("status", "entry_ts", "fill", "hits", "next_ts", "closed", "r")})
        coin = sig["symbol"].split("/")[0]
        words = {"ENTRY": "📥 Вхід досягнуто, сценарій активний", "SL": "❌ Stop Loss",
                 "INVALIDATED": "🚫 Сценарій скасовано", "EXPIRED": "⏳ Термін дії минув",
                 "AMBIGUOUS": "❔ TP і SL в одній 1m свічці, результат неоднозначний",
                 "TP1": "✅ TP1", "TP2": "✅ TP2", "TP3": "✅ TP3"}
        d = json.loads(sig.get("data") or "{}")
        thread = SCALP_THREAD if (d.get("scalp") or d.get("weak")) else EXCHANGES[sig["ex"]]["results"]
        for event in events:
            r = f"\nРезультат: {sig['r']:+.2f}R" if sig["closed"] and sig["r"] is not None else ""
            await self.send(f"{words[event]}\n#{sig['id']} {sig['side']} {coin}{r}", thread)
        if not sig["closed"] and sig["entry_ts"] and time.time() - sig["threat_check"] >= 900:
            await self.check_threat(sig)

    async def check_threat(self, sig):
        market = self.markets[sig["ex"]]
        frames, structs, price = await self.load(market, sig["symbol"], ["15m", "1h"])
        if len(frames) < 2:
            return
        self.db.save(sig["id"], threat_check=time.time())
        score, details = threat_score(frames["15m"], structs["1h"], sig)
        if score < 3 or score <= sig["threat"]:
            return
        verdict = ""
        for p in [p for p in ("gemini", "groq", "grok") if p in self.ai.available()]:
            raw = await self.ai.ask(p, (
                f"Open {sig['side']} {sig['symbol']}: fill {sig['fill']}, SL {sig['sl']}, "
                f"TPs {sig['tps']}, price {price}. Warning signs: {details}. "
                f"Last 15m OHLCV: {frames['15m'][COLS[1:]].tail(30).values.tolist()}. "
                'How real is the reversal threat? Return JSON only: '
                '{"threat":0-100,"reason":"short, in Ukrainian"}'))
            try:
                threat, reason = int(raw["threat"]), str(raw["reason"])[:300]
            except (TypeError, KeyError, ValueError):
                continue
            if threat < 50:
                return
            verdict = f"\n\n🤖 {p}: загроза {threat}%\n{html.escape(reason)}"
            break
        self.db.save(sig["id"], threat=score)
        pnl = (price - sig["fill"]) / sig["fill"] * 100 * (1 if sig["side"] == "LONG" else -1)
        d = json.loads(sig.get("data") or "{}")
        thread = SCALP_THREAD if (d.get("scalp") or d.get("weak")) else EXCHANGES[sig["ex"]]["results"]
        await self.send(f"⚠️ <b>Загроза позиції #{sig['id']}</b> ({score}/6)\nP&L: {pnl:+.2f}%\n• "
                        + "\n• ".join(details) + verdict + "\n\nРішення про закриття за вами.",
                        thread)

    async def track_loop(self):
        while True:
            for row in self.db.q("SELECT * FROM signals WHERE closed IS NULL"):
                try:
                    await self.track_one(row)
                except Exception as e:
                    self.errors += 1
                    log.warning("track #%s: %s", row["id"], safe_error(e))
            now = datetime.now(TZ)
            if now.hour >= DAILY_HOUR and self.db.get("report_day") != str(now.date()):
                if await self.send("🌙 <b>Щоденний звіт</b>\n" + stats_text(self.db)[:3900],
                                   EXCHANGES["okx"]["results"]):
                    self.db.set("report_day", now.date())
            await asyncio.sleep(TRACK_SEC)

    async def scan_loop(self):
        while True:
            try:
                await self.scan_once()
            except Exception as e:
                self.errors += 1
                log.exception("scan: %s", safe_error(e))
            await asyncio.sleep(SCAN_SEC)

    # ---------- Команди ----------
    def view(self, name):
        if name == "market":
            return "🌍 <b>BTC контекст</b>\n" + ("\n".join(
                f"{EXCHANGES[e]['label']}: {b['price']:g} · "
                + ", ".join(f"{t} {v}" for t, v in b["structure"].items())
                + (" · ⚡ сильний рух" if b["strong_move"] else "")
                for e, b in self.btc.items()) or "Ще немає даних.")
        if name == "scanner":
            groups = {}
            for (ex_id, symbol), c in self.scanner.items():
                for tag in c["tags"]:
                    groups.setdefault(tag, []).append(f"{symbol.split('/')[0]} ({ex_id})")
            return "🔎 <b>Сканер</b>\n" + ("\n".join(
                f"\n<b>{k}</b>: {', '.join(v[:12])}" for k, v in groups.items()) or "Кандидатів немає.")
        if name == "ai":
            return "🤖 <b>AI</b>\n" + "\n".join(
                f"{p} ({MODELS[p]}): {self.ai.status[p]} · {self.ai.used(p)}/{DAILY_LIMIT[p]}"
                for p in KEYS) + "\n\nРучний аналіз: /analysis BTC"
        if name == "watchlist":
            coins = ", ".join(r["coin"] for r in self.db.q("SELECT coin FROM watch")) or "порожньо"
            return f"👁 Watchlist: {coins}\n/watchlist add PEPE\n/watchlist del PEPE"
        if name == "scalp":
            rows = self.db.q("SELECT * FROM signals WHERE closed IS NULL "
                             "AND data LIKE '%\"scalp\": true%' ORDER BY id DESC LIMIT 10")
            return "⚡ <b>Швидкі угоди (50/50)</b>\n" + ("\n".join(
                f"#{r['id']} {r['side']} {r['symbol'].split('/')[0]} · {r['status']} · {r['score']}"
                for r in rows) or "Швидких угод немає.")
        where = {"long": "closed IS NULL AND side='LONG'", "short": "closed IS NULL AND side='SHORT'",
                 "signals": "closed IS NULL", "best": "closed IS NULL", "history": "1"}[name]
        order = "score DESC" if name == "best" else "id DESC"
        rows = self.db.q(f"SELECT * FROM signals WHERE {where} ORDER BY {order} LIMIT 20")
        return f"<b>{name.upper()}</b>\n" + ("\n".join(
            f"#{r['id']} {r['side']} {r['symbol'].split('/')[0]} · {r['status']} · {r['score']}"
            + (f" · {r['r']:+.2f}R" if r["r"] is not None else "") for r in rows) or "Порожньо.")

    def router(self):
        router = Router()
        router.message.filter(F.chat.id == CHAT_ID)
        router.callback_query.filter(F.message.chat.id == CHAT_ID)
        admin = lambda m: not ADMIN_IDS or (m.from_user and m.from_user.id in ADMIN_IDS)

        @router.message(Command("start"))
        async def start(m: Message):
            await m.answer("📡 <b>AI Signal Analyzer</b> (24/7, без автоторгівлі)\n"
                           "/signals /long /short /scalp /scanner /market /analysis /watchlist "
                           "/history /stats /daily /settings /pause /resume /health",
                           reply_markup=MENU)

        @router.message(Command("signals", "long", "short", "scalp", "scanner", "market", "history"))
        async def views(m: Message, command: CommandObject):
            await m.answer(self.view(command.command)[:4000])

        @router.message(Command("stats", "daily"))
        async def stats(m: Message):
            await m.answer(stats_text(self.db))

        @router.message(Command("health"))
        async def health(m: Message):
            ago = f"{time.time() - self.cycle_at:.0f} с тому" if self.cycle_at else "ще не завершено"
            await m.answer(
                f"🩺 <b>Health</b>\n"
                f"Останній скан: {ago}\n"
                f"Помилок: {self.errors}\n"
                f"Кандидатів: {len(self.scanner)}\n"
                f"AI: {', '.join(f'{p}={self.ai.status[p]}' for p in KEYS)}\n"
                f"Ліміти: {', '.join(f'{p}={self.ai.used(p)}/{DAILY_LIMIT[p]}' for p in KEYS)}")

        @router.message(Command("analysis"))
        async def analysis(m: Message, command: CommandObject):
            args = (command.args or "").upper().split()
            if not args:
                return await m.answer(self.view("ai"))
            base = args[0].split("/")[0].split(":")[0]
            if base.endswith("USDT") and len(base) > 4:
                base = base[:-4]
            if not base.isalnum():
                return await m.answer("Некоректна назва монети.")
            symbol = f"{base}/USDT:USDT"
            ex_ids = ([args[1].lower()] if len(args) > 1 and args[1].lower() in self.markets
                      else ["okx", "bingx"])
            await m.answer("⏳ Аналізую…")
            for idx, ex_id in enumerate(ex_ids):
                try:
                    return await m.answer(await self.analyze(ex_id, symbol, forced=True))
                except ccxt.BadSymbol as e:
                    if idx < len(ex_ids) - 1:
                        continue
                    log.warning("analysis: %s", safe_error(e))
                except Exception as e:
                    log.warning("analysis: %s", safe_error(e))
                    break
            await m.answer("Не вдалося виконати аналіз. Перевірте назву монети.")

        @router.message(Command("watchlist"))
        async def watchlist(m: Message, command: CommandObject):
            args = (command.args or "").upper().split()
            if len(args) == 2 and args[0] in ("ADD", "DEL"):
                coin = args[1].split("/")[0].split(":")[0]
                if coin.endswith("USDT") and len(coin) > 4:
                    coin = coin[:-4]
                if coin.isalnum():
                    sql = ("INSERT OR IGNORE INTO watch VALUES(?)" if args[0] == "ADD"
                           else "DELETE FROM watch WHERE coin=?")
                    self.db.q(sql, coin)
                    for market in self.markets.values():
                        market.symbols_at = 0
            await m.answer(self.view("watchlist"))

        @router.message(Command("settings"))
        async def settings(m: Message, command: CommandObject):
            args = (command.args or "").split()
            if len(args) == 2 and args[0] == "score" and args[1].isdigit() and admin(m):
                self.db.set("min_score", max(70, min(95, int(args[1]))))
            if len(args) == 2 and args[0] == "weak" and args[1] in ("on", "off") and admin(m):
                self.db.set("weak", int(args[1] == "on"))
            ago = f"{time.time() - self.cycle_at:.0f} с тому" if self.cycle_at else "ще не завершено"
            await m.answer(f"⚙️ Мін. Score: {self.db.get('min_score', '70')} (/settings score 80)\n"
                           f"Слабкі сигнали: {'так' if self.db.get('weak', '1') == '1' else 'ні'} "
                           "(/settings weak off)\n"
                           f"Пауза: {'так' if self.db.get('paused') == '1' else 'ні'}\n"
                           f"Останній скан: {ago}\nПомилок з запуску: {self.errors}")

        @router.message(Command("pause", "resume"))
        async def pause(m: Message, command: CommandObject):
            if admin(m):
                self.db.set("paused", int(command.command == "pause"))
                await m.answer("⏸ Нові сигнали зупинено, відкриті відстежуються."
                               if command.command == "pause" else "▶️ Роботу відновлено.")

        @router.callback_query()
        async def button(q: CallbackQuery):
            await q.answer()
            kind, _, value = (q.data or "").partition(":")
            thread = q.message.message_thread_id if q.message.is_topic_message else None
            if kind == "m" and value in ("long", "short", "best", "market", "ai",
                                         "watchlist", "history", "scalp"):
                await self.send(self.view(value)[:4000], thread)
            elif kind == "d" and value.isdigit():
                await self.send(self.details(int(value)), thread)
            elif kind == "c" and value.isdigit():
                for tf in ("15m", "1h", "4h"):
                    path = ROOT / "charts" / f"{value}_{tf}.png"
                    if path.exists():
                        await self.send(f"#{value} · {tf}", thread, photo=path.read_bytes())

        return router

    async def run(self):
        dp = Dispatcher()
        dp.include_router(self.router())
        async with aiohttp.ClientSession() as session:
            self.ai.session = session
            tasks = [asyncio.create_task(self.scan_loop()),
                     asyncio.create_task(self.track_loop())]
            try:
                await self.send("🚀 Бот запущено. Режим 24/7, тільки сигнали.",
                                EXCHANGES["okx"]["signals"])
                await dp.start_polling(self.bot)
            finally:
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                for market in self.markets.values():
                    await market.ex.close()
                await self.bot.session.close()


async def main():
    if not TOKEN or not CHAT_ID:
        sys.exit("Заповніть TELEGRAM_TOKEN і CHAT_ID у .env")
    await App().run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass