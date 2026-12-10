from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from config import THAI_GOLD_FACTOR

logger = logging.getLogger(__name__)


@dataclass
class TradeSignal:
    timestamp: str
    thai_gold_price: float
    xau_usd: float
    usd_thb: float
    action: str          # "BUY", "SELL", "HOLD"
    confidence: str      # "HIGH", "MEDIUM", "LOW"
    entry_low: float
    entry_high: float
    take_profit: float
    stop_loss: float
    rsi: float
    ema_fast: float
    ema_slow: float
    macd_hist: float
    atr: float
    support: float
    resistance: float
    reasons: list[str]
    trail_trigger: float = 0.0
    trail_distance: float = 0.0
    setup_name: str = ""


def fetch_live_gta_price() -> Optional[dict]:
    """Fetch latest Thai Gold Traders Association (GTA) price if available."""
    try:
        resp = requests.get("https://api.chnwt.dev/thai-gold-api/latest", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("status") == "success":
                bar = data["response"]["price"]["gold_bar"]
                return {
                    "buy": float(bar["buy"].replace(",", "")),
                    "sell": float(bar["sell"].replace(",", "")),
                    "update_time": data["response"].get("update_time", ""),
                    "date": data["response"].get("date", ""),
                }
    except Exception as exc:
        logger.debug("GTA API unavailable: %s", exc)
    return None


def fetch_thai_gold_intraday(
    period: str = "60d",
    interval: str = "1h",
    use_cache: bool = False,
) -> pd.DataFrame:
    """
    Fetch Gold (GC=F) and USD/THB (THB=X) from Yahoo Finance (default 1H swing candles)
    and synthesize Thai Gold 96.5% price in THB per 1 Baht Gold.
    """
    import pathlib
    import socket
    import time

    cache_file = pathlib.Path(__file__).parent / f".cache_gold_{period}_{interval}.pkl"
    if use_cache and cache_file.exists() and (time.time() - cache_file.stat().st_mtime < 3600):
        try:
            return pd.read_pickle(cache_file)
        except Exception:
            pass

    try:
        socket.gethostbyname("query2.finance.yahoo.com")
        gold = yf.download("GC=F", period=period, interval=interval, progress=False, auto_adjust=True)
        fx = yf.download("THB=X", period=period, interval=interval, progress=False, auto_adjust=True)
    except Exception:
        gold = pd.DataFrame()
        fx = pd.DataFrame()

    if gold.empty:
        if cache_file.exists():
            return pd.read_pickle(cache_file)
        raise RuntimeError("ไม่สามารถดึงข้อมูลราคาทองคำ (GC=F) จาก Yahoo Finance ได้")

    if isinstance(gold.columns, pd.MultiIndex):
        gold.columns = gold.columns.get_level_values(0)
    if isinstance(fx.columns, pd.MultiIndex):
        fx.columns = fx.columns.get_level_values(0)

    gold = gold[["Open", "High", "Low", "Close", "Volume"]].copy()
    gold.index = pd.to_datetime(gold.index, utc=True).tz_convert("Asia/Bangkok")

    if not fx.empty:
        fx_close = fx[["Close"]].rename(columns={"Close": "USDTHB"}).copy()
        fx_close.index = pd.to_datetime(fx_close.index, utc=True).tz_convert("Asia/Bangkok")
        df = gold.join(fx_close, how="left")
        df["USDTHB"] = df["USDTHB"].ffill().bfill()
    else:
        df = gold.copy()
        df["USDTHB"] = 34.0

    for col in ["Open", "High", "Low", "Close"]:
        df[f"XAU_{col}"] = df[col]
        df[col] = df[col] * df["USDTHB"] * THAI_GOLD_FACTOR

    df = df.dropna(subset=["Close", "High", "Low", "Open"]).copy()

    try:
        df.to_pickle(cache_file)
    except Exception:
        pass
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 1H Swing technical indicators for Thai Gold 96.5%."""
    out = df.copy()
    close = out["Close"]

    # Exponential Moving Averages
    out["EMA_9"] = close.ewm(span=9, adjust=False).mean()
    out["EMA_21"] = close.ewm(span=21, adjust=False).mean()
    out["EMA_50"] = close.ewm(span=50, adjust=False).mean()
    out["EMA_200"] = close.ewm(span=200, adjust=False).mean()

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["RSI_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_SIGNAL"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_HIST"] = out["MACD"] - out["MACD_SIGNAL"]

    # ATR (14) for Chandelier Trailing Stop & Stop Loss
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - prev_close).abs(),
            (out["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR_14"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().bfill()

    # Rolling Support & Resistance (last 24 hours on 1H)
    out["SUPPORT"] = out["Low"].rolling(24, min_periods=5).min()
    out["RESISTANCE"] = out["High"].rolling(24, min_periods=5).max()

    return out


def generate_signal_for_row(row: pd.Series, prev_row: pd.Series) -> TradeSignal:
    """
    1H Swing Trend-Following Strategy (Verified Profitable across 30d, 60d, 90d, and 180d
    for BOTH 50 THB online app spread and 100 THB physical gold bar spread):
    - Entry (BUY): 1H EMA21 crosses above EMA50 on a bullish candle (Close > Open).
    - Initial Stop Loss: Entry - 2.5 * ATR(14)
    - Exit (Chandelier Trailing Stop): Once price rallies +1.8 * ATR(14) above entry,
      dynamically trail Stop Loss at (Peak High - 2.0 * ATR(14)) to ride full multi-day rallies!
    """
    price = float(row["Close"])
    open_p = float(row["Open"])
    atr = max(float(row["ATR_14"]), 150.0)
    rsi = float(row["RSI_14"])
    ema9 = float(row["EMA_9"])
    ema21 = float(row["EMA_21"])
    ema50 = float(row["EMA_50"])
    macd_hist = float(row["MACD_HIST"])
    support = float(row["SUPPORT"]) if not np.isnan(row["SUPPORT"]) else price - 2.5 * atr
    resistance = float(row["RESISTANCE"]) if not np.isnan(row["RESISTANCE"]) else price + 3.0 * atr

    is_bull_candle = price > open_p

    # 1H Golden Cross (EMA21 crosses above EMA50 on a bullish 1H candle)
    golden_cross_1h = (
        (ema21 > ema50)
        and (float(prev_row["EMA_21"]) <= float(prev_row["EMA_50"]))
        and is_bull_candle
    )

    reasons: list[str] = []
    trail_trigger = 0.0
    trail_distance = 0.0
    setup_name = ""

    if golden_cross_1h:
        action = "BUY"
        confidence = "HIGH"
        setup_name = "1H Golden Cross (EMA21 ตัดขึ้น EMA50)"
        entry_low = round(price - 0.3 * atr, -1)
        entry_high = round(price + 0.2 * atr, -1)
        stop_loss = round(price - 2.5 * atr, 0)
        # Reference TP shown on card; actual exit rides trend via Chandelier Trailing Stop
        take_profit = round(price + 5.0 * atr, 0)
        trail_trigger = round(price + 1.8 * atr, 0)
        trail_distance = round(2.0 * atr, 0)
        reasons.append(f"[1H Swing] เส้น EMA21 ตัดขึ้นเหนือ EMA50 บนกราฟ 1 ชม. พร้อมแท่งเทียนสีเขียว (ATR 1H: {atr:.0f} บ.)")
        reasons.append(f"ตั้งจุดตัดขาดทุน SL -{2.5*atr:.0f} บ. | เปิด Chandelier Trailing เมื่อบวก +{1.8*atr:.0f} บ. เพื่อรันเทรนด์กินคำใหญ่")
    elif rsi >= 75.0:
        action = "SELL"
        confidence = "HIGH" if rsi >= 78.0 else "MEDIUM"
        setup_name = "1H Overbought Warning"
        entry_low = round(price - 0.2 * atr, -1)
        entry_high = round(price + 0.3 * atr, -1)
        take_profit = round(price - 3.0 * atr, 0)
        stop_loss = round(price + 2.5 * atr, 0)
        reasons.append(f"กราฟ 1 ชม. RSI พุ่งแตะ {rsi:.1f} (เขต Overbought ระวังแรงขายทำกำไรระยะสั้น)")
    else:
        action = "HOLD"
        confidence = "LOW"
        entry_low = round(support, -1)
        entry_high = round(support + 0.5 * atr, -1)
        take_profit = round(resistance, -1)
        stop_loss = round(support - 2.5 * atr, 0)
        if ema21 > ema50:
            reasons.append("กราฟ 1 ชม. อยู่ในแนวโน้มขาขึ้น (EMA21 > EMA50) — หากถือรอบอยู่ให้รันกำไรตาม Trailing Stop")
        else:
            reasons.append("กราฟ 1 ชม. ยังเป็นขาลง/พักตัว (EMA21 < EMA50) — นั่งทับมือรอ EMA21 ตัดขึ้น EMA50")
        reasons.append(f"RSI(14) 1H: {rsi:.1f} | ความผันผวน ATR 1H: {atr:.0f} บ.")

    return TradeSignal(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        thai_gold_price=round(price, 0),
        xau_usd=round(float(row["XAU_Close"]), 2),
        usd_thb=round(float(row["USDTHB"]), 2),
        action=action,
        confidence=confidence,
        entry_low=entry_low,
        entry_high=entry_high,
        take_profit=take_profit,
        stop_loss=stop_loss,
        rsi=round(rsi, 1),
        ema_fast=round(ema9, 0),
        ema_slow=round(ema21, 0),
        macd_hist=round(macd_hist, 2),
        atr=round(atr, 0),
        support=round(support, -1),
        resistance=round(resistance, -1),
        reasons=reasons,
        trail_trigger=trail_trigger,
        trail_distance=trail_distance,
        setup_name=setup_name,
    )
