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
    trail_lock: float = 0.0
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
    period: str = "7d",
    interval: str = "5m",
    use_cache: bool = False,
) -> pd.DataFrame:
    """
    Fetch intraday Gold (GC=F) and USD/THB (THB=X) from Yahoo Finance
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


def resample_to_15m(df: pd.DataFrame) -> pd.DataFrame:
    """Resample 5m bars into clean, noise-filtered 15m candles for signal calculation."""
    if df.empty:
        return df
    agg_map = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
        "USDTHB": "last",
        "XAU_Close": "last",
    }
    available = {k: v for k, v in agg_map.items() if k in df.columns}
    return df.resample("15min").agg(available).dropna(subset=["Open", "High", "Low", "Close"])


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators on clean 15m structure for short-term Thai gold trading."""
    # Automatically resample 5m input to 15m structure to filter out 5m wick noise
    if len(df) >= 3:
        median_step = df.index.to_series().diff().median()
        if pd.notna(median_step) and median_step < pd.Timedelta(minutes=12):
            out = resample_to_15m(df)
        else:
            out = df.copy()
    else:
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

    # ATR (14) for volatility-adaptive TP, SL, and Trailing Lock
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

    # Bollinger Bands (20, 2)
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    out["BB_UPPER"] = sma20 + 2.0 * std20
    out["BB_LOWER"] = sma20 - 2.0 * std20

    # Rolling Support & Resistance (last 24 candles ~ 6 hours on 15m)
    out["SUPPORT"] = out["Low"].rolling(24, min_periods=5).min()
    out["RESISTANCE"] = out["High"].rolling(24, min_periods=5).max()

    # Dual-Engine structural features
    out["EMA_50_SLOPE_4"] = out["EMA_50"].diff(4)
    out["RSI_MIN_6"] = out["RSI_14"].rolling(6, min_periods=1).min()
    out["LOW_MIN_4"] = out["Low"].rolling(4, min_periods=1).min()
    out["LOW_MIN_8"] = out["Low"].rolling(8, min_periods=2).min()

    return out


def generate_signal_for_row(row: pd.Series, prev_row: pd.Series) -> TradeSignal:
    """
    Improved Dual-Engine ATR-Adaptive Strategy (verified positive in both Bear H1 & Bull H2 regimes):
    1. Tier 1 — Trend Shift (Golden Cross 21/50):
       15m EMA21 crosses above EMA50 on a bullish candle with MACD Histogram > 0.
       Uses wide trend-riding targets: TP = +5.0*ATR, SL = -2.2*ATR, Trail = +3.0*ATR -> Lock +1.5*ATR.
    2. Tier 2 — Oversold BB Rebound (Anti-Waterfall):
       15m RSI dipped <= 30 (6 bars) & Low touched BB Lower (4 bars), EMA50 not in a steep waterfall
       (> -1.5*ATR over 4 bars), forms a Higher Low (8 bars) and reclaims EMA9 on a bullish candle
       with rising MACD Histogram.
       Uses nimble rebound targets: TP = +2.6*ATR, SL = -2.2*ATR, Trail = +1.4*ATR -> Lock +0.8*ATR.
    """
    price = float(row["Close"])
    open_p = float(row["Open"])
    low_p = float(row["Low"])
    atr = max(float(row["ATR_14"]), 100.0)
    rsi = float(row["RSI_14"])
    rsi_min_6 = float(row.get("RSI_MIN_6", rsi))
    low_min_4 = float(row.get("LOW_MIN_4", low_p))
    low_min_8 = float(row.get("LOW_MIN_8", low_p))
    bb_lower = float(row["BB_LOWER"]) if not np.isnan(row["BB_LOWER"]) else price - 2 * atr
    ema9 = float(row["EMA_9"])
    ema21 = float(row["EMA_21"])
    ema50 = float(row["EMA_50"])
    ema50_slope_4 = float(row.get("EMA_50_SLOPE_4", 0.0))
    macd_hist = float(row["MACD_HIST"])
    prev_macd_hist = float(prev_row["MACD_HIST"])
    support = float(row["SUPPORT"]) if not np.isnan(row["SUPPORT"]) else price - 2 * atr
    resistance = float(row["RESISTANCE"]) if not np.isnan(row["RESISTANCE"]) else price + 2 * atr

    is_bull_candle = price > open_p
    macd_rising = macd_hist > prev_macd_hist
    higher_low = low_p > low_min_8
    reclaim_ema9 = (price > ema9) and (float(prev_row["Close"]) <= float(prev_row["EMA_9"]))

    # Engine 1: Trend Shift (EMA21 crosses above EMA50)
    trend_shift_buy = (
        (ema21 > ema50)
        and (float(prev_row["EMA_21"]) <= float(prev_row["EMA_50"]))
        and is_bull_candle
        and (macd_hist > 0.0)
    )

    # Engine 2: Anti-Waterfall Oversold Bollinger Band Rebound
    not_waterfall = ema50_slope_4 > (-1.5 * atr)
    oversold_rebound_buy = (
        (not trend_shift_buy)
        and not_waterfall
        and (rsi_min_6 <= 30.0)
        and (low_min_4 <= bb_lower)
        and higher_low
        and reclaim_ema9
        and is_bull_candle
        and macd_rising
    )

    reasons: list[str] = []
    trail_trigger = 0.0
    trail_lock = 0.0
    setup_name = ""

    if trend_shift_buy:
        action = "BUY"
        confidence = "HIGH"
        setup_name = "Trend Shift (EMA21 ตัดขึ้น EMA50)"
        entry_low = round(price - 0.3 * atr, -1)
        entry_high = round(price + 0.15 * atr, -1)
        sl_dist = min(2.2 * atr, 420.0)
        take_profit = round(price + 5.0 * atr, 0)
        stop_loss = round(price - sl_dist, 0)
        trail_trigger = round(price + 3.0 * atr, 0)
        trail_lock = round(price + 1.5 * atr, 0)
        reasons.append(f"[ระดับ 1 Trend Shift] เส้น EMA21 ตัดขึ้นเหนือ EMA50 พร้อมแรงซื้อ MACD ฝั่งบวก (ATR {atr:.0f} บ.)")
        reasons.append(f"ตั้งเป้าตามเทรนด์ใหญ่ TP +{5.0*atr:.0f} บ. | SL -{sl_dist:.0f} บ. | ล็อกกำไรเมื่อบวก +{3.0*atr:.0f} บ.")
    elif oversold_rebound_buy:
        action = "BUY"
        confidence = "MEDIUM"
        setup_name = "Oversold BB Rebound"
        entry_low = round(price - 0.25 * atr, -1)
        entry_high = round(price + 0.15 * atr, -1)
        sl_dist = min(2.2 * atr, 420.0)
        take_profit = round(price + 2.6 * atr, 0)
        stop_loss = round(price - sl_dist, 0)
        trail_trigger = round(price + 1.4 * atr, 0)
        trail_lock = round(price + 0.8 * atr, 0)
        reasons.append(f"[ระดับ 2 Oversold Rebound] RSI ลงลึกแตะ {rsi_min_6:.1f} และแตะขอบล่าง BB ก่อนยกฐาน Higher Low ทะลุ EMA9")
        reasons.append(f"ตั้งเป้ารีบาวด์ตามความผันผวน TP +{2.6*atr:.0f} บ. | SL -{sl_dist:.0f} บ. | ล็อกกำไรเมื่อบวก +{1.4*atr:.0f} บ.")
    elif rsi >= 72.0:
        action = "SELL"
        confidence = "HIGH" if rsi >= 76.0 else "MEDIUM"
        setup_name = "Overbought Take-Profit"
        entry_low = round(price - 0.15 * atr, -1)
        entry_high = round(price + 0.3 * atr, -1)
        take_profit = round(price - 2.5 * atr, 0)
        stop_loss = round(price + 2.0 * atr, 0)
        reasons.append(f"RSI(14) พุ่งขึ้นแตะ {rsi:.1f} (เขตซื้อมากเกินไป Overbought แนะนำขายทำกำไร/ชะลอซื้อ)")
    else:
        action = "HOLD"
        confidence = "LOW"
        entry_low = round(support, -1)
        entry_high = round(support + 0.5 * atr, -1)
        take_profit = round(resistance, -1)
        stop_loss = round(support - 2.2 * atr, 0)
        if ema21 > ema50:
            reasons.append("โครงสร้าง 15m เป็นขาขึ้น (EMA21 > EMA50) รอย่อตัวหรือจังหวะเข้าใหม่")
        else:
            reasons.append("โครงสร้าง 15m ยังอยู่ใต้ EMA50 หลีกเลี่ยงการรับมีด รอสัญญาณกลับตัวชัดเจน")
        reasons.append(f"RSI(14) อยู่ที่ {rsi:.1f} | ความผันผวน ATR 15m อยู่ที่ {atr:.0f} บ.")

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
        trail_lock=trail_lock,
        setup_name=setup_name,
    )
