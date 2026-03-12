from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class TechnicalReport:
    ticker: str
    asof_date: str
    scalars: Dict[str, Any]
    regime: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    avg_loss = avg_loss.replace(0, np.nan)

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["MA50"] = df["Close"].rolling(window=50).mean()
    df["MA200"] = df["Close"].rolling(window=200).mean()
    df["RSI14"] = compute_rsi(df["Close"], period=14)

    rolling_mean = df["Close"].rolling(window=20).mean()
    rolling_std = df["Close"].rolling(window=20).std()

    df["BB_mid"] = rolling_mean
    df["BB_upper"] = rolling_mean + 2 * rolling_std
    df["BB_lower"] = rolling_mean - 2 * rolling_std
    df["BB_width"] = (df["BB_upper"] - df["BB_lower"]) / df["BB_mid"]

    df["Vol20"] = df["Volume"].rolling(window=20).mean()

    return df


def fetch_price_data(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
    )
    return df if not df.empty else pd.DataFrame()


def _latest_scalar(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns:
        return np.nan
    s = df[col].dropna()
    if s.empty:
        return np.nan
    try:
        return float(s.iloc[-1])
    except Exception:
        return np.nan


def classify_trend(close: float, ma50: float, ma200: float) -> str:
    if np.isnan(ma50) or np.isnan(ma200):
        return "Not enough data to determine trend (need at least 200 days)."
    if close > ma50 > ma200:
        return "Bullish trend (price above MA50 and MA200)."
    if close < ma50 < ma200:
        return "Bearish trend (price below MA50 and MA200)."
    return "Sideways / transitional trend (mixed MA alignment)."


def classify_momentum(rsi: float) -> str:
    if np.isnan(rsi):
        return "Not enough data to determine momentum (need RSI history)."
    if rsi >= 70:
        return f"Overbought / strong upward momentum (RSI = {rsi:.1f})."
    if rsi <= 30:
        return f"Oversold / downward pressure (RSI = {rsi:.1f})."
    if 55 <= rsi < 70:
        return f"Positive momentum (RSI = {rsi:.1f})."
    if 30 < rsi < 45:
        return f"Weak / negative momentum (RSI = {rsi:.1f})."
    return f"Neutral / balanced momentum (RSI = {rsi:.1f})."


def classify_volatility(df: pd.DataFrame) -> Tuple[str, float, float]:
    recent_widths = df["BB_width"].dropna().tail(120)
    if recent_widths.empty:
        return "Not enough data to determine volatility.", np.nan, np.nan

    latest_width = float(recent_widths.iloc[-1])
    median_width = float(recent_widths.median())
    ratio = latest_width / median_width if median_width > 0 else np.nan

    if np.isnan(ratio):
        return "Not enough data to determine volatility.", latest_width, median_width
    if ratio >= 1.5:
        label = "High volatility (BB width significantly above recent median)."
    elif ratio <= 0.7:
        label = "Low volatility (BB width significantly below recent median)."
    else:
        label = "Normal volatility."

    return f"{label} (width ratio = {ratio:.2f}).", latest_width, median_width


def classify_volume(volume: float, vol20: float) -> str:
    if np.isnan(volume) or np.isnan(vol20) or vol20 == 0:
        return "Not enough data to evaluate volume vs average."

    ratio = volume / vol20
    if ratio >= 1.5:
        return f"Unusually high volume today (≈ {ratio:.2f} × 20-day average)."
    if ratio <= 0.7:
        return f"Unusually low volume today (≈ {ratio:.2f} × 20-day average)."
    return f"Normal trading volume (≈ {ratio:.2f} × 20-day average)."


def analyze_technicals(df: pd.DataFrame, ticker: str) -> TechnicalReport:
    if df.empty:
        raise ValueError(f"No price data returned for ticker: {ticker}")

    df = add_indicators(df)
    latest_idx = df.index[-1]

    close = _latest_scalar(df, "Close")
    ma50 = _latest_scalar(df, "MA50")
    ma200 = _latest_scalar(df, "MA200")
    rsi14 = _latest_scalar(df, "RSI14")
    volume = _latest_scalar(df, "Volume")
    vol20 = _latest_scalar(df, "Vol20")

    volatility_text, bb_width, bb_width_median = classify_volatility(df)

    return TechnicalReport(
        ticker=ticker.upper(),
        asof_date=str(latest_idx.date()),
        scalars={
            "close": close,
            "ma50": ma50,
            "ma200": ma200,
            "rsi14": rsi14,
            "bb_width": bb_width,
            "bb_width_median": bb_width_median,
            "volume": volume,
            "vol20": vol20,
        },
        regime={
            "trend": classify_trend(close, ma50, ma200),
            "momentum": classify_momentum(rsi14),
            "volatility": volatility_text,
            "volume": classify_volume(volume, vol20),
        },
    )


def get_technical_snapshot(ticker: str, period: str = "1y", interval: str = "1d") -> Dict[str, Any]:
    df = fetch_price_data(ticker, period=period, interval=interval)
    report = analyze_technicals(df, ticker=ticker)
    return report.to_dict()


def pretty_print_technical_report(report: TechnicalReport) -> None:
    s = report.scalars
    r = report.regime

    print("\n===== TECHNICAL SNAPSHOT =====")
    print(f"Ticker:        {report.ticker}")
    print(f"Date:          {report.asof_date}")
    print(f"Close price:   {s['close']:.2f}" if not np.isnan(s["close"]) else "Close price:   n/a")
    print(f"MA50:          {s['ma50']:.2f}" if not np.isnan(s["ma50"]) else "MA50:          n/a")
    print(f"MA200:         {s['ma200']:.2f}" if not np.isnan(s["ma200"]) else "MA200:         n/a")
    print(f"RSI(14):       {s['rsi14']:.1f}" if not np.isnan(s["rsi14"]) else "RSI(14):       n/a")

    print("\n--- Regime classification ---")
    print(f"Trend:         {r['trend']}")
    print(f"Momentum:      {r['momentum']}")
    print(f"Volatility:    {r['volatility']}")
    print(f"Volume:        {r['volume']}")