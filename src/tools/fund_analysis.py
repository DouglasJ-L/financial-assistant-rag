from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional, List
import pandas as pd
import numpy as np
import yfinance as yf


@dataclass
class FundamentalRaw:
    ticker: str
    info: Dict[str, Any]
    income: pd.DataFrame
    balance: pd.DataFrame
    cashflow: pd.DataFrame
    price: pd.Series


@dataclass
class FundamentalReport:
    ticker: str
    company_name: str
    currency: str
    asof_date: str
    metrics: Dict[str, Any]
    flags: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _safe_get(d: Dict[str, Any], key: str, default=None):
    value = d.get(key, default)
    return default if value is None else value


def _col_latest(df: pd.DataFrame, row_name: str) -> Optional[float]:
    if df is None or df.empty or row_name not in df.index:
        return None
    s = df.loc[row_name].dropna()
    if s.empty:
        return None
    return float(s.iloc[0])


def _pct(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b in (None, 0):
        return None
    return a / b


def fetch_fundamental_data(ticker: str, period: str = "5y") -> FundamentalRaw:
    t = yf.Ticker(ticker)
    info = t.info or {}

    income = t.income_stmt if t.income_stmt is not None else pd.DataFrame()
    balance = t.balance_sheet if t.balance_sheet is not None else pd.DataFrame()
    cashflow = t.cash_flow if t.cash_flow is not None else pd.DataFrame()

    hist = t.history(period=period, interval="1d")
    price = hist["Close"].dropna() if "Close" in hist.columns else pd.Series(dtype=float)

    return FundamentalRaw(
        ticker=ticker.upper(),
        info=info,
        income=income,
        balance=balance,
        cashflow=cashflow,
        price=price,
    )


def analyze_fundamentals(raw: FundamentalRaw) -> FundamentalReport:
    info = raw.info

    revenue = _col_latest(raw.income, "Total Revenue")
    gross_profit = _col_latest(raw.income, "Gross Profit")
    operating_income = _col_latest(raw.income, "Operating Income")
    net_income = _col_latest(raw.income, "Net Income")

    total_assets = _col_latest(raw.balance, "Total Assets")
    total_equity = _col_latest(raw.balance, "Stockholders Equity")
    total_debt = (
        _col_latest(raw.balance, "Total Debt")
        or ((_col_latest(raw.balance, "Long Term Debt") or 0) +
            (_col_latest(raw.balance, "Short Long Term Debt") or 0))
    )
    cash = _col_latest(raw.balance, "Cash And Cash Equivalents")

    op_cf = _col_latest(raw.cashflow, "Operating Cash Flow")
    capex = _col_latest(raw.cashflow, "Capital Expenditure")
    free_cf = op_cf + capex if op_cf is not None and capex is not None else None

    market_cap = _safe_get(info, "marketCap")
    enterprise_value = _safe_get(info, "enterpriseValue")

    last_price = float(raw.price.iloc[-1]) if not raw.price.empty else None
    asof_date = str(raw.price.index[-1].date()) if not raw.price.empty else ""

    gross_margin = _pct(gross_profit, revenue)
    operating_margin = _pct(operating_income, revenue)
    net_margin = _pct(net_income, revenue)
    roe = _pct(net_income, total_equity)
    roa = _pct(net_income, total_assets)

    net_debt = total_debt - cash if total_debt is not None and cash is not None else None
    fcf_margin = _pct(free_cf, revenue)
    fcf_yield = _pct(free_cf, market_cap)
    ev_to_sales = _pct(enterprise_value, revenue)

    metrics = {
        "name": _safe_get(info, "shortName", raw.ticker),
        "sector": _safe_get(info, "sector"),
        "industry": _safe_get(info, "industry"),
        "currency": _safe_get(info, "currency"),
        "price": last_price,
        "beta": _safe_get(info, "beta"),
        "market_cap": market_cap,
        "enterprise_value": enterprise_value,
        "gross_margin": gross_margin,
        "operating_margin": operating_margin,
        "net_margin": net_margin,
        "roe": roe,
        "roa": roa,
        "operating_cash_flow": op_cf,
        "capex": capex,
        "free_cash_flow": free_cf,
        "fcf_margin": fcf_margin,
        "fcf_yield": fcf_yield,
        "total_debt": total_debt,
        "cash": cash,
        "net_debt": net_debt,
        "trailing_pe": _safe_get(info, "trailingPE"),
        "forward_pe": _safe_get(info, "forwardPE"),
        "ev_to_sales": ev_to_sales,
    }

    flags: List[str] = []

    if free_cf is not None and free_cf < 0:
        flags.append("Negative free cash flow (latest year).")
    if net_margin is not None and net_margin < 0:
        flags.append("Negative net margin (loss-making).")
    if roe is not None and roe < 0:
        flags.append("Negative ROE (loss or equity distortions).")
    if total_debt is not None and total_equity not in (None, 0):
        debt_to_equity = total_debt / total_equity
        if debt_to_equity > 2.0:
            flags.append("High leverage: debt/equity > 2.0.")
    if market_cap is None:
        flags.append("Missing market cap (data coverage issue).")

    return FundamentalReport(
        ticker=raw.ticker,
        company_name=metrics["name"],
        currency=metrics["currency"] or "",
        asof_date=asof_date,
        metrics=metrics,
        flags=flags,
    )


def get_fundamental_snapshot(ticker: str, period: str = "5y") -> Dict[str, Any]:
    raw = fetch_fundamental_data(ticker, period=period)
    report = analyze_fundamentals(raw)
    return report.to_dict()


def pretty_print_fundamental_report(report: FundamentalReport) -> None:
    m = report.metrics

    def fmt(x, pct: bool = False) -> str:
        if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
            return "n/a"
        if pct:
            return f"{x * 100:.1f}%"
        if abs(x) >= 1e12:
            return f"{x / 1e12:.2f}T"
        if abs(x) >= 1e9:
            return f"{x / 1e9:.2f}B"
        if abs(x) >= 1e6:
            return f"{x / 1e6:.2f}M"
        return f"{x:.2f}"

    print(f"\n===== FUNDAMENTAL SNAPSHOT: {report.ticker} =====")
    print(f"Company:   {report.company_name}")
    print(f"As of:     {report.asof_date}")
    print(f"Sector:    {m.get('sector')} | Industry: {m.get('industry')}")
    print(f"Price:     {fmt(m.get('price'))} {report.currency}")
    print(f"Mkt Cap:   {fmt(m.get('market_cap'))} | EV: {fmt(m.get('enterprise_value'))}")
    print("\nProfitability")
    print(f"Gross:     {fmt(m.get('gross_margin'), pct=True)}")
    print(f"Op:        {fmt(m.get('operating_margin'), pct=True)}")
    print(f"Net:       {fmt(m.get('net_margin'), pct=True)}")
    print(f"ROE:       {fmt(m.get('roe'), pct=True)} | ROA: {fmt(m.get('roa'), pct=True)}")
    print("\nCash Flow")
    print(f"OCF:       {fmt(m.get('operating_cash_flow'))}")
    print(f"FCF:       {fmt(m.get('free_cash_flow'))}")
    print(f"FCF margin:{fmt(m.get('fcf_margin'), pct=True)} | FCF yield: {fmt(m.get('fcf_yield'), pct=True)}")
    print("\nValuation")
    print(f"P/E TTM:   {fmt(m.get('trailing_pe'))} | Forward P/E: {fmt(m.get('forward_pe'))}")
    print(f"EV/Sales:  {fmt(m.get('ev_to_sales'))}")

    if report.flags:
        print("\nFlags")
        for flag in report.flags:
            print(f"- {flag}")