import numpy as np
import pandas as pd

from src.tools.fund_analysis import FundamentalRaw, analyze_fundamentals
from src.tools.tech_analysis import analyze_technicals


def test_analyze_fundamentals_with_synthetic_data():
    cols = [pd.Timestamp("2025-06-30")]
    income = pd.DataFrame(
        {
            cols[0]: {
                "Total Revenue": 1000.0,
                "Gross Profit": 650.0,
                "Operating Income": 300.0,
                "Net Income": 220.0,
            }
        }
    )
    balance = pd.DataFrame(
        {
            cols[0]: {
                "Total Assets": 5000.0,
                "Stockholders Equity": 2000.0,
                "Total Debt": 800.0,
                "Cash And Cash Equivalents": 250.0,
            }
        }
    )
    cashflow = pd.DataFrame(
        {cols[0]: {"Operating Cash Flow": 350.0, "Capital Expenditure": -80.0}}
    )
    price = pd.Series([400.0], index=cols)

    raw = FundamentalRaw(
        ticker="MSFT",
        info={"shortName": "Microsoft", "currency": "USD", "marketCap": 3000000000000},
        income=income,
        balance=balance,
        cashflow=cashflow,
        price=price,
    )
    report = analyze_fundamentals(raw)

    assert report.ticker == "MSFT"
    assert report.metrics["gross_margin"] == 0.65
    assert report.metrics["net_margin"] == 0.22
    assert report.metrics["free_cash_flow"] == 270.0


def test_analyze_technicals_with_synthetic_price_data():
    dates = pd.date_range("2025-01-01", periods=260, freq="D")
    close = np.linspace(90, 120, len(dates))
    volume = np.full(len(dates), 1000000.0)
    df = pd.DataFrame({"Close": close, "Volume": volume}, index=dates)

    report = analyze_technicals(df, ticker="MSFT")
    assert report.ticker == "MSFT"
    assert "trend" in report.regime
    assert report.scalars["close"] > 0
