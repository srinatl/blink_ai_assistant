from datetime import datetime, timezone
from urllib.parse import quote
from zoneinfo import ZoneInfo
import json
import yfinance as yf


SUPPORTED_PERIODS = {"5d", "1mo", "3mo", "6mo", "1y", "5y"}
MARKET_TIMEZONE = ZoneInfo("America/New_York")


def get_market_data(
        symbol: str,
        period: str = "1mo",
        include_history: bool = False
) -> dict:
    """Retrieve stock or ETF market data, including the latest available
    price observation and historical performance based on completed
    daily trading sessions.

    Args:
        symbol: Stock or ETF ticker symbol, e.g. AAPL or SPY.
        period: Historical period: 5d, 1mo, 3mo, 6mo, 1y or 5y.
        include_history: Include individual completed daily price
            observations when detailed historical analysis is needed.
    """

    symbol = symbol.strip().upper()

    if not symbol:
        raise ValueError("Symbol cannot be empty")

    if period not in SUPPORTED_PERIODS:
        raise ValueError(f"Unsupported period: {period}")

    ticker = yf.Ticker(symbol)

    history = ticker.history(
        period=period,
        interval="1d",
        auto_adjust=False,
        timeout=15
    )

    if history.empty:
        raise ValueError(f"No price data available for {symbol}")

    history = history.dropna(subset=["Close"]).sort_index()

    if history.empty:
        raise ValueError(f"No valid price observations for {symbol}")

    currency = ticker.history_metadata.get("currency")

    if not currency:
        raise ValueError(f"Currency unavailable for {symbol}")

    is_synthetic = ticker.history_metadata.get("data_mode") == "synthetic"

    retrieved_at = datetime.now(timezone.utc)
    market_date = retrieved_at.astimezone(MARKET_TIMEZONE).date()

    # Preserve the latest available price observation.
    latest_date = history.index[-1].date()
    latest_price = float(history["Close"].iloc[-1])

    is_current_day = latest_date == market_date

    latest_price_type = (
        "potentially_incomplete_daily_price"
        if is_current_day
        else "daily_closing_price"
    )

    # Use only previous trading dates for historical performance.
    completed_history = history[history.index.date < market_date]

    if len(completed_history) < 2:
        raise ValueError(
            f"Insufficient completed price observations for {symbol}"
        )

    start_close_price = float(completed_history["Close"].iloc[0])
    end_close_price = float(completed_history["Close"].iloc[-1])

    if start_close_price <= 0:
        raise ValueError(f"Invalid starting price for {symbol}")

    price_change = end_close_price - start_close_price
    price_change_pct = (price_change / start_close_price) * 100

    if price_change > 0:
        price_change_direction = "increase"
    elif price_change < 0:
        price_change_direction = "decrease"
    else:
        price_change_direction = "unchanged"

    prices = completed_history.reset_index()
    prices["Date"] = prices["Date"].dt.strftime("%Y-%m-%d")

    result = {
        "symbol": symbol,
        "data_source": "נתונים סינתטיים" if is_synthetic else "Yahoo Finance",
        "source": None if is_synthetic else (
            f"https://finance.yahoo.com/quote/{quote(symbol, safe='')}/"
        ),
        "retrieved_at_utc": retrieved_at.isoformat(),
        "price_currency": currency,
        "period": period,
        "interval": "1d",
        "latest_price": {
            "date": latest_date.isoformat(),
            "price": round(latest_price, 4),
            "price_type": latest_price_type
        },
        "performance": {
            "start_date": prices["Date"].iloc[0],
            "end_date": prices["Date"].iloc[-1],
            "start_close_price": round(start_close_price, 4),
            "end_close_price": round(end_close_price, 4),
            "price_change": round(price_change, 4),
            "price_change_pct": round(price_change_pct, 2),
            "price_change_direction": price_change_direction,
            "highest_price": round(
                float(completed_history["High"].max()), 4
            ),
            "lowest_price": round(
                float(completed_history["Low"].min()), 4
            ),
            "num_trading_sessions": len(completed_history)
        },
        "note": (
            "Historical performance is calculated using closing prices "
            "from previous trading dates only. "
            "highest_price and lowest_price are intraday highs and lows, "
            "not closing prices. "
            "The current trading date is excluded from performance "
            "calculations because its daily bar may be incomplete. "
            "The latest available price is reported separately and "
            "may be delayed. "
            "Price change does not represent total investment return."
        )
    }

    if include_history:
        result["history"] = json.loads(
            prices.to_json(orient="records")
        )

    return result


def _fraction_to_pct(value):
    return None if value is None else round(value * 100, 2)


def get_company_metrics(symbol: str) -> dict:
    """Retrieve company or ETF information and financial fundamentals."""

    symbol = symbol.strip().upper()

    if not symbol:
        raise ValueError("Symbol cannot be empty")

    ticker = yf.Ticker(symbol)
    info = ticker.info

    if not info or not info.get("quoteType"):
        raise ValueError(f"No company information available for {symbol}")

    return {
        "symbol": symbol,
        "data_source": "Yahoo Finance",
        "name": info.get("longName") or info.get("shortName"),
        "quote_type": info.get("quoteType"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "currency": info.get("currency"),
        "financial_currency": info.get("financialCurrency"),
        "market_cap": info.get("marketCap"),
        "trailing_pe": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "total_revenue": info.get("totalRevenue"),
        "profit_margin_pct": _fraction_to_pct(info.get("profitMargins")),
        # Yahoo Finance already reports dividendYield as a percentage.
        "dividend_yield_pct": info.get("dividendYield"),
        "total_assets": info.get("totalAssets"),
        "52_week_high": info.get("fiftyTwoWeekHigh"),
        "52_week_low": info.get("fiftyTwoWeekLow"),
        "average_volume": info.get("averageVolume"),
        "trailing_eps": info.get("trailingEps"),
        "expense_ratio": info.get("annualReportExpenseRatio"),
        "source": (
            f"https://finance.yahoo.com/quote/{quote(symbol, safe='')}/"
        ),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Financial metrics may have different reporting dates. "
            "Null values indicate unavailable or inapplicable metrics."
        )
    }