from datetime import datetime, timezone

import pandas as pd
import pytest

from tools import market_data


# Friday 2026-01-09 10:00 in New York, during regular trading hours.
NOW = datetime(2026, 1, 9, 15, 0, tzinfo=timezone.utc)


def freeze_time(monkeypatch, now):
    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    monkeypatch.setattr(market_data, "datetime", FrozenDatetime)


@pytest.fixture(autouse=True)
def frozen_now(monkeypatch):
    freeze_time(monkeypatch, NOW)


def make_history(closes, highs=None, lows=None, opens=None, start="2026-01-05"):
    dates = pd.date_range(start, periods=len(closes), freq="D", tz="America/New_York", name="Date")
    return pd.DataFrame(
        {
            "Open": opens or closes,
            "High": highs or closes,
            "Low": lows or closes,
            "Close": closes,
            "Adj Close": closes,
            "Volume": [1000] * len(closes)
        },
        index=dates
    )


class FakeTicker:
    def __init__(self, history=None, metadata=None, info=None):
        self._history = history if history is not None else pd.DataFrame()
        self.history_metadata = metadata if metadata is not None else {"currency": "USD"}
        self.info = info if info is not None else {}
        self.symbol = None
        self.history_kwargs = None

    def history(self, **kwargs):
        self.history_kwargs = kwargs
        return self._history


@pytest.fixture
def fake_ticker(monkeypatch):
    ticker = FakeTicker()

    def factory(symbol):
        ticker.symbol = symbol
        return ticker

    monkeypatch.setattr("tools.market_data.yf.Ticker", factory)
    return ticker


def test_get_market_data(fake_ticker):
    fake_ticker._history = make_history(
        [100.0, 105.0, 110.0],
        highs=[101.0, 112.0, 111.0],
        lows=[95.0, 104.0, 108.0]
    )

    result = market_data.get_market_data(" aapl ", period="5d")

    assert fake_ticker.symbol == "AAPL"
    assert fake_ticker.history_kwargs["period"] == "5d"
    assert fake_ticker.history_kwargs["interval"] == "1d"
    assert fake_ticker.history_kwargs["auto_adjust"] is False
    assert result["symbol"] == "AAPL"
    assert result["source"] == "https://finance.yahoo.com/quote/AAPL/"
    assert result["price_currency"] == "USD"
    assert result["period"] == "5d"
    assert result["interval"] == "1d"
    assert result["retrieved_at_utc"] == NOW.isoformat()
    assert result["latest_price"] == {
        "date": "2026-01-07",
        "price": 110.0,
        "price_type": "daily_closing_price"
    }
    assert result["performance"] == {
        "start_date": "2026-01-05",
        "end_date": "2026-01-07",
        "start_close_price": 100.0,
        "end_close_price": 110.0,
        "price_change": 10.0,
        "price_change_pct": 10.0,
        "price_change_direction": "increase",
        "highest_price": 112.0,
        "lowest_price": 95.0,
        "num_trading_sessions": 3
    }
    assert "history" not in result


def test_get_market_data_with_history(fake_ticker):
    fake_ticker._history = make_history([100.0, 90.0])

    result = market_data.get_market_data("SPY", include_history=True)

    assert [bar["Date"] for bar in result["history"]] == ["2026-01-05", "2026-01-06"]
    assert [bar["Close"] for bar in result["history"]] == [100.0, 90.0]
    assert result["performance"]["price_change"] == -10.0
    assert result["performance"]["price_change_pct"] == -10.0


def test_get_market_data_sorts_and_drops_missing_closes(fake_ticker):
    history = make_history([100.0, float("nan"), 120.0, 80.0])
    fake_ticker._history = history.iloc[::-1]

    result = market_data.get_market_data("AAPL", include_history=True)

    assert [bar["Date"] for bar in result["history"]] == ["2026-01-05", "2026-01-07", "2026-01-08"]
    assert result["performance"]["start_close_price"] == 100.0
    assert result["performance"]["end_close_price"] == 80.0


def test_get_market_data_encodes_symbol_in_source(fake_ticker):
    fake_ticker._history = make_history([100.0, 101.0])

    result = market_data.get_market_data("^gspc")

    assert result["source"] == "https://finance.yahoo.com/quote/%5EGSPC/"


def test_synthetic_data_is_not_attributed_to_yahoo(fake_ticker):
    fake_ticker._history = make_history([100.0, 101.0])
    fake_ticker.history_metadata = {"currency": "USD", "data_mode": "synthetic"}

    result = market_data.get_market_data("DEMOA")

    assert result["data_source"] == "נתונים סינתטיים"
    assert result["source"] is None


@pytest.mark.parametrize("symbol", ["", "   "])
def test_get_market_data_empty_symbol(symbol):
    with pytest.raises(ValueError, match="Symbol cannot be empty"):
        market_data.get_market_data(symbol)


def test_get_market_data_unsupported_period():
    with pytest.raises(ValueError, match="Unsupported period: 2d"):
        market_data.get_market_data("AAPL", period="2d")


def test_get_market_data_no_price_data(fake_ticker):
    with pytest.raises(ValueError, match="No price data available for AAPL"):
        market_data.get_market_data("AAPL")


def test_get_market_data_no_valid_price_observations(fake_ticker):
    fake_ticker._history = make_history([float("nan"), float("nan")])

    with pytest.raises(ValueError, match="No valid price observations for AAPL"):
        market_data.get_market_data("AAPL")


def test_get_market_data_insufficient_observations(fake_ticker):
    fake_ticker._history = make_history([100.0, float("nan")])

    with pytest.raises(ValueError, match="Insufficient completed price observations for AAPL"):
        market_data.get_market_data("AAPL")


def test_get_market_data_missing_currency(fake_ticker):
    fake_ticker._history = make_history([100.0, 101.0])
    fake_ticker.history_metadata = {}

    with pytest.raises(ValueError, match="Currency unavailable for AAPL"):
        market_data.get_market_data("AAPL")


def test_get_market_data_invalid_start_price(fake_ticker):
    fake_ticker._history = make_history([0.0, 101.0])

    with pytest.raises(ValueError, match="Invalid starting price for AAPL"):
        market_data.get_market_data("AAPL")


def test_get_company_metrics(fake_ticker):
    fake_ticker.info = {
        "quoteType": "EQUITY",
        "longName": "Apple Inc.",
        "shortName": "Apple",
        "sector": "Technology",
        "currency": "USD",
        "marketCap": 3_000_000_000_000,
        "trailingPE": 30.5,
        "fiftyTwoWeekHigh": 250.0,
        "fiftyTwoWeekLow": 160.0
    }

    result = market_data.get_company_metrics(" aapl ")

    assert fake_ticker.symbol == "AAPL"
    assert result["symbol"] == "AAPL"
    assert result["name"] == "Apple Inc."
    assert result["quote_type"] == "EQUITY"
    assert result["sector"] == "Technology"
    assert result["currency"] == "USD"
    assert result["market_cap"] == 3_000_000_000_000
    assert result["trailing_pe"] == 30.5
    assert result["52_week_high"] == 250.0
    assert result["52_week_low"] == 160.0
    assert result["forward_pe"] is None
    assert result["expense_ratio"] is None
    assert result["source"] == "https://finance.yahoo.com/quote/AAPL/"


def test_get_company_metrics_falls_back_to_short_name(fake_ticker):
    fake_ticker.info = {"quoteType": "ETF", "shortName": "SPDR S&P 500"}

    result = market_data.get_company_metrics("SPY")

    assert result["name"] == "SPDR S&P 500"


@pytest.mark.parametrize("symbol", ["", "   "])
def test_get_company_metrics_empty_symbol(symbol):
    with pytest.raises(ValueError, match="Symbol cannot be empty"):
        market_data.get_company_metrics(symbol)


@pytest.mark.parametrize("info", [{}, {"longName": "Unknown"}])
def test_get_company_metrics_no_information(fake_ticker, info):
    fake_ticker.info = info

    with pytest.raises(ValueError, match="No company information available for XYZ"):
        market_data.get_company_metrics("XYZ")


def test_get_market_data_provider_failure(fake_ticker, monkeypatch):
    def failing_history(**kwargs):
        raise TimeoutError("Yahoo Finance timeout")

    monkeypatch.setattr(fake_ticker, "history", failing_history)

    with pytest.raises(TimeoutError, match="Yahoo Finance timeout"):
        market_data.get_market_data("AAPL")


def test_get_etf_metrics(fake_ticker):
    fake_ticker.info = {
        "quoteType": "ETF",
        "longName": "SPDR S&P 500 ETF Trust",
        "currency": "USD",
        "totalAssets": 500_000_000_000,
        "trailingPE": 22.5,
        "dividendYield": 1.03
    }

    result = market_data.get_company_metrics("SPY")

    assert result["quote_type"] == "ETF"
    assert result["total_assets"] == 500_000_000_000
    assert result["trailing_pe"] == 22.5
    assert result["dividend_yield_pct"] == 1.03
    assert result["total_revenue"] is None
    assert result["profit_margin_pct"] is None
    assert result["market_cap"] is None


def test_current_trading_day_bar_is_excluded_from_performance(fake_ticker):
    fake_ticker._history = make_history([100.0, 110.0, 120.0, 999.0], start="2026-01-06")

    result = market_data.get_market_data("AAPL")

    assert result["performance"]["end_date"] == "2026-01-08"
    assert result["performance"]["end_close_price"] == 120.0
    assert result["performance"]["highest_price"] == 120.0
    assert result["performance"]["num_trading_sessions"] == 3


def test_latest_price_from_today_is_potentially_incomplete(fake_ticker):
    fake_ticker._history = make_history([100.0, 110.0, 120.0, 999.0], start="2026-01-06")

    result = market_data.get_market_data("AAPL")

    assert result["latest_price"] == {
        "date": "2026-01-09",
        "price": 999.0,
        "price_type": "potentially_incomplete_daily_price"
    }


def test_latest_price_from_previous_day_is_daily_closing_price(fake_ticker):
    fake_ticker._history = make_history([100.0, 110.0, 120.0], start="2026-01-06")

    result = market_data.get_market_data("AAPL")

    assert result["latest_price"] == {
        "date": "2026-01-08",
        "price": 120.0,
        "price_type": "daily_closing_price"
    }
    assert result["performance"]["end_date"] == "2026-01-08"


def test_market_date_uses_new_york_time_not_utc(fake_ticker, monkeypatch):
    # 2026-01-10 02:00 UTC is still 2026-01-09 21:00 in New York.
    freeze_time(monkeypatch, datetime(2026, 1, 10, 2, 0, tzinfo=timezone.utc))
    fake_ticker._history = make_history([100.0, 110.0, 120.0, 130.0], start="2026-01-06")

    result = market_data.get_market_data("AAPL")

    assert result["latest_price"]["date"] == "2026-01-09"
    assert result["latest_price"]["price_type"] == "potentially_incomplete_daily_price"
    assert result["performance"]["end_date"] == "2026-01-08"


def test_current_day_bar_is_excluded_even_after_market_close(fake_ticker, monkeypatch):
    # 2026-01-09 23:00 in New York, long after the 16:00 close.
    freeze_time(monkeypatch, datetime(2026, 1, 10, 4, 0, tzinfo=timezone.utc))
    fake_ticker._history = make_history([100.0, 110.0, 120.0, 130.0], start="2026-01-06")

    result = market_data.get_market_data("AAPL", include_history=True)

    assert result["latest_price"]["price_type"] == "potentially_incomplete_daily_price"
    assert result["performance"]["end_date"] == "2026-01-08"
    assert result["performance"]["end_close_price"] == 120.0
    assert "2026-01-09" not in [bar["Date"] for bar in result["history"]]


def test_performance_uses_closing_prices_not_opening_prices(fake_ticker):
    fake_ticker._history = make_history(
        [100.0, 105.0, 120.0],
        opens=[50.0, 200.0, 300.0],
        highs=[310.0, 310.0, 310.0],
        lows=[40.0, 40.0, 40.0]
    )

    result = market_data.get_market_data("AAPL")

    assert result["performance"]["start_close_price"] == 100.0
    assert result["performance"]["end_close_price"] == 120.0
    assert result["performance"]["price_change"] == 20.0
    assert result["performance"]["price_change_pct"] == 20.0


@pytest.mark.parametrize(
    ("closes", "price_change", "direction"),
    [
        ([100.0, 110.0], 10.0, "increase"),
        ([100.0, 90.0], -10.0, "decrease"),
        ([100.0, 100.0], 0.0, "unchanged")
    ]
)
def test_price_change_direction(fake_ticker, closes, price_change, direction):
    fake_ticker._history = make_history(closes)

    result = market_data.get_market_data("AAPL")

    assert result["performance"]["price_change"] == price_change
    assert result["performance"]["price_change_direction"] == direction


@pytest.mark.parametrize(
    ("closes", "start"),
    [
        ([100.0, 110.0], "2026-01-08"),
        ([110.0], "2026-01-09"),
        ([100.0], "2026-01-05")
    ]
)
def test_fewer_than_two_completed_observations(fake_ticker, closes, start):
    fake_ticker._history = make_history(closes, start=start)

    with pytest.raises(ValueError, match="Insufficient completed price observations for AAPL"):
        market_data.get_market_data("AAPL")


def test_include_history_returns_only_completed_daily_bars(fake_ticker):
    fake_ticker._history = make_history([100.0, 110.0, 120.0, 999.0], start="2026-01-06")

    result = market_data.get_market_data("AAPL", include_history=True)

    assert [bar["Date"] for bar in result["history"]] == ["2026-01-06", "2026-01-07", "2026-01-08"]
    assert [bar["Close"] for bar in result["history"]] == [100.0, 110.0, 120.0]
