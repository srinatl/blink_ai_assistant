import pandas as pd
import pytest


from tools import market_data


def make_history(closes, highs=None, lows=None):
    dates = pd.date_range("2026-01-05", periods=len(closes), freq="D", tz="America/New_York", name="Date")
    return pd.DataFrame(
        {
            "Open": closes,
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
    assert result["latest_bar"]["Date"] == "2026-01-07"
    assert result["latest_bar"]["Close"] == 110.0
    assert result["performance"] == {
        "start_date": "2026-01-05",
        "end_date": "2026-01-07",
        "start_price": 100.0,
        "end_price": 110.0,
        "price_change": 10.0,
        "price_change_pct": 10.0,
        "highest_price": 112.0,
        "lowest_price": 95.0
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
    assert result["performance"]["start_price"] == 100.0
    assert result["performance"]["end_price"] == 80.0


def test_get_market_data_encodes_symbol_in_source(fake_ticker):
    fake_ticker._history = make_history([100.0, 101.0])

    result = market_data.get_market_data("^gspc")

    assert result["source"] == "https://finance.yahoo.com/quote/%5EGSPC/"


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


def test_get_market_data_insufficient_observations(fake_ticker):
    fake_ticker._history = make_history([100.0, float("nan")])

    with pytest.raises(ValueError, match="Insufficient price observations for AAPL"):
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
    assert result["dividend_yield"] == 1.03
    assert result["total_revenue"] is None
    assert result["profit_margin"] is None
    assert result["market_cap"] is None