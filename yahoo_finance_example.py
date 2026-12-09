"""Fetch market history and selected company metrics from Yahoo Finance.

Install: python -m pip install -r requirements.txt
Run:     python yahoo_finance_example.py AAPL --period 1mo
"""
import argparse
import json
from datetime import datetime, timezone
from urllib.parse import quote

import yfinance as yf

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("symbol", nargs="?", default="AAPL")
parser.add_argument("--period", default="1mo", choices=["5d", "1mo", "3mo", "6mo", "1y", "5y"])
args = parser.parse_args()
symbol = args.symbol.strip().upper()
ticker = yf.Ticker(symbol)

# Explicitly keep Close and Adj Close separate.
history = ticker.history(period=args.period, interval="1d", auto_adjust=False, timeout=15)
if history.empty or history["Close"].dropna().empty:
    raise SystemExit(f"No price data for {symbol}. Check the symbol or try again later.")
history = history.dropna(subset=["Close"])

# Fundamentals can be missing (e.g. ETFs) or temporarily unavailable.
try:
    info = ticker.info or {}
    info_error = None
except Exception as exc:
    info = {}
    info_error = f"Company metrics unavailable: {type(exc).__name__}"

try:
    currency = ticker.history_metadata.get("currency") or info.get("currency")
except Exception:
    currency = info.get("currency")

columns = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in history]
prices = history[columns].rename_axis("date").reset_index()
prices["date"] = prices["date"].dt.strftime("%Y-%m-%d")
metrics = ["longName", "sector", "industry", "marketCap", "trailingPE", "forwardPE",
           "totalRevenue", "profitMargins", "dividendYield", "financialCurrency"]
result = {
    "symbol": symbol,
    "source": f"https://finance.yahoo.com/quote/{quote(symbol, safe='')}/",
    "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
    "price_currency": currency,
    "period": args.period,
    "interval": "1d",
    "latest_bar": json.loads(prices.tail(1).to_json(orient="records"))[0],
    "history": json.loads(prices.to_json(orient="records")),
    "company_metrics": {key: info.get(key) for key in metrics},
    "company_metrics_error": info_error,
    "note": "Daily bars may be delayed or incomplete. Close and Adj Close are different. Fundamentals have their own reporting dates; null means unavailable.",
}
print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
