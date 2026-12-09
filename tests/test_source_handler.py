from types import SimpleNamespace

import pytest

from source_handler import (
    extract_documentation_sources,
    extract_market_sources,
    extract_sources
)


def output_item(output):
    return SimpleNamespace(type="tool_call_output_item", output=output)


def make_result(*items):
    return SimpleNamespace(new_items=list(items))


def market_output(symbol, **fields):
    return {
        "symbol": symbol,
        "source": f"https://finance.yahoo.com/quote/{symbol}/",
        **fields
    }


def documentation_output(*sections):
    return {
        "note": "Blink help summary",
        "sections": [
            {
                "category": category,
                "title": title,
                "source": f"https://heyblink.com/support-category/{category}/",
                "content": "..."
            }
            for category, title in sections
        ]
    }


def test_extract_market_sources_from_dict_output():
    result = make_result(output_item(market_output("AAPL")))

    assert extract_market_sources(result) == [
        {
            "title": "Yahoo Finance — AAPL",
            "url": "https://finance.yahoo.com/quote/AAPL/"
        }
    ]


def test_extract_market_sources_from_string_output():
    output = str(market_output("SPY", trailing_pe=None, period="1mo"))
    result = make_result(output_item(output))

    assert extract_market_sources(result) == [
        {
            "title": "Yahoo Finance — SPY",
            "url": "https://finance.yahoo.com/quote/SPY/"
        }
    ]


def test_extract_market_sources_deduplicates_by_url_and_keeps_order():
    result = make_result(
        output_item(market_output("MSFT")),
        output_item(market_output("AAPL")),
        output_item(market_output("MSFT", period="1y"))
    )

    sources = extract_market_sources(result)

    assert [source["url"] for source in sources] == [
        "https://finance.yahoo.com/quote/MSFT/",
        "https://finance.yahoo.com/quote/AAPL/"
    ]


def test_extract_market_sources_ignores_other_item_types():
    result = make_result(
        SimpleNamespace(type="tool_call_item", output=market_output("AAPL")),
        SimpleNamespace(type="message_output_item", output=market_output("MSFT"))
    )

    assert extract_market_sources(result) == []


@pytest.mark.parametrize(
    "output",
    [
        "Error: No price data available for XYZ",
        "{'symbol': 'AAPL'",
        "Blink documentation text",
        "['AAPL', 'MSFT']",
        ["AAPL"],
        None
    ]
)
def test_extract_market_sources_ignores_non_dict_outputs(output):
    result = make_result(output_item(output))

    assert extract_market_sources(result) == []


@pytest.mark.parametrize(
    "output",
    [
        {"source": "https://finance.yahoo.com/quote/AAPL/"},
        {"symbol": "", "source": "https://finance.yahoo.com/quote/AAPL/"},
        {"symbol": "AAPL"},
        {"symbol": "AAPL", "source": None},
        {"symbol": "AAPL", "source": "https://example.com/quote/AAPL/"},
        {"symbol": "AAPL", "source": "http://finance.yahoo.com/quote/AAPL/"},
        {"symbol": "AAPL", "source": "https://finance.yahoo.com/news/"}
    ]
)
def test_extract_market_sources_ignores_invalid_sources(output):
    result = make_result(output_item(output))

    assert extract_market_sources(result) == []


def test_extract_market_sources_from_company_metrics_output():
    output = market_output("SPY", name="SPDR S&P 500", quote_type="ETF")
    result = make_result(output_item(output))

    assert extract_market_sources(result)[0]["title"] == "Yahoo Finance — SPY"


def test_extract_market_sources_empty_result():
    assert extract_market_sources(make_result()) == []


def test_extract_market_sources_ignores_documentation_output():
    result = make_result(output_item(documentation_output(("investments", "השקעות ומסחר"))))

    assert extract_market_sources(result) == []


def test_extract_documentation_sources_from_dict_output():
    result = make_result(output_item(documentation_output(("investments", "השקעות ומסחר"))))

    assert extract_documentation_sources(result) == [
        {
            "title": "Blink — השקעות ומסחר",
            "url": "https://heyblink.com/support-category/investments/"
        }
    ]


def test_extract_documentation_sources_from_string_output():
    output = str(documentation_output(("fees", "עמלות")))
    result = make_result(output_item(output))

    assert extract_documentation_sources(result) == [
        {
            "title": "Blink — עמלות",
            "url": "https://heyblink.com/support-category/fees/"
        }
    ]


def test_extract_documentation_sources_deduplicates_and_keeps_order():
    result = make_result(
        output_item(documentation_output(("fees", "עמלות"), ("taxes", "מיסוי"))),
        output_item(documentation_output(("fees", "עמלות")))
    )

    assert [source["title"] for source in extract_documentation_sources(result)] == [
        "Blink — עמלות",
        "Blink — מיסוי"
    ]


@pytest.mark.parametrize(
    "sections",
    [
        None,
        "not a list",
        ["not a dict"],
        [{"title": "עמלות"}],
        [{"title": "עמלות", "source": None}],
        [{"title": "", "source": "https://heyblink.com/pricing/"}],
        [{"title": "עמלות", "source": "https://example.com/pricing/"}]
    ]
)
def test_extract_documentation_sources_ignores_invalid_sections(sections):
    result = make_result(output_item({"note": "...", "sections": sections}))

    assert extract_documentation_sources(result) == []


def test_extract_sources_combines_documentation_and_market_sources():
    result = make_result(
        output_item(market_output("AAPL")),
        output_item(documentation_output(("investments", "השקעות ומסחר"))),
        output_item(market_output("AAPL"))
    )

    assert extract_sources(result) == [
        {
            "title": "Blink — השקעות ומסחר",
            "url": "https://heyblink.com/support-category/investments/"
        },
        {
            "title": "Yahoo Finance — AAPL",
            "url": "https://finance.yahoo.com/quote/AAPL/"
        }
    ]


def test_extract_sources_empty_result():
    assert extract_sources(make_result()) == []
