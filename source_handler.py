import ast

BLINK_SOURCE_PREFIX = "https://heyblink.com/"
YAHOO_SOURCE_PREFIX = "https://finance.yahoo.com/quote/"


def _iter_tool_outputs(result):
    """Yield agent tool outputs that are dictionaries."""
    for item in result.new_items:
        if item.type != "tool_call_output_item":
            continue

        output = item.output

        if isinstance(output, str):
            try:
                output = ast.literal_eval(output)
            except (ValueError, SyntaxError):
                continue

        if isinstance(output, dict):
            yield output


def extract_market_sources(result) -> list[dict]:
    """Extract market source metadata from agent tool outputs."""
    sources = {}

    for output in _iter_tool_outputs(result):
        url = output.get("source")
        symbol = output.get("symbol")

        if (
            symbol
            and isinstance(url, str)
            and url.startswith(YAHOO_SOURCE_PREFIX)
        ):
            sources[url] = {
                "title": f"Yahoo Finance — {symbol}",
                "url": url
            }

    return list(sources.values())


def extract_documentation_sources(result) -> list[dict]:
    """Extract Blink documentation source metadata from agent tool outputs."""
    sources = {}

    for output in _iter_tool_outputs(result):
        sections = output.get("sections")

        if not isinstance(sections, list):
            continue

        for section in sections:
            if not isinstance(section, dict):
                continue

            url = section.get("source")
            title = section.get("title")

            if (
                title
                and isinstance(url, str)
                and url.startswith(BLINK_SOURCE_PREFIX)
            ):
                sources[url] = {
                    "title": f"Blink — {title}",
                    "url": url
                }

    return list(sources.values())


def extract_sources(result) -> list[dict]:
    """Extract documentation and market sources, without duplicates."""
    sources = {}

    for source in (
        extract_documentation_sources(result)
        + extract_market_sources(result)
    ):
        sources.setdefault(source["url"], source)

    return list(sources.values())
