import ast


def extract_market_sources(result) -> list[dict]:
    """Extract market source metadata from agent tool outputs."""
    sources = {}

    for item in result.new_items:
        if item.type != "tool_call_output_item":
            continue

        output = item.output

        if isinstance(output, str):
            try:
                output = ast.literal_eval(output)
            except (ValueError, SyntaxError):
                continue

        if not isinstance(output, dict):
            continue

        url = output.get("source")
        symbol = output.get("symbol")

        if (
            symbol
            and isinstance(url, str)
            and url.startswith("https://finance.yahoo.com/quote/")
        ):
            sources[url] = {
                "title": f"Yahoo Finance — {symbol}",
                "url": url
            }

    return list(sources.values())