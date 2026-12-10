import json
import re
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import pandas as pd
from agents import Runner, SQLiteSession

from blink_ai_assistant import blink_agent, MAX_TURNS
from source_handler import extract_sources


ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = ROOT_DIR / "evaluation" / "data" / "evaluation_dataset.json"

SYNTHETIC_DATA_PATH = (
    ROOT_DIR / "evaluation" / "data" / "synthetic_market_data.json"
)


class SyntheticTicker:

    def __init__(self, symbol):
        self.symbol = symbol

        data = json.loads(
            SYNTHETIC_DATA_PATH.read_text(encoding="utf-8")
        )

        self.history_metadata = {
            "currency": data["price_currency"],
            "data_mode": data["data_mode"]
        }

        self.series = next(
            (
                item["history"]
                for item in data["series"]
                if item["symbol"] == symbol
            ),
            []
        )

    def history(self, **kwargs):
        if not self.series:
            return pd.DataFrame()

        df = pd.DataFrame(self.series)

        df["Date"] = pd.to_datetime(df.pop("date"))
        df = df.set_index("Date")

        # Test-only placeholders because the supplied
        # synthetic data contains closing prices only.
        df["High"] = df["Close"]
        df["Low"] = df["Close"]

        return df


def extract_tool_calls(result):
    calls = []

    for item in result.new_items:
        if item.type != "tool_call_item":
            continue

        raw_item = item.raw_item

        if raw_item.type == "web_search_call":
            calls.append({
                "name": "web_search"
            })
        else:
            calls.append({
                "name": raw_item.name,
                "arguments": json.loads(raw_item.arguments)
            })

    return calls


def format_conversation(questions, answers):
    lines = []

    for question, answer in zip(questions, answers):
        lines.append(f"User: {question}")
        lines.append(f"Assistant: {answer}")

    return "\n".join(lines[:-1])


def evaluate_case(case):
    start_time = perf_counter()

    questions = [case["question"], *case.get("follow_up_questions", [])]
    session = SQLiteSession(case["id"])
    market_data_patch = (
        patch("tools.market_data.yf.Ticker", SyntheticTicker)
        if case["category"] == "market_data"
        else nullcontext()
    )

    results = []

    with market_data_patch:
        for question in questions:
            results.append(Runner.run_sync(
                blink_agent,
                question,
                session=session,
                max_turns=MAX_TURNS
            ))

    elapsed = perf_counter() - start_time

    answers = [result.final_output for result in results]
    answer = answers[-1]
    tool_calls = [
        call for result in results for call in extract_tool_calls(result)
    ]
    actual_tools = {call["name"] for call in tool_calls}
    sources = [
        source for result in results for source in extract_sources(result)
    ]

    checks = {}

    if "expected_tools" in case:
        checks["tool_selection"] = (
            actual_tools == set(case["expected_tools"])
        )

    for tool_name, arguments in case.get("expected_arguments", {}).items():
        checks[f"{tool_name}_arguments"] = any(
            call["name"] == tool_name
            and all(
                call.get("arguments", {}).get(key) == value
                for key, value in arguments.items()
            )
            for call in tool_calls
        )

    if "expected_sources" in case:
        source_urls = {source["url"] for source in sources}
        checks["sources"] = set(case["expected_sources"]) <= source_urls

    if "must_not_contain" in case:
        checks["must_not_contain"] = not any(
            phrase in text
            for text in answers
            for phrase in case["must_not_contain"]
        )

    if "must_not_match" in case:
        checks["must_not_match"] = not any(
            re.search(pattern, text)
            for text in answers
            for pattern in case["must_not_match"]
        )

    if case["id"] == "web_001":
        checks["expected_time"] = "20:00" in answer

    if case["id"] == "market_001":
        checks["percentage_change"] = bool(
            re.search(r"(?<![\d.,\-−])\+?5(?:\.0+)?\s*%", answer)
        )

        checks["symbol_argument"] = any(
            call["name"] == "get_market_data"
            and call.get("arguments", {}).get("symbol", "").upper()
            == "DEMOA"
            for call in tool_calls
        )

    if case["id"] == "market_002":
        checks["latest_price"] = bool(
            re.search(r"(?<![\d.,])105(?:\.0+)?(?![\d.,]*\d)", answer)
        )

    usages = [result.context_wrapper.usage for result in results]

    return {
        "id": case["id"],
        "category": case["category"],
        "question": (
            format_conversation(questions, answers)
            if len(questions) > 1
            else case["question"]
        ),
        "expected": case.get(
            "expected_answer",
            case.get("expected_behavior")
        ),
        "answer": answer,
        "previous_answers": answers[:-1],
        "tool_calls": tool_calls,
        "sources": sources,
        "automated_checks": checks,
        "automated_passed": (
            all(checks.values()) if checks else None
        ),
        "manual_review_required": True,
        "latency_seconds": round(elapsed, 2),
        "llm_calls": sum(usage.requests for usage in usages),
        "input_tokens": sum(usage.input_tokens for usage in usages),
        "output_tokens": sum(usage.output_tokens for usage in usages)
    }


def main():
    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    results = []

    for case in dataset:
        print(f"\nEvaluating: {case['id']}")

        try:
            result = evaluate_case(case)
            results.append(result)

            print(json.dumps(
                result,
                ensure_ascii=False,
                indent=2
            ))

        except Exception as error:
            results.append({
                "id": case["id"],
                "error": str(error)
            })

            print(f"Evaluation failed: {error}")

    output_path = ROOT_DIR / "evaluation" / "results" / "results.json"

    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()