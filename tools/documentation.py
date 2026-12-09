import re
from pathlib import Path
from typing import Literal

DOCUMENT_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "blink_help.md"
)

SOURCE_PREFIX = "מקור:"

BlinkCategory = Literal[
    "onboarding",
    "investments",
    "deposits_withdrawals",
    "fees",
    "taxes",
    "account",
    "recurring_investment",
    "blinkids",
    "about",
    "friends_program",
    "crypto"
]

CATEGORY_TITLES = {
    "onboarding": "הצטרפות ופתיחת חשבון",
    "investments": "השקעות ומסחר",
    "deposits_withdrawals": "הפקדות ומשיכות",
    "fees": "עמלות",
    "taxes": "מיסוי",
    "account": "ניהול החשבון",
    "recurring_investment": "השקעה קבועה",
    "blinkids": "Blinkids",
    "about": "אודות Blink",
    "friends_program": "תוכנית החברים",
    "crypto": "קריפטו"
}

TITLE_CATEGORIES = {title: category for category, title in CATEGORY_TITLES.items()}


def parse_documentation(text: str) -> dict:
    """Split the help document into its known sections, each with
    its own source URL. Unknown sections are skipped."""

    intro, *raw_sections = re.split(r"^## ", text, flags=re.MULTILINE)

    note = "\n".join(
        line for line in intro.splitlines()
        if not line.startswith("# ")
    ).strip()

    sections = []

    for raw_section in raw_sections:
        title, _, body = raw_section.partition("\n")
        title = title.strip()
        category = TITLE_CATEGORIES.get(title)

        if category is None:
            continue

        source = None
        content_lines = []

        for line in body.splitlines():
            if source is None and line.startswith(SOURCE_PREFIX):
                source = line.removeprefix(SOURCE_PREFIX).strip()
            else:
                content_lines.append(line)

        sections.append({
            "category": category,
            "title": title,
            "source": source,
            "content": "\n".join(content_lines).strip()
        })

    return {"note": note, "sections": sections}


def get_blink_documentation(category: BlinkCategory | None = None) -> dict:
    """Retrieve Blink help documentation covering application
    functionality, trading orders, fees, taxation, deposits,
    withdrawals and account management. Each section includes
    the URL of its source page.

    Args:
        category: Documentation topic to retrieve. Omit it to
            retrieve all topics.
    """

    if category is not None and category not in CATEGORY_TITLES:
        raise ValueError(f"Unsupported category: {category}")

    documentation = parse_documentation(
        DOCUMENT_PATH.read_text(encoding="utf-8")
    )

    if category is not None:
        documentation["sections"] = [
            section for section in documentation["sections"]
            if section["category"] == category
        ]

    return documentation


if __name__ == "__main__":
    import json

    print(json.dumps(
        get_blink_documentation("investments"),
        ensure_ascii=False,
        indent=2
    ))
