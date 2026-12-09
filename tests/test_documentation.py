from typing import get_args

import pytest

from tools import documentation


SAMPLE_DOCUMENT = """# Blink – מידע

הקדמה כללית.

מרכז העזרה: https://heyblink.com/support/

## השקעות ומסחר
מקור: https://heyblink.com/support-category/investments/

- הוראות Market ו-Limit.

## עמלות
מקור: https://heyblink.com/pricing/

- עמלה של $1.50 – €1.50.

## קריפטו

- ללא שורת מקור.

## מקורות נוספים

- אתר החברה: https://heyblink.com/
"""


@pytest.fixture
def sample_document(monkeypatch, tmp_path):
    document_path = tmp_path / "blink_help.md"
    document_path.write_text(SAMPLE_DOCUMENT, encoding="utf-8")
    monkeypatch.setattr(documentation, "DOCUMENT_PATH", document_path)


def test_get_blink_documentation():
    result = documentation.get_blink_documentation()

    assert [section["category"] for section in result["sections"]] == list(documentation.CATEGORY_TITLES)
    assert "Blink" in result["note"]
    assert "https://heyblink.com/support/" in result["note"]

    for section in result["sections"]:
        assert section["title"] == documentation.CATEGORY_TITLES[section["category"]]
        assert section["source"].startswith("https://heyblink.com/")
        assert section["content"]
        assert documentation.SOURCE_PREFIX not in section["content"]


@pytest.mark.parametrize(
    ("category", "source"),
    [
        ("investments", "https://heyblink.com/support-category/investments/"),
        ("fees", "https://heyblink.com/pricing/")
    ]
)
def test_get_blink_documentation_by_category(category, source):
    result = documentation.get_blink_documentation(category)

    assert len(result["sections"]) == 1
    assert result["sections"][0]["category"] == category
    assert result["sections"][0]["source"] == source
    assert result["note"]


def test_get_blink_documentation_unsupported_category():
    with pytest.raises(ValueError, match="Unsupported category: stocks"):
        documentation.get_blink_documentation("stocks")


def test_category_type_matches_category_titles():
    assert set(get_args(documentation.BlinkCategory)) == set(documentation.CATEGORY_TITLES)


def test_parse_documentation(sample_document):
    result = documentation.get_blink_documentation()

    assert result == {
        "note": "הקדמה כללית.\n\nמרכז העזרה: https://heyblink.com/support/",
        "sections": [
            {
                "category": "investments",
                "title": "השקעות ומסחר",
                "source": "https://heyblink.com/support-category/investments/",
                "content": "- הוראות Market ו-Limit."
            },
            {
                "category": "fees",
                "title": "עמלות",
                "source": "https://heyblink.com/pricing/",
                "content": "- עמלה של $1.50 – €1.50."
            },
            {
                "category": "crypto",
                "title": "קריפטו",
                "source": None,
                "content": "- ללא שורת מקור."
            }
        ]
    }


def test_parse_documentation_without_sections(monkeypatch, tmp_path):
    document_path = tmp_path / "blink_help.md"
    document_path.write_text("# Title\n\nIntro only.\n", encoding="utf-8")
    monkeypatch.setattr(documentation, "DOCUMENT_PATH", document_path)

    assert documentation.get_blink_documentation() == {
        "note": "Intro only.",
        "sections": []
    }


def test_missing_documentation_file(monkeypatch, tmp_path):
    monkeypatch.setattr(
        documentation,
        "DOCUMENT_PATH",
        tmp_path / "missing.md"
    )

    with pytest.raises(FileNotFoundError):
        documentation.get_blink_documentation()
