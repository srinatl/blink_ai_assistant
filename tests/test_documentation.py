import pytest

from tools import documentation


def test_get_blink_documentation():
    result = documentation.get_blink_documentation()

    assert isinstance(result, str)
    assert result.strip()
    assert "Blink" in result
    assert "https://heyblink.com/" in result


def test_missing_documentation_file(monkeypatch, tmp_path):
    monkeypatch.setattr(
        documentation,
        "DOCUMENT_PATH",
        tmp_path / "missing.md"
    )

    with pytest.raises(FileNotFoundError):
        documentation.get_blink_documentation()


def test_get_blink_documentation_reads_utf8_file(monkeypatch, tmp_path):
    content = "# Blink Help\n\nעמלות – €1.50 per trade\n"
    document_path = tmp_path / "blink_help.md"
    document_path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(documentation, "DOCUMENT_PATH", document_path)

    assert documentation.get_blink_documentation() == content
