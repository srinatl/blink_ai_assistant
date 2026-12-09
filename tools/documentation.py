from pathlib import Path

DOCUMENT_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "blink_help.md"
)


def get_blink_documentation() -> str:
    """Retrieve Blink help documentation covering application
    functionality, trading orders, fees, taxation, deposits,
    withdrawals and account management.
    """
    return DOCUMENT_PATH.read_text(encoding="utf-8")


if __name__ == "__main__":
    documentation = get_blink_documentation()
    print(documentation)
    print(f"\nTotal characters: {len(documentation)}")