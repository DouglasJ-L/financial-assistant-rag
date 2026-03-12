from src.ingestion.cleaners import clean_text


def test_clean_text_normalizes_spaces_and_newlines():
    raw = "Line one.\r\nLine two.\n\n\nLine\t\tthree."
    cleaned = clean_text(raw)

    assert "\r" not in cleaned
    assert "\n\n\n" not in cleaned
    assert "  " not in cleaned
    assert "Line one. Line two." in cleaned
