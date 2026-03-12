import re # for regex operations

def clean_text(text: str) -> str:
    if not text:
        return ""

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove excessive spaces/tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Collapse too many blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Join awkward single newlines inside paragraphs
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    text = text.strip()  # Final trim
    return text