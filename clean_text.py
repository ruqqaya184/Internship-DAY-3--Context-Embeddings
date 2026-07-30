"""
clean_text.py
--------------
Cleans raw scraped text using only the `re` module (+ str methods), as
specified in the Day 1 brief:
    - strip HTML tags        e.g. <p>, <b>, &mdash;, &amp;
    - strip Markdown markers e.g. *italic*, **bold**, ### headers, [text](url)
    - strip special characters (keep basic sentence punctuation)
    - strip numbers
"""

import re

HTML_TAG_RE = re.compile(r"<[^>]+>")
HTML_ENTITY_RE = re.compile(r"&[a-zA-Z#0-9]+;")
MD_HEADER_RE = re.compile(r"^#{1,6}\s*", flags=re.MULTILINE)
MD_BOLD_ITALIC_RE = re.compile(r"(\*\*\*|\*\*|\*|___|__|_)(.*?)\1")
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)]*)\)")
MD_BULLET_RE = re.compile(r"^\s*[-*+]\s+", flags=re.MULTILINE)
BRACKET_TAG_RE = re.compile(r"\[(IMAGE|CAPTION)\]", flags=re.IGNORECASE)
NUMBER_RE = re.compile(r"\d+([.,]\d+)?%?")
SPECIAL_CHAR_RE = re.compile(r"[^a-zA-Z\s.,!?']")
MULTI_SPACE_RE = re.compile(r"\s+")


def strip_html(text: str) -> str:
    text = HTML_TAG_RE.sub(" ", text)
    text = HTML_ENTITY_RE.sub(" ", text)
    return text


def strip_markdown(text: str) -> str:
    text = MD_LINK_RE.sub(r"\1", text)          # keep link text, drop URL
    text = MD_HEADER_RE.sub("", text)
    text = MD_BOLD_ITALIC_RE.sub(r"\2", text)    # keep inner text
    text = MD_BULLET_RE.sub("", text)
    text = BRACKET_TAG_RE.sub("", text)
    return text


def strip_numbers(text: str) -> str:
    return NUMBER_RE.sub(" ", text)


def strip_special_chars(text: str) -> str:
    return SPECIAL_CHAR_RE.sub(" ", text)


def normalize_whitespace(text: str) -> str:
    return MULTI_SPACE_RE.sub(" ", text).strip()


LINE_BREAK_RE = re.compile(r"[ \t]*\n[ \t]*")


def preserve_sentence_boundaries(text: str) -> str:
    """
    Day 1's cleaner collapsed all whitespace (including newlines) into a
    single space, which silently merges the last sentence of one line/
    section with the first sentence of the next (e.g. an unpunctuated
    section header like 'images' or 'tables' gets glued onto the next
    real sentence). For Day 2, sentence boundaries matter (TF-IDF
    retrieval, Word2Vec context windows), so we force a period at every
    line break *before* collapsing whitespace, unless the line already
    ends in sentence-ending punctuation.
    """
    lines = text.split("\n")
    fixed = []
    for line in lines:
        stripped = line.rstrip()
        if stripped and not re.search(r"[.!?]\s*$", stripped):
            stripped += "."
        fixed.append(stripped)
    return "\n".join(fixed)


def clean(text: str) -> str:
    text = preserve_sentence_boundaries(text)
    text = strip_html(text)
    text = strip_markdown(text)
    text = strip_numbers(text)
    text = strip_special_chars(text)
    text = normalize_whitespace(text)
    return text


def clean_corpus_file(in_path: str, out_path: str) -> str:
    with open(in_path, "r", encoding="utf-8") as f:
        raw = f.read()
    cleaned = clean(raw)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(cleaned)
    return cleaned


if __name__ == "__main__":
    sample = (
        "<p>The central bank raised interest rates by 0.25% on Tuesday, "
        "its 5th hike this year &mdash; a *surprising* move.</p>\n"
        "### Section header\n"
        "[IMAGE] Chart showing inflation rising to 4.8%"
    )
    print("BEFORE:\n", sample)
    print("\nAFTER:\n", clean(sample))

    import os
    os.makedirs("outputs", exist_ok=True)
    cleaned_text = clean_corpus_file("input_corpus.txt", "outputs/01_cleaned_corpus.txt")
    print(f"\nCleaned corpus written to outputs/01_cleaned_corpus.txt "
          f"({len(cleaned_text.split())} words)")
