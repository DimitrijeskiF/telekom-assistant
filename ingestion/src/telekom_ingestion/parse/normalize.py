"""Cleaning rules for every format. They work on Markdown and give the same content one spelling,
so that it also has one content_hash."""

import re
import unicodedata

# Soft hyphen, zero-width space / non-joiner / joiner, word joiner, byte order mark.
_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"))
_FENCE = re.compile(r"\s*(```|~~~)")
_BULLET = re.compile(r"[*+•-] (?![-*\s]*$)")  # the lookahead leaves "* * *" alone
_UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")
_SEPARATOR_CELL = re.compile(r":?-+:?")
_WORD = re.compile(r"[^\W\d_]+")
_CYRILLIC = re.compile(r"[\u0400-\u04ff]")
_LATIN = re.compile(r"[A-Za-z\u00c0-\u024f]")


def normalize_markdown(text: str) -> str:
    # Invisible characters first: one of them could keep a letter and its accent apart.
    text = unicodedata.normalize("NFC", text.translate(_INVISIBLE))
    lines: list[str] = []
    in_code = False
    for line in text.splitlines():
        is_fence = _FENCE.match(line) is not None
        if in_code or is_fence:
            lines.append(line)
            in_code = in_code != is_fence
            continue
        cleaned = _normalize_line(line)
        if cleaned or (lines and lines[-1]):  # at most one blank line in a row
            lines.append(cleaned)
    return "\n".join(lines).strip("\n")


def _normalize_line(line: str) -> str:
    content = " ".join(line.split())  # split() also splits at non-breaking spaces
    if not content:
        return ""
    if content.startswith("|"):
        return table_row(_UNESCAPED_PIPE.split(content.strip()[1:].removesuffix("|")))
    if _BULLET.match(content):
        content = f"- {content[2:]}"
    # Indentation is structure in Markdown: it nests lists.
    expanded = line.expandtabs(4)
    return " " * (len(expanded) - len(expanded.lstrip())) + content


def table_row(cells: list[str]) -> str:
    """One row of a Markdown table. Pipes inside a cell must be escaped already."""
    cells = [cell.strip() for cell in cells]
    if all(_SEPARATOR_CELL.fullmatch(cell) for cell in cells):
        cells = ["---"] * len(cells)
    return f"| {' | '.join(cells)} |"


def mixed_script_words(text: str) -> tuple[str, ...]:
    """Words with both Cyrillic and Latin letters, in order, each once. They look right on screen,
    but a keyword search for the correctly typed word does not find them."""
    words = dict.fromkeys(_WORD.findall(text))
    return tuple(word for word in words if _CYRILLIC.search(word) and _LATIN.search(word))
