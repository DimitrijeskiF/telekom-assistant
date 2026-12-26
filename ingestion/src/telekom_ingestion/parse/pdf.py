"""PDF to Markdown. A PDF has no paragraphs, headings or tables, only characters at positions and
drawn lines. Everything here is inferred from positions and font sizes."""

import io
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pdfplumber
from pdfplumber.page import Page

from telekom_ingestion.parse.normalize import table_row

MARGIN = 0.1  # share of the page height at the top and bottom that can hold a header or footer
SAME_HEIGHT = 3  # points
PARAGRAPH_GAP = 0.6  # white space between lines, as a share of the font size

_BULLET = re.compile(r"[•◦▪‣●]\s*")
_NUMBERED = re.compile(r"(\d{1,2})[.)]\s")
_PAGE_WORD = r"(?:page|страница|стр\.|faqja|faqe)"
_PAGE_NUMBER = re.compile(
    rf"(?:{_PAGE_WORD}\s*\d+(?:\s*(?:/|of|од|nga)\s*\d+)?|\d+\s*(?:/|of|од|nga)\s*\d+)",
    re.IGNORECASE,
)
_SPLIT_WORD = re.compile(r"(\w+)-$")
_SENTENCE_END = tuple(".!?:;“”\"')")


@dataclass(frozen=True)
class _Line:
    page: int
    top: float
    bottom: float
    page_height: float
    size: float  # font size
    text: str

    @property
    def in_margin(self) -> bool:
        edge = MARGIN * self.page_height
        return self.bottom <= edge or self.top >= self.page_height - edge


@dataclass(frozen=True)
class _Table:
    page: int
    top: float
    markdown: str


@dataclass
class _Block:
    """A heading, a paragraph or a list item."""

    level: int  # 0: body text
    marker: str  # "- ", "1. " or ""
    lines: list[_Line] = field(default_factory=list)


def pdf_to_markdown(content: bytes) -> tuple[str, tuple[str, ...]]:
    """The Markdown and the warnings."""
    items: list[_Line | _Table] = []
    sizes: Counter[float] = Counter()
    warnings = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        for page in pdf.pages:
            if not page.chars:
                warnings.append(f"page {page.page_number} has no text (a scan?)")
                continue
            sizes.update(round(char["size"], 1) for char in page.chars)
            items.extend(_page_items(page))

    lines = [item for item in items if isinstance(item, _Line)]
    furniture = {id(line) for line in lines if _is_furniture(line, lines)}
    kept = [item for item in items if id(item) not in furniture]
    return _to_markdown(kept, sizes), tuple(warnings)


def _page_items(page: Page) -> list[_Line | _Table]:
    """Text lines and tables from top to bottom."""
    # Many tables draw no line between rows, and then the rows would be read as one. Their vertical
    # lines are drawn row by row, though, so each end of a vertical line is a row boundary. That
    # also works when a cell wraps, where guessing from the text position does not.
    row_edges = {
        round(edge[side], 1)
        for edge in page.edges
        if edge["orientation"] == "v"
        for side in ("top", "bottom")
    }
    found = page.find_tables({"explicit_horizontal_lines": sorted(row_edges)})
    # A single row or column is a frame around text, not a table.
    tables = [table for table in found if len(table.rows) > 1 and len(table.columns) > 1]

    def outside_tables(obj: dict[str, Any]) -> bool:
        x, y = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
        return not any(
            x0 <= x <= x1 and top <= y <= bottom
            for x0, top, x1, bottom in (table.bbox for table in tables)
        )

    items: list[_Line | _Table] = [
        _Table(page.page_number, table.bbox[1], _table_markdown(table.extract()))
        for table in tables
    ]
    for line in page.filter(outside_tables).extract_text_lines():
        size = Counter(round(char["size"], 1) for char in line["chars"]).most_common(1)[0][0]
        items.append(
            _Line(page.page_number, line["top"], line["bottom"], page.height, size, line["text"])
        )
    return sorted(items, key=lambda item: item.top)


def _table_markdown(rows: list[list[str | None]]) -> str:
    cells = [
        [join_lines((cell or "").splitlines()).replace("|", r"\|") for cell in row] for row in rows
    ]
    header, *body = cells
    return "\n".join(table_row(row) for row in (header, ["---"] * len(header), *body))


def _is_furniture(line: _Line, lines: Sequence[_Line]) -> bool:
    """A page number, or a running header or footer: the same text at the same height on at least
    half of the pages. Digits are ignored, because they often count the pages."""
    if not line.in_margin:
        return False
    text = line.text.strip(" -–—")
    if text == str(line.page) or _PAGE_NUMBER.fullmatch(text):
        return True
    page_count = max(other.page for other in lines)
    pages = {
        other.page
        for other in lines
        if abs(other.top - line.top) <= SAME_HEIGHT and _mask(other.text) == _mask(line.text)
    }
    return len(pages) >= max(2, page_count / 2)


def _mask(text: str) -> str:
    return re.sub(r"\d+", "#", text)


def _to_markdown(items: Sequence[_Line | _Table], sizes: Counter[float]) -> str:
    # The most common size is body text; every larger one is a heading level, largest first.
    body_size = sizes.most_common(1)[0][0] if sizes else 0
    used = {item.size for item in items if isinstance(item, _Line)}
    heading_sizes = sorted((size for size in used if size > body_size * 1.05), reverse=True)
    levels = {size: min(level, 6) for level, size in enumerate(heading_sizes, start=1)}

    blocks: list[_Block | _Table] = []
    for item in items:
        if isinstance(item, _Table):
            blocks.append(item)
            continue
        level = levels.get(item.size, 0)
        previous = blocks[-1] if blocks and isinstance(blocks[-1], _Block) else None
        marker = "" if level else _list_marker(item, previous)
        if previous is None or marker or not _continues(item, level, previous):
            blocks.append(_Block(level, marker, [item]))
        else:
            previous.lines.append(item)

    full_text = "\n".join(item.text for item in items if isinstance(item, _Line))
    parts: list[str] = []
    was_item = False
    for block in blocks:
        is_item = isinstance(block, _Block) and block.marker != ""
        if parts:
            parts.append("\n" if is_item and was_item else "\n\n")
        parts.append(_render(block, full_text))
        was_item = is_item
    return "".join(parts)


def _list_marker(line: _Line, previous: _Block | None) -> str:
    if _BULLET.match(line.text):
        return "- "
    if match := _NUMBERED.match(line.text):
        # Only the next number of the list: "15. март" can also be the middle of a sentence.
        last = _NUMBERED.match(previous.marker) if previous else None
        if int(match[1]) == (int(last[1]) + 1 if last else 1):
            return f"{match[1]}. "
    return ""


def _continues(line: _Line, level: int, block: _Block) -> bool:
    """Whether `line` belongs to the same heading, paragraph or list item as the line before."""
    last = block.lines[-1]
    if level != block.level or line.size != last.size:
        return False
    if line.page == last.page:
        return line.top - last.bottom <= PARAGRAPH_GAP * line.size
    # Across a page break there is no gap to measure, so look at the sentence.
    return not last.text.endswith(_SENTENCE_END) and line.text[:1].islower()


def _render(block: _Block | _Table, full_text: str) -> str:
    if isinstance(block, _Table):
        return block.markdown
    texts = [line.text for line in block.lines]
    if block.marker:
        texts[0] = (_BULLET if block.marker == "- " else _NUMBERED).sub("", texts[0], count=1)
    prefix = f"{'#' * block.level} " if block.level else block.marker
    return prefix + join_lines(texts, full_text)


def join_lines(lines: Sequence[str], full_text: str = "") -> str:
    """Join the lines of one paragraph and rejoin words that were split at a line end.

    A hyphen at the end of a line is ambiguous: "интер-/нет" is one word, but "онлајн-/услуга" has
    a hyphen of its own. It stays when the part before it is not a lowercase word (SIM-, 15-, е-)
    or when `full_text` has the hyphenated word elsewhere."""
    joined = ""
    for line in (line.strip() for line in lines):
        split = _SPLIT_WORD.search(joined)
        if joined.endswith("\u00ad"):  # a soft hyphen only ever marks a split
            joined = joined[:-1] + line
        elif split is None:
            joined = f"{joined} {line}".strip()
        else:
            left = split[1]
            right = re.match(r"\w*", line)
            whole = f"{left}-{right[0] if right else ''}"
            is_split = (
                line[:1].islower() and left.islower() and len(left) > 1 and whole not in full_text
            )
            joined = (joined[:-1] if is_split else joined) + line
    return joined
