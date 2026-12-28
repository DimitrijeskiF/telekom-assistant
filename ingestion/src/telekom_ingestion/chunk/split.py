"""Cut Markdown into units that must stay whole, and pack units into chunks."""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from telekom_tokens import estimate_tokens

from telekom_ingestion.chunk.model import ChunkError
from telekom_ingestion.parse.sections import table_line_ranges

_PARAGRAPH = re.compile(r".+?(?:\n{2,}|\Z)", re.DOTALL)
_WORD = re.compile(r"\s*\S+\s*")
# A sentence ends at a line end (list items) or at . ! ? … before a space. Not when a lowercase
# letter follows ("12 ден. месечно"), and not after the number of a list item ("1. Исклучете").
_SENTENCE_END = re.compile(r"\n+|[.!?…][\"“”»)]* +")
_LIST_NUMBER = re.compile(r"\s*\d+\. +")


@dataclass(frozen=True)
class Unit:
    """An exact piece of the text with the whitespace after it: joined units are the text again."""

    text: str
    # On every table row after the first: the header to repeat if a chunk starts with this row.
    table_header: str = ""


def fixed_units(text: str) -> list[Unit]:
    """Words, and whole table rows."""
    units: list[Unit] = []
    for block, is_table in _blocks(text):
        units += _rows(block) if is_table else _words(block)
    return units


def recursive_units(text: str, limit: int) -> list[Unit]:
    """Whole paragraphs and tables. Only one that is over the limit is cut further: a table into
    rows, a paragraph into sentences, and a sentence into words."""
    units: list[Unit] = []
    for block, is_table in _blocks(text):
        if is_table:
            units += [Unit(block)] if _fits(block, limit) else _rows(block)
            continue
        for paragraph in _PARAGRAPH.findall(block):
            if _fits(paragraph, limit):
                units.append(Unit(paragraph))
                continue
            for sentence in _sentences(paragraph):
                units += [Unit(sentence)] if _fits(sentence, limit) else _words(sentence)
    return units


def pack(units: Sequence[Unit], limit: int, overlap: int = 0) -> list[str]:
    """Fill each chunk with as many units as fit. A chunk repeats the last units of the one before,
    up to `overlap` tokens, but fewer if the next unit would not fit after them."""
    chunks = []
    start = end = 0  # the chunk is units[start:end]; units[:end] are done
    while end < len(units):
        while start < end and not _fits(_render(units[start : end + 1]), limit):
            start += 1
        if not _fits(_render(units[start : end + 1]), limit):
            raise ChunkError(f"over {limit} tokens and cannot be cut: {units[end].text[:60]!r}")
        end += 1
        while end < len(units) and _fits(_render(units[start : end + 1]), limit):
            end += 1
        chunks.append(_render(units[start:end]))
        start = end
        while start > 0 and _fits(_join(units[start - 1 : end]), overlap):
            start -= 1
    return chunks


def _blocks(text: str) -> Iterator[tuple[str, bool]]:
    """(text, is it a table), in order. Blank lines after a table belong to it."""
    lines = text.splitlines(keepends=True)
    done = 0
    for first, after in table_line_ranges(text):
        while after < len(lines) and not lines[after].strip():
            after += 1
        if first > done:
            yield "".join(lines[done:first]), False
        yield "".join(lines[first:after]), True
        done = after
    if done < len(lines):
        yield "".join(lines[done:]), False


def _rows(table: str) -> list[Unit]:
    """The first unit is the header with the first row, so that no chunk ends with a bare header."""
    lines = table.splitlines(keepends=True)
    header = "".join(lines[:2])
    rows = [Unit("".join(lines[:3]))]
    for line in lines[3:]:
        if line.strip():
            rows.append(Unit(line, header))
        else:
            rows[-1] = Unit(rows[-1].text + line, rows[-1].table_header)
    return rows


def _sentences(paragraph: str) -> Iterator[str]:
    start = 0
    for match in _SENTENCE_END.finditer(paragraph):
        end = match.end()
        sentence = paragraph[start:end]
        if not match[0].startswith("\n") and (
            paragraph[end : end + 1].islower() or _LIST_NUMBER.fullmatch(sentence)
        ):
            continue
        yield sentence
        start = end
    if start < len(paragraph):
        yield paragraph[start:]


def _words(text: str) -> list[Unit]:
    return [Unit(word) for word in _WORD.findall(text)]


def _join(units: Sequence[Unit]) -> str:
    # Not strip(): spaces at the start of a line nest lists.
    return "".join(unit.text for unit in units).strip("\n").rstrip()


def _render(units: Sequence[Unit]) -> str:
    return units[0].table_header + _join(units)


def _fits(text: str, limit: int) -> bool:
    return estimate_tokens(text.strip("\n").rstrip()) <= limit
