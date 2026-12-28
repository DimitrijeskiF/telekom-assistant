"""Split normalized Markdown into sections."""

from itertools import pairwise

from markdown_it import MarkdownIt
from markdown_it.token import Token

from telekom_ingestion.parse.model import Section

_markdown = MarkdownIt("commonmark").enable("table")


def split_sections(text: str, title: str) -> tuple[Section, ...]:
    """One section per heading. `title` (from the manifest) is the root of the path; a level 1
    heading in the text takes its place."""
    lines = text.splitlines()
    tokens = _markdown.parse(text)
    # (level, heading, first line of the heading, first line after it)
    headings = [(1, title, 0, 0)]
    for token, inline in pairwise(tokens):
        if token.type == "heading_open" and token.level == 0 and token.map:
            headings.append((int(token.tag[1:]), _plain_text(inline), *token.map))

    sections = []
    path: list[tuple[int, str]] = []
    for i, (level, heading, _, start) in enumerate(headings):
        path = [entry for entry in path if entry[0] < level] + [(level, heading)]
        following = headings[i + 1] if i + 1 < len(headings) else None
        body = "\n".join(lines[start : following[2] if following else None]).strip("\n")
        # Without text of its own a heading is still visible in the paths of its subheadings.
        # The first entry is the manifest title, not a heading of the text.
        has_subheading = following is not None and following[0] > level
        if body or not (has_subheading or i == 0):
            sections.append(Section(tuple(name for _, name in path), body))
    return tuple(sections)


def count_tables(text: str) -> int:
    return len(table_line_ranges(text))


def table_line_ranges(text: str) -> list[tuple[int, int]]:
    """(first line, line after the last) of every table."""
    return [
        (token.map[0], token.map[1])
        for token in _markdown.parse(text)
        if token.type == "table_open" and token.map
    ]


def _plain_text(inline: Token) -> str:
    """The heading without markup such as ** or a link target."""
    return "".join(child.content for child in inline.children or ()).strip()
