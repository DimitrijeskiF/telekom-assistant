"""One test per HTML cleaning rule."""

import pytest
from telekom_ingestion.parse.html import html_to_markdown
from telekom_ingestion.parse.normalize import normalize_markdown


def parse(html: str) -> str:
    return normalize_markdown(html_to_markdown(html.encode()))


@pytest.mark.parametrize("tag", ["nav", "footer", "script", "style", "noscript", "template"])
def test_furniture_is_removed(tag: str) -> None:
    assert parse(f"<body><{tag}>furniture</{tag}><p>text</p></body>") == "text"
    assert parse(f"<main><{tag}>furniture</{tag}><p>text</p></main>") == "text"


def test_only_main_is_used_when_present() -> None:
    assert parse("<body><div>menu</div><main><p>text</p></main></body>") == "text"


def test_title_inside_a_header_element_is_kept() -> None:
    assert parse("<body><header><h1>Max</h1></header><p>text</p></body>") == "# Max\n\ntext"


def test_page_title_and_comments_are_left_out() -> None:
    page = "<head><title>Max | TelekomMK</title></head><body><!-- todo --><p>text</p></body>"
    assert parse(page) == "text"


def test_source_line_breaks_are_spaces() -> None:
    assert parse("<p>one\n    two</p>") == "one two"


def test_lists_and_entities() -> None:
    page = "<ul><li>a &amp; b</li><li>c_d*</li></ul><ol><li>x</li><li>y</li></ol>"
    assert parse(page) == "- a & b\n- c_d*\n\n1. x\n2. y"


def test_table_stays_a_table() -> None:
    page = "<table><tr><th>Plan</th><th>Price</th></tr><tr><td>Max</td><td>1|2</td></tr></table>"
    assert parse(page) == "| Plan | Price |\n| --- | --- |\n| Max | 1\\|2 |"


def test_first_row_is_the_header_when_a_table_has_none() -> None:
    page = "<table><tr><td>Plan</td><td>Price</td></tr><tr><td>Max</td><td>1</td></tr></table>"
    assert parse(page) == "| Plan | Price |\n| --- | --- |\n| Max | 1 |"
