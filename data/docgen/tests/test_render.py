"""The three output formats, rendered from one Markdown body."""

import io
from datetime import date

import pytest
from pypdf import PdfReader
from telekom_docs.content import Doc
from telekom_docs.model import DocMeta, Language
from telekom_docs.render import render

BODY = """Редовна цена & услови.

## Што добивате

| Тарифа | Цена |
|---|---|
| Smart | 699 ден. |
| Max | 1599 ден. |

- Прва ставка
- Втора ставка

1. Чекор **еден**
2. Чекор два
"""


def make_doc(suffix: str, body: str = BODY, language: Language = "mk") -> Doc:
    meta = DocMeta(
        doc_id="example",
        title="Ценовник <2026>",
        language=language,
        category="tariffs",
        version=1,
        effective_date=date(2025, 12, 1),
        audience="public",
        tenant_id=None,
        source_path=f"tariffs/example-v1.{suffix}",
    )
    return Doc(meta, body)


def pdf_text(content: bytes) -> str:
    return "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(content)).pages)


def test_markdown_has_the_title_as_heading() -> None:
    text = render(make_doc("md")).decode()
    assert text.startswith("# Ценовник <2026>\n\nРедовна цена & услови.\n")
    assert text.endswith("2. Чекор два\n")


def test_html_is_a_full_page() -> None:
    text = render(make_doc("html")).decode()
    assert text.startswith('<!DOCTYPE html>\n<html lang="mk">')
    assert "<h1>Ценовник &lt;2026&gt;</h1>" in text
    assert "<td>1599 ден.</td>" in text
    assert "<nav>" in text
    assert "<footer>" in text


def test_pdf_text_can_be_read_back() -> None:
    # Cyrillic needs an embedded Unicode font with a ToUnicode map; without it the page looks
    # right but parsers read garbage.
    text = pdf_text(render(make_doc("pdf")))
    for expected in ("Ценовник <2026>", "Што добивате", "1599 ден.", "Втора ставка", "Чекор еден"):
        assert expected in text


def test_pdf_keeps_albanian_letters() -> None:
    text = pdf_text(render(make_doc("pdf", "Çmimi është i njëjtë.", "sq")))
    assert "Çmimi është i njëjtë." in text


def test_pdf_metadata() -> None:
    info = PdfReader(io.BytesIO(render(make_doc("pdf")))).metadata
    assert info is not None
    assert info.title == "Ценовник <2026>"
    assert info.creation_date is not None
    assert info.creation_date.date() == date(2025, 12, 1)


@pytest.mark.parametrize("suffix", ["md", "html", "pdf"])
def test_rendering_twice_gives_the_same_bytes(suffix: str) -> None:
    assert render(make_doc(suffix)) == render(make_doc(suffix))
