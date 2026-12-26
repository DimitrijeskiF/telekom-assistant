"""Render a Doc as Markdown, HTML or PDF. Every format starts from the same Markdown body."""

from datetime import UTC, datetime, time
from html import escape
from pathlib import Path, PurePosixPath

from fpdf import FPDF, FontFace, TextStyle
from markdown_it import MarkdownIt

from telekom_docs.content import Doc

FONTS_DIR = Path(__file__).resolve().parents[2] / "fonts"
FONT = "DejaVu"
HEADING_COLOR = "#a3005c"

_markdown = MarkdownIt("commonmark").enable("table")

# Page furniture around the content, as on a real site. It is not part of the document, so the
# ingestion parser has to leave it out.
_NAV = {
    "mk": ("Почетна", "Тарифи", "Роаминг", "Поддршка"),
    "en": ("Home", "Plans", "Roaming", "Support"),
    "sq": ("Ballina", "Tarifat", "Roaming", "Ndihma"),
}
_FOOTER = {
    "mk": "© TelekomMK. Сите права се задржани. Политика за приватност | Колачиња",
    "en": "© TelekomMK. All rights reserved. Privacy policy | Cookies",
    "sq": "© TelekomMK. Të gjitha të drejtat e rezervuara. Politika e privatësisë | Cookies",
}


def render(doc: Doc) -> bytes:
    """The file content, in the format that the suffix of source_path names."""
    match PurePosixPath(doc.meta.source_path).suffix:
        case ".md":
            return f"# {doc.meta.title}\n\n{doc.body.strip()}\n".encode()
        case ".html":
            return _html_page(doc).encode()
        case ".pdf":
            return _pdf(doc)
        case suffix:
            raise ValueError(f"no renderer for {suffix}")


def _html_content(doc: Doc) -> str:
    return f"<h1>{escape(doc.meta.title)}</h1>\n{_markdown.render(doc.body)}"


def _html_page(doc: Doc) -> str:
    language = doc.meta.language
    links = "\n".join(f'    <a href="#">{label}</a>' for label in _NAV[language])
    return f"""<!DOCTYPE html>
<html lang="{language}">
<head>
  <meta charset="utf-8">
  <title>{escape(doc.meta.title)} | TelekomMK</title>
</head>
<body>
  <nav>
{links}
  </nav>
  <main>
{_html_content(doc)}  </main>
  <footer>{_FOOTER[language]}</footer>
</body>
</html>
"""


def _pdf(doc: Doc) -> bytes:
    pdf = FPDF(format="A4")
    # fpdf2 stamps the current time by default, which would change the file on every run.
    pdf.set_creation_date(datetime.combine(doc.meta.effective_date, time(), tzinfo=UTC))
    pdf.set_title(doc.meta.title)
    pdf.set_author("TelekomMK")
    pdf.set_lang(doc.meta.language)
    # The built-in PDF fonts have no Cyrillic, so embed one that does. Only used glyphs are kept.
    pdf.add_font(FONT, style="", fname=FONTS_DIR / "DejaVuSans.ttf")
    pdf.add_font(FONT, style="B", fname=FONTS_DIR / "DejaVuSans-Bold.ttf")
    pdf.add_page()
    pdf.set_font(FONT, size=10)
    content = (
        _html_content(doc)
        .replace("<table>", '<table border="1" cellpadding="2">')
        .replace("<td>", '<td align="left">')  # the default is justified text
    )
    pdf.write_html(
        content,
        font_family=FONT,
        tag_styles={
            "h1": TextStyle(color=HEADING_COLOR, font_style="B", font_size_pt=18, b_margin=1),
            "h2": TextStyle(
                color=HEADING_COLOR, font_style="B", font_size_pt=13, t_margin=4, b_margin=0.5
            ),
            "strong": FontFace(emphasis="BOLD"),
        },
    )
    return bytes(pdf.output())
