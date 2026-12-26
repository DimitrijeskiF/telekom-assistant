"""One test per PDF cleaning rule, on small PDFs built here: the knowledge base has only
one-page PDFs without headers, footers or split words."""

from collections.abc import Sequence

import pytest
from fpdf import FPDF
from telekom_docs.render import FONT, FONTS_DIR
from telekom_ingestion.parse.normalize import normalize_markdown
from telekom_ingestion.parse.pdf import join_lines, pdf_to_markdown

TOP, MIDDLE, BOTTOM = 10, 150, 285  # mm on an A4 page
type Item = tuple[float, str] | tuple[float, str, float]  # (y, text[, font size])


def make_pdf(*pages: Sequence[Item]) -> bytes:
    pdf = FPDF(format="A4")
    pdf.add_font(FONT, fname=FONTS_DIR / "DejaVuSans.ttf")
    pdf.set_auto_page_break(False)
    for items in pages:
        pdf.add_page()
        for y, text, *size in items:
            pdf.set_font(FONT, size=size[0] if size else 10)
            pdf.text(20, y, text)
    return bytes(pdf.output())


def parse(*pages: Sequence[Item]) -> str:
    markdown, _ = pdf_to_markdown(make_pdf(*pages))
    return normalize_markdown(markdown)


def test_repeated_header_and_footer_are_removed() -> None:
    pages = [
        [(TOP, "TelekomMK Ценовник"), (100, f"Текст {word}."), (BOTTOM, f"Верзија 1, лист {n}")]
        for n, word in enumerate(("прв", "втор", "трет"), start=1)
    ]
    assert parse(*pages) == "Текст прв.\n\nТекст втор.\n\nТекст трет."


def test_repeated_line_in_the_middle_of_the_page_is_kept() -> None:
    assert parse([(MIDDLE, "Важно.")], [(MIDDLE, "Важно.")]) == "Важно.\n\nВажно."


def test_different_lines_in_the_margin_are_kept() -> None:
    assert parse([(TOP, "Прва.")], [(TOP, "Втора.")]) == "Прва.\n\nВтора."


@pytest.mark.parametrize(
    "label", ["1", "- 1 -", "Page 1 of 5", "Страница 1 од 5", "Faqja 1", "1/5"]
)
def test_page_number_is_removed(label: str) -> None:
    assert parse([(MIDDLE, "Текст."), (BOTTOM, label)]) == "Текст."


def test_number_that_is_not_a_page_number_is_kept() -> None:
    assert parse([(MIDDLE, "Цена:"), (BOTTOM, "1599")]) == "Цена:\n\n1599"
    assert parse([(MIDDLE, "1")]) == "1"


def test_font_sizes_become_heading_levels() -> None:
    page = [(30, "Max", 18), (45, "Роаминг", 13), (55, "Роамингот е вклучен во тарифата.")]
    assert parse(page) == "# Max\n\n## Роаминг\n\nРоамингот е вклучен во тарифата."


def test_wrapped_lines_are_joined_and_gaps_start_a_paragraph() -> None:
    page = [(50, "Прва реченица"), (54, "продолжува."), (64, "Нов пасус.")]
    assert parse(page) == "Прва реченица продолжува.\n\nНов пасус."


def test_bullets_become_list_items() -> None:
    page = [(50, "Услови:"), (54, "• прво"), (58, "продолжува"), (62, "• второ")]
    assert parse(page) == "Услови:\n\n- прво продолжува\n- второ"


def test_numbered_items_follow_each_other() -> None:
    # "15. " continues a sentence: a list would start at 1.
    page = [(50, "Рокот е до"), (54, "15. март."), (64, "1. Отворете"), (68, "2. Потврдете")]
    assert parse(page) == "Рокот е до 15. март.\n\n1. Отворете\n2. Потврдете"


def test_sentence_continues_on_the_next_page() -> None:
    pages = [[(270, "Цената важи до")], [(30, "крајот на месецот.")]]
    assert parse(*pages) == "Цената важи до крајот на месецот."


def test_split_word_is_rejoined() -> None:
    assert parse([(50, "Мобилен интер-"), (54, "нет во странство.")]) == (
        "Мобилен интернет во странство."
    )


@pytest.mark.parametrize(
    ("lines", "elsewhere", "expected"),
    [
        (["ин\u00ad", "тернет"], "", "интернет"),
        (["SIM-", "картичка"], "", "SIM-картичка"),  # the word has its own hyphen
        (["до 15-", "ти март"], "", "до 15-ти март"),
        (["е-", "пошта"], "", "е-пошта"),
        (["онлајн-", "услуга"], "Секоја онлајн-услуга", "онлајн-услуга"),
        (["Скопје-", "Тетово"], "", "Скопје-Тетово"),
        (["петок -", "сабота"], "", "петок - сабота"),
    ],
)
def test_hyphen_at_the_end_of_a_line(lines: list[str], elsewhere: str, expected: str) -> None:
    assert join_lines(lines, elsewhere) == expected


def table_pdf() -> bytes:
    pdf = FPDF(format="A4")
    pdf.add_font(FONT, fname=FONTS_DIR / "DejaVuSans.ttf")
    pdf.add_page()
    pdf.set_font(FONT, size=10)
    pdf.cell(text="Пред табелата.", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    rows = (("Зона", "Цена"), ("Остатокот од светот", "45 ден."), ("ЕУ", "3|4 ден."))
    # Narrow columns, so that "Остатокот од светот" wraps.
    with pdf.table(rows, width=60, borders_layout="ALL", first_row_as_headings=False):
        pass
    pdf.ln(5)
    pdf.cell(text="По табелата.")
    return bytes(pdf.output())


def test_table_with_all_lines() -> None:
    markdown, _ = pdf_to_markdown(table_pdf())
    assert normalize_markdown(markdown) == (
        "Пред табелата.\n\n"
        "| Зона | Цена |\n| --- | --- |\n| Остатокот од светот | 45 ден. |\n| ЕУ | 3\\|4 ден. |\n\n"
        "По табелата."
    )


def test_box_around_text_is_not_a_table() -> None:
    pdf = FPDF(format="A4")
    pdf.add_font(FONT, fname=FONTS_DIR / "DejaVuSans.ttf")
    pdf.add_page()
    pdf.set_font(FONT, size=10)
    pdf.cell(w=80, h=10, text="Важно!", border=1)
    assert pdf_to_markdown(bytes(pdf.output()))[0] == "Важно!"


def test_page_without_text_is_reported() -> None:
    markdown, warnings = pdf_to_markdown(make_pdf([(MIDDLE, "Текст.")], []))
    assert markdown == "Текст."
    assert warnings == ("page 2 has no text (a scan?)",)
