"""One test per cleaning rule that applies to every format."""

import pytest
from telekom_ingestion.parse.normalize import mixed_script_words, normalize_markdown


def test_unicode_is_nfc() -> None:
    # к + combining acute accent, as some editors write ќ
    assert normalize_markdown("ку\u043a\u0301а") == "куќа"


def test_invisible_characters_are_removed() -> None:
    assert normalize_markdown("\ufeffро\u00adа\u200bминг") == "роаминг"


def test_whitespace_is_collapsed() -> None:
    assert normalize_markdown("399\u00a0ден.  за \t месец  \r\n") == "399 ден. за месец"


def test_blank_lines_are_collapsed() -> None:
    assert normalize_markdown("\n\na\n\n \n\nb\n") == "a\n\nb"


def test_list_indentation_is_kept() -> None:
    assert normalize_markdown("1. a\n   - b  c") == "1. a\n   - b c"


@pytest.mark.parametrize("bullet", ["-", "*", "+", "•"])
def test_bullets_have_one_style(bullet: str) -> None:
    assert normalize_markdown(f"{bullet}   a\n{bullet} b") == "- a\n- b"


def test_bold_text_and_thematic_breaks_are_not_bullets() -> None:
    assert normalize_markdown("**Цена:** 1\n\n* * *") == "**Цена:** 1\n\n* * *"


def test_table_rows_have_one_style() -> None:
    table = "|Plan|  Price |\n|:---|-----:|\n| Max |1599 MKD|"
    assert normalize_markdown(table) == "| Plan | Price |\n| --- | --- |\n| Max | 1599 MKD |"


def test_empty_cells_and_escaped_pipes_survive() -> None:
    assert normalize_markdown("|a\\|b||") == "| a\\|b |  |"


def test_code_blocks_are_not_changed() -> None:
    code = "```\n* a   b\n\n\n| x|y |\n```"
    assert normalize_markdown(code) == code


def test_mixed_script_words_are_found() -> None:
    # The first letter of the first word is a Cyrillic М, the last of the second a Latin a.
    assert mixed_script_words("тарифа Мax и ценa") == ("Мax", "ценa")


@pytest.mark.parametrize("text", ["SIM-картичка", "QR-кодот", "Мој TelekomMK", "5GB", "përfshirë"])
def test_words_in_one_script_are_not_reported(text: str) -> None:
    assert mixed_script_words(text) == ()
