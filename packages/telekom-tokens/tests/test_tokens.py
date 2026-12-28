"""The token estimate."""

from telekom_tokens import estimate_tokens


def test_estimate_of_empty_text_is_zero() -> None:
    assert estimate_tokens("") == 0


def test_estimate_is_utf8_bytes_over_four_rounded_up() -> None:
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_estimate_charges_cyrillic_double() -> None:
    # Same 8 letters; Cyrillic letters are 2 bytes each in UTF-8.
    assert estimate_tokens("zdravoto") == 2
    assert estimate_tokens("здравото") == 4
