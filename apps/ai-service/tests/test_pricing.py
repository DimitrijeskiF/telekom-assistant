"""The price table: the shipped pricing.toml, cost math and validation of hand-edited tables."""

from decimal import Decimal

import pytest
from ai_service.llm.pricing import load_prices, parse_prices
from ai_service.llm.types import Usage
from pydantic import ValidationError


def test_shipped_pricing_file_loads_and_ollama_model_is_free() -> None:
    prices = load_prices()

    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert prices["llama3.1:8b"].cost(usage) == 0


def test_cost_is_price_per_million_tokens() -> None:
    prices = parse_prices("[models.m]\ninput_usd_per_mtok = 0.22\noutput_usd_per_mtok = 0.72\n")

    cost = prices["m"].cost(Usage(input_tokens=1_500, output_tokens=200))

    assert cost == Decimal("0.000474")  # (1500 * 0.22 + 200 * 0.72) / 1M


def test_prices_are_exact_decimals() -> None:
    # With floats, 0.1 + 0.2 is 0.30000000000000004.
    prices = parse_prices("[models.m]\ninput_usd_per_mtok = 0.1\noutput_usd_per_mtok = 0.2\n")

    cost = prices["m"].cost(Usage(input_tokens=1_000_000, output_tokens=1_000_000))

    assert cost == Decimal("0.3")


@pytest.mark.parametrize(
    "toml_text",
    [
        "[models.m]\ninput_usd_per_mtok = -1\noutput_usd_per_mtok = 0\n",
        "[models.m]\ninput_usd_per_mtok = 1\n",
        "[models.m]\ninput_usd_per_mtok = 1\noutput_usd_per_mtok = 1\ncurrency = 'EUR'\n",
        "[model.m]\ninput_usd_per_mtok = 1\noutput_usd_per_mtok = 1\n",
    ],
    ids=["negative-price", "missing-price", "unknown-key", "misspelt-table"],
)
def test_rejects_invalid_tables(toml_text: str) -> None:
    with pytest.raises(ValidationError):
        parse_prices(toml_text)
