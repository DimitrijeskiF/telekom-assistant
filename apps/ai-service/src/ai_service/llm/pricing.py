"""Per-model token prices from pricing.toml, and what a given usage costs."""

import tomllib
from decimal import Decimal
from importlib.resources import files

from pydantic import BaseModel, ConfigDict, Field

from ai_service.llm.types import Usage

_TOKENS_PER_PRICE_UNIT = 1_000_000


class ModelPrice(BaseModel):
    """USD per 1 million tokens. Decimal, not float: prices such as 0.22 are exact, so costs add up
    to the cent the way a bill does."""

    # extra="forbid": a misspelt key fails loudly instead of being ignored.
    model_config = ConfigDict(frozen=True, extra="forbid")

    input_usd_per_mtok: Decimal = Field(ge=0)
    output_usd_per_mtok: Decimal = Field(ge=0)

    def cost(self, usage: Usage) -> Decimal:
        return (
            usage.input_tokens * self.input_usd_per_mtok
            + usage.output_tokens * self.output_usd_per_mtok
        ) / _TOKENS_PER_PRICE_UNIT


class _PriceTable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: dict[str, ModelPrice]


def parse_prices(toml_text: str) -> dict[str, ModelPrice]:
    """Model id -> price. Raises tomllib.TOMLDecodeError or pydantic.ValidationError."""
    # parse_float=Decimal: read 0.22 as Decimal("0.22"), never as the nearest binary float.
    data = tomllib.loads(toml_text, parse_float=Decimal)
    return _PriceTable.model_validate(data).models


def load_prices() -> dict[str, ModelPrice]:
    """The pricing.toml shipped inside this package (works the same from a wheel or a checkout)."""
    text = files("ai_service.llm").joinpath("pricing.toml").read_text(encoding="utf-8")
    return parse_prices(text)
