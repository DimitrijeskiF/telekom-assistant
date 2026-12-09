"""System prompts as versioned files, prompts/<name>_<version>.md, loaded by name and version.

A version is frozen once it has been used: new wording goes into a new file (support_v2.md), so a
version logged next to an answer, or used in a cache key, always stands for the same text."""

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict

# apps/ai-service/prompts. It is outside src/, so a built wheel would not contain it; this works
# because uv installs workspace members in editable mode. A container image has to copy prompts/,
# or the files move into the package and are read with importlib.resources, like llm/pricing.toml.
PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"

# fullmatch, not a "$" anchor: "$" also matches before a trailing newline.
_NAME = re.compile(r"[a-z][a-z0-9-]*")
_VERSION = re.compile(r"v[1-9][0-9]*")


class PromptError(Exception):
    """The prompt cannot be loaded: invalid name or version, no such file, or an empty file."""


class Prompt(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    version: str
    text: str


def load_prompt(name: str, version: str, *, prompts_dir: Path = PROMPTS_DIR) -> Prompt:
    """Load `prompts_dir/<name>_<version>.md`. The whole file is the prompt, without leading and
    trailing whitespace: what the file shows is exactly what the model gets.

    Name and version must match strict patterns before any path is built, so a value from the
    environment such as "../../x" can never read a file outside `prompts_dir`."""
    if not _NAME.fullmatch(name):
        raise PromptError(f"invalid prompt name {name!r}: use lowercase letters, digits and '-'")
    if not _VERSION.fullmatch(version):
        raise PromptError(f"invalid prompt version {version!r}: use v1, v2, ...")
    path = prompts_dir / f"{name}_{version}.md"
    try:
        text = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        available = ", ".join(_versions(name, prompts_dir)) or "none"
        raise PromptError(
            f"no prompt {name} {version} in {prompts_dir} (available: {available})"
        ) from None
    if not text:
        raise PromptError(f"prompt file {path} is empty")
    return Prompt(name=name, version=version, text=text)


def _versions(name: str, prompts_dir: Path) -> list[str]:
    """The versions of `name` that exist, in numeric order (v2 before v10)."""
    stems = (path.stem.removeprefix(f"{name}_") for path in prompts_dir.glob(f"{name}_v*.md"))
    return sorted((v for v in stems if _VERSION.fullmatch(v)), key=lambda v: int(v[1:]))
