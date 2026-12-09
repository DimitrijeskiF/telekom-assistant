"""The prompt loader against temporary prompt folders, and the shipped support prompt."""

from pathlib import Path

import pytest
from ai_service.llm.budget import estimate_tokens
from ai_service.prompts import Prompt, PromptError, load_prompt

# Agreed size limit for the support prompt: the context window is 4096 tokens, and the history,
# retrieved documents (phase 3) and the answer all need room next to it.
SUPPORT_PROMPT_MAX_TOKENS = 600


def write_prompt(prompts_dir: Path, file_name: str, text: str) -> None:
    (prompts_dir / file_name).write_text(text, encoding="utf-8")


def test_loads_name_version_and_text_without_surrounding_whitespace(tmp_path: Path) -> None:
    write_prompt(tmp_path, "support_v1.md", "\n# Role\nYou help.\n\n")

    prompt = load_prompt("support", "v1", prompts_dir=tmp_path)

    assert prompt == Prompt(name="support", version="v1", text="# Role\nYou help.")


def test_loads_the_requested_version(tmp_path: Path) -> None:
    write_prompt(tmp_path, "support_v1.md", "one")
    write_prompt(tmp_path, "support_v2.md", "two")

    assert load_prompt("support", "v2", prompts_dir=tmp_path).text == "two"


def test_missing_version_lists_the_available_ones_in_numeric_order(tmp_path: Path) -> None:
    for version in ("v10", "v2", "v1"):
        write_prompt(tmp_path, f"support_{version}.md", "text")
    write_prompt(tmp_path, "other_v3.md", "text")  # another prompt name: not listed

    with pytest.raises(PromptError, match=r"no prompt support v9 .*\(available: v1, v2, v10\)"):
        load_prompt("support", "v9", prompts_dir=tmp_path)


def test_missing_prompt_name_says_none_available(tmp_path: Path) -> None:
    with pytest.raises(PromptError, match=r"\(available: none\)"):
        load_prompt("support", "v1", prompts_dir=tmp_path)


@pytest.mark.parametrize(
    "version", ["v1/../../../x", "../v1", "V1", "1", "v0", "v01", "v1.1", "v1\n", ""]
)
def test_rejects_invalid_versions(tmp_path: Path, version: str) -> None:
    # "invalid", not "no prompt": the pattern is checked before any path is built or read.
    with pytest.raises(PromptError, match="invalid prompt version"):
        load_prompt("support", version, prompts_dir=tmp_path)


@pytest.mark.parametrize("name", ["../support", "Support", "support_v1", "1support", ""])
def test_rejects_invalid_names(tmp_path: Path, name: str) -> None:
    with pytest.raises(PromptError, match="invalid prompt name"):
        load_prompt(name, "v1", prompts_dir=tmp_path)


def test_rejects_an_empty_prompt_file(tmp_path: Path) -> None:
    write_prompt(tmp_path, "support_v1.md", "  \n\n")

    with pytest.raises(PromptError, match="is empty"):
        load_prompt("support", "v1", prompts_dir=tmp_path)


def test_shipped_support_v1_loads_and_fits_the_token_budget() -> None:
    prompt = load_prompt("support", "v1")

    assert prompt.version == "v1"
    assert estimate_tokens(prompt.text) <= SUPPORT_PROMPT_MAX_TOKENS
