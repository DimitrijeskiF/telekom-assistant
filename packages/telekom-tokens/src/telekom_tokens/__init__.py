"""The one token estimate of this repo. The AI service budgets its context window with it, and the
ingestion pipeline sizes chunks with it, so a chunk's token_count is what the budget will count."""

from math import ceil


def estimate_tokens(text: str) -> int:
    """Estimate the tokens `text` needs as one token per 4 bytes of UTF-8, rounded up.

    - English averages about 4 characters per token in BPE tokenizers (Llama 3, GPT), and ASCII is
      1 byte per character, so for English this is the usual "characters / 4".
    - Byte-level BPE vocabularies have far fewer merges for Cyrillic than for English, so Macedonian
      needs more tokens per character. Cyrillic letters are 2 bytes in UTF-8, so counting bytes
      charges them double, without having to detect the language.
    - The error is meant to fall on the safe side: an overestimate only drops a turn earlier than
      needed, while an underestimate overflows the window.

    Checked against llama3.1:8b in Ollama (2026-12-07): English and Macedonian support questions
    came within 7% of the real prompt tokens. A real tokenizer would be exact, but it adds a
    dependency and ties this code to one model."""
    return ceil(len(text.encode("utf-8")) / 4)
