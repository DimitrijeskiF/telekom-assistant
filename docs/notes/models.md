# Model notes

## llama3.1:8b (Ollama, M1 16 GB)

### Baseline (2026-12-02)
- Speed: __ tokens/s
- Macedonian quality:
- Follows the system prompt:
- Hallucinations:

### Context and tokens (2026-12-07)
- Context length in Ollama: 4096 (default for under 24 GiB, kept on purpose to save memory)
- Same question, input tokens: Macedonian __, English __ (ratio __x)
- Overflow test: after ~__ tokens of filler the model (remembered / forgot) the first message
- Consequence: history must be trimmed on our side; RAG in phase 3 will need few
  chunks or a larger context

## bge-m3
- Dimensions: 1024
