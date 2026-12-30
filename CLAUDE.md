# TelekomMK Support Assistant

## Overview

A production-style customer support assistant for TelekomMK, a fictional telecom. It answers
customer questions with RAG over TelekomMK documentation and uses multiple LangGraph agents that call
billing and network tools through MCP servers. This is a learning project built step by step: the
user reviews every diff.

## Repo map

| Path | What lives there |
|---|---|
| `apps/ai-service/` | Python FastAPI + LangGraph service: RAG retrieval and agent orchestration |
| `apps/ai-service/prompts/` | Versioned system prompts, `<name>_<version>.md`; never edit a used version, add the next one |
| `apps/gateway/` | TypeScript/NestJS public API gateway in front of the ai-service (pnpm) |
| `services/mcp-billing/` | MCP server with billing tools: get_bill, get_usage, list_plans, change_plan |
| `services/mcp-network/` | MCP server with network tools: check_outage, create_ticket |
| `ingestion/` | Document pipeline `telekom-ingestion` (uv member): load → chunk → embed → store in Postgres/pgvector. So far the parser, the chunker and the schema |
| `ingestion/src/telekom_ingestion/parse/` | Every file of the manifest (md, html, pdf) → `ParsedDocument`: normalized Markdown, sections with heading path, `content_hash`, warnings |
| `ingestion/src/telekom_ingestion/chunk/` | `ParsedDocument` → `Chunk`s with strategy `fixed`, `recursive` or `contextual`; sizes from `CHUNK_*`. Nothing is stored yet |
| `ingestion/src/telekom_ingestion/embed/` | `EmbeddingProvider` interface and its Ollama implementation; `models.toml` has the query format of each embedding model |
| `ingestion/src/telekom_ingestion/evaluate/` | `make embed-compare`: question file, recall@5 and MRR, report |
| `ingestion/migrations/` | Alembic migrations of schema `kb` (hand-written SQL, no ORM models); version table `public.kb_alembic_version`. Never edit an applied migration, add the next one |
| `packages/telekom-tokens/` | `estimate_tokens` (uv member, no dependencies): the one token estimate, used by the context budget and the chunker |
| `data/` | Fictional TelekomMK source documents and fixtures |
| `data/seed/` | Synthetic billing system: `schema.sql` (schema `billing`) and the `telekom-seed` generator (uv member) |
| `data/docgen/` | Knowledge base generator `telekom-docs` (uv member): templates in `content/*.yaml`; prices come from `telekom-seed`, every other number from `content/facts.yaml` |
| `data/docs/` | Generated knowledge base: 80 documents (md, html, pdf) and `manifest.yaml`. Never edit by hand: change `data/docgen/content` and run `make docs` |
| `evals/` | RAG and agent evaluation datasets and harness (not part of `make test`) |
| `evals/prompt_smoke/` | `questions.yaml` smoke set for `make prompt-check`; answers per prompt version in `results/<version>.md` |
| `evals/router/` | `labeled.yaml` (40 messages with expected intent and language) for `make router-eval`; reports per router prompt version in `results/<version>.md` |
| `evals/golden/` | `v0.yaml`: questions with language, script and `expected_doc_ids` (any of them is a hit), written by the user; grows into the golden set |
| `evals/embeddings/` | Reports of `make embed-compare` in `results/<question file>-<model>.md`; `v0-bge-m3.md` is the baseline |
| `ml/` | ML experiments (MLflow; `mlruns/` is gitignored) |
| `docs/adr/` | Architecture Decision Records |
| `infra/terraform/bootstrap/` | One-time Terraform remote-state setup (**read-only for Claude**) |
| `infra/terraform/envs/dev/` | Dev environment Terraform root module (**read-only for Claude**) |
| `docker-compose.yml` | Local infrastructure: postgres, redis, phoenix, aws-emulator (see Local stack) |
| `docker/postgres/init/` | SQL run once when the postgres volume is first created (enables `vector`) |
| `docker/aws-emulator/` | Dockerfile for AWS Emulator, the local AWS (profile `aws`) |
| `scripts/` | Developer scripts: `smoke.sh` (local stack smoke check), `emulator-env.sh` (AWS env vars for the emulator) |
| `.env.example` | Every environment variable, with no real values. Copy to `.env` (gitignored) |
| `pyproject.toml` | uv workspace root, dev tools, and ruff and pytest config |
| `uv.lock` | Locked Python dependency versions for the whole workspace (committed) |
| `Makefile` | Developer commands (see Commands) |
| `.python-version` | Python minor version uv uses (3.12) |
| `.editorconfig` | Editor whitespace and indent rules |

## Stack

- **Python 3.12**, managed with **uv**: one uv workspace at the repo root. Use `uv add` and `uv run`,
  never pip. Add each new Python package explicitly to `[tool.uv.workspace].members`.
- Ruff and pytest config live only in the root `pyproject.toml`. Members must not add `[tool.ruff]`
  or pytest config.
- **FastAPI**, **LangGraph**, **Postgres + pgvector**, **Redis**.
- **TypeScript** (strict) + **NestJS** for `apps/gateway`, managed with **pnpm**.
- **Terraform** in `infra/terraform`.

## Rules for Claude

- Never create or edit files under `infra/terraform`. You may read and review them, and explain
  `terraform plan` output.
- For any non-trivial change, propose a plan first and wait for approval.
- Keep changes small and scoped to the current step. No speculative features or extra abstractions.
- Python: type hints everywhere and pytest tests for new logic. Run `make lint` and `make test` before
  saying you are done.
- No secrets in code or commits. Config comes from environment variables. Keep `.env.example` up to
  date whenever a variable is added, renamed or removed.
- In your summary, explain non-obvious decisions and the alternatives you rejected (the user is
  preparing for technical interviews).

## Commands

| Command | What it does |
|---|---|
| `make lint` | `ruff check` and `ruff format --check` on all Python code |
| `make test` | Unit tests: `pytest` across the workspace (`apps`, `services`, `packages`, `ingestion`, `ml`, `data`), skipping tests marked `integration` |
| `make test-integration` | Only tests marked `integration`; needs `make up` (replaces the `billing` schema; the `kb` tests use a scratch database) and Ollama running with `LLM_MODEL` pulled |
| `make migrate` | Upgrade schema `kb` to the newest Alembic migration; needs `make up` |
| `make migrate-down` | Revert the last `kb` migration; needs `make up`. Reverting `0001` deletes the whole knowledge base |
| `make seed` | Drop and recreate the `billing` schema with deterministic synthetic data; needs `make up` |
| `make docs` | Regenerate `data/docs/` and its manifest (deterministic, needs no database). Run it after changing a template or a plan; a unit test fails if the committed files are stale |
| `make parse` | Parse all documents in `data/docs` and write one `.md` per document plus `summary.md` (sections, tables, warnings, duplicates) to `ingestion/parsed/` (gitignored, replaced on every run); needs no database |
| `make chunk` | Cut all documents of `data/docs` with the three strategies and write `summary.md` (chunks and min, average, max tokens per strategy) and `example.md` (one document cut three ways) to `ingestion/chunked/` (gitignored, replaced on every run); needs no database. Other sizes: `make chunk CHUNK_MAX_TOKENS=100 CHUNK_OVERLAP_TOKENS=20` |
| `make chat` | Chat REPL against `LLM_MODEL` (sends as much history as fits `LLM_CONTEXT_WINDOW`; streams the answer, then prints time to first token, total time, tokens and estimated hosted cost); `/exit` quits; needs Ollama. `make chat CUSTOMER_ID=42` simulates that logged-in customer and gives the model the `get_bill` tool (prints each tool call); needs `make up` and `make seed` |
| `make prompt-check` | Asks the 10 questions in `evals/prompt_smoke/questions.yaml` with the support prompt `PROMPT_VERSION` (override: `make prompt-check PROMPT_VERSION=v2`) and writes answers, tokens and latency to `evals/prompt_smoke/results/<version>.md`; needs Ollama |
| `make router-eval` | Routes the 40 messages in `evals/router/labeled.yaml` with the router prompt `ROUTER_PROMPT_VERSION` (override: `make router-eval ROUTER_PROMPT_VERSION=v2`); prints intent and language accuracy, a confusion table and the failures, and writes them to `evals/router/results/<version>.md`; needs Ollama |
| `make embed-compare` | Searches the public chunks (recursive strategy, in memory) with the questions in `evals/golden/v0.yaml`; writes recall@5, MRR (also by language and script), embedding time and every miss to `evals/embeddings/results/`; needs Ollama with the model pulled. Other models: `make embed-compare MODELS=bge-m3,qwen3-embedding:0.6b`; a new model needs an entry in `embed/models.toml` |
| `make up` | Start postgres + redis; returns once they are healthy |
| `make up-obs` | Same, plus phoenix (profile `obs`) |
| `make up-aws` | Same, plus AWS Emulator (profile `aws`; builds the image on first run) |
| `make aws-env` | Prints `source scripts/emulator-env.sh`; load it with `eval "$(make aws-env)"` |
| `make down` | Stop and remove all containers. Data in named volumes is kept |
| `make ps` | Container status and health |
| `make logs` | Follow logs of all containers |
| `make psql` | Interactive psql inside the postgres container |
| `make smoke` | `scripts/smoke.sh`: postgres + vector, redis PING, phoenix/aws-emulator if running |

`uv run` syncs `.venv` from `uv.lock` automatically, so only `uv` needs to be installed.

### Local stack

Docker Compose, configured from `.env` (copy `.env.example`). Ports are bound to 127.0.0.1 only.

| Service | Host port | Profile | Memory limit |
|---|---|---|---|
| postgres (pgvector, pg16) | 5432 | default | 1g |
| redis 7 (256mb, allkeys-lru) | 6379 | default | 512m |
| phoenix | 6006 (UI, OTLP/HTTP), 4317 (OTLP/gRPC) | `obs` | 1g |
| aws-emulator (built from `docker/aws-emulator`) | 9297 (HTTPS) | `aws` | 2g |

- AWS Emulator is the local AWS; LocalStack is the fallback (see `docs/adr/0001`). The emulator
  writes its CA certificate and credentials to `~/.aws/emulator/9297/`, which Compose mounts at the
  same path inside the container. Run `eval "$(make aws-env)"` before using Terraform or the AWS CLI.
- Ollama is not in Compose: it runs natively on macOS (GPU). Use `OLLAMA_BASE_URL`, which is
  `http://localhost:11434` from the host and `http://host.docker.internal:11434` from a container.
- Redis evicts keys under memory pressure (`allkeys-lru`): store only data that can be rebuilt.
- Init SQL in `docker/postgres/init/` runs only when the postgres volume is empty.
- Wiping all local data is deliberately not a make target:
  `docker compose --profile obs --profile aws down -v`.

## Commit convention

[Conventional Commits](https://www.conventionalcommits.org/): `type(scope): subject`

- Types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `build`, `ci`, `perf`
- Scope: the folder or service name, e.g. `feat(ai-service): add retrieval endpoint`,
  `fix(mcp-billing): handle missing invoice`
- Use the imperative mood, lowercase, and no trailing period. Mark breaking changes with `!` or a
  `BREAKING CHANGE:` footer.
- 
## Architecture invariants
These hold in every phase. Flag any change that would break one.

- The customer's identity comes from the authenticated session, never from
  model output or from tool arguments chosen by the model.
- Access control is enforced in code: ACL filters in retrieval SQL and
  authorization checks inside MCP tools. Never rely on the prompt for security.
- Actions that change customer state (e.g. change_plan) require explicit user
  confirmation through a LangGraph interrupt.
- All data in this repo is synthetic. Never add real personal data.

## How we work

- Work is split into phases and numbered steps (e.g. step 2.3). Stay within
  the step I give you.
- Do not run `git commit` or `git push`. I commit after reviewing.
- Never run `terraform apply`, `terraform destroy`, or AWS CLI commands that
  create, change or delete resources.
- Unit tests must not call real LLM or AWS APIs. Mock them. Real calls go in
  separately marked integration tests.

- All model calls go through the LLMProvider interface. Business logic never
  imports a provider SDK directly, so switching from Ollama to Bedrock is a
  config change.
