.PHONY: lint test test-integration migrate migrate-down seed docs parse chunk chat prompt-check router-eval embed-compare up up-obs up-aws aws-env down ps logs psql smoke

lint:
	uv run ruff check .
	uv run ruff format --check .

# --all-packages: a plain `uv run` at the root installs only the root project, not the
# workspace members whose tests pytest collects.
test: # unit tests; skips tests marked integration
	uv run --all-packages pytest

test-integration: # tests marked integration; needs `make up` and Ollama, replaces the billing schema
	uv run --all-packages --env-file .env pytest -m integration

migrate: # upgrades the kb schema to the newest migration; needs `make up`
	uv run --package telekom-ingestion --env-file .env alembic -c ingestion/alembic.ini upgrade head

# Stepping back from the first migration (0001) deletes the whole knowledge base.
migrate-down: # reverts the last kb migration; needs `make up`
	uv run --package telekom-ingestion --env-file .env alembic -c ingestion/alembic.ini downgrade -1

seed: # drops and recreates the billing schema with synthetic data; needs `make up`
	uv run --package telekom-seed --env-file .env python -m telekom_seed

docs: # regenerates the knowledge base in data/docs from data/docgen/content; needs no database
	uv run --package telekom-docs python -m telekom_docs

parse: # parses data/docs and writes the result to ingestion/parsed (gitignored); needs no database
	uv run --package telekom-ingestion python -m telekom_ingestion.parse data/docs/manifest.yaml

# Other sizes for one run: make chunk CHUNK_MAX_TOKENS=100 CHUNK_OVERLAP_TOKENS=20
chunk: # cuts data/docs with every strategy, statistics in ingestion/chunked (gitignored); no database
	uv run --package telekom-ingestion --env-file .env python -m telekom_ingestion.chunk data/docs/manifest.yaml

# Logged in as a customer, with the billing tools: make chat CUSTOMER_ID=42 (needs `make up` and
# `make seed`). Without CUSTOMER_ID the chat is anonymous and has no tools.
chat: # chat REPL against LLM_MODEL; needs Ollama running
	uv run --package ai-service --env-file .env python -m ai_service.cli \
		$(if $(CUSTOMER_ID),--customer-id $(CUSTOMER_ID))

# Another version for one run: make prompt-check PROMPT_VERSION=v2 (uv keeps a variable that is
# already set in the environment over the value in .env).
prompt-check: # asks evals/prompt_smoke/questions.yaml with PROMPT_VERSION; needs Ollama
	uv run --package ai-service --env-file .env python -m ai_service.prompt_check \
		evals/prompt_smoke/questions.yaml evals/prompt_smoke/results

# Another version for one run: make router-eval ROUTER_PROMPT_VERSION=v2
router-eval: # routes evals/router/labeled.yaml with ROUTER_PROMPT_VERSION; needs Ollama
	uv run --package ai-service --env-file .env python -m ai_service.router.evaluate \
		evals/router/labeled.yaml evals/router/results

# Several models: make embed-compare MODELS=bge-m3,qwen3-embedding:0.6b (each pulled in Ollama and
# with a query format in ingestion/src/telekom_ingestion/embed/models.toml)
MODELS := bge-m3
embed-compare: # recall@5 and MRR of embedding models on evals/golden/v0.yaml; needs Ollama
	uv run --package telekom-ingestion --env-file .env python -m telekom_ingestion.evaluate \
		evals/golden/v0.yaml data/docs/manifest.yaml evals/embeddings/results --models "$(MODELS)"

# --- Local stack (docker-compose.yml) ---
# down/ps/logs name every profile so they also cover phoenix and aws-emulator.
ALL_PROFILES := --profile obs --profile aws

up: # postgres + redis; returns once healthy
	docker compose up -d --wait

up-obs: # + phoenix
	docker compose --profile obs up -d --wait

up-aws: # + aws-emulator (image built from docker/aws-emulator on first run)
	docker compose --profile aws up -d --wait

# Prints instead of sourcing: make runs recipes in a child shell, which cannot change
# your shell's environment. Usage: eval "$(make aws-env)"
aws-env:
	@echo 'source scripts/emulator-env.sh'

down: # stops and removes containers; named volumes (data) are kept
	docker compose $(ALL_PROFILES) down

ps:
	docker compose $(ALL_PROFILES) ps

logs:
	docker compose $(ALL_PROFILES) logs -f --tail=100

psql: # interactive psql inside the postgres container
	docker compose exec postgres sh -c 'exec psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"'

smoke:
	./scripts/smoke.sh
