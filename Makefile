.PHONY: lint test up up-obs up-aws aws-env down ps logs psql smoke

lint:
	uv run ruff check .
	uv run ruff format --check .

# pytest exits 5 when it collects no tests. Accept that only while the repo has
# no tests; drop `|| [ $$? -eq 5 ]` once the first tests land.
test:
	uv run pytest || [ $$? -eq 5 ]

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
