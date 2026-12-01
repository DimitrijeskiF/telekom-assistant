-- Runs once, when the postgres data volume is empty (first start).
-- To re-run it: docker compose down -v (deletes all local data).
CREATE EXTENSION IF NOT EXISTS vector;
