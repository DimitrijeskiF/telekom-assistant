#!/usr/bin/env bash
# Smoke check for the local Docker Compose stack (see docker-compose.yml).
#   Required: postgres accepts connections and has the vector extension; redis answers PING.
#   Optional: phoenix and localstack are checked only if they are running.
# Exits non-zero if any check fails. Written for macOS's bash 3.2.
set -uo pipefail # no -e on purpose: run every check and report all failures

cd "$(dirname "$0")/.." || exit 1

compose() { docker compose --profile obs --profile aws "$@"; }

failures=0
ok() { printf 'ok    %s\n' "$1"; }
fail() {
    printf 'FAIL  %s\n' "$1"
    failures=$((failures + 1))
}
skip() { printf 'skip  %s\n' "$1"; }

running=$(compose ps --status running --services 2>/dev/null)
is_running() { grep -qx "$1" <<<"$running"; }

# --- postgres: login, query and extension check in one round trip
if is_running postgres; then
    sql="SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    # Single quotes are intentional: the variables expand inside the container.
    # shellcheck disable=SC2016
    if version=$(compose exec -T postgres \
        sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -tAc "$1"' _ "$sql" 2>&1) &&
        [ -n "$version" ]; then
        ok "postgres: accepts connections, vector extension $version"
    else
        fail "postgres: ${version:-vector extension is not installed}"
    fi
else
    fail "postgres: not running (make up)"
fi

# --- redis
if is_running redis; then
    if reply=$(compose exec -T redis redis-cli ping 2>&1) && [ "$reply" = "PONG" ]; then
        ok "redis: PING -> PONG"
    else
        fail "redis: ${reply:-no reply to PING}"
    fi
else
    fail "redis: not running (make up)"
fi

# --- phoenix (profile "obs")
if is_running phoenix; then
    if err=$(curl -fsS -m 5 -o /dev/null http://127.0.0.1:6006/healthz 2>&1); then
        ok "phoenix: http://127.0.0.1:6006 responds"
    else
        fail "phoenix: $err"
    fi
else
    skip "phoenix: not running (make up-obs)"
fi

# --- localstack (profile "aws")
if is_running localstack; then
    if health=$(curl -fsS -m 5 http://127.0.0.1:4566/_localstack/health 2>&1); then
        missing=""
        for svc in s3 sqs secretsmanager iam sts; do
            grep -Eq "\"$svc\": *\"(available|running)\"" <<<"$health" || missing="$missing $svc"
        done
        if [ -z "$missing" ]; then
            ok "localstack: s3, sqs, secretsmanager, iam, sts available"
        else
            fail "localstack: not available:$missing"
        fi
    else
        fail "localstack: $health"
    fi
else
    skip "localstack: not running (make up-aws)"
fi

if [ "$failures" -gt 0 ]; then
    echo "$failures check(s) failed"
    exit 1
fi
echo "all checks passed"
