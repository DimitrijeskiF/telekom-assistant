# TelekomMK Support Assistant

An AI customer support assistant for TelekomMK, a fictional telecom operator. It answers customer questions from company documentation with citations, and it acts on the customer's account (bills, plans, outages, tickets) through tools, asking for confirmation before anything changes.

It is built the way a production system would be: retrieval over company documents, several specialised agents, model access behind one interface, caching on several layers, evaluation and tracing, and infrastructure as code. The whole stack runs on a laptop and deploys to AWS with Terraform.

> **Status:** early development. The foundation and the LLM layer (phase 1) are in place; see the [roadmap](#roadmap).
> TelekomMK is not a real company, and all data in this repository is synthetic.

## What it does

| The customer says | The assistant |
|---|---|
| "What does the Regija roaming package include?" | Searches TelekomMK documentation and answers with citations to the source |
| "Why is my bill higher this month?" | Reads the customer's invoices and usage and explains the difference, for example roaming charges |
| "Switch me to the Max plan." | Shows the new price, waits for an explicit "yes", then changes the plan |
| "No internet in Strumica since this morning." | Checks for known outages in the area and opens a support ticket |
| "I want to talk to a person." | Hands the conversation to a human agent, with a summary |

Answers are in the customer's language: Macedonian, Albanian or English.

## Architecture

```mermaid
flowchart LR
    user(["Customer<br/>web or mobile chat"])

    subgraph edge["Edge"]
        direction TB
        gw["API gateway<br/>NestJS: auth, rate limits, streaming"]
        cache[("Response cache<br/>Redis: exact and semantic")]
        gw <--> cache
    end

    subgraph ai["AI service: FastAPI + LangGraph"]
        direction TB
        gin["Input guardrails"] --> router{"Router"}
        router --> ka["Knowledge agent<br/>retrieval over documents"]
        router --> aa["Account agent<br/>bills and plans"]
        router --> ta["Tech agent<br/>outages and tickets"]
    end

    subgraph data["Data and tools"]
        direction TB
        pg[("Postgres + pgvector<br/>chunks, embeddings, state")]
        mcpb["MCP server: billing"]
        mcpn["MCP server: network"]
    end

    llm[["LLM provider<br/>Ollama locally, Bedrock in AWS"]]

    user --> gw
    gw -- "cache miss" --> gin
    ka --> pg
    aa --> mcpb
    ta --> mcpn
    ai -. "every model call" .-> llm
```

- **Gateway** authenticates the customer, applies rate limits and streams answers back.
- **Response cache** returns answers to repeated, non-personal questions without calling a model.
- **Router** decides which agent handles the message: a small classifier first, a model with structured output when it is unsure.
- **Knowledge agent** answers from documentation using hybrid search and reranking.
- **Account and Tech agents** call tools exposed by MCP servers. The customer's identity always comes from the session, never from the model.
- **Guardrails** check the input for prompt injection, and every answer for grounding and personal data before it is streamed back.
- **LLM provider** sits behind one interface, so switching from a local model to Amazon Bedrock is a configuration change.

### Answering a question from documentation

```mermaid
sequenceDiagram
    autonumber
    actor C as Customer
    participant G as Gateway
    participant R as Redis
    participant A as AI service
    participant DB as Postgres
    participant L as LLM

    C->>G: What does the Max plan include?
    G->>R: Look up normalized question + tenant + index version
    R-->>G: Miss
    G->>A: Forward
    A->>L: Rewrite into a standalone question, pick a route
    A->>DB: Hybrid search: vector + full-text, filtered by access rights
    DB-->>A: Top 50 chunks
    A->>A: Rerank to the best 8
    A->>L: Answer only from these chunks, cite them
    L-->>A: Streamed tokens
    A-->>G: Answer + citations
    G-->>C: Streamed answer
    G->>R: Store for next time
```

### Changing something on the account

```mermaid
sequenceDiagram
    actor C as Customer
    participant A as Account agent
    participant B as MCP billing

    C->>A: Switch me to the Max plan
    A->>B: list_plans, current subscription
    B-->>A: Plans and prices
    A-->>C: Max costs X per month instead of Y. Confirm?
    Note over A: The graph pauses and its state is saved in Postgres
    C->>A: Yes
    A->>B: change_plan with an idempotency key
    B-->>A: Done
    A-->>C: Your plan is now Max
```

### Getting documents in

```mermaid
flowchart LR
    docs["Source documents<br/>tariffs, FAQs, guides, contracts"] --> s3[("S3")]
    s3 -- "upload event" --> sqs["SQS + dead-letter queue"]
    sqs --> worker["Ingestion worker<br/>parse, clean, chunk, embed"]
    worker --> pg[("Postgres + pgvector<br/>vectors and full-text index")]
```

Unchanged documents are skipped by content hash. Every chunk carries metadata: source, language, version and who may see it.

## Design principles

- **Security lives in code, not in prompts.** Access filters run inside the retrieval query, and authorization runs inside each tool.
- **Nothing changes without confirmation.** Actions such as a plan change pause the agent until the customer says yes.
- **Quality is measured.** Golden question sets, retrieval metrics, model-graded answers and per-request traces show whether a change helped.
- **Caching on several layers.** Response, embedding and retrieval caches use versioned keys, so updated documents never return stale answers.
- **Local first.** The full stack runs on a laptop with local models; AWS is for deployment.

## Tech stack

| Area | Technology |
|---|---|
| AI service | Python 3.12, FastAPI, LangGraph, uv |
| Gateway and UI | TypeScript, NestJS, React |
| Models | Ollama (`llama3.1:8b`, `bge-m3`) locally; Amazon Bedrock in AWS |
| Retrieval | Postgres with pgvector and full-text search, cross-encoder reranking |
| Tools | Model Context Protocol (MCP) servers |
| Caching | Redis |
| Evaluation and tracing | Arize Phoenix (OpenTelemetry), golden datasets, LLM-as-judge |
| ML | scikit-learn, PyTorch with LoRA, MLflow, DVC |
| Infrastructure | Docker Compose, AWS Emulator, Terraform, ECS Fargate, RDS, ElastiCache, S3, SQS |
| CI/CD | GitHub Actions with OIDC |

## Running it locally

```mermaid
flowchart LR
    subgraph laptop["Developer machine"]
        code["Python services<br/>uv run"]
        ollama["Ollama<br/>native, uses the GPU"]
        subgraph compose["Docker Compose"]
            pg[("Postgres + pgvector")]
            redis[("Redis")]
            phoenix["Phoenix<br/>profile: obs"]
            emu["AWS Emulator<br/>profile: aws"]
        end
    end
    code --> ollama
    code --> pg
    code --> redis
    code -.-> phoenix
    code -.-> emu
```

Requirements: Docker, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com). Terraform and the AWS CLI are needed only for the infrastructure.

```bash
git clone https://github.com/DimitrijeskiF/telekom-assistant.git
cd telekom-assistant
cp .env.example .env              # then set POSTGRES_PASSWORD

ollama pull llama3.1:8b
ollama pull bge-m3

make up                           # Postgres and Redis
make migrate                      # knowledge base schema (kb)
make seed                         # synthetic billing data
make chat                         # chat with the model in the terminal
make chat CUSTOMER_ID=42          # ... logged in as customer 42, with the get_bill tool
make test                         # unit tests
```

| Command | What it does |
|---|---|
| `make up` | Starts Postgres and Redis and waits until they are healthy |
| `make up-obs` | Also starts Phoenix for tracing (http://localhost:6006) |
| `make up-aws` | Also starts AWS Emulator for local AWS APIs |
| `make down` | Stops everything; data in volumes is kept |
| `make migrate` / `make migrate-down` | Upgrades the knowledge base schema `kb` to the newest migration / reverts the last one (reverting the first deletes the knowledge base) |
| `make seed` | Recreates the synthetic billing data (1,000 customers, 12 months) |
| `make docs` | Regenerates the knowledge base in `data/docs`; plan prices come from the billing data |
| `make parse` | Parses the knowledge base documents and writes the cleaned text and a summary to `ingestion/parsed` |
| `make chunk` | Cuts the documents with the three chunking strategies and writes statistics and an example to `ingestion/chunked` |
| `make chat` | Terminal chat with the configured model: answers stream in as they are generated, followed by time to first token, total time, tokens and estimated cost. With `CUSTOMER_ID=42` it simulates that logged-in customer, and the model can look up their bill |
| `make prompt-check` | Asks a 10-question smoke set with the chosen prompt version and saves the answers for review |
| `make router-eval` | Measures the intent router on 40 labeled messages: accuracy, confusion table and failures |
| `make embed-compare` | Measures how well an embedding model finds the right document for our own questions: recall@5, MRR and every miss |
| `make lint` / `make test` | Ruff and unit tests |
| `make test-integration` | Tests against the running local stack and Ollama |
| `make smoke` | Quick health check of the local stack |

## Repository layout

```
apps/
  ai-service/        FastAPI + LangGraph service: retrieval, agents, LLM providers
  gateway/           NestJS API gateway
services/
  mcp-billing/       MCP server: get_bill, get_usage, list_plans, change_plan
  mcp-network/       MCP server: check_outage, create_ticket
ingestion/           Document pipeline: parse, chunk, embed, index
packages/
  telekom-tokens/    Token estimate shared by the AI service and the ingestion
data/seed/           Synthetic billing data: schema and deterministic generator
data/docgen/         Knowledge base generator: templates and renderers
data/docs/           Generated knowledge base: 80 documents in Macedonian, English and Albanian
evals/               Golden datasets and evaluation harness
ml/                  Router classifier, fine-tuning, experiments
infra/terraform/     AWS infrastructure
docker/              Local images: Postgres init, AWS Emulator
docs/                Architecture decisions and notes
```

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0. Foundation | Monorepo, local stack, AWS Emulator, Terraform state bucket, synthetic billing data | Done |
| 1. LLM fundamentals | Provider interface, token budgets, prompts, structured output, function calling, streaming, retries | Done |
| 2. Ingestion | Parsing, chunking strategies, embeddings, pgvector and full-text indexes | Planned |
| 3. Retrieval and generation | Hybrid search, reranking, citations, streaming API | Planned |
| 4. Evaluation and tracing | Golden sets, retrieval metrics, LLM-as-judge, Phoenix, data quality checks | Planned |
| 5. Agents and MCP | LangGraph supervisor, three agents, MCP servers, confirmation before actions | Planned |
| 6. Gateway and caching | NestJS gateway, exact and semantic cache, model routing, chat UI | Planned |
| 7. AWS deployment | Terraform for VPC, ECS, RDS, ElastiCache, S3 and SQS; CI/CD with OIDC; Bedrock | Planned |
| 8. Safety | Guardrails, PII redaction, red-team suite, data deletion | Planned |
| 9. ML and fine-tuning | Intent classifier, LoRA fine-tuned router, MLflow, DVC, evaluation gate in CI | Planned |
| 10. Production readiness | Load tests, autoscaling, graceful degradation, continuous evaluation | Planned |

## Architecture decisions

Significant decisions and the alternatives considered are recorded in [`docs/adr`](docs/adr).
