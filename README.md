# Minimal LLM Gateway

A small, production-minded HTTP gateway that sits between callers and LLM providers, adding **virtual API keys**, **atomic per-key INR (`₹`) budget enforcement**, **synchronous usage & spend logging**, and **retry + circuit-breaker + fallback resilience**.

See [`DECISIONS.md`](./DECISIONS.md) for architecture, tradeoffs, and first-principles reasoning, and [`AI-LOG.md`](./AI-LOG.md) for how AI was used.

## Features

- **OpenAI-compatible proxy (`POST /v1/chat/completions`)** — non-streaming; works with Groq, Google Gemini, OpenAI, OpenRouter, Ollama, or the built-in `mock` provider.
- **Virtual API keys (`lgw_...`)** — SHA-256 hashed in SQLite (raw key returned once on creation); real provider keys live only in server env vars.
- **Atomic per-key INR budget enforcement** — pre-request `BEGIN IMMEDIATE` reservation prevents concurrent bursts from overspending; rejects over-budget keys with `402 Payment Required`.
- **Usage & spend logging** — persists every request (key, provider, model, tokens in/out, `₹` cost, latency, status, fallback flag) in SQLite WAL mode. Query via `GET /usage` or `GET /admin/usage`.
- **Resilience & fallback** — per-attempt timeout (`15s`), 1 jittered retry on transient `429/5xx`/network errors, fail-fast on caller `400/422`, consecutive-failure circuit breaker, and automatic fallback to a secondary provider.

## Quickstart (Local)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env: set ADMIN_API_KEY and at least one provider key (e.g. GROQ_API_KEY)
# Or set PRIMARY_PROVIDER=mock to run locally with zero external API keys.

uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Example Usage (`curl`)

Set your gateway URL and admin key:

```bash
export GATEWAY_URL="http://localhost:8000"
export ADMIN_KEY="change-me-to-a-long-random-secret"
```

### 1. Health Check
```bash
curl -s "$GATEWAY_URL/health" | jq
```

### 2. Create a Virtual API Key (₹1.00 budget)
```bash
curl -s -X POST "$GATEWAY_URL/admin/keys" \
  -H "Authorization: Bearer $ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "demo-client", "budget_inr": 1.0}' | jq
```

Save the returned `api_key` (shown once):
```bash
export VIRTUAL_KEY="lgw_..."
```

### 3. Proxy a Chat Completion
```bash
curl -i -X POST "$GATEWAY_URL/v1/chat/completions" \
  -H "Authorization: Bearer $VIRTUAL_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Give one sentence on why LLM gateways matter."}],
    "max_tokens": 80
  }'
```

Response headers include `X-Gateway-Provider`, `X-Gateway-Model`, `X-Gateway-Fallback`, `X-Gateway-Cost-INR`, and `X-Gateway-Request-Id`.

### 4. Check Spend for a Key
```bash
# Caller self-service
curl -s "$GATEWAY_URL/usage" \
  -H "Authorization: Bearer $VIRTUAL_KEY" | jq

# Admin query (by key_prefix or key_id, or omit both for all keys)
curl -s "$GATEWAY_URL/admin/usage?key_prefix=lgw_..." \
  -H "Authorization: Bearer $ADMIN_KEY" | jq
```

### 5. Verify Budget Blocking (`402 Payment Required`)
Create a `₹0.00` key and call `/v1/chat/completions` — the gateway blocks it before any upstream provider is contacted.

## Running Tests

```bash
pytest -v
```

## Deploying to Production

No secrets are committed to the repo. Set `ADMIN_API_KEY` and your provider keys (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `OPENROUTER_API_KEY`) in your host's secret manager.

- **Render:** Connect the GitHub repo — `render.yaml` configures the Docker web service automatically. Set `ADMIN_API_KEY` and provider keys in the Render dashboard.
- **Fly.io:** `fly launch --no-deploy`, then `fly secrets set ADMIN_API_KEY=... GROQ_API_KEY=... GEMINI_API_KEY=...`, then `fly deploy`.
- **Docker:**
  ```bash
  docker build -t minimal-llm-gateway .
  docker run -p 8000:8000 --env-file .env minimal-llm-gateway
  ```
