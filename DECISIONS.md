# Architectural & Engineering Decisions (`DECISIONS.md`)

## What I Built

I built a minimal, production-oriented LLM gateway in Python (FastAPI + `httpx` + SQLite in WAL mode) that proxies non-streaming OpenAI-compatible chat completions (`POST /v1/chat/completions`) to real upstream LLM providers (Groq, Google Gemini, OpenAI, OpenRouter, or local Ollama, plus a deterministic mock fallback). Callers authenticate exclusively with gateway-issued virtual API keys (`lgw_...`) whose SHA-256 hashes live in SQLite while real provider credentials stay server-side in environment variables. Every request passes through an atomic pre-request INR (`₹`) budget reservation, executes with timeouts, jittered retry, a per-provider circuit breaker, and secondary-provider fallback, and settles actual token spend synchronously to `usage_logs` so per-key spend is queryable in real time via `GET /usage` and `GET /admin/usage`.

---

## Moving Parts & Request Lifecycle

```text
  Caller (holds virtual key lgw_...)
     │
     │  POST /v1/chat/completions
     │  Authorization: Bearer lgw_...
     ▼
┌──────────────────────────────────────────────────────────────────────┐
│ FastAPI Gateway (app/main.py)                                        │
│                                                                      │
│  1. Auth (require_virtual_key)                                       │
│     • SHA-256 hash bearer token → lookup in SQLite virtual_keys      │
│     • Reject unknown (401) or revoked (403); reject stream=true (400)│
│                                                                      │
│  2. Atomic Budget Reservation (app/db.py :: reserve_budget)          │
│     • Estimate worst-case cost from prompt chars + max_tokens        │
│     • BEGIN IMMEDIATE transaction:                                   │
│         if spent + reserved + est > budget → ROLLBACK, log & 402     │
│         else reserved += est → COMMIT                                │
│                                                                      │
│  3. Resilient Provider Routing (app/providers.py :: ProviderRouter)  │
│     • Check primary CircuitBreaker (skip primary if OPEN)            │
│     • Call primary with 15s timeout; on 429/5xx/timeout retry 1x     │
│       with jittered backoff; on 400/422 fail fast (no fallback)      │
│     • If primary fails (or CB open) → call fallback provider         │
│                                                                      │
│  4. Synchronous Settlement & Logging (app/db.py :: settle_and_log)   │
│     • Compute actual cost in integer micro-INR from provider usage   │
│     • BEGIN IMMEDIATE transaction:                                   │
│         reserved = MAX(0, reserved - est)                            │
│         spent += actual_cost  (0 on error)                           │
│         INSERT INTO usage_logs (...)                                 │
│       → COMMIT (wrapped in try/finally so reservations never leak)   │
└──────────────────────────────────────────────────────────────────────┘
     │
     │  200 OK (OpenAI-compatible JSON)
     │  Headers: X-Gateway-Provider, X-Gateway-Model,
     │           X-Gateway-Fallback, X-Gateway-Cost-INR, X-Gateway-Request-Id
     ▼
  Caller
```

---

## Top 5 Engineering Decisions

### 1. Non-Streaming Only (vs. SSE Streaming)
- **Options considered:** Full Server-Sent Events (SSE) passthrough vs. non-streaming request/response only.
- **Picked:** Non-streaming only (`stream: true` explicitly returns `400 Bad Request`).
- **Tradeoff accepted:** Higher time-to-first-token (TTFT) for interactive chat UIs. In exchange, we get two huge backend guarantees for a minimal gateway: (a) exact `prompt_tokens` and `completion_tokens` are present in the JSON payload before returning, so budget settlement is exact without fragile SSE chunk parsing; (b) if the primary provider errors or stalls mid-generation, the gateway can transparently retry or fall back to the secondary provider before sending a single byte to the caller — something impossible once HTTP 200 SSE headers are flushed.

### 2. INR (`₹`) Spend Caps Stored as Integer `micro_inr` (vs. Request Count / Token Count / Floats)
- **Options considered:** Request-count caps, raw token caps, USD/INR floating-point caps, or integer micro-currency caps.
- **Picked:** INR (`₹`) caps stored internally as 64-bit integer `micro_inr` (`1 INR = 1,000,000 micro_inr`, `₹0.000001` precision), derived from a static USD/1M-token pricing table multiplied by configurable `USD_TO_INR_RATE`.
- **Tradeoff accepted:** Pricing table entries and FX rate can drift over time if not updated (and unknown models fall back to a conservative `$1/$3 per 1M` rate rather than `₹0`). However, request counts ignore huge differences between a 20-token and 8,000-token call, raw token counts ignore 50× price differences between `llama-3.1-8b-instant` and `gpt-4o`, and floating-point accumulation (`0.1 + 0.2 != 0.3`) corrupts financial ledgers. Integer micro-INR gives exact, auditable cost enforcement.

### 3. SQLite in WAL Mode with Synchronous Settlement + Logging (vs. Postgres / Async Fire-and-Forget Queue)
- **Options considered:** Managed Postgres + Redis, SQLite with background async logging queue, or SQLite (WAL mode) with synchronous atomic settlement + logging.
- **Picked:** SQLite in WAL mode (`busy_timeout=5000`, `foreign_keys=ON`), writing `usage_logs` inside the exact same `BEGIN IMMEDIATE` transaction that settles `spent_micro_inr` and releases `reserved_micro_inr`.
- **Tradeoff accepted:** Single-node write throughput ceiling (~hundreds of writes/sec) and no multi-region horizontal scaling without migrating to Postgres. In exchange, deployment is zero-dependency, there is zero risk of losing billing logs on process crash/OOM, and `GET /usage` has immediate read-your-own-writes consistency. The ~1–3 ms SQLite commit overhead is noise next to a 300–3,000 ms LLM roundtrip.

### 4. OpenAI-Compatible Request/Response Schema + `X-Gateway-*` Headers (vs. Custom Schema)
- **Options considered:** Inventing a custom `/chat` JSON payload vs. matching OpenAI's `/v1/chat/completions` contract.
- **Picked:** OpenAI-compatible `/v1/chat/completions` JSON body, with gateway metadata (`X-Gateway-Provider`, `X-Gateway-Model`, `X-Gateway-Fallback`, `X-Gateway-Cost-INR`, `X-Gateway-Request-Id`) returned in HTTP headers.
- **Tradeoff accepted:** We do not expose provider-specific knobs (e.g., Anthropic thinking blocks or Gemini safety settings). The payoff is that any existing OpenAI SDK or `curl` script works against the gateway by changing only `base_url` and `api_key`, and Groq, Gemini (OpenAI-compat endpoint), OpenAI, OpenRouter, and Ollama all share a single `OpenAICompatibleAdapter`.

### 5. Hashed Virtual Keys + Dedicated Admin Bearer Secret (vs. Plaintext Keys / Full Auth System)
- **Options considered:** Storing virtual keys in plaintext, building JWT/OAuth user accounts, or storing SHA-256 hashes of opaque `lgw_...` keys plus an env-configured `ADMIN_API_KEY`.
- **Picked:** `lgw_<32 hex chars>` keys generated with `secrets.token_hex(16)`, shown once on `POST /admin/keys`, stored only as SHA-256 hashes + 12-char non-secret `key_prefix`. Admin routes check `ADMIN_API_KEY` using `hmac.compare_digest`.
- **Tradeoff accepted:** Lost virtual keys cannot be recovered (must be revoked and re-issued), and there is no multi-tenant RBAC. In exchange, a leaked SQLite backup cannot be replayed to spend provider credits, and admin operations stay completely isolated from caller keys.

---

## First-Principles: Why Enforce Budgets at the Gateway Instead of Trusting Callers?

1. **Untrusted / buggy clients:** Even well-meaning internal services ship infinite retry loops, runaway agent loops, or prompt bugs that burn through a monthly LLM budget in minutes. A client-side counter resets on container restart and is bypassed by a single misconfigured retry decorator.
2. **Blast-radius isolation:** Without virtual keys and server-side caps, every caller holds the shared root provider key. One leaked key in a frontend bundle, CI log, or intern laptop compromises the entire organization's provider account and forces an emergency key rotation across every service.
3. **Single source of truth for spend:** Callers do not know live model pricing, fallback model substitutions, or concurrent spend from other replicas using the same key. Only the gateway sits on the choke point of every outbound provider call and can atomically meter, cap, and audit spend before money leaves the account.

---

## Concurrency: Two Requests on the Same Near-Exhausted Key

**What happens without protection:** Both requests read `spent = ₹9.96, budget = ₹10.00`, both pass `spent < budget`, both invoke the upstream LLM concurrently, and the key ends up spending `₹10.06` (overshoot grows linearly with concurrency).

**How this gateway handles it:**
1. Before calling any upstream provider, `reserve_budget()` opens a SQLite `BEGIN IMMEDIATE` transaction (which acquires SQLite's `RESERVED` write lock immediately, serializing concurrent writers rather than deferring lock acquisition until `UPDATE`).
2. Inside the transaction, it checks `spent_micro_inr + reserved_micro_inr + estimated_request_cost <= budget_micro_inr`.
3. If it fits, it increments `reserved_micro_inr` and commits. The second concurrent request waits on the lock (`busy_timeout=5000`), sees the updated `reserved_micro_inr`, fails the check, and is rejected with `402 Payment Required` before touching the provider.
4. When the winning request finishes (or errors/cancels — guarded by `try/finally`), `settle_and_log()` atomically decrements `reserved_micro_inr` and adds `actual_cost_micro_inr` to `spent_micro_inr`.

This behavior is directly verified by `test_concurrent_requests_on_near_exhausted_key_do_not_overspend` in `tests/test_gateway.py`.

**Remaining concurrency edge cases knowingly accepted:**
- If the caller omits `max_tokens`, the reservation uses `DEFAULT_RESERVATION_MAX_TOKENS` (512). If the upstream model returns 4,000 completion tokens, actual spend on that single request can exceed its reservation and slightly overshoot the cap on settlement.
- If the gateway process receives `SIGKILL` mid-request, `finally` will not run and `reserved_micro_inr` stays stuck until cleared (a production version would track per-request reservation rows with a TTL sweep).

---

## Fallback & Resilience Policy

1. **Strict per-attempt timeout (`PROVIDER_TIMEOUT_SECONDS=15.0`):** Never let a hung provider tie up worker sockets indefinitely.
2. **Retry once on transient failures (`429`, `500`, `502`, `503`, `504`, timeouts, network errors):** Short backoff (`0.5s` + random `0–150ms` jitter) absorbs brief provider blips without adding multi-second tail latency or thundering herds.
3. **Fail fast on caller errors (`400`, `404`, `422`):** Do not retry and do not fall back — a malformed prompt or invalid parameter will fail everywhere and falling back wastes money and hides the bug.
4. **Fall back on server-side auth failures (`401`, `403`) or exhausted primary retries:** Route to `FALLBACK_PROVIDER` (e.g., Gemini when Groq is down, or deterministic `mock` when no second paid key is configured), mapping to `FALLBACK_MODEL` and returning `X-Gateway-Fallback: true`.
5. **Per-provider consecutive-failure circuit breaker (`CB_FAILURE_THRESHOLD=3`, `CB_COOLDOWN_SECONDS=30s`):** When the primary is hard-down, stop paying `15s × 2` latency on every request; route straight to fallback during cooldown, then allow a half-open probe.
6. **Total failure:** Release the budget reservation (`spent += 0`), log the error in `usage_logs`, and return `504` (all timed out) or `502` (upstream error) with sanitized messages that never leak upstream credentials.

---

## What I Deliberately Did NOT Build (and Why)

- **Frontend / Dashboard UI:** Explicitly out of scope; FastAPI's `/docs` + `GET /usage` and `GET /admin/usage` answer every spend question cleanly.
- **SSE Streaming:** Cut to keep retry/fallback clean and token accounting exact before settlement.
- **Per-minute RPM/TPM rate limiting:** Budget caps already bound financial risk; sliding-window rate limiting would add Redis/state complexity for little extra signal in a weekend scope.
- **Semantic caching:** High risk of subtle stale/wrong cache hits across prompts and requires embedding latency/storage; kept core rock-solid instead.
- **Multi-tenant RBAC / orgs / billing webhooks:** Single `ADMIN_API_KEY` + flat virtual keys cover the core security boundary without gold-plating.

---

## The Decision I'm Least Confident About

**Pre-request reservation using `DEFAULT_RESERVATION_MAX_TOKENS=512` when callers omit `max_tokens`.**

- **Argument for it:** Without pre-request reservation, concurrent bursts on a near-exhausted key trivially blow past the cap. Estimating with 512 output tokens is small enough that normal keys aren't over-locked while still blocking real race conditions.
- **Argument against it:** Two opposite failure modes exist. (1) If a key has `₹0.02` left and sends a tiny 10-token prompt without `max_tokens`, the gateway may conservatively reserve `₹0.04` and reject a request that would have actually cost `₹0.005` (false-positive `402`). (2) Conversely, if a caller omits `max_tokens` on an expensive model and gets a 2,000-token answer, the actual cost exceeds the 512-token reservation (slight overshoot). A stricter policy would inject `max_tokens` into the upstream payload whenever the caller omits it (guaranteeing zero overshoot, at the cost of occasionally truncating responses).

---

## Where It Breaks & What I'd Do With One More Week

### Where it breaks today
1. **Horizontal scaling:** SQLite lives on local disk and the circuit breaker is in-memory per process. Running 2+ replicas behind a load balancer splits both the budget ledger and circuit breaker state.
2. **Hard-crash reservation leaks:** `SIGKILL` mid-request leaves `reserved_micro_inr > 0` permanently.
3. **Stale pricing:** Hardcoded `MODEL_PRICING_USD` and static `USD_TO_INR_RATE` drift as providers change prices.
4. **No streaming:** Interactive chat frontends expecting SSE cannot stream tokens yet.

### With one more week
1. Move `virtual_keys`, `usage_logs`, and a new `budget_reservations(id, key_id, amount_micro_inr, expires_at)` table to **PostgreSQL** (`SELECT ... FOR UPDATE` + background reaper for expired reservations) and move circuit-breaker + RPM/TPM rate-limit state to **Redis**.
2. Add **SSE streaming** support using `stream_options: {"include_usage": true}` with post-stream settlement and fallback limited to pre-first-chunk connection failures.
3. Add **per-key model allowlists** and **daily/monthly rolling budget resets** (currently lifetime caps).
4. Emit **structured JSON logs + Prometheus metrics** (`gateway_requests_total`, `gateway_fallback_total`, `gateway_upstream_latency_seconds`, `gateway_spend_inr_total`) and load-test with `locust` under simulated provider chaos.
