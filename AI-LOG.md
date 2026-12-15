# AI Usage Log (`AI-LOG.md`)

## AI Tools & Models Used

- **Devin (coding agent):** Used to scaffold the FastAPI project structure, draft the SQLite schema and provider adapter boilerplate, generate the initial `pytest` suite, and draft deployment manifests (`Dockerfile`, `render.yaml`, `fly.toml`).
- **Role split:** I used AI as a high-speed implementation partner for boilerplate, HTTP error-mapping tables, and test fixtures, while keeping architectural decisions (budget unit, concurrency reservation model, fallback policy, and scope cuts) explicit and verified against tests.

---

## One Place the AI Was Wrong (and How I Caught It)

**SQLite `executescript()` inside a `BEGIN IMMEDIATE` transaction + FastAPI closure `Depends()` with `from __future__ import annotations`.**

1. In `app/db.py`, the AI initially wrapped `conn.executescript(...)` inside `with self._immediate_tx() as conn:`. In Python's `sqlite3` module, `executescript()` issues an implicit `COMMIT` before executing the SQL script. When the context manager exited and tried to run `COMMIT`, it crashed immediately with `sqlite3.OperationalError: cannot commit - no transaction is active`.
2. In `app/main.py`, the AI placed `from __future__ import annotations` at the top of the file while defining `require_virtual_key` as a closure inside `create_app()` and referencing it via `Annotated[VirtualKeyRecord, Depends(require_virtual_key)]`. On Python 3.10 + FastAPI 0.162, deferred string annotations caused FastAPI to fail to resolve the local closure dependency and treat it as a query/body parameter, turning every `/v1/chat/completions` call into `422 Unprocessable Entity`.

**How I caught both:** Running `pytest -v` immediately surfaced both failures before any manual testing. I fixed `_init_schema()` to manage its own connection for `executescript()` and removed `from __future__ import annotations` from `app/main.py` (since Python 3.10 supports `X | Y` unions natively at runtime).

---

## One Place I Overrode the AI's Suggestion (and Why)

**Budget storage and enforcement model.**

A standard generated LLM proxy stores `spent` and `budget` as SQLite `REAL` (IEEE-754 floating-point) and enforces budgets with a simple post-hoc check (`if spent >= budget: reject`, then `spent += actual_cost` after the LLM returns).

I overrode both:
1. **Integer `micro_inr` instead of floats:** Money arithmetic in floating point accumulates rounding drift (`0.1 + 0.2`), which is sloppy in any billing ledger. Storing `1 INR = 1,000,000 micro_inr` as `INTEGER` keeps every SQL `CHECK` constraint and aggregation exact.
2. **Pre-request `BEGIN IMMEDIATE` reservation instead of post-hoc check:** A post-hoc check fails under even two concurrent requests on a near-exhausted key. Adding `reserved_micro_inr` with atomic check-and-reserve + `try/finally` settlement closes the race condition cleanly in ~30 lines of SQLite code.

---

## How I Stayed in Control of Code I Didn't Type by Hand

For every security- and money-critical path, I enforced explicit invariants and wrote tests that directly attack those invariants:

- **Secrets & keys:** Verified `app/main.py` and `app/providers.py` never interpolate `api_key` into error strings or `/health`, verified `hmac.compare_digest` is used for `ADMIN_API_KEY`, and wrote a test that opens the raw SQLite file directly to assert the plaintext `lgw_...` virtual key is never stored anywhere in `virtual_keys`.
- **Budget logic:** Audited `reserve_budget()` and `settle_and_log()` line by line to confirm `BEGIN IMMEDIATE` is used (not SQLite's default deferred `BEGIN`), `try/finally` always releases reservations on error/timeout, and wrote an async `asyncio.gather` concurrency test proving only 1 of 2 racing requests on a tight key succeeds.
- **Provider calls:** Verified every HTTP status class (`400/422` fail-fast vs. `401/403` fallback vs. `429/5xx/timeout` retry + fallback) with deterministic `ScriptedAdapter` and `httpx.MockTransport` tests so no edge case was left to guesswork.

---

## Something I Learned From Scratch

1. **SQLite `BEGIN` vs. `BEGIN IMMEDIATE` in WAL mode:** By default, SQLite's `BEGIN` is `DEFERRED` — two concurrent transactions can both read `spent_micro_inr`, and only when both attempt `UPDATE` does SQLite hit a lock conflict (`SQLITE_BUSY`) immediately without even honoring `busy_timeout` for upgrade deadlocks. Using `isolation_level=None` with explicit `BEGIN IMMEDIATE` acquires the write lock up front so `busy_timeout` cleanly serializes concurrent budget reservations.
2. **OpenAI-compatible endpoints across non-OpenAI providers:** Groq, Google Gemini (`generativelanguage.googleapis.com/v1beta/openai`), OpenRouter, and local Ollama all expose `/chat/completions` with the same Bearer-auth JSON contract, which let me support 5 real providers cleanly with one small, auditable adapter instead of pulling in 5 heavy vendor SDKs.
