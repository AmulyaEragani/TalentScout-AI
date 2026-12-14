# TalentScout AI — Talent Market Scout Agent

TalentScout AI is an evidence-only, human-in-the-loop talent-market research application. It turns an approved hiring request into a Pydantic-validated JSON and Markdown brief covering demand, recency, employer concentration, salary evidence, and normalized skills. Jooble remains the default provider; Adzuna is an explicitly selected backup. The primary application is a React/Vite workspace served by FastAPI; the original Streamlit app remains available as an emergency fallback.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
pytest -q
```

Set `JOOBLE_API_KEY_IN` for India, plus `GROQ_API_KEY`, in `.env`. The India endpoint is `https://in.jooble.org/api/{api_key}`; it is configured by default. `GROQ_MODEL` defaults to `openai/gpt-oss-120b`; replace it only with a Groq model available to your account that supports tool calling. `JOBS_PROVIDER=jooble` and `JOBS_COUNTRY=in` are the defaults. An Indian Jooble key is never assumed to authorize another country: add the corresponding `JOOBLE_API_KEY_US` before setting `JOBS_COUNTRY=us`. Keep `TALENT_SCOUT_LIVE_MODE=false` until you have confirmed free-tier access. Live calls are blocked while it is false, so tests never incur API usage.

## Run a checkpointed workflow

```powershell
python -m talent_scout.cli --role "Data Analyst" --location Bangalore --thread-id demo-data-analyst
```

The command pauses twice. Resume the same thread after answering the clarification or search-plan approval payload printed by the CLI.

## Run the web application

```powershell
.\.venv\Scripts\Activate.ps1
npm --prefix web_client install
npm --prefix web_client run build
python -m uvicorn talent_scout.web:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). For development with live frontend reload, run `npm --prefix web_client run dev` in a second terminal, then open the Vite URL. The FastAPI service owns a private, HttpOnly browser session cookie; browser clients never select `user_id` or a thread owner.

For any shared deployment, set a unique `TALENT_SCOUT_SESSION_SECRET` in the server environment. It is used only to derive server-side browser ownership identifiers and is never exposed to the React bundle.

The workspace creates a persistent thread ID, displays the actual LangGraph interruption state, resumes it with `Command(resume=...)`, and reuses the existing SQLite checkpointer, durable cache, preference store, and report history. API-backed collection begins only after the user submits a request and explicitly approves the editable plan. Keep `TALENT_SCOUT_LIVE_MODE=false` for a no-cost UI and workflow review.

## Architecture

`React client → FastAPI validation/session boundary → intake → clarify (conditional) → plan → approve plan → LLM tool decision → deduplicate → sufficient? → broaden (up to two) → demand/compensation → [zero evidence → truthful report] / [evidence → Send skill batches → merge → guarded LLM market synthesis] → Pydantic report → JSON/Markdown export`

The graph uses a typed `TalentScoutState`, LangGraph `interrupt()`/`Command(resume=...)`, and a SQLite `SqliteSaver` checkpointer. The LLM receives only the compact approved plan and a bound provider-neutral `search_jobs` tool; it still decides whether and how to call it. Jooble and optional Adzuna results are cached per query, retried on transient HTTP failures, rate-limit-aware, bounded by a per-run request budget, validated with Pydantic, and deduplicated by source ID or canonical URL. Explicit title, location, and seniority contradictions are removed before analysis; missing provider metadata is disclosed rather than guessed. Phase 2 uses LangGraph `Send` for token-aware skill batches (hard split after 200 postings) and a semaphore capped at two concurrent analysis calls by default. A separate structured market-synthesis node uses a compact, capped evidence payload and a reserved output/reasoning budget. It treats representative descriptions as untrusted content. Python rejects drafts with unsupported counts, IDs, confidence, skills, salary bands, or candidate-supply claims and falls back to the deterministic report. If no validated postings survive, the graph skips skills and synthesis and returns `no_evidence`: no outlook, recommendations, or market statistics are asserted.

## Persistent preferences and cache

Thread checkpoints, durable job-result cache, and long-term preferences use separate SQLite files. The preference feature uses LangGraph's `SqliteStore` with namespaces shaped as `("talentscout", "preferences", user_id)`. At intake, confirmed currency, seniority, work arrangement, and preferred location may fill omitted request fields; explicitly supplied current-request values always win. The React application presents a fixed ISO-currency selection rather than arbitrary text. Invalid legacy preference records are repaired to safe values during review, rather than causing a request-time crash. Preferences are written only if the plan-approval resume payload includes `"save_preferences": true`; role text, free-form details, and sensitive personal data are never saved.

Provider caches persist successful normalized responses for 24 hours by default. Every physical API attempt, including retries, consumes the graph-run request quota and is subject to the requests-per-minute limit. Groq skill batches are controlled by both concurrency and a rolling token-per-minute limiter.

For an explicitly approved controlled live run, set `TALENT_SCOUT_PROVIDER_MAX_ATTEMPTS=1`, `TALENT_SCOUT_ANALYSIS_MAX_ATTEMPTS=1`, `TALENT_SCOUT_SYNTHESIS_MAX_ATTEMPTS=1`, and `TALENT_SCOUT_MAX_BROADEN_ATTEMPTS=0`. The graph records provider cache/API/retry telemetry and counts each LLM invocation in its checkpoint state.

## Verified live behavior

Controlled, capped live checks were completed with Adzuna and Groq. A cached Texas workflow used zero Adzuna HTTP requests, one cache hit, and three Groq requests; its constrained JSON-object synthesis passed all evidence guardrails. A separate Bangalore run deliberately bypassed the cache and made one fresh Adzuna request with no retry, plus three Groq requests with no retry. The Bangalore synthesis correctly fell back to the deterministic report when Groq output failed its qualitative-summary guardrail. These runs are private diagnostics, not public sample artifacts.

## Public samples

The two files in `samples/` are historical, genuine Adzuna snapshots: Bangalore (`b9a3d4fb`) and clarified Texas (`5883cd75`). Their JSON and Markdown exports are schema-validated and evidence-count consistent. They are not claims about current supply, current total demand, or the behavior of a future provider response. A later private Bangalore verification exposed and fixed location-punctuation matching; that pre-fix diagnostic report is intentionally not published as a sample.

## Limitations

Salary statistics use only parseable, provider-supplied values; currencies remain separate and no exchange rates are invented. Provider-reported salary availability is distinct from confirmed employer disclosure. A job-posting sample measures advertised demand only; it cannot directly measure candidate supply. Market synthesis is attempted only with validated evidence and is skipped for zero-evidence runs. Its provenance (`llm`, deterministic fallback, or skipped) is retained separately from skill-extraction provenance. Historical reports with zero postings are normalized at read/export time so legacy unsupported outlooks cannot be presented as current analysis. Dashboard charts appear only for a real completed report; UI and API tests use clearly labelled synthetic or live-mode-disabled fixtures. The React build currently ships Recharts in the primary client chunk; it can be code-split later if bundle size becomes important.

## Credentials

You need a **Groq API key** and a country-appropriate **Jooble API key**. The integration calls Jooble only after the selected country key exists and live mode is explicitly enabled. To use the backup, set `JOBS_PROVIDER=adzuna` and configure its separate credentials. No key is logged, committed, or printed.

## Live smoke test (after configuring credentials)

1. Keep `JOBS_PROVIDER=jooble`, `JOBS_COUNTRY=in`, and add `JOOBLE_API_KEY_IN` plus `GROQ_API_KEY` to `.env`.
2. Confirm your Groq and Jooble free-tier limits, then set `TALENT_SCOUT_LIVE_MODE=true`.
3. Run `python -m talent_scout.cli --role "Data Analyst" --location Bangalore --thread-id live-jooble-in`.
4. Resume the plan-approval interrupt with `{"approved": true}`. Review source links and run limitations. If access is rejected, a country-specific provider key is absent, a quota is exhausted, or no postings exist, the agent returns `no_evidence` rather than reusing another provider's cache or presenting market claims.

Do not change `JOBS_COUNTRY` to another country unless its matching `JOOBLE_API_KEY_<COUNTRY>` support has been configured and verified.

## Data Source and Usage

Vacancy and salary data in the assessment samples are sourced
from [The Adzuna API](https://www.adzuna.co.uk/).

TalentScout AI is a non-commercial technical assessment
prototype. Sample reports represent limited historical
snapshots, not comprehensive labour market statistics.

Live API usage is subject to provider quotas and terms:
https://developer.adzuna.com/docs/terms_of_service

## Free-host deployment

FastAPI serves the compiled React bundle, so one web process is sufficient. `deployment.toml` builds the Vite client and starts Uvicorn using the host-provided `PORT` (falling back to `8000` locally). Keep all credentials in the host's server-side environment variables, set a unique `TALENT_SCOUT_SESSION_SECRET`, and leave both `TALENT_SCOUT_LIVE_MODE=false` and `TALENT_SCOUT_BYPASS_JOB_CACHE=false` by default. Do not upload `.env`, SQLite databases, `reports/`, internal audit notes, or assessment source material.
