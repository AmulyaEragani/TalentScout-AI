# TalentScout AI — Talent Market Scout Agent

**Live Demo:** [TalentScout AI](https://talentscout-ai-6e8i.onrender.com/)

TalentScout AI is an evidence-backed, human-in-the-loop talent-market research application developed for the Joveo AI Enablement Engineer Fellowship assessment.

It turns an approved hiring request into a Pydantic-validated JSON and Markdown brief covering demand, posting recency, employer concentration, salary evidence, normalized skills, and hiring recommendations.

The application supports Adzuna and Jooble as job market data providers. The deployed application uses Adzuna for live evidence collection and Groq for LLM inference.

The primary application is a React/Vite workspace served by FastAPI; the original Streamlit application remains available as an alternative interface.

## Setup

### Prerequisites

- Python 3.12
- Node.js and npm
- Git
- Adzuna or Jooble API credentials for live job collection
- Groq API credentials for live LLM inference

API credentials are not required to explore the bundled sample reports or run offline tests.

### Clone and install

```powershell
git clone https://github.com/AmulyaEragani/TalentScout-AI.git
cd TalentScout-AI

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
Copy-Item .env.example .env

python -m pytest -q
```

### Configure environment variables

For live research, configure the `.env` file using one of the following provider configurations.

**Option 1 — Adzuna (recommended)**

Adzuna is the provider used in the deployed application and the historical assessment samples.

Obtain credentials from:

- [Adzuna Developer Portal](https://developer.adzuna.com/)
- [Groq Console](https://console.groq.com/)

```dotenv
JOBS_PROVIDER=adzuna
ADZUNA_COUNTRY=in

ADZUNA_APP_ID=your_app_id
ADZUNA_APP_KEY=your_api_key

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b

TALENT_SCOUT_LIVE_MODE=false
TALENT_SCOUT_BYPASS_JOB_CACHE=false
```

**Option 2 — Jooble**

Jooble remains supported as an alternative provider.

```dotenv
JOBS_PROVIDER=jooble
JOBS_COUNTRY=in

JOOBLE_API_KEY_IN=your_jooble_api_key

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b

TALENT_SCOUT_LIVE_MODE=false
```

The configured India endpoint is `https://in.jooble.org/api/{api_key}`.

An Indian Jooble key is never assumed to authorize another country. Configure the corresponding country-specific credential, such as `JOOBLE_API_KEY_US`, before using that country's Jooble integration.

`GROQ_MODEL` defaults to `openai/gpt-oss-120b`. Replace it only with a model available to your account that supports tool calling.

Keep `TALENT_SCOUT_LIVE_MODE=false` until you have confirmed provider access and free-tier limits. Live calls are blocked while it is false.

Never commit `.env`, API credentials, or session secrets.

## Run the web application

From the repository root:

```powershell
.\.venv\Scripts\Activate.ps1

npm --prefix web_client install
npm --prefix web_client run build

python -m uvicorn talent_scout.web:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

For development with live frontend reload, run the following command in a second terminal:

```powershell
npm --prefix web_client run dev
```

Open the Vite URL displayed in the terminal.

### Offline evaluation

Keep `TALENT_SCOUT_LIVE_MODE=false` to explore the interface, inspect bundled historical reports, and review the human-in-the-loop workflow without consuming external API credits.

New research requests in offline mode do not collect fresh external job evidence.

### Live evaluation

After configuring valid API credentials and confirming provider usage limits, set:

```dotenv
TALENT_SCOUT_LIVE_MODE=true
```

Restart the application after changing environment variables.

Try the following research requests:

| Request | Expected workflow |
|---|---|
| Data Analyst in Bangalore | Clear request proceeds directly to research planning |
| Engineer in Texas | Agent pauses to clarify the engineering specialization |
| Senior Python Developer in Hyderabad | Research incorporates the specified seniority |

Review the generated research plan, edit it if necessary, and approve it to begin evidence collection.

Actual results depend on provider coverage, API availability, and the approved search scope.

### Session management

The FastAPI service owns a private, HttpOnly browser session cookie; browser clients never select `user_id` or a thread owner.

For any shared deployment, set a unique `TALENT_SCOUT_SESSION_SECRET` in the server environment. It is used to derive server-side browser ownership identifiers and is never exposed to the React bundle.

The workspace creates a persistent thread ID, displays the actual LangGraph interruption state, resumes it with `Command(resume=...)`, and reuses the SQLite checkpointer, job-result cache, preference store, and report history.

API-backed collection begins only after the user explicitly approves the editable research plan.

## Run a checkpointed CLI workflow

```powershell
python -m talent_scout.cli --role "Data Analyst" --location Bangalore --thread-id demo-data-analyst
```

Ambiguous requests pause for clarification before research planning. Clear requests skip clarification and proceed directly to plan approval.

Resume the same thread using the clarification or search-plan approval instructions printed by the CLI.

Both interruption types preserve the existing workflow state rather than restarting the research process.

## Architecture

The application uses LangGraph for stateful agent orchestration and LangChain for LLM integration and tool calling.

```mermaid
flowchart TD
    A[Hiring request] --> B[Intake and validation]
    B --> C{Request clear?}
    C -->|No| D[Clarification interrupt]
    D --> B
    C -->|Yes| E[Research plan]
    E --> F[Human approval interrupt]
    F --> G[LLM tool decision]
    G --> H[Fetch job postings]
    H --> I[Deduplicate and validate]
    I --> J{Enough relevant postings?}
    J -->|No - budget available| K[Broaden search]
    K --> G
    J -->|Yes or budget exhausted| L{Validated evidence exists?}
    L -->|No| M[No-evidence report]
    L -->|Yes| N[Demand and compensation analysis]
    N --> O[Parallel skill batches]
    O --> P[Merge skill evidence]
    P --> Q[Guarded market synthesis]
    Q --> R[Pydantic report]
    M --> R
    R --> S[JSON and Markdown export]
```

The graph uses a typed `TalentScoutState`, LangGraph `interrupt()` and `Command(resume=...)`, and a SQLite `SqliteSaver` checkpointer.

The LLM receives a compact approved research plan and a bound, provider-neutral `search_jobs` tool; it decides whether and how to call it. Tool arguments are constrained by the approved research scope.

Adzuna and Jooble results are cached per query, retried on transient HTTP failures, rate-limit-aware, bounded by a per-run request budget, validated with Pydantic, and deduplicated by source ID or canonical URL.

Explicit title, location, and seniority contradictions are removed before analysis. Missing provider metadata is disclosed rather than guessed.

When insufficient relevant postings are available, the graph can broaden the search up to twice, subject to configured request limits.

The analysis stage uses LangGraph `Send` for token-aware skill batches, with a hard split after 200 postings and a semaphore capped at two concurrent analysis calls by default.

A separate structured market-synthesis node uses a compact, capped evidence payload and a reserved output/reasoning budget. It treats representative job descriptions as untrusted content.

Python guardrails reject drafts with unsupported counts, evidence IDs, confidence levels, skills, salary bands, or candidate-supply claims and fall back to deterministic reporting.

If LLM skill extraction fails, a deterministic taxonomy-based fallback extracts normalized skills from available job descriptions.

If no validated postings survive, the graph skips skill analysis and synthesis and returns `no_evidence`. No hiring outlook, recommendations, or market statistics are asserted without evidence.

For further explanation of the design decisions, see [TECHNICAL_WRITEUP.md](TECHNICAL_WRITEUP.md).

## Project structure

```text
TalentScout-AI/
├── talent_scout/          # Agent, providers, analysis and backend
├── web_client/            # React and TypeScript frontend
├── tests/                 # Automated tests
├── samples/               # Historical JSON and Markdown reports
├── reports/               # Local generated report directory
├── .streamlit/            # Alternative interface configuration
├── app.py                 # Streamlit application
├── .env.example           # Environment configuration template
├── .gitignore             # Excludes credentials and runtime files
├── requirements.txt       # Python dependencies
├── deployment.toml        # Deployment configuration
├── TECHNICAL_WRITEUP.md   # Architecture and design decisions
├── DEMO_WALKTHROUGH.md    # Demonstration guide
└── README.md
```

## Persistent preferences and cache

Thread checkpoints, durable job-result cache, and long-term preferences use separate SQLite files.

The preference feature uses LangGraph's `SqliteStore` with namespaces shaped as:

```python
("talentscout", "preferences", user_id)
```

At intake, confirmed currency, seniority, work arrangement, and preferred location may fill omitted request fields. Explicitly supplied current-request values always take precedence.

The React application presents a fixed ISO-currency selection rather than arbitrary text. Invalid legacy preference records are repaired to safe values during review.

Preferences are written only if the plan-approval resume payload includes:

```json
{
  "save_preferences": true
}
```

Role text, free-form details, and sensitive personal data are not saved as reusable preferences.

Provider caches persist successful normalized responses for 24 hours by default.

Every physical API attempt, including retries, consumes the graph-run request quota and is subject to request-rate limits. Groq skill batches are controlled by both concurrency and a rolling token-per-minute limiter.

For a controlled live run, configure:

```dotenv
TALENT_SCOUT_PROVIDER_MAX_ATTEMPTS=1
TALENT_SCOUT_ANALYSIS_MAX_ATTEMPTS=1
TALENT_SCOUT_SYNTHESIS_MAX_ATTEMPTS=1
TALENT_SCOUT_MAX_BROADEN_ATTEMPTS=0
```

The graph records provider cache activity, API requests, retries, and LLM invocation counts in its checkpoint state.

## Verified live behavior

Controlled, capped live checks were completed with Adzuna and Groq.

A cached Texas workflow used zero fresh Adzuna HTTP requests, one cache hit, and three Groq requests. Its constrained JSON-object synthesis passed the evidence-validation guardrails.

A separate Bangalore run deliberately bypassed the cache and made one fresh Adzuna request with no retry, plus three Groq requests with no retry.

The Bangalore synthesis correctly fell back to deterministic reporting when Groq output failed its qualitative-summary guardrail.

These runs are private diagnostics, not public sample artifacts.

### Hosted application verification

On December 14, 2026, the deployed Render application successfully completed a live research request for Data Analyst in Bangalore.

| Metric | Observed result |
|---|---|
| Validated unique postings | 10 |
| Distinct employers | 9 |
| Normalized skills | SQL, Power BI, Python |
| Skill extraction | Taxonomy-based fallback |
| Compensation | Insufficient supporting salary evidence |
| Report status | Complete |

This run demonstrated successful live evidence collection, validation, market analysis, fallback skill extraction, and report generation.

The findings describe the collected sample rather than comprehensive market demand.

## Public samples

The [samples/](samples/) directory contains two historical, genuine Adzuna research reports, each available in JSON and Markdown formats.

### Sample 1 — Clear request

**Request:** Data Analyst in Bangalore

- [JSON report](samples/talentscout-2026-12-13-b9a3d4fb.json)
- [Markdown report](samples/talentscout-2026-12-13-b9a3d4fb.md)

### Sample 2 — Ambiguous request

**Initial request:** Engineer in Texas

**Clarified role:** Software Engineer

- [JSON report](samples/talentscout-2026-12-13-5883cd75.json)
- [Markdown report](samples/talentscout-2026-12-13-5883cd75.md)

Their JSON and Markdown exports are schema-validated and evidence-count consistent. Clarification details are retained in the applicable report.

The samples can also be explored and downloaded directly from the web application without initiating external API requests.

They are historical snapshots, not claims about current candidate supply, total demand, or the behavior of a future provider response.

A later private Bangalore verification exposed and fixed location-punctuation matching. That pre-fix diagnostic report is intentionally excluded from the public samples.

## Testing

Run the automated Python test suite:

```powershell
python -m pytest -q
```

Build the production frontend:

```powershell
npm --prefix web_client run build
```

The final backend release verification passed 96 automated Python tests. The subsequent branding update passed frontend type checking and production compilation.

The tests cover graph routing, human interruptions, checkpoint resume behavior, input validation, provider normalization, deduplication, compensation analysis, skill batching, structured synthesis, fallback behavior, preference storage, and zero-evidence reporting.

UI and API tests use clearly labelled synthetic or live-mode-disabled fixtures.

## Live smoke test

After configuring Adzuna and Groq credentials:

1. Set `JOBS_PROVIDER=adzuna` and `ADZUNA_COUNTRY=in`.
2. Confirm provider access and usage limits.
3. Set `TALENT_SCOUT_LIVE_MODE=true`.
4. Restart the web application.
5. Enter `Data Analyst in Bangalore`.
6. Review and approve the research plan.
7. Inspect the completed report, source links, analysis provenance, and run limitations.

Alternatively, start a CLI workflow:

```powershell
python -m talent_scout.cli --role "Data Analyst" --location Bangalore --thread-id live-adzuna-in
```

Follow the CLI's printed resume instructions and approve the research plan with the appropriate approval payload.

If access is rejected, a required provider key is absent, a quota is exhausted, or no relevant postings exist, the agent returns a no-evidence result rather than reusing another provider's cache or presenting unsupported market claims.

## Known limitations

- Salary statistics use only parseable, provider-supplied values. Currencies remain separate, and no exchange rates or unsupported salary periods are invented.
- Provider-reported salary availability is distinct from confirmed employer disclosure.
- A job-posting sample measures advertised demand only; it cannot directly measure candidate supply or time-to-hire.
- Niche roles and small locations may return insufficient evidence.
- Provider coverage, availability, and free-tier limits affect research results.
- LLM-generated structured output may fail validation, requiring deterministic fallback.
- Taxonomy-based skill extraction may miss skills outside its configured vocabulary.
- Historical sample reports may differ from newly generated results.
- Session isolation is not a substitute for full user authentication.
- The React build currently ships Recharts in the primary client chunk; it can be code-split later if bundle size becomes important.

Market synthesis is attempted only with validated evidence and is skipped for zero-evidence runs. Its provenance (`llm`, deterministic fallback, or skipped) is retained separately from skill-extraction provenance.

Historical reports with zero postings are normalized at read/export time so legacy unsupported outlooks cannot be presented as current analysis.

## Free-host deployment

**Hosted application:** https://talentscout-ai-6e8i.onrender.com/

FastAPI serves the compiled React bundle, so one web process is sufficient.

The repository includes `deployment.toml` with deployment configuration.

The current Render deployment uses the following commands.

**Build command:**

```bash
pip install -r requirements.txt && npm --prefix web_client ci && npm --prefix web_client run build
```

**Start command:**

```bash
python -m uvicorn talent_scout.web:app --host 0.0.0.0 --port $PORT
```

Keep all credentials in the host's server-side environment variables and set a unique `TALENT_SCOUT_SESSION_SECRET`.

For new deployments, leave both `TALENT_SCOUT_LIVE_MODE=false` and `TALENT_SCOUT_BYPASS_JOB_CACHE=false` by default until provider access and usage limits have been confirmed.

The current hosted demonstration has live research enabled.

Do not upload `.env`, SQLite databases, generated private reports, internal audit notes, or assessment source material.

### Hosting limitations

The public demo uses Render's free hosting tier. Initial requests may experience a cold-start delay after inactivity.

SQLite-backed history, preferences, checkpoints, and caches may not survive redeployment or instance replacement because the free service does not provide persistent disk storage.

Live research is subject to external API quotas. Per-run request limits do not guarantee a global usage cap across all visitors.

Bundled historical sample reports remain available when external API access is unavailable.

## Data source and usage

Vacancy and salary data in the assessment samples are sourced from [The Adzuna API](https://www.adzuna.co.uk/).

TalentScout AI is a non-commercial technical assessment prototype. Sample reports represent limited historical snapshots, not comprehensive labour market statistics.

Live API usage is subject to applicable provider quotas, permissions, and terms.

Adzuna Terms of Service: https://developer.adzuna.com/docs/terms_of_service

## Additional documentation

- [Technical write-up](TECHNICAL_WRITEUP.md)
- [Demo walkthrough guide](DEMO_WALKTHROUGH.md)
- [Sample reports](samples/)
- [Environment configuration template](.env.example)

## Developer

**Amulya Eragani**

Computer Science and Engineering — Data Science

[GitHub](https://github.com/AmulyaEragani) | [Portfolio](https://amulya-eragani-portfolio.vercel.app/)
