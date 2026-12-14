# TalentScout AI — Technical Write-up

**Author:** Amulya Eragani

**Live Demo:** [TalentScout AI](https://talentscout-ai-6e8i.onrender.com/) | **Source Code:** [GitHub](https://github.com/AmulyaEragani/TalentScout-AI)

## 1. Architecture and Design Decisions

TalentScout AI uses a typed LangGraph `StateGraph` to orchestrate a multi-stage talent-market research workflow.

**Workflow:** Intake → Conditional clarification → Research planning → Human approval → Tool-based collection → Evidence validation → Conditional broadening → Analysis → Guarded synthesis → Structured report.

I chose LangGraph because the workflow requires conditional routing, persistent state, bounded loops, parallel processing, and human intervention. The shared state records the validated request, clarification answers, approved plan, normalized postings, broadening count, provider telemetry, analysis results, and limitations.

Adzuna and Jooble operate behind a common provider interface exposed through a LangChain `@tool`. The deployed application uses Adzuna and Groq. The LLM makes tool-calling decisions while graph constraints preserve the approved research scope.

Demand and compensation metrics are calculated deterministically. Skill extraction uses token-aware LangGraph `Send` batches, followed by a guarded synthesis node that generates structured market insights. Pydantic and Python validation enforce evidence consistency before JSON and Markdown reports are generated.

## 2. Human-in-the-Loop Implementation

The agent incorporates two human decision points: conditional clarification and research-plan approval.

For ambiguous requests such as “Engineer in Texas,” the agent pauses using LangGraph's `interrupt()` to request clarification. Clear requests bypass this stage.

The agent then presents an editable research plan for approval before initiating external API collection.

A SQLite `SqliteSaver` preserves workflow state under a persistent thread ID. User responses are passed through `Command(resume=...)`, allowing execution to continue from the existing checkpoint.

A separate LangGraph `SqliteStore` retains explicitly saved hiring preferences across sessions, subject to storage availability. Current request values take precedence over stored preferences.

## 3. Failure Modes and Reliability

- **Insufficient evidence:** Search broadening is bounded to a maximum of two attempts. Zero validated postings produce an explicit `no_evidence` report without unsupported recommendations or market statistics.
- **API failures and rate limits:** TTL caching, bounded retries, request budgets, and token-rate controls reduce unnecessary calls and resource consumption.
- **Inconsistent salary information:** Unsupported salary periods and currencies are excluded from compensation calculations. Provider-reported values are distinguished from confirmed employer disclosure.
- **Invalid LLM output:** Structured responses are validated against evidence IDs, counts, skills, confidence thresholds, and salary constraints. Failed skill extraction uses a taxonomy-based fallback, while invalid synthesis uses deterministic reporting.
- **Market interpretation:** Job postings represent advertised demand, not candidate supply. The system therefore qualifies its hiring outlook rather than claiming comprehensive market conditions.

Controlled live verification demonstrated successful Adzuna connectivity and guard-accepted Groq synthesis. A separate run exposed a location-normalization defect, which was corrected and covered by regression testing.

The deployed application also successfully generated a Data Analyst report for Bangalore using 10 validated postings from nine employers. Skill extraction used the deterministic fallback, and compensation statistics remained unavailable due to insufficient salary evidence.

The final backend release passed 96 automated Python tests.

## 4. Future Improvements

With additional development time, I would prioritize:

- Improving skill extraction and evidence-constrained LLM synthesis.
- Expanding provider coverage and automated live integration testing.
- Introducing global API usage controls and production observability.
- Adding authenticated user accounts, persistent cloud storage, encryption, and retention policies.
- Moving long-running research workflows to background workers for improved scalability.

The primary objective is to improve analytical coverage and production reliability without compromising evidence integrity or human control.
