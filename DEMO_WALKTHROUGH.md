# Demo walkthrough

1. Copy `.env.example` to `.env`, add a Groq API key plus Adzuna ID/key, and deliberately set `TALENT_SCOUT_LIVE_MODE=true` only after confirming free-tier limits.
2. Run `python -m talent_scout.cli --role "Data Analyst" --location Bangalore --thread-id analyst-demo`.
3. Inspect the proposed title variants and approve or edit the plan. Explain that this is a durable LangGraph interrupt.
4. The Groq model chooses calls to the bound Adzuna tool. Show events, source URLs, deduplication count, and the retry-limited expansion path.
5. Run `python -m talent_scout.cli --role Engineer --location Texas --thread-id ambiguous-demo` to demonstrate the targeted clarification interrupt before search planning.
6. Note that this phase returns evidence only; structured market analysis and the premium dashboard arrive in the next phase.
