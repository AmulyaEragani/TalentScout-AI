"""FastAPI adapter for the existing durable TalentScout LangGraph workflow.

This module is deliberately thin: it validates browser input, owns browser
sessions on the server, and delegates research work to the existing graph.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import secrets
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError, field_validator

from talent_scout.config import Settings
from talent_scout.graph import _request_from_state, build_graph, resume
from talent_scout.history import ResearchHistory
from talent_scout.analysis import analyze_compensation, analyze_demand, build_skill_batches, extract_skill_batch, free_tier_skill_batch_budget, resolve_skill_analysis, skill_prompt_tokens
from talent_scout.llm import get_chat_model
from talent_scout.persistence import TokenRateLimiter
from talent_scout.preferences import PreferenceMemory
from talent_scout.reporting import build_market_report, export_report, normalize_report_for_display, render_markdown
from talent_scout.schemas import CompensationAnalysis, DemandAnalysis, HiringRequest, JobPosting, MarketReport, SearchPlan, SkillBatchResult, WorkArrangement

CURRENCIES = ("USD", "INR", "GBP", "EUR", "CAD", "AUD", "AED", "SGD", "JPY")
ASSESSMENT_SAMPLES = {
    "data-analyst-bangalore": "talentscout-2026-12-13-b9a3d4fb.json",
    "software-engineer-texas": "talentscout-2026-12-13-5883cd75.json",
}
STAGES = (
    "Understanding request", "Clarifying requirements", "Planning research", "Awaiting approval",
    "Collecting job evidence", "Deduplicating and validating", "Analysing demand and compensation",
    "Extracting skills", "Synthesising evidence-backed brief", "Generating market brief", "Research complete",
)


class ResearchInput(BaseModel):
    prompt: str | None = Field(default=None, max_length=1_500)
    role: str | None = Field(default=None, max_length=160)
    location: str | None = Field(default=None, max_length=160)
    seniority: str | None = Field(default=None, max_length=80)
    currency: Literal["USD", "INR", "GBP", "EUR", "CAD", "AUD", "AED", "SGD", "JPY"] | None = None
    work_arrangement: WorkArrangement | None = None

    @field_validator("currency", mode="before")
    @classmethod
    def normalize_currency(cls, value: str | None) -> str | None:
        return value.strip().upper() if isinstance(value, str) else value


class PreferenceInput(BaseModel):
    currency: Literal["USD", "INR", "GBP", "EUR", "CAD", "AUD", "AED", "SGD", "JPY"] | None = None
    seniority: str | None = Field(default=None, max_length=80)
    work_arrangement: WorkArrangement | None = None
    preferred_locations: list[str] | None = Field(default=None, max_length=10)

    @field_validator("currency", mode="before")
    @classmethod
    def normalize_currency(cls, value: str | None) -> str | None:
        return value.strip().upper() if isinstance(value, str) else value


class PlanApproval(BaseModel):
    approved: Literal[True]
    plan: dict[str, Any] | None = None
    save_preferences: bool = False


class SessionRegistry:
    """Small ownership registry; clients never choose a user or thread owner."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, check_same_thread=False)
        with self.connection:
            self.connection.execute("CREATE TABLE IF NOT EXISTS web_threads (thread_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL)")

    def register(self, thread_id: str, owner_id: str) -> None:
        with self.connection:
            self.connection.execute("INSERT INTO web_threads(thread_id, owner_id) VALUES (?, ?)", (thread_id, owner_id))

    def owns(self, thread_id: str, owner_id: str) -> bool:
        row = self.connection.execute("SELECT 1 FROM web_threads WHERE thread_id = ? AND owner_id = ?", (thread_id, owner_id)).fetchone()
        return row is not None


_COMPOSER_INTENT = re.compile(
    r"^(?:find|hire|research(?:\s+the\s+hiring\s+market\s+for)?)\s+(?:the\s+)?",
    re.IGNORECASE,
)
_COMPOSER_LOCATION = re.compile(r"^(?P<role>.+?)\s+\bin\s+(?P<location>[A-Za-z][A-Za-z ,.-]{0,100})$", re.IGNORECASE)
_COMPOSER_SENIORITY = re.compile(
    r"^(?P<seniority>senior|junior|mid(?:[- ]level)?|lead|principal)\s+(?P<role>.+)$",
    re.IGNORECASE,
)


def _parse_composer_prompt(prompt: str) -> dict[str, str]:
    """Extract only explicit filters from a short natural-language composer request.

    This is intentionally a small deterministic pre-parser.  The graph remains
    responsible for ambiguity questions; this function just makes the role
    available before the request's required-field validation runs.
    """
    text = re.sub(r"\s+", " ", prompt).strip().rstrip(".?! ")
    if not text:
        return {}
    subject = _COMPOSER_INTENT.sub("", text).strip()
    location_match = _COMPOSER_LOCATION.match(subject)
    if location_match:
        role_text = location_match.group("role").strip(" ,")
        location = location_match.group("location").strip(" ,")
    else:
        role_text, location = subject, ""
    seniority_match = _COMPOSER_SENIORITY.match(role_text)
    if seniority_match:
        role_text = seniority_match.group("role").strip()
        seniority = seniority_match.group("seniority").replace("-", " ").title()
    else:
        seniority = ""
    parsed = {"role": role_text} if role_text else {}
    if location:
        parsed["location"] = location
    if seniority:
        parsed["seniority"] = seniority
    return parsed


def _request_values(payload: ResearchInput) -> dict[str, Any]:
    values = payload.model_dump(exclude_none=True)
    prompt = (values.pop("prompt", None) or "").strip()
    parsed = _parse_composer_prompt(prompt)

    # Empty advanced controls are omitted by the React client.  Explicit values
    # win, while text-derived values fill only absent fields.
    if not values.get("role") and parsed.get("role"):
        values["role"] = parsed["role"]
    prompt_location = parsed.get("location")
    if prompt_location and values.get("location") and prompt_location.casefold() != str(values["location"]).strip().casefold():
        raise ValueError(f"Your research request says '{prompt_location}', but the location setting says '{values['location']}'. Choose one location before continuing.")
    if prompt_location and not values.get("location"):
        values["location"] = prompt_location
    if not values.get("seniority") and parsed.get("seniority"):
        values["seniority"] = parsed["seniority"]
    if prompt:
        values["details"] = prompt
    if not values.get("role"):
        raise ValueError("Please add a role, or describe one in your research request.")
    return HiringRequest.model_validate(values).model_dump(mode="json", exclude_none=True)


def _stage(values: dict[str, Any], next_nodes: tuple[str, ...]) -> int:
    if values.get("final_report"):
        return 10
    if "clarify" in next_nodes:
        return 1
    if "approve_plan" in next_nodes:
        return 3
    text = " ".join(values.get("events", [])).casefold()
    if "synthesis" in text:
        return 8
    if "skill" in text:
        return 7
    if "demand" in text or "compensation" in text:
        return 6
    if "deduplicated" in text:
        return 5
    if "search" in text or "processed" in text:
        return 4
    return 0


def _report_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Safe display metadata for a report already authorized for this response."""
    report = normalize_report_for_display(report)
    plan = report.get("approved_search_plan") or {}
    demand = report.get("demand") or {}
    recommendation = report.get("recommended_role") or {}
    title_variants = plan.get("title_variants") if isinstance(plan.get("title_variants"), list) else []
    recommended_title = recommendation.get("job_title")
    # A no-evidence report deliberately withholds a recommendation. History
    # should still name the role the user approved for research.
    role = title_variants[0] if recommended_title == "Insufficient evidence" and title_variants else recommended_title or (title_variants[0] if title_variants else "Role unavailable")
    return {
        "role": role,
        "location": plan.get("location") or "Location unavailable",
        "posting_count": demand.get("relevant_unique_posting_count", 0),
        "analysis_status": report.get("analysis_status", "unknown"),
        "generated_at": report.get("generated_at"),
    }


def _sample_path(sample_id: str) -> Path:
    filename = ASSESSMENT_SAMPLES.get(sample_id)
    if not filename:
        raise HTTPException(status_code=404, detail="Assessment sample not found.")
    path = Path(__file__).resolve().parents[1] / "samples" / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Assessment sample file is unavailable.")
    return path


def _read_report(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail="The saved report could not be read.") from exc


class TalentScoutService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.preferences = PreferenceMemory(self.settings.preference_db)
        self.history = ResearchHistory(self.settings.history_db)
        self.graph = build_graph(self.settings, preference_memory=self.preferences, history=self.history)
        self.registry = SessionRegistry(self.settings.history_db.with_name("talentscout_web_sessions.sqlite"))
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="talentscout-web")
        self.running: set[str] = set()
        self.errors: dict[str, str] = {}

    def owner_for(self, session_id: str) -> str:
        secret = os.getenv("TALENT_SCOUT_SESSION_SECRET", "local-development-session-secret")
        return "web-" + hashlib.sha256(f"{secret}:{session_id}".encode()).hexdigest()[:24]

    def require_owner(self, thread_id: str, owner_id: str) -> None:
        if not self.registry.owns(thread_id, owner_id):
            raise HTTPException(status_code=404, detail="Research session not found.")

    def state(self, thread_id: str) -> dict[str, Any]:
        state = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        values = jsonable_encoder(dict(state.values))
        if isinstance(values.get("final_report"), dict):
            values["final_report"] = normalize_report_for_display(values["final_report"])
        next_nodes = tuple(state.next)
        interrupt: dict[str, Any] | None = None
        if "clarify" in next_nodes:
            interrupt = {"kind": "clarification", "questions": values.get("clarification_questions", [])}
        elif "approve_plan" in next_nodes:
            interrupt = {"kind": "plan_approval", "plan": values.get("search_plan")}
        stage_index = _stage(values, next_nodes)
        report_status = values.get("final_report", {}).get("analysis_status") if values.get("final_report") else None
        partial = report_status == "partial"
        stage = (
            "Market brief ready — skill analysis incomplete" if partial
            else "Research finished — no validated posting evidence" if report_status == "no_evidence"
            else "Market brief ready — limited evidence" if report_status == "limited_evidence"
            else STAGES[stage_index]
        )
        return {"thread_id": thread_id, "values": values, "next_nodes": next_nodes, "interrupt": interrupt, "stage_index": stage_index, "stage": stage, "running": thread_id in self.running, "error": self.errors.get(thread_id), "live_mode": self.settings.live_mode}

    def start(self, owner_id: str, payload: ResearchInput) -> dict[str, Any]:
        try:
            request = _request_values(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        thread_id = str(uuid4())
        self.registry.register(thread_id, owner_id)
        try:
            self.graph.invoke({"user_id": owner_id, "research_id": thread_id, "request": request, "broaden_attempts": 0}, {"configurable": {"thread_id": thread_id}})
        except Exception as exc:  # Never expose internal stack traces to a browser.
            self.errors[thread_id] = "We could not start this research session. Please review your request and try again."
        return self.state(thread_id)

    def resume(self, thread_id: str, payload: dict[str, Any]) -> None:
        if thread_id in self.running:
            raise HTTPException(status_code=409, detail="Research is already running for this session.")
        self.running.add(thread_id)
        self.errors.pop(thread_id, None)

        def run() -> None:
            try:
                resume(self.graph, thread_id, payload)
            except Exception:
                self.errors[thread_id] = "Research could not continue. No credentials or diagnostic details were exposed."
            finally:
                self.running.discard(thread_id)

        self.executor.submit(run)

    def retry_skills(self, thread_id: str) -> None:
        """Retry skills from cached postings; offline mode uses deterministic taxonomy only."""
        if thread_id in self.running:
            raise HTTPException(status_code=409, detail="Research is already running for this session.")
        initial = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        if not initial.values.get("deduplicated_postings"):
            raise HTTPException(status_code=409, detail="No cached postings are available for a skill-analysis retry.")
        self.running.add(thread_id)
        self.errors.pop(thread_id, None)

        def run() -> None:
            try:
                values = dict(self.graph.get_state({"configurable": {"thread_id": thread_id}}).values)
                postings = [JobPosting.model_validate(item) for item in values["deduplicated_postings"]]
                results: list[SkillBatchResult] = []
                if self.settings.live_mode:
                    model = get_chat_model(self.settings)
                    limiter = TokenRateLimiter(self.settings.analysis_tokens_per_minute)
                    batch_budget = free_tier_skill_batch_budget(self.settings.analysis_tokens_per_minute, self.settings.analysis_token_budget)
                    for index, batch in enumerate(build_skill_batches(postings, token_budget=batch_budget)):
                        estimate = 200 + sum(skill_prompt_tokens(posting) for posting in batch)
                        results.append(extract_skill_batch(model, batch, index, attempt_gate=lambda estimate=estimate: limiter.consume(estimate)))
                skills, skill_analysis, resolved_results = resolve_skill_analysis(postings, results)
                retained = [item for item in values.get("limitations", []) if "skill extraction" not in item.casefold() and "skill batch" not in item.casefold()]
                retry_limits = [item for result in results for item in result.limitations]
                demand = DemandAnalysis.model_validate(values["demand_analysis"]) if values.get("demand_analysis") else analyze_demand(postings)
                compensation = CompensationAnalysis.model_validate(values["compensation_analysis"]) if values.get("compensation_analysis") else analyze_compensation(postings)
                report = build_market_report(
                    request_role=_request_from_state(values).role, plan=SearchPlan.model_validate(values["search_plan"]),
                    postings=postings, demand=demand, compensation=compensation, skills=skills, skill_analysis=skill_analysis,
                    market_synthesis={"method": "deterministic_fallback", "fallback_used": True, "limitations": ["Market synthesis was not rerun during cached skill-analysis retry."]},
                    clarification_questions=values.get("clarification_history", values.get("clarification_questions", [])),
                    clarification_answers=values.get("clarification_answers", {}),
                    run_notes=values.get("events", []) + ["Retried skill analysis using cached postings; no job search was repeated."], limitations=list(dict.fromkeys(retained + retry_limits)),
                )
                json_path, markdown_path = export_report(report, self.settings.report_directory)
                self.history.record(values.get("user_id", ""), values.get("research_id", thread_id), str(json_path), str(markdown_path))
                self.graph.update_state({"configurable": {"thread_id": thread_id}}, {
                    "skill_batch_results": [result.model_dump(mode="json") for result in resolved_results], "priority_skills": [skill.model_dump(mode="json") for skill in skills], "skill_analysis": skill_analysis.model_dump(mode="json"),
                    "limitations": list(dict.fromkeys(retained + retry_limits)), "final_report": report.model_dump(mode="json"), "report_paths": {"json": str(json_path), "markdown": str(markdown_path)},
                    "events": ["Retried skill analysis using cached postings; no job search was repeated.", "Skill analysis produced validated evidence." if skills else "Skill analysis completed without validated evidence."],
                }, as_node="export_report")
            except Exception:
                self.errors[thread_id] = "Skill analysis could not be retried. Cached job evidence was preserved."
            finally:
                self.running.discard(thread_id)

        self.executor.submit(run)


def create_app(settings: Settings | None = None, service: TalentScoutService | None = None) -> FastAPI:
    app = FastAPI(title="TalentScout AI", docs_url=None, redoc_url=None)
    service = service or TalentScoutService(settings)
    app.state.service = service

    @app.middleware("http")
    async def attach_session(request: Request, call_next: Any) -> Response:
        session_id = request.cookies.get("talentscout_session")
        fresh = not session_id or not re.fullmatch(r"[a-f0-9]{32}", session_id)
        if fresh:
            session_id = secrets.token_hex(16)
        request.state.owner_id = service.owner_for(session_id)
        response = await call_next(request)
        if fresh:
            response.set_cookie("talentscout_session", session_id, httponly=True, samesite="lax", secure=False, max_age=60 * 60 * 24 * 30)
        return response

    @app.exception_handler(ValueError)
    async def validation_error(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    def owner(request: Request) -> str:
        return request.state.owner_id

    @app.get("/api/health")
    def health() -> dict[str, bool]:
        return {"ok": True, "live_mode": service.settings.live_mode}

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        return {"currencies": CURRENCIES, "live_mode": service.settings.live_mode, "provider": service.settings.jobs_provider}

    @app.post("/api/research", status_code=201)
    def start_research(payload: ResearchInput, request: Request) -> dict[str, Any]:
        return service.start(owner(request), payload)

    @app.get("/api/research/{thread_id}")
    def research_state(thread_id: str, request: Request) -> dict[str, Any]:
        service.require_owner(thread_id, owner(request))
        return service.state(thread_id)

    @app.post("/api/research/{thread_id}/clarification", status_code=202)
    def answer_clarification(thread_id: str, answers: dict[str, str], request: Request) -> dict[str, Any]:
        service.require_owner(thread_id, owner(request))
        service.resume(thread_id, {key: value.strip() for key, value in answers.items() if isinstance(value, str) and value.strip()})
        return service.state(thread_id)

    @app.post("/api/research/{thread_id}/approval", status_code=202)
    def approve_plan(thread_id: str, approval: PlanApproval, request: Request) -> dict[str, Any]:
        service.require_owner(thread_id, owner(request))
        payload = approval.model_dump(exclude_none=True)
        if payload.get("plan") is not None:
            try:
                payload["plan"] = SearchPlan.model_validate(payload["plan"]).model_dump(mode="json")
            except ValidationError as exc:
                raise HTTPException(
                    status_code=422,
                    detail="Please correct the plan: days back must be 1–90, target postings must be 1–100, and a title and location are required.",
                ) from exc
        service.resume(thread_id, payload)
        return service.state(thread_id)

    @app.post("/api/research/{thread_id}/retry-skills", status_code=202)
    def retry_skills(thread_id: str, request: Request) -> dict[str, Any]:
        service.require_owner(thread_id, owner(request))
        service.retry_skills(thread_id)
        return service.state(thread_id)

    @app.get("/api/research/{thread_id}/events")
    async def research_events(thread_id: str, request: Request) -> StreamingResponse:
        service.require_owner(thread_id, owner(request))

        async def events() -> Any:
            for _ in range(30):
                yield f"event: state\ndata: {json.dumps(service.state(thread_id))}\n\n"
                if thread_id not in service.running:
                    break
                await asyncio.sleep(0.5)

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/api/research/{thread_id}/report")
    def report(thread_id: str, request: Request) -> dict[str, Any]:
        service.require_owner(thread_id, owner(request))
        state = service.state(thread_id)
        if not state["values"].get("final_report"):
            raise HTTPException(status_code=404, detail="A completed market brief is not available yet.")
        return state["values"]["final_report"]

    @app.get("/api/research/{thread_id}/evidence")
    def evidence(thread_id: str, request: Request, query: str = "") -> list[dict[str, Any]]:
        service.require_owner(thread_id, owner(request))
        postings = service.state(thread_id)["values"].get("deduplicated_postings", [])
        text = query.casefold().strip()
        return [posting for posting in postings if not text or text in " ".join(str(posting.get(key) or "") for key in ("title", "company", "location", "description")).casefold()]

    @app.get("/api/preferences")
    def get_preferences(request: Request) -> dict[str, Any]:
        return service.preferences.review(owner(request)).model_dump(mode="json")

    @app.put("/api/preferences")
    def update_preferences(payload: PreferenceInput, request: Request) -> dict[str, Any]:
        return service.preferences.update(owner(request), payload.model_dump(exclude_none=True)).model_dump(mode="json")

    @app.delete("/api/preferences", status_code=204)
    def clear_preferences(request: Request) -> Response:
        service.preferences.clear(owner(request))
        return Response(status_code=204)

    @app.get("/api/history")
    def history(request: Request) -> list[dict[str, Any]]:
        # Only the current server-derived owner can enumerate these paths.
        summaries: list[dict[str, Any]] = []
        for entry in service.history.list_for_user(owner(request)):
            path = Path(entry.json_path)
            if not path.is_file():
                continue
            summaries.append({**entry.__dict__, **_report_summary(_read_report(path))})
        return summaries

    @app.get("/api/history/{research_id}")
    def historical_report(research_id: str, request: Request) -> dict[str, Any]:
        entry = next((item for item in service.history.list_for_user(owner(request), limit=100) if item.research_id == research_id), None)
        if not entry:
            raise HTTPException(status_code=404, detail="Report not found.")
        path = Path(entry.json_path)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Report file is unavailable.")
        try:
            return normalize_report_for_display(_read_report(path))
        except HTTPException:
            raise

    @app.get("/api/history/{research_id}/download/{format_name}")
    def download_report(research_id: str, format_name: Literal["json", "markdown"], request: Request) -> Response:
        entry = next((item for item in service.history.list_for_user(owner(request), limit=100) if item.research_id == research_id), None)
        if not entry:
            raise HTTPException(status_code=404, detail="Report not found.")
        json_path = Path(entry.json_path)
        if not json_path.is_file():
            raise HTTPException(status_code=404, detail="Report file is unavailable.")
        normalized = normalize_report_for_display(_read_report(json_path))
        try:
            report_model = MarketReport.model_validate(normalized)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail="The saved report could not be normalized for download.") from exc
        if format_name == "json":
            return Response(
                content=report_model.model_dump_json(indent=2), media_type="application/json",
                headers={"Content-Disposition": "attachment; filename=talentscout-report.json"},
            )
        return Response(
            content=render_markdown(report_model), media_type="text/markdown",
            headers={"Content-Disposition": "attachment; filename=talentscout-report.md"},
        )

    @app.get("/api/samples")
    def assessment_samples() -> list[dict[str, Any]]:
        """Curated bundled assessment artifacts; never queries private user history."""
        result: list[dict[str, Any]] = []
        for sample_id in ASSESSMENT_SAMPLES:
            report = _read_report(_sample_path(sample_id))
            result.append({"sample_id": sample_id, "label": "Bundled assessment sample", **_report_summary(report)})
        return result

    @app.get("/api/samples/{sample_id}")
    def assessment_sample(sample_id: str) -> dict[str, Any]:
        return _read_report(_sample_path(sample_id))

    @app.get("/api/samples/{sample_id}/download/{format_name}")
    def download_assessment_sample(sample_id: str, format_name: Literal["json", "markdown"]) -> FileResponse:
        json_path = _sample_path(sample_id)
        path = json_path if format_name == "json" else json_path.with_suffix(".md")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Assessment sample export is unavailable.")
        return FileResponse(path, filename=path.name)

    client_dist = Path(__file__).resolve().parents[1] / "web_client" / "dist"
    if client_dist.is_dir():
        app.mount("/", StaticFiles(directory=client_dist, html=True), name="frontend")
    return app


app = create_app()
