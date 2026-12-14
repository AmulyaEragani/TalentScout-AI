"""Durable Phase 1 LangGraph workflow."""

from __future__ import annotations

import sqlite3
import re
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any, Literal, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from talent_scout.analysis import analyze_compensation, analyze_demand, build_skill_batches, extract_skill_batch, free_tier_skill_batch_budget, resolve_skill_analysis, skill_prompt_tokens
from talent_scout.config import Settings
from talent_scout.llm import LLMConfigurationError, SEARCH_DECISION_PROMPT, get_chat_model
from talent_scout.schemas import ClarificationQuestion, CompensationAnalysis, DemandAnalysis, HiringRequest, JobPosting, MarketReport, SearchPlan, SkillBatchResult, SkillFrequency, WorkArrangement
from talent_scout.providers import JobsProvider, create_jobs_provider, create_jobs_search_tool, parse_tool_result
from talent_scout.preferences import PreferenceMemory
from talent_scout.persistence import TokenRateLimiter
from talent_scout.history import ResearchHistory
from talent_scout.reporting import build_market_report, export_report
from talent_scout.synthesis import synthesize_market
from talent_scout.state import TalentScoutState

GENERIC_ROLES = {"engineer", "developer", "analyst", "manager", "designer", "consultant", "scientist"}
VAGUE_CLARIFICATION_ANSWERS = {"any", "anything", "idk", "i don't know", "dont know", "n/a", "na", "none", "not sure", "unknown", "unsure"}
SENIORITY_TOKENS = {"senior", "lead", "principal", "staff", "junior", "entry", "intern", "graduate"}
EXPLICIT_JUNIOR_TOKENS = {"junior", "entry", "intern", "graduate", "trainee"}


class ToolCapableModel(Protocol):
    def bind_tools(self, tools: list[Any]) -> Any: ...


def detect_ambiguity(request: HiringRequest) -> list[ClarificationQuestion]:
    questions: list[ClarificationQuestion] = []
    role_words = request.role.casefold().replace("/", " ").split()
    if request.role.casefold().strip() in GENERIC_ROLES or len(role_words) == 1:
        questions.append(ClarificationQuestion(key="specialization", question="Which specialization should we research (for example backend, data, ML, or QA)?", rationale="The role title is broad and would otherwise return unrelated postings."))
    if not request.location:
        questions.append(ClarificationQuestion(key="location", question="What city, region, or country should the search cover?", rationale="Location determines the available postings and salary context."))
    return questions[:3]


def _request_from_state(state: TalentScoutState) -> HiringRequest:
    merged = dict(state["request"])
    answers = state.get("clarification_answers", {})
    if answers.get("specialization"):
        specialization = answers["specialization"].strip()
        original_role = str(merged["role"]).strip()
        # A full answer such as "Software Engineer" replaces the generic
        # "Engineer" rather than producing "Software Engineer Engineer".
        merged["role"] = specialization if original_role.casefold() in specialization.casefold() else f"{specialization} {original_role}"
    if answers.get("location"):
        merged["location"] = answers["location"]
    if answers.get("work_arrangement"):
        merged["work_arrangement"] = answers["work_arrangement"].casefold()
    return HiringRequest.model_validate(merged)


def _title_variants(request: HiringRequest) -> list[str]:
    variants = [request.role]
    aliases = {"data analyst": ["business data analyst", "analytics analyst"], "software engineer": ["software developer", "backend engineer"]}
    variants.extend(aliases.get(request.role.casefold(), []))
    return list(dict.fromkeys(variants))[:3]


def make_intake_node(preferences: PreferenceMemory, max_broaden_attempts: int = 2):
    def intake_node(state: TalentScoutState) -> dict[str, Any]:
        user_id = state.get("user_id")
        applied: dict[str, Any] = {}
        if user_id:
            request, applied = preferences.apply_to_request(user_id, state["request"])
        else:
            request = HiringRequest.model_validate(state["request"])
        questions = detect_ambiguity(request)
        event = "Applied confirmed preferences: " + ", ".join(sorted(applied)) + "." if applied else "Validated hiring request."
        serialized_questions = [item.model_dump() for item in questions]
        return {"request": request.model_dump(mode="json"), "applied_preferences": applied, "clarification_questions": serialized_questions, "clarification_history": serialized_questions, "max_broaden_attempts": max_broaden_attempts, "events": [event]}

    return intake_node


def ambiguity_router(state: TalentScoutState) -> Literal["clarify", "plan"]:
    return "clarify" if state.get("clarification_questions") else "plan"


def clarification_node(state: TalentScoutState) -> dict[str, Any]:
    payload = interrupt({"kind": "clarification", "questions": state["clarification_questions"], "instruction": "Provide concise answers keyed by question key."})
    if not isinstance(payload, dict):
        raise ValueError("Clarification resume payload must be an object keyed by question key.")
    questions = state["clarification_questions"]
    allowed = {item["key"] for item in questions}
    answers = dict(state.get("clarification_answers", {}))
    accepted: set[str] = set()
    for key, value in payload.items():
        answer = str(value).strip()
        if key in allowed and answer and answer.casefold() not in VAGUE_CLARIFICATION_ANSWERS:
            answers[key] = answer
            accepted.add(key)
    unresolved = [item for item in questions if item["key"] not in accepted and item["key"] not in answers]
    if unresolved:
        return {
            "clarification_answers": answers,
            "clarification_questions": unresolved,
            "events": ["A clarification answer was too vague; requested a specific answer before planning."],
        }
    return {"clarification_answers": answers, "clarification_questions": [], "events": ["Received clarification answers."]}


def clarification_resume_router(state: TalentScoutState) -> Literal["clarify", "plan"]:
    """Keep the human-in-the-loop pause until all targeted answers are usable."""
    return "clarify" if state.get("clarification_questions") else "plan"


def plan_node(state: TalentScoutState) -> dict[str, Any]:
    request = _request_from_state(state)
    if not request.location:
        raise ValueError("A location is required before search planning.")
    plan = SearchPlan(title_variants=_title_variants(request), location=request.location, date_posted_days=30, target_posting_count=state.get("min_postings", 10), work_arrangement=request.work_arrangement, rationale="Use a recent, location-specific sample and closely related title variants.")
    return {"search_plan": plan.model_dump(mode="json"), "events": ["Generated search plan."]}


def approval_node(state: TalentScoutState) -> dict[str, Any]:
    payload = interrupt({"kind": "plan_approval", "plan": state["search_plan"], "instruction": "Resume with {'approved': true} or {'approved': true, 'plan': {...edited plan...}}."})
    if not isinstance(payload, dict) or payload.get("approved") is not True:
        raise ValueError("Search plan must be explicitly approved to continue.")
    plan = SearchPlan.model_validate(payload.get("plan", state["search_plan"]))
    return {"search_plan": plan.model_dump(mode="json"), "plan_approved": True, "save_preferences": payload.get("save_preferences") is True, "events": ["Search plan approved."]}


def make_remember_preferences_node(preferences: PreferenceMemory):
    def remember_preferences_node(state: TalentScoutState) -> dict[str, Any]:
        if not state.get("save_preferences"):
            return {"events": ["Preferences were not saved; explicit confirmation is required."]}
        user_id = state.get("user_id")
        if not user_id:
            return {"events": ["Preferences were not saved because no user_id was supplied."]}
        request = _request_from_state(state)
        updates: dict[str, Any] = {}
        if request.currency:
            updates["currency"] = request.currency
        if request.seniority:
            updates["seniority"] = request.seniority
        if request.work_arrangement is not WorkArrangement.UNSPECIFIED:
            updates["work_arrangement"] = request.work_arrangement.value
        if request.location:
            updates["preferred_locations"] = [request.location]
        preferences.update(user_id, updates)
        return {"events": ["Saved explicitly confirmed hiring preferences."]}

    return remember_preferences_node


def derive_country_from_location(location: str, fallback: str) -> str:
    """Use the hiring location rather than a global default whenever identifiable."""
    normalized = location.casefold()
    india_markers = {"india", "bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "pune", "chennai"}
    us_markers = {"united states", "usa", "texas", "austin", "dallas", "houston", "california", "new york"}
    if any(marker in normalized for marker in india_markers):
        return "in"
    if any(marker in normalized for marker in us_markers):
        return "us"
    return fallback.casefold().strip()


def _tool_calls(model: ToolCapableModel, tool: Any, plan: SearchPlan, on_attempt: Callable[[], None] | None = None) -> list[dict[str, Any]]:
    bound = model.bind_tools([tool])
    if on_attempt is not None:
        on_attempt()
    message = bound.invoke([SystemMessage(content=SEARCH_DECISION_PROMPT), HumanMessage(content=plan.model_dump_json())])
    return list(getattr(message, "tool_calls", []) or [])


def make_search_node(settings: Settings, client: JobsProvider, model_factory: Callable[[Settings], ToolCapableModel] = get_chat_model):
    tool = create_jobs_search_tool(client)

    def search_node(state: TalentScoutState) -> dict[str, Any]:
        plan = SearchPlan.model_validate(state["search_plan"])
        country = derive_country_from_location(plan.location, settings.jobs_country)
        llm_attempts = 0

        def count_attempt() -> None:
            nonlocal llm_attempts
            llm_attempts += 1

        try:
            calls = _tool_calls(model_factory(settings), tool, plan, on_attempt=count_attempt)
        except LLMConfigurationError as exc:
            return {"limitations": [str(exc)], "events": ["Skipped external search because live mode is disabled."], "llm_request_count": llm_attempts}
        except Exception as exc:  # Provider failures must not create synthetic evidence.
            return {"errors": [f"LLM tool decision failed: {type(exc).__name__}"], "limitations": ["No search was performed because the LLM tool decision failed."], "events": ["LLM tool decision failed."], "llm_request_count": llm_attempts}
        selected_calls = []
        for call in calls[: settings.max_concurrency]:
            if call.get("name") != tool.name:
                continue
            args = dict(call.get("args", {}))
            # The model chooses *which approved title variant* merits a tool call.
            # Request-scoped geography and retrieval bounds are graph constraints,
            # not model choices: accepting a tool-provided country can silently turn
            # Bangalore into a GB query and bypass the correct persistent cache.
            args["location"] = plan.location
            args["days"] = plan.date_posted_days
            args["results_per_page"] = min(plan.target_posting_count, 50)
            args["country"] = country
            selected_calls.append(args)

        postings: list[dict[str, Any]] = []
        warnings: list[str] = []

        def invoke_tool(args: dict[str, Any]):
            try:
                return parse_tool_result(tool.invoke(args))
            except Exception as exc:
                return f"Search tool call failed: {type(exc).__name__}"

        # The cap limits both parallel work and external-request pressure.
        with ThreadPoolExecutor(max_workers=settings.max_concurrency) as executor:
            for outcome in executor.map(invoke_tool, selected_calls):
                if isinstance(outcome, str):
                    warnings.append(outcome)
                else:
                    postings.extend(item.model_dump(mode="json") for item in outcome.postings)
                    if outcome.warning:
                        warnings.append(outcome.warning)
        if not calls:
            warnings.append("The LLM returned no jobs-provider tool calls; no postings were fabricated.")
        return {"collected_postings": state.get("collected_postings", []) + postings, "limitations": warnings, "provider_telemetry": getattr(client, "telemetry").snapshot(), "llm_request_count": llm_attempts, "events": [f"Processed {len(calls)} model-selected search call(s) for country '{country}'."]}

    return search_node


def _terms(value: str | None) -> set[str]:
    """Normalize punctuation so provider locations such as ``Bangalore, Karnataka`` match Bangalore."""
    return {part for part in re.findall(r"[a-z0-9]+", (value or "").casefold()) if len(part) > 2}


def _is_relevant_posting(posting: JobPosting, request: HiringRequest, plan: SearchPlan) -> bool:
    """Conservative title/location validation without relabelling seniority."""
    title = posting.title.casefold()
    variants = [request.role, *plan.title_variants]
    title_matches = any(variant.casefold() in title for variant in variants if variant.strip())
    if not title_matches:
        requested_terms = set().union(*(_terms(variant) for variant in variants)) - GENERIC_ROLES - SENIORITY_TOKENS
        title_matches = bool(requested_terms and requested_terms.issubset(_terms(posting.title)))
    if not title_matches:
        return False
    # If a provider supplied a location, it must agree with the approved plan.
    # Missing provider location remains explicitly incomplete rather than guessed.
    location_terms = _terms(plan.location)
    if posting.location and location_terms and not location_terms.intersection(_terms(posting.location)):
        return False
    requested_seniority = (request.seniority or "").casefold()
    if requested_seniority in {"senior", "lead", "principal", "staff"} and EXPLICIT_JUNIOR_TOKENS.intersection(_terms(posting.title)):
        return False
    return True


def deduplicate_node(state: TalentScoutState) -> dict[str, Any]:
    unique: dict[str, dict[str, Any]] = {}
    request = _request_from_state(state)
    plan = SearchPlan.model_validate(state["search_plan"])
    rejected = 0
    for raw in state.get("collected_postings", []):
        posting = JobPosting.model_validate(raw)
        if not _is_relevant_posting(posting, request, plan):
            rejected += 1
            continue
        key = f"id:{posting.source_id}" if posting.source_id else f"url:{str(posting.redirect_url).casefold()}"
        unique.setdefault(key, posting.model_dump(mode="json"))
    event = f"Validated relevance and deduplicated to {len(unique)} posting(s)."
    if rejected:
        event += f" Excluded {rejected} posting(s) that did not match the approved role, location, or explicit seniority constraints."
    return {"deduplicated_postings": list(unique.values()), "events": [event]}


def evidence_router(state: TalentScoutState) -> Literal["end", "broaden", "limited"]:
    if len(state.get("deduplicated_postings", [])) >= state.get("min_postings", 10):
        return "end"
    if state.get("broaden_attempts", 0) < state.get("max_broaden_attempts", 2):
        return "broaden"
    return "limited"


def broaden_node(state: TalentScoutState) -> dict[str, Any]:
    plan = SearchPlan.model_validate(state["search_plan"])
    attempt = state.get("broaden_attempts", 0) + 1
    variants = plan.title_variants + ([f"{plan.title_variants[0]} jobs"] if attempt == 1 else [plan.title_variants[0].replace("senior ", "")])
    updated = plan.model_copy(update={"title_variants": list(dict.fromkeys(variants))[:6], "date_posted_days": min(90, plan.date_posted_days + 30)})
    return {"search_plan": updated.model_dump(mode="json"), "broaden_attempts": attempt, "events": [f"Broadened search (attempt {attempt}/2)."]}


def limited_evidence_node(state: TalentScoutState) -> dict[str, Any]:
    max_broaden_attempts = state.get("max_broaden_attempts", 2)
    attempts = state.get("broaden_attempts", 0)
    if max_broaden_attempts == 0:
        limitation = "Collected fewer postings than requested; automatic search broadening was disabled for this run, so treat this as limited evidence."
    else:
        limitation = f"Collected fewer postings than requested after {attempts} bounded expansion(s); treat this as limited evidence."
    return {"limitations": [limitation], "events": ["Completed with limited evidence."]}


def market_metrics_node(state: TalentScoutState) -> dict[str, Any]:
    postings = [JobPosting.model_validate(item) for item in state.get("deduplicated_postings", [])]
    demand = analyze_demand(postings)
    compensation = analyze_compensation(postings)
    return {
        "demand_analysis": demand.model_dump(mode="json"),
        "compensation_analysis": compensation.model_dump(mode="json"),
        "events": ["Computed demand and compensation metrics from deduplicated evidence."],
    }


def analysis_router(state: TalentScoutState) -> Literal["report", "skills"]:
    """Never invoke skills or synthesis when collection produced no evidence."""
    return "report" if not state.get("deduplicated_postings", []) else "skills"


def prepare_skill_batches_node(state: TalentScoutState) -> dict[str, Any]:
    return {"events": ["Prepared token-aware skill-analysis batches."]}


def skill_batch_router(state: TalentScoutState, token_budget: int = 3_600):
    postings = [JobPosting.model_validate(item) for item in state.get("deduplicated_postings", [])]
    # A batch must fit both the model context budget and one free-tier rolling
    # token window; otherwise it would be falsely reported as analyzed.
    batches = build_skill_batches(postings, token_budget=token_budget)
    if not batches:
        return "merge_skills"
    return [Send("analyze_skill_batch", {"skill_batch": [item.model_dump(mode="json") for item in batch], "skill_batch_index": index}) for index, batch in enumerate(batches)]


def make_skill_batch_node(settings: Settings, model_factory: Callable[[Settings], ToolCapableModel] = get_chat_model, semaphore: BoundedSemaphore | None = None, token_limiter: TokenRateLimiter | None = None):
    # Send can fan out freely; this semaphore keeps real Groq analysis calls within
    # the configured free-tier-safe concurrency even under a parallel runtime.
    semaphore = semaphore or BoundedSemaphore(settings.analysis_max_concurrency)
    token_limiter = token_limiter or TokenRateLimiter(settings.analysis_tokens_per_minute)

    def analyze_skill_batch_node(state: TalentScoutState) -> dict[str, Any]:
        postings = [JobPosting.model_validate(item) for item in state["skill_batch"]]
        model: Any | None = None
        limitations: list[str] = []
        llm_attempts = 0
        with semaphore:
            if settings.live_mode:
                try:
                    model = model_factory(settings)
                except Exception as exc:
                    limitations.append(f"LLM skill extraction unavailable: {type(exc).__name__}.")
            estimated_tokens = 200 + sum(skill_prompt_tokens(posting) for posting in postings)
            def count_attempt() -> None:
                nonlocal llm_attempts
                llm_attempts += 1

            result = extract_skill_batch(model, postings, state["skill_batch_index"], max_attempts=settings.analysis_max_attempts, attempt_gate=lambda: token_limiter.consume(estimated_tokens), on_attempt=count_attempt)
        event = f"Extracted validated skills from batch {state['skill_batch_index'] + 1}." if result.skills else f"Skill batch {state['skill_batch_index'] + 1} was skipped or failed: {'; '.join(limitations + result.limitations) or 'no validated skills returned.'}"
        return {"skill_batch_results": [result.model_dump(mode="json")], "limitations": limitations + result.limitations, "llm_request_count": llm_attempts, "events": [event]}

    return analyze_skill_batch_node


def merge_skills_node(state: TalentScoutState) -> dict[str, Any]:
    results = [SkillBatchResult.model_validate(item) for item in state.get("skill_batch_results", [])]
    postings = [JobPosting.model_validate(item) for item in state.get("deduplicated_postings", [])]
    skills, metadata, resolved_results = resolve_skill_analysis(postings, results)
    event = "Used deterministic full-description taxonomy fallback after Groq produced no validated skills." if metadata.fallback_used else f"Merged {len(results)} LLM skill batch result(s) without double-counting postings."
    return {"skill_batch_results": [item.model_dump(mode="json") for item in resolved_results[len(results):]], "priority_skills": [item.model_dump(mode="json") for item in skills], "skill_analysis": metadata.model_dump(mode="json"), "events": [event]}


def make_market_synthesis_node(settings: Settings, model_factory: Callable[[Settings], ToolCapableModel] = get_chat_model, semaphore: BoundedSemaphore | None = None, token_limiter: TokenRateLimiter | None = None):
    """Run one bounded, guarded synthesis after authoritative metrics exist."""
    semaphore = semaphore or BoundedSemaphore(settings.analysis_max_concurrency)
    token_limiter = token_limiter or TokenRateLimiter(settings.analysis_tokens_per_minute)

    def market_synthesis_node(state: TalentScoutState) -> dict[str, Any]:
        postings = [JobPosting.model_validate(item) for item in state.get("deduplicated_postings", [])]
        request = _request_from_state(state)
        plan = SearchPlan.model_validate(state["search_plan"])
        demand = DemandAnalysis.model_validate(state["demand_analysis"])
        compensation = CompensationAnalysis.model_validate(state["compensation_analysis"])
        skills = [SkillFrequency.model_validate(item) for item in state.get("priority_skills", [])]
        model: Any | None = None
        if postings and settings.live_mode:
            try:
                model = model_factory(settings)
            except Exception:
                model = None
        with semaphore:
            draft, provenance = synthesize_market(
                model, request, plan, postings, demand, compensation, skills,
                state.get("clarification_answers", {}), state.get("limitations", []) + state.get("errors", []),
                # JSON-object synthesis reserves prompt plus GPT-OSS reasoning/
                # completion tokens, so keep evidence at 1,000 tokens.
                token_budget=min(1_000, settings.analysis_token_budget),
                attempt_gate=lambda estimate: token_limiter.consume(estimate),
                max_attempts=settings.synthesis_max_attempts,
            )
        event = "Generated guarded LLM market synthesis." if draft else "Used deterministic market-report fallback; LLM synthesis was unavailable, invalid, or skipped."
        return {"synthesis_draft": draft.model_dump(mode="json") if draft else {}, "market_synthesis": provenance.model_dump(mode="json"), "llm_request_count": provenance.attempts, "events": [event]}

    return market_synthesis_node


def report_node(state: TalentScoutState) -> dict[str, Any]:
    postings = [JobPosting.model_validate(item) for item in state.get("deduplicated_postings", [])]
    request = _request_from_state(state)
    report = build_market_report(
        request_role=request.role,
        plan=SearchPlan.model_validate(state["search_plan"]),
        postings=postings,
        demand=DemandAnalysis.model_validate(state["demand_analysis"]),
        compensation=CompensationAnalysis.model_validate(state["compensation_analysis"]),
        skills=[SkillFrequency.model_validate(item) for item in state.get("priority_skills", [])] if postings else [],
        skill_analysis=state.get("skill_analysis") if postings else None,
        synthesis_draft=state.get("synthesis_draft") if postings else None,
        market_synthesis=state.get("market_synthesis") if postings else {"method": "skipped_no_evidence"},
        clarification_questions=state.get("clarification_history", state.get("clarification_questions", [])),
        clarification_answers=state.get("clarification_answers", {}),
        run_notes=state.get("events", []),
        limitations=state.get("limitations", []) + state.get("errors", []),
    )
    return {"final_report": report.model_dump(mode="json"), "events": ["Built structured market report."]}


def make_export_node(settings: Settings, history: ResearchHistory):
    def export_node(state: TalentScoutState) -> dict[str, Any]:
        report = MarketReport.model_validate(state["final_report"])
        json_path, markdown_path = export_report(report, settings.report_directory)
        history.record(state.get("user_id", ""), state.get("research_id", ""), str(json_path), str(markdown_path))
        return {"report_paths": {"json": str(json_path), "markdown": str(markdown_path)}, "events": ["Exported JSON and Markdown report."]}

    return export_node


def create_sqlite_checkpointer(path: Path) -> SqliteSaver:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False)
    return SqliteSaver(connection)


def build_graph(settings: Settings | None = None, checkpointer: Any | None = None, model_factory: Callable[[Settings], ToolCapableModel] = get_chat_model, analysis_model_factory: Callable[[Settings], ToolCapableModel] = get_chat_model, preference_memory: PreferenceMemory | None = None, history: ResearchHistory | None = None):
    settings = settings or Settings.from_env()
    client = create_jobs_provider(settings)
    preference_memory = preference_memory or PreferenceMemory(settings.preference_db)
    history = history or ResearchHistory(settings.history_db)
    analysis_semaphore = BoundedSemaphore(settings.analysis_max_concurrency)
    analysis_token_limiter = TokenRateLimiter(settings.analysis_tokens_per_minute)
    graph = StateGraph(TalentScoutState)
    graph.add_node("intake", make_intake_node(preference_memory, settings.max_broaden_attempts))
    graph.add_node("clarify", clarification_node)
    graph.add_node("plan", plan_node)
    graph.add_node("approve_plan", approval_node)
    graph.add_node("remember_preferences", make_remember_preferences_node(preference_memory))
    graph.add_node("search", make_search_node(settings, client, model_factory))
    graph.add_node("deduplicate", deduplicate_node)
    graph.add_node("broaden", broaden_node)
    graph.add_node("limited_evidence", limited_evidence_node)
    graph.add_node("market_metrics", market_metrics_node)
    graph.add_node("prepare_skill_batches", prepare_skill_batches_node)
    graph.add_node("analyze_skill_batch", make_skill_batch_node(settings, analysis_model_factory, analysis_semaphore, analysis_token_limiter))
    graph.add_node("merge_skills", merge_skills_node)
    graph.add_node("synthesize_market", make_market_synthesis_node(settings, analysis_model_factory, analysis_semaphore, analysis_token_limiter))
    graph.add_node("build_report", report_node)
    graph.add_node("export_report", make_export_node(settings, history))
    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", ambiguity_router, {"clarify": "clarify", "plan": "plan"})
    graph.add_conditional_edges("clarify", clarification_resume_router, {"clarify": "clarify", "plan": "plan"})
    graph.add_edge("plan", "approve_plan")
    graph.add_edge("approve_plan", "remember_preferences")
    graph.add_edge("remember_preferences", "search")
    graph.add_edge("search", "deduplicate")
    graph.add_conditional_edges("deduplicate", evidence_router, {"end": "market_metrics", "broaden": "broaden", "limited": "limited_evidence"})
    graph.add_edge("broaden", "search")
    graph.add_edge("limited_evidence", "market_metrics")
    graph.add_conditional_edges("market_metrics", analysis_router, {"report": "build_report", "skills": "prepare_skill_batches"})
    graph.add_conditional_edges("prepare_skill_batches", lambda state: skill_batch_router(state, free_tier_skill_batch_budget(settings.analysis_tokens_per_minute, settings.analysis_token_budget)), {"analyze_skill_batch": "analyze_skill_batch", "merge_skills": "merge_skills"})
    graph.add_edge("analyze_skill_batch", "merge_skills")
    graph.add_edge("merge_skills", "synthesize_market")
    graph.add_edge("synthesize_market", "build_report")
    graph.add_edge("build_report", "export_report")
    graph.add_edge("export_report", END)
    return graph.compile(checkpointer=checkpointer or create_sqlite_checkpointer(settings.checkpoint_db), store=preference_memory.store)


def resume(graph: Any, thread_id: str, answer: dict[str, Any]) -> dict[str, Any]:
    return graph.invoke(Command(resume=answer), {"configurable": {"thread_id": thread_id}})
