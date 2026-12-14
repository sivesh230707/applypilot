"""TinyFish AI autonomous browser agent integration for ApplyPilot."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

PLACEHOLDER_KEYS = {
    "",
    "PASTE_YOUR_TINYFISH_API_KEY_HERE",
    "your_tinyfish_api_key_here",
    "your_api_key_here",
}

# Strictly follows TinyFish's supported output_schema keyword allowlist
JOB_SEARCH_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "portal_name": {"type": "string", "nullable": True},
        "blocked_reason": {
            "type": "string",
            "enum": [
                "none",
                "login_required",
                "captcha",
                "access_denied",
                "empty_results",
                "other",
            ],
        },
        "status_message": {"type": "string"},
        "jobs": {
            "type": "array",
            "maxItems": 15,
            "items": {
                "type": "object",
                "properties": {
                    "job_title": {"type": "string"},
                    "company_name": {"type": "string"},
                    "location": {"type": "string"},
                    "job_description": {"type": "string"},
                    "required_technical_skills": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "eligibility_criteria": {"type": "string"},
                    "experience_requirements": {"type": "string"},
                    "internship_duration": {"type": "string"},
                    "stipend_or_salary": {"type": "string"},
                    "application_deadline": {"type": "string"},
                    "application_url": {"type": "string"},
                    "job_type": {"type": "string"},
                },
                "required": [
                    "job_title",
                    "company_name",
                    "location",
                    "job_description",
                    "required_technical_skills",
                    "eligibility_criteria",
                    "experience_requirements",
                    "internship_duration",
                    "stipend_or_salary",
                    "application_deadline",
                    "application_url",
                    "job_type",
                ],
            },
        },
    },
    "required": ["blocked_reason", "status_message", "jobs"],
}


@dataclass
class JobSearchResult:
    """Normalized outcome from a TinyFish job discovery run."""

    success: bool
    run_id: str = ""
    streaming_url: str = ""
    portal_name: str = ""
    blocked_reason: str = "none"
    status_message: str = ""
    jobs: List[Dict[str, Any]] = field(default_factory=list)
    error_message: str = ""
    progress_logs: List[str] = field(default_factory=list)


def get_tinyfish_api_key() -> str:
    """Reload .env safely and return the configured TINYFISH_API_KEY (or empty string)."""
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=True)
    else:
        load_dotenv(override=True)
    key = (os.getenv("TINYFISH_API_KEY") or "").strip()
    if key in PLACEHOLDER_KEYS:
        return ""
    return key


def is_api_key_configured() -> bool:
    """Return True if a non-placeholder TINYFISH_API_KEY is available."""
    return bool(get_tinyfish_api_key())


def get_api_key_status() -> str:
    """Return a safe display label without ever exposing the secret key."""
    key = get_tinyfish_api_key()
    if not key:
        return "Not configured"
    return f"Configured ({len(key)} chars)"


def validate_portal_url(url: str) -> Tuple[bool, str]:
    """Validate that the user-provided job portal URL is a safe http/https URL."""
    cleaned = (url or "").strip()
    if not cleaned:
        return False, "Please enter a job portal URL."
    try:
        parsed = urlparse(cleaned)
    except Exception:
        return False, "The entered URL could not be parsed."
    if parsed.scheme.lower() not in ("http", "https"):
        return False, "URL must start with http:// or https://."
    if not parsed.netloc or "." not in parsed.netloc:
        return False, "Please enter a valid domain URL (e.g., https://internshala.com)."
    return True, cleaned


def build_job_search_goal(
    preferences: Dict[str, Any],
    max_jobs: int = 6,
) -> str:
    """Construct the natural-language goal for TinyFish TinyAgent."""
    role = (preferences.get("preferred_role") or "Software Engineering Intern").strip()
    location = (preferences.get("preferred_location") or "Any / Remote").strip()
    skills = ", ".join(preferences.get("skills") or []) or "Not specified"
    exp_level = (preferences.get("experience_level") or "Student / Fresher").strip()
    job_type = (preferences.get("job_type") or "Internship").strip()
    min_comp = (preferences.get("min_compensation") or "").strip()

    comp_line = f"- Minimum stipend/salary preference: {min_comp}\n" if min_comp else ""

    return (
        f"You are an autonomous job discovery assistant visiting this job portal.\n"
        f"Target preferences:\n"
        f"- Preferred role: {role}\n"
        f"- Preferred location: {location}\n"
        f"- Job type preference: {job_type}\n"
        f"- Candidate experience level: {exp_level}\n"
        f"- Candidate technical skills: {skills}\n"
        f"{comp_line}\n"
        f"Steps to perform:\n"
        f"1. Open the provided job portal page.\n"
        f"2. Search or filter for '{role}' (and location '{location}' if a location filter is available).\n"
        f"3. Browse the resulting job listings and open up to {max_jobs} relevant job descriptions.\n"
        f"4. For each opened listing, extract ONLY factual information visible on the page:\n"
        f"   - job_title\n"
        f"   - company_name\n"
        f"   - location\n"
        f"   - job_description (concise summary of responsibilities & requirements)\n"
        f"   - required_technical_skills (list of technical skills explicitly mentioned)\n"
        f"   - eligibility_criteria (degree, batch, branch, or eligibility rules if shown)\n"
        f"   - experience_requirements\n"
        f"   - internship_duration (for internships, otherwise 'Not specified')\n"
        f"   - stipend_or_salary\n"
        f"   - application_deadline\n"
        f"   - application_url (direct URL to the job listing)\n"
        f"   - job_type ('Internship' or 'Full-time' or 'Contract' or 'Not specified')\n\n"
        f"CRITICAL RULES:\n"
        f"- NEVER submit any job application, NEVER click final Apply/Submit buttons, and NEVER enter personal details.\n"
        f"- NEVER attempt to bypass CAPTCHA, anti-bot walls, or login gates.\n"
        f"- If a login wall, CAPTCHA, or access block prevents viewing listings, stop immediately, return jobs=[], "
        f"and set blocked_reason to 'login_required', 'captcha', or 'access_denied' with an explanation in status_message.\n"
        f"- NEVER fabricate or guess unavailable details. If a field is not shown on the listing, write 'Not specified' "
        f"(or [] for required_technical_skills).\n"
        f"- If the search yields zero listings, set blocked_reason to 'empty_results' and jobs=[]."
    )


def _normalize_jobs_payload(raw_result: Any, fallback_portal_url: str) -> Dict[str, Any]:
    """Safely parse and normalize TinyAgent's result payload."""
    if raw_result is None:
        return {"blocked_reason": "other", "status_message": "Empty response from TinyFish.", "jobs": []}

    if isinstance(raw_result, str):
        try:
            raw_result = json.loads(raw_result)
        except json.JSONDecodeError:
            return {
                "blocked_reason": "other",
                "status_message": "Agent returned non-JSON output.",
                "jobs": [],
            }

    if not isinstance(raw_result, dict):
        return {
            "blocked_reason": "other",
            "status_message": "Unexpected response structure from TinyFish.",
            "jobs": [],
        }

    jobs_in = raw_result.get("jobs") or []
    normalized_jobs: List[Dict[str, Any]] = []
    if isinstance(jobs_in, list):
        for item in jobs_in:
            if not isinstance(item, dict):
                continue
            title = str(item.get("job_title") or "").strip()
            company = str(item.get("company_name") or "").strip()
            if not title or not company:
                continue

            skills = item.get("required_technical_skills") or []
            if isinstance(skills, str):
                skills = [s.strip() for s in skills.split(",") if s.strip()]
            elif isinstance(skills, list):
                skills = [str(s).strip() for s in skills if str(s).strip()]
            else:
                skills = []

            app_url = str(item.get("application_url") or "").strip() or fallback_portal_url
            normalized_jobs.append(
                {
                    "job_title": title,
                    "company_name": company,
                    "location": str(item.get("location") or "Not specified").strip() or "Not specified",
                    "job_description": str(item.get("job_description") or "Not specified").strip() or "Not specified",
                    "required_technical_skills": skills,
                    "eligibility_criteria": str(item.get("eligibility_criteria") or "Not specified").strip() or "Not specified",
                    "experience_requirements": str(item.get("experience_requirements") or "Not specified").strip() or "Not specified",
                    "internship_duration": str(item.get("internship_duration") or "Not specified").strip() or "Not specified",
                    "stipend_or_salary": str(item.get("stipend_or_salary") or "Not specified").strip() or "Not specified",
                    "application_deadline": str(item.get("application_deadline") or "Not specified").strip() or "Not specified",
                    "application_url": app_url,
                    "job_type": str(item.get("job_type") or "Not specified").strip() or "Not specified",
                }
            )

    return {
        "portal_name": str(raw_result.get("portal_name") or "").strip(),
        "blocked_reason": str(raw_result.get("blocked_reason") or "none").strip() or "none",
        "status_message": str(raw_result.get("status_message") or "").strip(),
        "jobs": normalized_jobs,
    }


def _friendly_error_message(exc: Exception) -> str:
    """Convert TinyFish / network exceptions into clear user-facing errors without leaking secrets."""
    msg = str(exc) or exc.__class__.__name__
    lowered = msg.lower()
    if "401" in lowered or "invalid_api_key" in lowered or "missing_api_key" in lowered or "unauthorized" in lowered:
        return "TinyFish authentication failed. Please check that your TINYFISH_API_KEY in .env is valid and active."
    if "402" in lowered or "insufficient_credits" in lowered or "wallet" in lowered:
        return "TinyFish account has insufficient credits. Please top up your TinyFish wallet at agent.tinyfish.ai."
    if "403" in lowered or "forbidden" in lowered:
        return "TinyFish access forbidden (403). Check your API key permissions or subscription status."
    if "429" in lowered or "rate" in lowered:
        return "TinyFish rate limit reached. Please wait a moment before trying again."
    if "timeout" in lowered or "timed out" in lowered:
        return "The TinyFish browser run timed out while navigating the portal. Try a more specific portal URL or fewer listings."
    return f"TinyFish search failed: {msg}"


def run_job_search(
    portal_url: str,
    preferences: Dict[str, Any],
    max_jobs: int = 6,
    browser_profile: str = "lite",
    max_duration_seconds: int = 300,
    use_async_polling: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
    streaming_url_callback: Optional[Callable[[str], None]] = None,
) -> JobSearchResult:
    """
    Execute an autonomous TinyFish job discovery run against a single portal URL.

    Uses the official `tinyfish` Python SDK (`client.agent.stream` by default,
    with automatic `client.runs.get` recovery if SSE disconnects, or
    `client.agent.queue` + polling when `use_async_polling=True`).
    """
    api_key = get_tinyfish_api_key()
    if not api_key:
        return JobSearchResult(
            success=False,
            error_message=(
                "TINYFISH_API_KEY is missing. Open ApplyPilot/.env, set "
                "TINYFISH_API_KEY=<your key>, and save the file."
            ),
        )

    is_valid, validated_url = validate_portal_url(portal_url)
    if not is_valid:
        return JobSearchResult(success=False, error_message=validated_url)

    try:
        from tinyfish import AgentConfig, ProgressEvent, RunStatus, TinyFish
    except ImportError as exc:
        return JobSearchResult(
            success=False,
            error_message=f"TinyFish Python SDK is not installed: {exc}. Run `pip install -r requirements.txt`.",
        )

    goal = build_job_search_goal(preferences=preferences, max_jobs=max_jobs)
    logs: List[str] = []
    run_id = ""
    streaming_url = ""

    def log_progress(text: str) -> None:
        logs.append(text)
        if progress_callback:
            progress_callback(text)

    def set_stream_url(url: str) -> None:
        nonlocal streaming_url
        if url and url != streaming_url:
            streaming_url = url
            if streaming_url_callback:
                streaming_url_callback(url)

    client = TinyFish(api_key=api_key, timeout=float(max_duration_seconds + 60))
    agent_cfg = AgentConfig(max_duration_seconds=max_duration_seconds)

    try:
        if use_async_polling:
            log_progress("Queuing TinyFish autonomous browser run...")
            queued = client.agent.queue(
                url=validated_url,
                goal=goal,
                output_schema=JOB_SEARCH_OUTPUT_SCHEMA,
                browser_profile=browser_profile,
                agent_config=agent_cfg,
            )
            if getattr(queued, "error", None):
                err_msg = getattr(queued.error, "message", str(queued.error))
                return JobSearchResult(
                    success=False,
                    error_message=f"Could not start TinyFish run: {err_msg}",
                    progress_logs=logs,
                )
            run_id = queued.run_id or ""
            log_progress(f"Run queued (ID: {run_id}). Polling status...")
            final_run = _poll_until_done(
                client=client,
                run_id=run_id,
                RunStatus=RunStatus,
                timeout_seconds=max_duration_seconds,
                log_progress=log_progress,
                set_stream_url=set_stream_url,
            )
            return _finalize_run_object(final_run, RunStatus, validated_url, run_id, streaming_url, logs)

        # Default: live SSE stream with automatic polling recovery if disconnected
        log_progress("Connecting to TinyFish browser agent...")
        final_status = None
        final_result = None
        final_error = None

        try:
            with client.agent.stream(
                url=validated_url,
                goal=goal,
                output_schema=JOB_SEARCH_OUTPUT_SCHEMA,
                browser_profile=browser_profile,
                agent_config=agent_cfg,
            ) as stream:
                for event in stream:
                    ev_type = str(getattr(event, "type", "")).upper()
                    if getattr(event, "run_id", None) and not run_id:
                        run_id = event.run_id
                    if ev_type == "STARTED":
                        log_progress(f"Browser agent started (Run ID: {run_id}).")
                    elif ev_type == "STREAMING_URL":
                        s_url = getattr(event, "streaming_url", "") or ""
                        set_stream_url(s_url)
                        if s_url:
                            log_progress("Live browser view ready.")
                    elif isinstance(event, ProgressEvent) or ev_type == "PROGRESS":
                        purpose = getattr(event, "purpose", "") or "Working on page..."
                        log_progress(purpose)
                    elif ev_type == "COMPLETE":
                        final_status = getattr(event, "status", None)
                        final_result = getattr(event, "result_json", None)
                        if final_result is None:
                            final_result = getattr(event, "result", None)
                        final_error = getattr(event, "error", None)
        except Exception as stream_exc:
            if run_id:
                log_progress("Stream interrupted; recovering run status via polling...")
                final_run = _poll_until_done(
                    client=client,
                    run_id=run_id,
                    RunStatus=RunStatus,
                    timeout_seconds=max_duration_seconds,
                    log_progress=log_progress,
                    set_stream_url=set_stream_url,
                )
                return _finalize_run_object(
                    final_run, RunStatus, validated_url, run_id, streaming_url, logs
                )
            raise stream_exc

        if final_status is None and run_id:
            final_run = _poll_until_done(
                client=client,
                run_id=run_id,
                RunStatus=RunStatus,
                timeout_seconds=max_duration_seconds,
                log_progress=log_progress,
                set_stream_url=set_stream_url,
            )
            return _finalize_run_object(
                final_run, RunStatus, validated_url, run_id, streaming_url, logs
            )

        status_str = str(final_status).upper()
        if "COMPLETED" not in status_str:
            err_msg = _extract_error_text(final_error) or f"Run ended with status: {status_str}"
            return JobSearchResult(
                success=False,
                run_id=run_id,
                streaming_url=streaming_url,
                error_message=err_msg,
                progress_logs=logs,
            )

        return _build_success_result(final_result, validated_url, run_id, streaming_url, logs)

    except Exception as exc:
        return JobSearchResult(
            success=False,
            run_id=run_id,
            streaming_url=streaming_url,
            error_message=_friendly_error_message(exc),
            progress_logs=logs,
        )


def _poll_until_done(
    client: Any,
    run_id: str,
    RunStatus: Any,
    timeout_seconds: int,
    log_progress: Callable[[str], None],
    set_stream_url: Callable[[str], None],
) -> Any:
    deadline = time.monotonic() + timeout_seconds + 30
    terminal = {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}
    last_status = None

    while time.monotonic() < deadline:
        run = client.runs.get(run_id)
        if getattr(run, "streaming_url", None):
            set_stream_url(run.streaming_url)
        if run.status != last_status:
            last_status = run.status
            log_progress(f"Run status: {run.status}")
        if run.status in terminal or str(run.status).upper() in ("COMPLETED", "FAILED", "CANCELLED"):
            return run
        time.sleep(4)

    raise TimeoutError("Timed out while waiting for TinyFish run to finish.")


def _extract_error_text(err: Any) -> str:
    if not err:
        return ""
    if isinstance(err, dict):
        return str(err.get("message") or err.get("help_message") or err)
    return str(getattr(err, "message", None) or getattr(err, "help_message", None) or err)


def _finalize_run_object(
    run: Any,
    RunStatus: Any,
    validated_url: str,
    run_id: str,
    streaming_url: str,
    logs: List[str],
) -> JobSearchResult:
    status_val = getattr(run, "status", None)
    if status_val == RunStatus.COMPLETED or str(status_val).upper() == "COMPLETED":
        return _build_success_result(getattr(run, "result", None), validated_url, run_id, streaming_url, logs)
    err_msg = _extract_error_text(getattr(run, "error", None)) or f"TinyFish run ended with status: {status_val}"
    return JobSearchResult(
        success=False,
        run_id=run_id,
        streaming_url=streaming_url,
        error_message=err_msg,
        progress_logs=logs,
    )


def _build_success_result(
    raw_result: Any,
    validated_url: str,
    run_id: str,
    streaming_url: str,
    logs: List[str],
) -> JobSearchResult:
    parsed = _normalize_jobs_payload(raw_result, validated_url)
    blocked = parsed["blocked_reason"]
    jobs = parsed["jobs"]
    status_msg = parsed["status_message"]

    if blocked in ("login_required", "captcha", "access_denied") and not jobs:
        reason_labels = {
            "login_required": "Portal requires login/authentication",
            "captcha": "Portal presented a CAPTCHA or anti-bot verification",
            "access_denied": "Portal denied automated access",
        }
        return JobSearchResult(
            success=False,
            run_id=run_id,
            streaming_url=streaming_url,
            portal_name=parsed["portal_name"],
            blocked_reason=blocked,
            status_message=status_msg,
            jobs=[],
            error_message=f"{reason_labels.get(blocked, 'Portal blocked access')}. {status_msg}".strip(),
            progress_logs=logs,
        )

    return JobSearchResult(
        success=True,
        run_id=run_id,
        streaming_url=streaming_url,
        portal_name=parsed["portal_name"],
        blocked_reason=blocked,
        status_message=status_msg,
        jobs=jobs,
        progress_logs=logs,
    )
