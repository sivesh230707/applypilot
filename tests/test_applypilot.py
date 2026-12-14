"""Unit and Streamlit UI smoke tests for ApplyPilot (no TinyFish credits spent)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import fitz
from streamlit.testing.v1 import AppTest

from cover_letter import generate_cover_letter
from database import (
    get_all_jobs,
    get_applications,
    get_dashboard_metrics,
    get_preferences,
    get_profile,
    init_db,
    save_preferences,
    save_profile,
    upsert_application,
    upsert_jobs,
)
from job_matcher import calculate_job_match
from resume_parser import ResumeParseError, parse_resume_pdf
from tinyfish_agent import (
    JOB_SEARCH_OUTPUT_SCHEMA,
    _build_success_result,
    build_job_search_goal,
    run_job_search,
    validate_portal_url,
)

TINYFISH_ALLOWED_SCHEMA_KEYWORDS = {
    "anyOf",
    "enum",
    "format",
    "items",
    "maxItems",
    "maximum",
    "minItems",
    "minimum",
    "nullable",
    "properties",
    "propertyOrdering",
    "required",
    "type",
}


def _collect_schema_keywords(node: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(node, dict):
        for k, v in node.items():
            keys.add(k)
            if k == "properties" and isinstance(v, dict):
                for prop_schema in v.values():
                    keys |= _collect_schema_keywords(prop_schema)
            else:
                keys |= _collect_schema_keywords(v)
    elif isinstance(node, list):
        for item in node:
            keys |= _collect_schema_keywords(item)
    return keys


def _make_sample_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    y = 50
    for line in text.splitlines():
        page.insert_text((50, y), line)
        y += 16
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_resume_parser_valid_and_invalid():
    sample_text = (
        "Aarav Sharma\n"
        "aarav.sharma@example.com | +91 9876543210\n"
        "EDUCATION\n"
        "B.Tech in Computer Science, NIT Trichy (2022 - 2026), CGPA 8.7\n"
        "TECHNICAL SKILLS\n"
        "Python, SQL, FastAPI, Streamlit, Pandas, Git, Docker\n"
        "PROJECTS\n"
        "Built an automated expense analyzer using Python, Pandas, and Streamlit.\n"
        "EXPERIENCE\n"
        "Software Engineering Intern at FinLabs (May 2025 - Jul 2025)\n"
    )
    pdf_bytes = _make_sample_pdf_bytes(sample_text)
    parsed = parse_resume_pdf(pdf_bytes, "aarav_resume.pdf")
    assert parsed["full_name"] == "Aarav Sharma"
    assert parsed["email"] == "aarav.sharma@example.com"
    assert "Python" in parsed["skills"]
    assert "SQL" in parsed["skills"]
    assert len(parsed["education"]) >= 1
    assert len(parsed["projects"]) >= 1

    try:
        parse_resume_pdf(b"not a pdf", "bad.pdf")
        assert False, "Expected ResumeParseError"
    except ResumeParseError:
        pass


def test_database_dedup_matching_and_tracker(tmp_path: Path):
    db_path = tmp_path / "test_applypilot.db"
    init_db(db_path)

    profile = {
        "full_name": "Aarav Sharma",
        "email": "aarav@example.com",
        "phone": "+91 9876543210",
        "location": "Bengaluru",
        "skills": ["Python", "SQL", "Pandas", "Streamlit"],
        "education": ["B.Tech in Computer Science, NIT Trichy"],
        "projects": ["Expense Analyzer in Python & Streamlit"],
        "experience": ["Software Engineering Intern at FinLabs"],
        "raw_text": "B.Tech Computer Science Python SQL Pandas Streamlit",
        "source_filename": "resume.pdf",
    }
    save_profile(profile, db_path)
    loaded_profile = get_profile(db_path)
    assert loaded_profile is not None
    assert loaded_profile["full_name"] == "Aarav Sharma"

    prefs = {
        "preferred_role": "Python Backend Intern",
        "preferred_location": "Bengaluru",
        "skills": ["Python", "SQL"],
        "experience_level": "Student / Fresher",
        "job_type": "Internship",
        "min_compensation": "15000",
        "portal_url": "https://internshala.com",
    }
    save_preferences(prefs, db_path)
    assert get_preferences(db_path)["preferred_role"] == "Python Backend Intern"

    job_1 = {
        "job_title": "Python Backend Intern",
        "company_name": "Acme Cloud",
        "location": "Bengaluru",
        "job_description": "Build APIs using Python, SQL, and Docker for a B.Tech CS intern.",
        "required_technical_skills": ["Python", "SQL", "Docker"],
        "eligibility_criteria": "Pursuing B.Tech / B.E. in Computer Science",
        "experience_requirements": "0-1 years / Fresher",
        "internship_duration": "6 months",
        "stipend_or_salary": "₹25,000 / month",
        "application_deadline": "Not specified",
        "application_url": "https://example.com/jobs/101",
        "job_type": "Internship",
    }

    match = calculate_job_match(job_1, loaded_profile, prefs)
    assert 60 <= match["overall_score"] <= 100
    assert "Python" in match["matching_skills"]
    assert "Docker" in match["missing_skills"]
    assert match["eligibility_status"] == "Verified Eligible"
    assert "Application deadline" in match["unavailable_fields"]

    job_1["compatibility_score"] = match["overall_score"]
    job_1["match_details"] = match

    inserted, dupes, ids = upsert_jobs([job_1], portal_url="https://example.com", db_path=db_path)
    assert inserted == 1 and dupes == 0 and len(ids) == 1

    inserted2, dupes2, _ = upsert_jobs([job_1], portal_url="https://example.com", db_path=db_path)
    assert inserted2 == 0 and dupes2 == 1

    all_jobs = get_all_jobs(db_path)
    assert len(all_jobs) == 1

    letter = generate_cover_letter(loaded_profile, all_jobs[0])
    assert "Aarav Sharma" in letter["text"]
    assert "Acme Cloud" in letter["text"]
    assert "Python" in letter["text"]

    upsert_application(
        all_jobs[0]["id"],
        status="Draft Prepared",
        cover_letter=letter["text"],
        db_path=db_path,
    )
    apps = get_applications(db_path)
    assert len(apps) == 1
    assert apps[0]["status"] == "Draft Prepared"

    metrics = get_dashboard_metrics(db_path)
    assert metrics["resume_uploaded"] is True
    assert metrics["jobs_discovered"] == 1
    assert metrics["applications_tracked"] == 1


def test_tinyfish_agent_validation_and_schema(monkeypatch):
    # Schema must strictly adhere to TinyFish's allowed keywords
    used_keywords = _collect_schema_keywords(JOB_SEARCH_OUTPUT_SCHEMA)
    assert used_keywords.issubset(TINYFISH_ALLOWED_SCHEMA_KEYWORDS)

    assert validate_portal_url("https://internshala.com/internships/")[0] is True
    assert validate_portal_url("ftp://example.com")[0] is False
    assert validate_portal_url("not-a-url")[0] is False

    goal = build_job_search_goal({"preferred_role": "ML Intern", "preferred_location": "Remote"})
    assert "NEVER submit any job application" in goal
    assert "NEVER attempt to bypass CAPTCHA" in goal

    monkeypatch.setenv("TINYFISH_API_KEY", "")
    # Even if .env is empty, missing key should fail cleanly
    res = run_job_search("https://internshala.com/internships/", {"preferred_role": "Python Intern"})
    assert res.success is False
    assert "TINYFISH_API_KEY" in res.error_message

    blocked = _build_success_result(
        {"blocked_reason": "captcha", "status_message": "Cloudflare challenge", "jobs": []},
        "https://example.com",
        "run_1",
        "",
        [],
    )
    assert blocked.success is False
    assert blocked.blocked_reason == "captcha"


def test_streamlit_app_renders_all_pages():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception

    for page_name in [
        "My Resume",
        "Find Jobs",
        "Job Matches",
        "Cover Letter Generator",
        "Application Tracker",
        "Settings",
        "Dashboard",
    ]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page {page_name} raised an exception: {at.exception}"
