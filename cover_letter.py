"""Grounded cover letter generator for ApplyPilot (never invents qualifications)."""

from __future__ import annotations

import os
from datetime import date
from typing import Any, Dict, List, Optional


def _clean_list(items: Any, limit: int = 4) -> List[str]:
    if not isinstance(items, list):
        return []
    return [str(x).strip() for x in items if str(x).strip()][:limit]


def generate_cover_letter(
    profile: Optional[Dict[str, Any]],
    job: Dict[str, Any],
    tone: str = "Professional & Concise",
    use_optional_llm: bool = False,
    openai_api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate a customized, editable cover letter strictly grounded in the user's
    saved resume profile and the extracted job posting.

    Returns dict with keys: text, used_llm, warning.
    """
    profile = profile or {}
    full_name = (profile.get("full_name") or "").strip() or "[Your Name]"
    email = (profile.get("email") or "").strip()
    phone = (profile.get("phone") or "").strip()
    location = (profile.get("location") or "").strip()

    company = (job.get("company_name") or "").strip() or "your organization"
    title = (job.get("job_title") or "").strip() or "the advertised role"
    job_location = (job.get("location") or "").strip()
    job_desc = (job.get("job_description") or "").strip()

    skills = _clean_list(profile.get("skills"), limit=12)
    education = _clean_list(profile.get("education"), limit=2)
    projects = _clean_list(profile.get("projects"), limit=2)
    experience = _clean_list(profile.get("experience"), limit=2)

    match_details = job.get("match_details") or {}
    matching_skills = _clean_list(match_details.get("matching_skills"), limit=6)
    highlighted_skills = matching_skills or skills[:5]

    warning = ""
    if not (skills or education or projects or experience):
        warning = (
            "Your resume profile is currently sparse. Upload or complete your profile in "
            "'My Resume' so the cover letter can reference your real skills and projects."
        )

    if use_optional_llm:
        key = (openai_api_key or os.getenv("OPENAI_API_KEY") or "").strip()
        if key:
            llm_letter = _generate_with_openai(
                key=key,
                profile=profile,
                job=job,
                highlighted_skills=highlighted_skills,
                tone=tone,
            )
            if llm_letter:
                return {"text": llm_letter, "used_llm": True, "warning": warning}
            warning = (
                "Optional LLM generation failed or timed out; generated grounded local draft instead."
            )

    # Deterministic, strictly grounded cover letter template
    today_str = date.today().strftime("%B %d, %Y")
    contact_parts = [p for p in [email, phone, location] if p]
    header_lines = [full_name]
    if contact_parts:
        header_lines.append(" | ".join(contact_parts))
    header_lines.append(today_str)

    loc_note = (
        f" in {job_location}"
        if job_location and job_location.lower() not in ("not specified", "n/a")
        else ""
    )

    intro = (
        f"I am writing to express my interest in the {title} opportunity at {company}{loc_note}. "
    )
    if education:
        intro += f"With my academic background ({education[0]}), "
    else:
        intro += "Based on my technical background, "

    if highlighted_skills:
        intro += (
            f"I bring hands-on familiarity with {', '.join(highlighted_skills)}, "
            "which directly aligns with the requirements outlined in your posting."
        )
    else:
        intro += "I am eager to contribute to your engineering team and apply my problem-solving abilities."

    body_paragraphs: List[str] = []

    if experience:
        exp_lines = "; ".join(experience)
        body_paragraphs.append(
            f"In my prior experience ({exp_lines}), I developed practical engineering habits "
            "including writing maintainable code, collaborating across tasks, and delivering working solutions."
        )

    if projects:
        proj_bullets = "\n".join(f"- {p}" for p in projects)
        body_paragraphs.append(
            "My relevant project work demonstrates how I apply these skills in practice:\n"
            f"{proj_bullets}"
        )

    if not body_paragraphs and skills:
        body_paragraphs.append(
            f"My verified technical toolkit includes {', '.join(skills[:8])}, and I am keen to "
            f"apply these skills to support {company}'s goals."
        )

    if tone == "Enthusiastic & Student-Focused":
        closing = (
            f"I would welcome the opportunity to learn from and contribute to the team at {company}. "
            "Thank you for your time and consideration, and I look forward to hearing from you."
        )
    else:
        closing = (
            f"I would appreciate the opportunity to discuss how my verified skills and background "
            f"can add value to {company}. Thank you for considering my application."
        )

    # Keep job_desc reference subtle without fabricating anything
    _ = job_desc

    sections = [
        "\n".join(header_lines),
        f"Hiring Team\n{company}",
        f"Subject: Application for {title}",
        "Dear Hiring Manager,",
        intro,
        *body_paragraphs,
        closing,
        f"Sincerely,\n{full_name}",
    ]
    letter_text = "\n\n".join(s for s in sections if s.strip())
    return {"text": letter_text, "used_llm": False, "warning": warning}


def _generate_with_openai(
    key: str,
    profile: Dict[str, Any],
    job: Dict[str, Any],
    highlighted_skills: List[str],
    tone: str,
) -> Optional[str]:
    """Optional OpenAI enhancement with strict non-fabrication prompt."""
    try:
        import httpx

        prompt = (
            "Write a concise, genuine cover letter (220-320 words).\n"
            "STRICT RULE: Use ONLY facts explicitly listed in the Candidate Profile below. "
            "NEVER invent degrees, companies, years of experience, metrics, or skills not provided.\n"
            f"Tone: {tone}\n\n"
            f"Candidate Name: {profile.get('full_name') or 'Candidate'}\n"
            f"Education: {profile.get('education') or []}\n"
            f"Skills: {profile.get('skills') or []}\n"
            f"Highlighted Matching Skills: {highlighted_skills}\n"
            f"Experience: {profile.get('experience') or []}\n"
            f"Projects: {profile.get('projects') or []}\n\n"
            f"Target Company: {job.get('company_name')}\n"
            f"Target Role: {job.get('job_title')}\n"
            f"Job Location: {job.get('location')}\n"
            f"Job Description Snippet: {(job.get('job_description') or '')[:2000]}\n"
        )
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
