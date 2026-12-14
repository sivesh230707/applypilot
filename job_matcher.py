"""Transparent resume-to-job compatibility scoring engine for ApplyPilot."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from resume_parser import KNOWN_SKILLS

# Alias normalization map so minor spelling differences still match accurately
SKILL_ALIASES: Dict[str, str] = {
    "py": "python",
    "python3": "python",
    "js": "javascript",
    "ts": "typescript",
    "reactjs": "react",
    "react.js": "react",
    "nextjs": "next.js",
    "nodejs": "node.js",
    "expressjs": "express.js",
    "express": "express.js",
    "postgres": "postgresql",
    "sklearn": "scikit-learn",
    "ml": "machine learning",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "genai": "generative ai",
    "gcp": "google cloud",
    "rest": "rest apis",
    "rest api": "rest apis",
    "restful apis": "rest apis",
    "tailwindcss": "tailwind css",
    "tailwind": "tailwind css",
    "golang": "go",
}

EXPERIENCE_LEVEL_YEARS: Dict[str, float] = {
    "Student / Fresher": 0.0,
    "0-1 years": 0.5,
    "1-3 years": 2.0,
    "3+ years": 4.0,
}

UNAVAILABLE_MARKERS = {"", "not specified", "n/a", "na", "none", "unknown", "unavailable", "null"}


def _is_missing(value: Optional[str]) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in UNAVAILABLE_MARKERS


def _normalize_skill(skill: str) -> str:
    cleaned = " ".join(skill.strip().lower().split())
    return SKILL_ALIASES.get(cleaned, cleaned)


def _extract_skills_from_text(text: str) -> List[str]:
    if _is_missing(text):
        return []
    lowered = text.lower()
    found: List[str] = []
    seen: Set[str] = set()
    for key, canonical in KNOWN_SKILLS.items():
        if key == "c":
            pattern = r"(?<![A-Za-z0-9_+#])c(?![A-Za-z0-9_+#.])"
        elif key in ("c++", "c#"):
            pattern = rf"(?<![A-Za-z0-9_]){re.escape(key)}(?![A-Za-z0-9_])"
        else:
            pattern = rf"(?<![A-Za-z0-9_]){re.escape(key)}(?![A-Za-z0-9_])"
        if re.search(pattern, lowered):
            norm = _normalize_skill(canonical)
            if norm not in seen:
                seen.add(norm)
                found.append(canonical)
    return found


def _score_technical_skills(
    candidate_skills: List[str],
    job_required_skills: List[str],
    job_description: str,
) -> Tuple[float, List[str], List[str], str, bool]:
    """Return (score_out_of_40, matching_skills, missing_skills, reason, skills_unavailable)."""
    cand_map: Dict[str, str] = {}
    for s in candidate_skills:
        norm = _normalize_skill(s)
        if norm and norm not in cand_map:
            cand_map[norm] = s.strip()

    req_map: Dict[str, str] = {}
    for s in job_required_skills:
        if not _is_missing(s):
            norm = _normalize_skill(s)
            if norm and norm not in req_map:
                req_map[norm] = s.strip()

    # Supplement explicit skills list with recognized skills from job description
    for s in _extract_skills_from_text(job_description):
        norm = _normalize_skill(s)
        if norm and norm not in req_map:
            req_map[norm] = s

    if not req_map:
        return (
            20.0,
            [],
            [],
            "Skills (20/40): Required technical skills were unavailable in the listing; assigned neutral baseline.",
            True,
        )

    matching = [display for norm, display in req_map.items() if norm in cand_map]
    missing = [display for norm, display in req_map.items() if norm not in cand_map]
    ratio = len(matching) / len(req_map)
    score = round(40.0 * ratio, 1)

    reason = (
        f"Skills ({score}/40): Matched {len(matching)} of {len(req_map)} detected skill requirements"
        + (f" ({', '.join(matching[:5])})." if matching else ".")
    )
    return score, matching, missing, reason, False


def _score_education(
    profile: Dict[str, Any],
    eligibility_criteria: str,
    job_description: str,
) -> Tuple[float, str, str, bool]:
    """Return (score_out_of_20, status_tag, reason, unavailable)."""
    edu_text = " ".join(profile.get("education") or []).lower()
    raw_text = (profile.get("raw_text") or "").lower()
    candidate_edu = f"{edu_text} {raw_text}"

    combined_req = ""
    if not _is_missing(eligibility_criteria):
        combined_req += f" {eligibility_criteria}"
    if not _is_missing(job_description):
        combined_req += f" {job_description}"
    req_lower = combined_req.lower()

    req_markers = [
        "b.tech", "btech", "b.e", "bachelor", "m.tech", "mtech", "master",
        "mca", "bca", "b.sc", "bsc", "computer science", "engineering",
        "graduate", "undergraduate", "student", "pursuing", "degree", "cgpa", "gpa", "phd",
    ]
    has_explicit_edu_req = any(m in req_lower for m in req_markers)

    if _is_missing(eligibility_criteria) and not has_explicit_edu_req:
        return (
            12.0,
            "unavailable",
            "Education (12/20): Eligibility criteria unavailable in the job posting; cannot verify degree match.",
            True,
        )

    if not candidate_edu.strip():
        return (
            8.0,
            "unverified",
            "Education (8/20): Your profile has no education details yet; add your degree in My Resume.",
            False,
        )

    requires_phd = bool(re.search(r"\bph\.?d\b|\bdoctorate\b", req_lower))
    has_phd = bool(re.search(r"\bph\.?d\b|\bdoctorate\b", candidate_edu))

    requires_masters = bool(re.search(r"\bm\.?\s?tech\b|\bmaster'?s\b|\bmca\b|\bm\.?\s?sc\b", req_lower)) and not bool(
        re.search(r"\bb\.?\s?tech\b|\bbachelor'?s\b|\bundergraduate\b|\bany graduate\b", req_lower)
    )
    has_masters = bool(re.search(r"\bm\.?\s?tech\b|\bmaster\b|\bmca\b|\bm\.?\s?sc\b", candidate_edu))
    has_bachelors_or_student = bool(
        re.search(
            r"\bb\.?\s?tech\b|\bb\.?\s?e\.?\b|\bbachelor\b|\bbca\b|\bb\.?\s?sc\b|\buniversity\b|\bcollege\b|\binstitute\b|\bstudent\b|\bpursuing\b",
            candidate_edu,
        )
    )

    if requires_phd and not has_phd:
        return (
            4.0,
            "mismatch",
            "Education (4/20): Listing indicates PhD/Doctorate requirement not found in your resume.",
            False,
        )
    if requires_masters and not (has_masters or has_phd):
        return (
            8.0,
            "partial",
            "Education (8/20): Listing prefers a Master's degree; your resume shows undergraduate/other credentials.",
            False,
        )

    if has_bachelors_or_student or has_masters or has_phd:
        return (
            20.0,
            "verified",
            "Education (20/20): Verified eligible — your academic background aligns with the listed requirements.",
            False,
        )

    return (
        14.0,
        "partial",
        "Education (14/20): Education details present, but specific degree keywords in the listing could not be fully verified.",
        False,
    )


def _extract_required_years(text: str) -> Optional[Tuple[float, bool]]:
    """Return (min_years, is_internship_or_fresher) or None if unavailable."""
    if _is_missing(text):
        return None
    lowered = text.lower()
    if any(k in lowered for k in ("fresher", "intern", "internship", "student", "0 years", "no prior experience")):
        # Check if it also says something like 2+ years
        year_match = re.search(r"(\d+)\s*(?:\+|to|\-)?\s*\d*\s*years?", lowered)
        if year_match and int(year_match.group(1)) >= 2:
            return float(year_match.group(1)), False
        return 0.0, True

    year_match = re.search(r"(\d+)\s*(?:\+|to|\-)?\s*\d*\s*years?", lowered)
    if year_match:
        return float(year_match.group(1)), False
    return None


def _score_experience(
    profile: Dict[str, Any],
    prefs: Dict[str, Any],
    experience_requirements: str,
    job_title: str,
    job_description: str,
) -> Tuple[float, str, str, bool]:
    """Return (score_out_of_20, status_tag, reason, unavailable)."""
    cand_level = prefs.get("experience_level") or "Student / Fresher"
    cand_years = EXPERIENCE_LEVEL_YEARS.get(cand_level, 0.0)
    has_projects_or_exp = bool((profile.get("experience") or []) or (profile.get("projects") or []))

    parsed = _extract_required_years(experience_requirements)
    if parsed is None:
        parsed = _extract_required_years(f"{job_title} {job_description}")

    if parsed is None:
        base = 13.0 if has_projects_or_exp else 10.0
        return (
            base,
            "unavailable",
            f"Experience ({base}/20): Experience requirement unavailable in listing; evaluated based on your profile.",
            True,
        )

    req_years, is_entry = parsed
    if is_entry or req_years <= cand_years:
        return (
            20.0,
            "verified",
            f"Experience (20/20): Verified eligible — listing suits {cand_level} ({experience_requirements if not _is_missing(experience_requirements) else 'entry-level/internship'}).",
            False,
        )

    gap = req_years - cand_years
    if gap <= 1.0:
        score = 13.0 if has_projects_or_exp else 10.0
        return (
            score,
            "partial",
            f"Experience ({score}/20): Listing asks for ~{req_years:g}+ years while your preference is {cand_level}.",
            False,
        )

    return (
        5.0,
        "mismatch",
        f"Experience (5/20): Listing asks for {req_years:g}+ years, exceeding your selected level ({cand_level}).",
        False,
    )


def _tokenize(text: str) -> Set[str]:
    stop = {
        "the", "and", "for", "with", "this", "that", "from", "are", "will",
        "you", "our", "your", "role", "job", "work", "team", "looking", "in",
        "to", "of", "a", "an", "on", "at", "or", "as", "is", "be", "we",
    }
    tokens = set(re.findall(r"[a-z0-9\+\#]{2,}", (text or "").lower()))
    return tokens - stop


def _score_role_relevance(
    profile: Dict[str, Any],
    prefs: Dict[str, Any],
    job: Dict[str, Any],
) -> Tuple[float, str]:
    """Return (score_out_of_20, reason)."""
    preferred_role = (prefs.get("preferred_role") or "").strip()
    preferred_type = (prefs.get("job_type") or "Both").strip().lower()
    job_title = (job.get("job_title") or "").strip()
    job_desc = (job.get("job_description") or "").strip()
    job_type = (job.get("job_type") or "").strip().lower()

    role_tokens = _tokenize(preferred_role)
    title_tokens = _tokenize(job_title)
    desc_tokens = _tokenize(job_desc)
    profile_tokens = _tokenize(
        " ".join(profile.get("projects") or []) + " " + " ".join(profile.get("experience") or [])
    )

    score = 0.0
    notes: List[str] = []

    if role_tokens:
        title_overlap = len(role_tokens & title_tokens) / len(role_tokens)
        desc_overlap = len(role_tokens & desc_tokens) / len(role_tokens)
        score += 12.0 * max(title_overlap, desc_overlap * 0.6)
        if title_overlap >= 0.5:
            notes.append(f"title matches '{preferred_role}'")
        elif desc_overlap >= 0.5:
            notes.append(f"description aligns with '{preferred_role}'")
    else:
        score += 8.0

    # Project / experience keyword alignment (up to 4 pts)
    if profile_tokens and (title_tokens | desc_tokens):
        overlap_count = len(profile_tokens & (title_tokens | desc_tokens))
        proj_pts = min(4.0, overlap_count * 0.8)
        score += proj_pts
        if proj_pts >= 2.0:
            notes.append("resume projects/experience align")

    # Job type alignment (up to 4 pts)
    if preferred_type == "both":
        score += 4.0
    elif preferred_type == "internship":
        if "intern" in job_type or "intern" in job_title.lower() or not _is_missing(job.get("internship_duration")):
            score += 4.0
            notes.append("matches internship preference")
        elif "full" in job_type:
            score += 1.0
        else:
            score += 2.5
    elif preferred_type == "full-time":
        if "full" in job_type or ("intern" not in job_title.lower() and _is_missing(job.get("internship_duration"))):
            score += 4.0
            notes.append("matches full-time preference")
        else:
            score += 1.0

    final_role_score = round(min(20.0, max(0.0, score)), 1)
    detail_text = "; ".join(notes) if notes else "general alignment with your target role"
    return final_role_score, f"Role Relevance ({final_role_score}/20): Based on {detail_text}."


def calculate_job_match(
    job: Dict[str, Any],
    profile: Optional[Dict[str, Any]],
    prefs: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compare a job against candidate profile & preferences and return a transparent
    0-100 compatibility report.
    """
    profile = profile or {}
    prefs = prefs or {}

    candidate_skills = list(
        dict.fromkeys((profile.get("skills") or []) + (prefs.get("skills") or []))
    )

    skills_score, matching_skills, missing_skills, skills_reason, skills_unavail = _score_technical_skills(
        candidate_skills=candidate_skills,
        job_required_skills=job.get("required_technical_skills") or [],
        job_description=job.get("job_description") or "",
    )

    edu_score, edu_status, edu_reason, edu_unavail = _score_education(
        profile=profile,
        eligibility_criteria=job.get("eligibility_criteria") or "",
        job_description=job.get("job_description") or "",
    )

    exp_score, exp_status, exp_reason, exp_unavail = _score_experience(
        profile=profile,
        prefs=prefs,
        experience_requirements=job.get("experience_requirements") or "",
        job_title=job.get("job_title") or "",
        job_description=job.get("job_description") or "",
    )

    role_score, role_reason = _score_role_relevance(
        profile=profile,
        prefs=prefs,
        job=job,
    )

    overall_score = round(min(100.0, max(0.0, skills_score + edu_score + exp_score + role_score)), 1)

    unavailable_fields: List[str] = []
    for field_name, label in [
        ("required_technical_skills", "Required technical skills"),
        ("eligibility_criteria", "Eligibility criteria"),
        ("experience_requirements", "Experience requirements"),
        ("stipend_or_salary", "Stipend / Salary"),
        ("application_deadline", "Application deadline"),
        ("internship_duration", "Internship duration"),
    ]:
        val = job.get(field_name)
        if field_name == "required_technical_skills":
            if skills_unavail:
                unavailable_fields.append(label)
        elif _is_missing(val):
            unavailable_fields.append(label)

    if edu_status == "mismatch" or exp_status == "mismatch":
        eligibility_status = "Requirements Not Met"
    elif edu_status == "verified" and exp_status == "verified":
        eligibility_status = "Verified Eligible"
    else:
        eligibility_status = "Partially Verified (Some Criteria Unavailable)"

    return {
        "overall_score": overall_score,
        "breakdown": {
            "technical_skills": skills_score,
            "education": edu_score,
            "experience": exp_score,
            "role_relevance": role_score,
        },
        "matching_skills": matching_skills,
        "missing_skills": missing_skills,
        "eligibility_status": eligibility_status,
        "unavailable_fields": unavailable_fields,
        "reasons": [skills_reason, edu_reason, exp_reason, role_reason],
    }
