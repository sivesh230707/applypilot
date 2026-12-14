"""PDF resume extraction and structured profile parsing for ApplyPilot."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF


class ResumeParseError(Exception):
    """Raised when a PDF resume cannot be read or parsed."""


# Canonical skills dictionary mapped to normalized display names
KNOWN_SKILLS: Dict[str, str] = {
    "python": "Python",
    "java": "Java",
    "c++": "C++",
    "c#": "C#",
    "c": "C",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "html": "HTML",
    "css": "CSS",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "express": "Express.js",
    "express.js": "Express.js",
    "django": "Django",
    "flask": "Flask",
    "fastapi": "FastAPI",
    "streamlit": "Streamlit",
    "spring boot": "Spring Boot",
    "sql": "SQL",
    "mysql": "MySQL",
    "postgresql": "PostgreSQL",
    "postgres": "PostgreSQL",
    "sqlite": "SQLite",
    "mongodb": "MongoDB",
    "redis": "Redis",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "keras": "Keras",
    "machine learning": "Machine Learning",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "computer vision": "Computer Vision",
    "opencv": "OpenCV",
    "langchain": "LangChain",
    "llm": "LLMs",
    "generative ai": "Generative AI",
    "data analysis": "Data Analysis",
    "data visualization": "Data Visualization",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "matplotlib": "Matplotlib",
    "plotly": "Plotly",
    "seaborn": "Seaborn",
    "excel": "Excel",
    "git": "Git",
    "github": "GitHub",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "azure": "Azure",
    "gcp": "Google Cloud",
    "google cloud": "Google Cloud",
    "linux": "Linux",
    "bash": "Bash",
    "rest api": "REST APIs",
    "restful api": "REST APIs",
    "graphql": "GraphQL",
    "ci/cd": "CI/CD",
    "tailwind": "Tailwind CSS",
    "tailwind css": "Tailwind CSS",
    "bootstrap": "Bootstrap",
    "flutter": "Flutter",
    "kotlin": "Kotlin",
    "swift": "Swift",
    "android": "Android",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "php": "PHP",
    "ruby": "Ruby",
    "spark": "Apache Spark",
    "pyspark": "PySpark",
    "hadoop": "Hadoop",
    "kafka": "Kafka",
    "airflow": "Apache Airflow",
    "selenium": "Selenium",
    "playwright": "Playwright",
    "pytest": "Pytest",
    "figma": "Figma",
}

SECTION_HEADERS = {
    "education": [
        "education",
        "academic background",
        "academic qualifications",
        "qualifications",
    ],
    "skills": [
        "skills",
        "technical skills",
        "core competencies",
        "technologies",
        "tech stack",
        "tools and technologies",
    ],
    "projects": [
        "projects",
        "academic projects",
        "personal projects",
        "key projects",
        "selected projects",
    ],
    "experience": [
        "experience",
        "work experience",
        "internships",
        "internship experience",
        "professional experience",
        "employment",
    ],
    "other": [
        "certifications",
        "certificates",
        "achievements",
        "awards",
        "publications",
        "extracurricular",
        "activities",
        "summary",
        "objective",
        "profile",
        "languages",
        "interests",
    ],
}


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract plain text from PDF bytes using PyMuPDF."""
    if not pdf_bytes:
        raise ResumeParseError("The uploaded file is empty.")
    if not pdf_bytes[:1024].lstrip().startswith(b"%PDF"):
        raise ResumeParseError("Invalid file format. Please upload a valid PDF file.")

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ResumeParseError(f"Unable to open PDF file: {exc}") from exc

    try:
        if doc.is_encrypted:
            raise ResumeParseError(
                "This PDF is password-protected. Please upload an unlocked PDF resume."
            )
        if doc.page_count == 0:
            raise ResumeParseError("The uploaded PDF has no pages.")

        pages: List[str] = []
        for page in doc:
            text = page.get_text("text") or ""
            if text.strip():
                pages.append(text.strip())
    finally:
        doc.close()

    full_text = "\n".join(pages).strip()
    if len(full_text) < 20:
        raise ResumeParseError(
            "No readable text could be extracted from this PDF. "
            "If it is a scanned image-based PDF, please export a text-based PDF and try again."
        )
    return full_text


def _split_into_sections(text: str) -> Dict[str, List[str]]:
    """Split resume text into coarse sections based on common resume headings."""
    sections: Dict[str, List[str]] = {
        "header": [],
        "education": [],
        "skills": [],
        "projects": [],
        "experience": [],
        "other": [],
    }
    current = "header"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cleaned_heading = re.sub(r"[^a-z\s&/]", "", line.lower()).strip()
        matched_section: Optional[str] = None
        if len(cleaned_heading.split()) <= 4:
            for section_name, aliases in SECTION_HEADERS.items():
                if cleaned_heading in aliases:
                    matched_section = section_name
                    break
        if matched_section:
            current = matched_section
            continue
        sections[current].append(line)
    return sections


def _extract_email(text: str) -> str:
    match = re.search(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", text)
    return match.group(0) if match else ""


def _extract_phone(text: str) -> str:
    match = re.search(
        r"(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{3,5}\)?[\s\-]?)?\d{3,5}[\s\-]?\d{4,5}",
        text,
    )
    if not match:
        return ""
    digits = re.sub(r"\D", "", match.group(0))
    return match.group(0).strip() if 10 <= len(digits) <= 13 else ""


def _extract_name(header_lines: List[str], email: str) -> str:
    for line in header_lines[:6]:
        if email and email in line:
            continue
        if any(tok in line.lower() for tok in ("http", "linkedin", "github", "resume", "curriculum")):
            continue
        if re.search(r"\d{5,}", line):
            continue
        words = [w for w in re.split(r"\s+", line) if w]
        if 1 <= len(words) <= 4 and all(re.match(r"^[A-Za-z.\-']+$", w) for w in words):
            return line
    return ""


def _extract_skills(text: str, skill_lines: List[str]) -> List[str]:
    found: List[str] = []
    seen_lower = set()

    # 1. Scan full text against known skill patterns with safe boundaries
    lowered = text.lower()
    for key, canonical in KNOWN_SKILLS.items():
        if key == "c":
            pattern = r"(?<![A-Za-z0-9_+#])c(?![A-Za-z0-9_+#.])"
        elif key in ("c++", "c#"):
            pattern = rf"(?<![A-Za-z0-9_]){re.escape(key)}(?![A-Za-z0-9_])"
        else:
            pattern = rf"(?<![A-Za-z0-9_]){re.escape(key)}(?![A-Za-z0-9_])"
        if re.search(pattern, lowered):
            if canonical.lower() not in seen_lower:
                seen_lower.add(canonical.lower())
                found.append(canonical)

    # 2. Parse comma/pipe/bullet delimited tokens from the Skills section
    for line in skill_lines:
        stripped = re.sub(r"^[A-Za-z\s/&]+:\s*", "", line)
        parts = re.split(r"[,|•·/]+", stripped)
        for part in parts:
            token = part.strip(" -–—•·\t.")
            if 2 <= len(token) <= 32 and not re.search(r"\d{4}", token):
                canonical = KNOWN_SKILLS.get(token.lower(), token)
                if canonical.lower() not in seen_lower and len(canonical.split()) <= 3:
                    seen_lower.add(canonical.lower())
                    found.append(canonical)

    return found


def _group_bullets(lines: List[str], max_items: int = 10) -> List[str]:
    """Merge wrapped resume lines into concise bullet entries."""
    items: List[str] = []
    bullet_prefix = re.compile(r"^[•●▪\-–—\*]\s*")
    for line in lines:
        cleaned = bullet_prefix.sub("", line).strip()
        if not cleaned:
            continue
        is_new_bullet = bool(bullet_prefix.match(line)) or (
            len(items) == 0
            or line[0].isupper() and len(items[-1]) > 75
            or bool(re.search(r"\b(20\d{2}|19\d{2}|present|intern|engineer|developer|b\.?tech|b\.?e|m\.?tech|b\.?sc|bca|mca|university|college)\b", line, re.I))
        )
        if is_new_bullet:
            items.append(cleaned)
        else:
            items[-1] = f"{items[-1]} {cleaned}".strip()
        if len(items) >= max_items:
            break
    return items


def parse_resume_pdf(pdf_bytes: bytes, filename: str = "resume.pdf") -> Dict[str, Any]:
    """Extract and structure candidate details from a PDF resume."""
    raw_text = extract_text_from_pdf_bytes(pdf_bytes)
    sections = _split_into_sections(raw_text)

    email = _extract_email(raw_text)
    phone = _extract_phone(raw_text)
    full_name = _extract_name(sections["header"], email)
    skills = _extract_skills(raw_text, sections["skills"])
    education = _group_bullets(sections["education"], max_items=6)
    projects = _group_bullets(sections["projects"], max_items=8)
    experience = _group_bullets(sections["experience"], max_items=8)

    # Fallback education scan if section heading wasn't detected
    if not education:
        edu_pattern = re.compile(
            r"\b(b\.?\s?tech|b\.?\s?e\.?|m\.?\s?tech|bca|mca|b\.?\s?sc|m\.?\s?sc|bachelor|master|university|institute of technology|college)\b",
            re.I,
        )
        education = [
            line.strip()
            for line in raw_text.splitlines()
            if edu_pattern.search(line)
        ][:5]

    return {
        "full_name": full_name,
        "email": email,
        "phone": phone,
        "location": "",
        "skills": skills,
        "education": education,
        "projects": projects,
        "experience": experience,
        "raw_text": raw_text,
        "source_filename": filename,
    }


def optional_llm_refine_resume(
    raw_text: str, api_key: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Optional OpenAI refinement for resume extraction.
    Returns None if OPENAI_API_KEY is not configured or request fails.
    """
    key = (api_key or os.getenv("OPENAI_API_KEY") or "").strip()
    if not key:
        return None
    try:
        import httpx

        prompt = (
            "Extract ONLY facts explicitly written in this resume. Do NOT invent any skills, "
            "degrees, companies, or projects. Return strict JSON with keys: "
            "full_name (string), email (string), phone (string), location (string), "
            "skills (string[]), education (string[]), projects (string[]), experience (string[]).\n\n"
            f"Resume:\n{raw_text[:8000]}"
        )
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": "gpt-4o-mini",
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            },
            timeout=25,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        return None
    return None
