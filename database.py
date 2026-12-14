"""SQLite database management for ApplyPilot."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlparse, urlunparse

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_DB_PATH = DATA_DIR / "applypilot.db"

APPLICATION_STATUSES = [
    "Saved",
    "Interested",
    "Draft Prepared",
    "Applied",
    "Interview",
    "Rejected",
    "Selected",
]


class DatabaseError(Exception):
    """Raised when a database operation fails."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def normalize_url(url: str) -> str:
    """Normalize URLs for consistent duplicate detection."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    try:
        parsed = urlparse(cleaned)
        scheme = parsed.scheme.lower() or "https"
        netloc = parsed.netloc.lower()
        path = parsed.path.rstrip("/")
        # Keep query params only if non-empty because some job IDs live in ?jk=... or ?id=...
        return urlunparse((scheme, netloc, path, "", parsed.query, ""))
    except Exception:
        return cleaned.lower()


def make_dedup_key(
    application_url: str,
    company_name: str,
    job_title: str,
    location: str,
) -> str:
    """Generate a deterministic deduplication key for a job listing."""
    norm_url = normalize_url(application_url)
    if norm_url and norm_url.startswith(("http://", "https://")):
        basis = f"url::{norm_url}"
    else:
        company = " ".join((company_name or "").lower().split())
        title = " ".join((job_title or "").lower().split())
        loc = " ".join((location or "").lower().split())
        basis = f"meta::{company}::{title}::{loc}"
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()


@contextmanager
def get_connection(db_path: Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield an initialized SQLite connection with row factory and foreign keys enabled."""
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
    except sqlite3.Error as exc:
        raise DatabaseError(f"Could not connect to database at {db_path}: {exc}") from exc

    try:
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        raise DatabaseError(f"Database transaction failed: {exc}") from exc
    finally:
        conn.close()


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create database tables if they do not exist."""
    status_list = ", ".join(f"'{s}'" for s in APPLICATION_STATUSES)
    with get_connection(db_path) as conn:
        conn.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS candidate_profile (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                full_name TEXT DEFAULT '',
                email TEXT DEFAULT '',
                phone TEXT DEFAULT '',
                location TEXT DEFAULT '',
                skills_json TEXT DEFAULT '[]',
                education_json TEXT DEFAULT '[]',
                projects_json TEXT DEFAULT '[]',
                experience_json TEXT DEFAULT '[]',
                raw_text TEXT DEFAULT '',
                source_filename TEXT DEFAULT '',
                updated_at TEXT
            );

            CREATE TABLE IF NOT EXISTS job_preferences (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                preferred_role TEXT DEFAULT '',
                preferred_location TEXT DEFAULT '',
                skills_json TEXT DEFAULT '[]',
                experience_level TEXT DEFAULT 'Student / Fresher',
                job_type TEXT DEFAULT 'Internship',
                min_compensation TEXT DEFAULT '',
                portal_url TEXT DEFAULT '',
                updated_at TEXT
            );

            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dedup_key TEXT UNIQUE NOT NULL,
                portal_url TEXT DEFAULT '',
                job_title TEXT NOT NULL,
                company_name TEXT NOT NULL,
                location TEXT DEFAULT 'Not specified',
                job_description TEXT DEFAULT 'Not specified',
                required_skills_json TEXT DEFAULT '[]',
                eligibility_criteria TEXT DEFAULT 'Not specified',
                experience_requirements TEXT DEFAULT 'Not specified',
                internship_duration TEXT DEFAULT 'Not specified',
                stipend_or_salary TEXT DEFAULT 'Not specified',
                application_deadline TEXT DEFAULT 'Not specified',
                application_url TEXT DEFAULT '',
                job_type TEXT DEFAULT 'Not specified',
                compatibility_score REAL DEFAULT 0,
                match_details_json TEXT DEFAULT '{{}}',
                tinyfish_run_id TEXT DEFAULT '',
                created_at TEXT,
                updated_at TEXT
            );

            CREATE TABLE IF NOT EXISTS applications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id INTEGER UNIQUE NOT NULL,
                status TEXT NOT NULL CHECK (status IN ({status_list})),
                cover_letter TEXT DEFAULT '',
                notes TEXT DEFAULT '',
                created_at TEXT,
                updated_at TEXT,
                FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS search_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                portal_url TEXT NOT NULL,
                preferred_role TEXT DEFAULT '',
                run_id TEXT DEFAULT '',
                status TEXT NOT NULL,
                jobs_found INTEGER DEFAULT 0,
                duplicates_skipped INTEGER DEFAULT 0,
                error_message TEXT DEFAULT '',
                created_at TEXT
            );
            """
        )


def _safe_json_loads(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return default


def save_profile(profile: Dict[str, Any], db_path: Path = DEFAULT_DB_PATH) -> None:
    """Insert or update the single candidate profile record."""
    now = _utc_now()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO candidate_profile (
                id, full_name, email, phone, location,
                skills_json, education_json, projects_json, experience_json,
                raw_text, source_filename, updated_at
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                full_name = excluded.full_name,
                email = excluded.email,
                phone = excluded.phone,
                location = excluded.location,
                skills_json = excluded.skills_json,
                education_json = excluded.education_json,
                projects_json = excluded.projects_json,
                experience_json = excluded.experience_json,
                raw_text = excluded.raw_text,
                source_filename = excluded.source_filename,
                updated_at = excluded.updated_at;
            """,
            (
                (profile.get("full_name") or "").strip(),
                (profile.get("email") or "").strip(),
                (profile.get("phone") or "").strip(),
                (profile.get("location") or "").strip(),
                json.dumps(profile.get("skills") or []),
                json.dumps(profile.get("education") or []),
                json.dumps(profile.get("projects") or []),
                json.dumps(profile.get("experience") or []),
                profile.get("raw_text") or "",
                profile.get("source_filename") or "",
                now,
            ),
        )


def get_profile(db_path: Path = DEFAULT_DB_PATH) -> Optional[Dict[str, Any]]:
    """Return the saved candidate profile, or None if not yet created."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM candidate_profile WHERE id = 1").fetchone()
    if row is None:
        return None
    return {
        "full_name": row["full_name"] or "",
        "email": row["email"] or "",
        "phone": row["phone"] or "",
        "location": row["location"] or "",
        "skills": _safe_json_loads(row["skills_json"], []),
        "education": _safe_json_loads(row["education_json"], []),
        "projects": _safe_json_loads(row["projects_json"], []),
        "experience": _safe_json_loads(row["experience_json"], []),
        "raw_text": row["raw_text"] or "",
        "source_filename": row["source_filename"] or "",
        "updated_at": row["updated_at"] or "",
    }


def save_preferences(prefs: Dict[str, Any], db_path: Path = DEFAULT_DB_PATH) -> None:
    """Insert or update job search preferences."""
    now = _utc_now()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO job_preferences (
                id, preferred_role, preferred_location, skills_json,
                experience_level, job_type, min_compensation, portal_url, updated_at
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                preferred_role = excluded.preferred_role,
                preferred_location = excluded.preferred_location,
                skills_json = excluded.skills_json,
                experience_level = excluded.experience_level,
                job_type = excluded.job_type,
                min_compensation = excluded.min_compensation,
                portal_url = excluded.portal_url,
                updated_at = excluded.updated_at;
            """,
            (
                (prefs.get("preferred_role") or "").strip(),
                (prefs.get("preferred_location") or "").strip(),
                json.dumps(prefs.get("skills") or []),
                prefs.get("experience_level") or "Student / Fresher",
                prefs.get("job_type") or "Internship",
                (prefs.get("min_compensation") or "").strip(),
                (prefs.get("portal_url") or "").strip(),
                now,
            ),
        )


def get_preferences(db_path: Path = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Return saved job preferences or sensible defaults."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM job_preferences WHERE id = 1").fetchone()
    if row is None:
        return {
            "preferred_role": "",
            "preferred_location": "",
            "skills": [],
            "experience_level": "Student / Fresher",
            "job_type": "Internship",
            "min_compensation": "",
            "portal_url": "",
            "updated_at": "",
        }
    return {
        "preferred_role": row["preferred_role"] or "",
        "preferred_location": row["preferred_location"] or "",
        "skills": _safe_json_loads(row["skills_json"], []),
        "experience_level": row["experience_level"] or "Student / Fresher",
        "job_type": row["job_type"] or "Internship",
        "min_compensation": row["min_compensation"] or "",
        "portal_url": row["portal_url"] or "",
        "updated_at": row["updated_at"] or "",
    }


def upsert_jobs(
    jobs: List[Dict[str, Any]],
    portal_url: str = "",
    run_id: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> Tuple[int, int, List[int]]:
    """
    Save extracted jobs with duplicate detection.

    Returns (inserted_count, duplicate_count, saved_job_ids).
    """
    inserted = 0
    duplicates = 0
    saved_ids: List[int] = []
    now = _utc_now()

    with get_connection(db_path) as conn:
        for job in jobs:
            title = (job.get("job_title") or "").strip()
            company = (job.get("company_name") or "").strip()
            if not title or not company:
                continue

            location = (job.get("location") or "Not specified").strip()
            app_url = (job.get("application_url") or "").strip()
            dedup_key = make_dedup_key(app_url, company, title, location)

            existing = conn.execute(
                "SELECT id FROM jobs WHERE dedup_key = ?", (dedup_key,)
            ).fetchone()

            req_skills = job.get("required_technical_skills") or job.get("required_skills") or []
            if isinstance(req_skills, str):
                req_skills = [s.strip() for s in req_skills.split(",") if s.strip()]

            match_details = job.get("match_details") or {}
            score = float(job.get("compatibility_score") or 0)

            if existing is not None:
                duplicates += 1
                job_id = int(existing["id"])
                conn.execute(
                    """
                    UPDATE jobs SET
                        job_description = ?,
                        required_skills_json = ?,
                        eligibility_criteria = ?,
                        experience_requirements = ?,
                        internship_duration = ?,
                        stipend_or_salary = ?,
                        application_deadline = ?,
                        application_url = COALESCE(NULLIF(?, ''), application_url),
                        job_type = ?,
                        compatibility_score = ?,
                        match_details_json = ?,
                        tinyfish_run_id = COALESCE(NULLIF(?, ''), tinyfish_run_id),
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        job.get("job_description") or "Not specified",
                        json.dumps(req_skills),
                        job.get("eligibility_criteria") or "Not specified",
                        job.get("experience_requirements") or "Not specified",
                        job.get("internship_duration") or "Not specified",
                        job.get("stipend_or_salary") or "Not specified",
                        job.get("application_deadline") or "Not specified",
                        app_url,
                        job.get("job_type") or "Not specified",
                        score,
                        json.dumps(match_details),
                        run_id,
                        now,
                        job_id,
                    ),
                )
                saved_ids.append(job_id)
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO jobs (
                        dedup_key, portal_url, job_title, company_name, location,
                        job_description, required_skills_json, eligibility_criteria,
                        experience_requirements, internship_duration, stipend_or_salary,
                        application_deadline, application_url, job_type,
                        compatibility_score, match_details_json, tinyfish_run_id,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dedup_key,
                        portal_url,
                        title,
                        company,
                        location,
                        job.get("job_description") or "Not specified",
                        json.dumps(req_skills),
                        job.get("eligibility_criteria") or "Not specified",
                        job.get("experience_requirements") or "Not specified",
                        job.get("internship_duration") or "Not specified",
                        job.get("stipend_or_salary") or "Not specified",
                        job.get("application_deadline") or "Not specified",
                        app_url,
                        job.get("job_type") or "Not specified",
                        score,
                        json.dumps(match_details),
                        run_id,
                        now,
                        now,
                    ),
                )
                inserted += 1
                if cursor.lastrowid is not None:
                    saved_ids.append(int(cursor.lastrowid))

    return inserted, duplicates, saved_ids


def _row_to_job(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "dedup_key": row["dedup_key"],
        "portal_url": row["portal_url"] or "",
        "job_title": row["job_title"],
        "company_name": row["company_name"],
        "location": row["location"] or "Not specified",
        "job_description": row["job_description"] or "Not specified",
        "required_technical_skills": _safe_json_loads(row["required_skills_json"], []),
        "eligibility_criteria": row["eligibility_criteria"] or "Not specified",
        "experience_requirements": row["experience_requirements"] or "Not specified",
        "internship_duration": row["internship_duration"] or "Not specified",
        "stipend_or_salary": row["stipend_or_salary"] or "Not specified",
        "application_deadline": row["application_deadline"] or "Not specified",
        "application_url": row["application_url"] or "",
        "job_type": row["job_type"] or "Not specified",
        "compatibility_score": float(row["compatibility_score"] or 0),
        "match_details": _safe_json_loads(row["match_details_json"], {}),
        "tinyfish_run_id": row["tinyfish_run_id"] or "",
        "created_at": row["created_at"] or "",
        "updated_at": row["updated_at"] or "",
    }


def get_all_jobs(db_path: Path = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Fetch all discovered jobs sorted by compatibility score desc, then newest."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY compatibility_score DESC, id DESC"
        ).fetchall()
    return [_row_to_job(r) for r in rows]


def get_job_by_id(job_id: int, db_path: Path = DEFAULT_DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetch a single job by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return _row_to_job(row) if row else None


def update_job_match_scores(
    updates: List[Tuple[int, float, Dict[str, Any]]],
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Batch-update compatibility scores and match details after resume updates."""
    now = _utc_now()
    with get_connection(db_path) as conn:
        for job_id, score, details in updates:
            conn.execute(
                """
                UPDATE jobs
                SET compatibility_score = ?, match_details_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (float(score), json.dumps(details), now, job_id),
            )


def delete_job(job_id: int, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Delete a job listing and any associated application record."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))


def upsert_application(
    job_id: int,
    status: str = "Saved",
    cover_letter: Optional[str] = None,
    notes: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Create or update an application record for a job. Never auto-submits externally."""
    if status not in APPLICATION_STATUSES:
        raise DatabaseError(f"Invalid application status: {status}")
    now = _utc_now()
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM applications WHERE job_id = ?", (job_id,)
        ).fetchone()
        if existing is None:
            conn.execute(
                """
                INSERT INTO applications (job_id, status, cover_letter, notes, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job_id, status, cover_letter or "", notes or "", now, now),
            )
        else:
            new_cover = existing["cover_letter"] if cover_letter is None else cover_letter
            new_notes = existing["notes"] if notes is None else notes
            conn.execute(
                """
                UPDATE applications
                SET status = ?, cover_letter = ?, notes = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (status, new_cover, new_notes, now, job_id),
            )


def get_applications(db_path: Path = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Fetch all tracked applications joined with their job details."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                a.id AS application_id,
                a.job_id,
                a.status,
                a.cover_letter,
                a.notes,
                a.created_at AS tracked_at,
                a.updated_at AS status_updated_at,
                j.job_title,
                j.company_name,
                j.location,
                j.stipend_or_salary,
                j.application_deadline,
                j.application_url,
                j.compatibility_score,
                j.job_type
            FROM applications a
            JOIN jobs j ON j.id = a.job_id
            ORDER BY a.updated_at DESC, a.id DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def delete_application(application_id: int, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Remove an application from the tracker."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM applications WHERE id = ?", (application_id,))


def log_search_run(
    portal_url: str,
    preferred_role: str,
    run_id: str,
    status: str,
    jobs_found: int = 0,
    duplicates_skipped: int = 0,
    error_message: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Record each TinyFish search execution in search_history."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO search_history (
                portal_url, preferred_role, run_id, status,
                jobs_found, duplicates_skipped, error_message, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                portal_url,
                preferred_role,
                run_id,
                status,
                jobs_found,
                duplicates_skipped,
                error_message,
                _utc_now(),
            ),
        )


def get_search_history(limit: int = 15, db_path: Path = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Return recent TinyFish search runs."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM search_history ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_dashboard_metrics(db_path: Path = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Compute top-level KPIs for the dashboard."""
    profile = get_profile(db_path)
    jobs = get_all_jobs(db_path)
    apps = get_applications(db_path)

    resume_uploaded = bool(profile and (profile.get("raw_text") or profile.get("skills")))
    jobs_count = len(jobs)
    high_matches = sum(1 for j in jobs if j["compatibility_score"] >= 70)
    apps_count = len(apps)
    avg_score = (
        round(sum(j["compatibility_score"] for j in jobs) / jobs_count, 1)
        if jobs_count > 0
        else 0.0
    )

    return {
        "resume_uploaded": resume_uploaded,
        "jobs_discovered": jobs_count,
        "high_match_opportunities": high_matches,
        "applications_tracked": apps_count,
        "average_compatibility_score": avg_score,
    }


def clear_all_jobs_and_applications(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Clear discovered jobs and tracked applications (from Settings)."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM applications;")
        conn.execute("DELETE FROM jobs;")
        conn.execute("DELETE FROM search_history;")
