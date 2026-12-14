"""ApplyPilot — AI-Powered Autonomous Job Search & Application Assistant."""

from __future__ import annotations

import html
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

from cover_letter import generate_cover_letter
from database import (
    APPLICATION_STATUSES,
    DEFAULT_DB_PATH,
    DatabaseError,
    clear_all_jobs_and_applications,
    delete_application,
    delete_job,
    get_all_jobs,
    get_applications,
    get_dashboard_metrics,
    get_preferences,
    get_profile,
    get_search_history,
    init_db,
    log_search_run,
    save_preferences,
    save_profile,
    update_job_match_scores,
    upsert_application,
    upsert_jobs,
)
from job_matcher import calculate_job_match
from resume_parser import ResumeParseError, optional_llm_refine_resume, parse_resume_pdf
from tinyfish_agent import (
    get_api_key_status,
    is_api_key_configured,
    run_job_search,
    validate_portal_url,
)

NAV_ITEMS = [
    "Dashboard",
    "My Resume",
    "Find Jobs",
    "Job Matches",
    "Cover Letter Generator",
    "Application Tracker",
    "Settings",
]

PORTAL_PRESETS = {
    "Custom URL": "",
    "Internshala (Internships)": "https://internshala.com/internships/",
    "RemoteOK (Remote Tech Jobs)": "https://remoteok.com/",
    "We Work Remotely": "https://weworkremotely.com/",
    "Y Combinator Work at a Startup": "https://www.workatastartup.com/jobs",
}


def inject_custom_theme() -> None:
    """Apply dark navy, purple, and blue dashboard styling."""
    st.markdown(
        """
        <style>
        /* Main App & Sidebar Background */
        .stApp {
            background: linear-gradient(180deg, #070B16 0%, #0B1120 100%);
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] {
            background-color: #090E1C;
            border-right: 1px solid #1E293B;
        }
        /* Typography */
        h1, h2, h3, h4 {
            color: #F8FAFC !important;
            letter-spacing: -0.015em;
        }
        p, li, label, .stMarkdown {
            color: #CBD5E1;
        }
        /* Hero Banner */
        .ap-hero {
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.22) 0%, rgba(37, 99, 235, 0.22) 100%);
            border: 1px solid rgba(139, 92, 246, 0.35);
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 30px rgba(2, 6, 23, 0.45);
        }
        .ap-hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0 0 0.35rem 0;
        }
        .ap-hero-sub {
            color: #CBD5E1;
            font-size: 0.96rem;
            margin: 0;
        }
        /* KPI Metric Cards */
        .ap-kpi {
            background: #111827;
            border: 1px solid #1E293B;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 6px 20px rgba(2, 6, 23, 0.35);
            height: 100%;
        }
        .ap-kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
            margin-bottom: 0.35rem;
        }
        .ap-kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .ap-kpi-accent {
            color: #A78BFA;
        }
        /* Job / Info Cards */
        .ap-card {
            background: #10172A;
            border: 1px solid #1E293B;
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
        }
        .ap-card-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .ap-job-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
        }
        .ap-job-meta {
            color: #94A3B8;
            font-size: 0.9rem;
            margin-top: 0.25rem;
        }
        /* Badges & Skill Pills */
        .ap-score-badge {
            display: inline-block;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.85rem;
        }
        .ap-score-high {
            background: rgba(16, 185, 129, 0.16);
            color: #34D399;
            border: 1px solid rgba(52, 211, 153, 0.4);
        }
        .ap-score-mid {
            background: rgba(59, 130, 246, 0.18);
            color: #60A5FA;
            border: 1px solid rgba(96, 165, 250, 0.4);
        }
        .ap-score-low {
            background: rgba(245, 158, 11, 0.16);
            color: #FBBF24;
            border: 1px solid rgba(251, 191, 36, 0.4);
        }
        .ap-pill {
            display: inline-block;
            background: rgba(124, 58, 237, 0.16);
            border: 1px solid rgba(139, 92, 246, 0.35);
            color: #DDD6FE;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }
        .ap-pill-missing {
            background: rgba(239, 68, 68, 0.12);
            border: 1px solid rgba(248, 113, 113, 0.3);
            color: #FCA5A5;
        }
        .ap-pill-muted {
            background: rgba(148, 163, 184, 0.12);
            border: 1px solid rgba(148, 163, 184, 0.25);
            color: #CBD5E1;
        }
        /* Primary Buttons */
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #7C3AED 0%, #3B82F6 100%);
            border: none;
            color: #FFFFFF;
            border-radius: 10px;
            font-weight: 600;
        }
        .stButton > button {
            border-radius: 10px;
            border: 1px solid #2D3B55;
            background-color: #131C31;
            color: #E2E8F0;
        }
        .stButton > button:hover {
            border-color: #7C3AED;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _esc(text: Any) -> str:
    return html.escape(str(text or ""))


def _score_badge_class(score: float) -> str:
    if score >= 70:
        return "ap-score-high"
    if score >= 45:
        return "ap-score-mid"
    return "ap-score-low"


def _navigate_to(page_name: str) -> None:
    st.session_state["nav_page"] = page_name
    st.rerun()


def _recalculate_all_job_scores() -> int:
    """Recompute match scores for all stored jobs using current profile & preferences."""
    profile = get_profile()
    prefs = get_preferences()
    jobs = get_all_jobs()
    if not jobs:
        return 0
    updates = []
    for job in jobs:
        result = calculate_job_match(job, profile, prefs)
        updates.append((job["id"], result["overall_score"], result))
    update_job_match_scores(updates)
    return len(updates)


def render_sidebar() -> str:
    """Render sidebar navigation and safety/API status summary."""
    with st.sidebar:
        st.markdown("## ✈️ ApplyPilot")
        st.caption("AI Job Discovery & Application Copilot")
        st.divider()

        if "nav_page" not in st.session_state:
            st.session_state["nav_page"] = "Dashboard"

        selected = st.radio(
            "Navigation",
            NAV_ITEMS,
            index=NAV_ITEMS.index(st.session_state["nav_page"]),
            label_visibility="collapsed",
        )
        if selected != st.session_state["nav_page"]:
            st.session_state["nav_page"] = selected

        st.divider()
        key_ok = is_api_key_configured()
        if key_ok:
            st.success("TinyFish API: Ready", icon="✅")
        else:
            st.warning("TinyFish API: Missing Key", icon="⚠️")

        st.caption("Safety Rule: ApplyPilot never submits applications automatically.")
    return st.session_state["nav_page"]


def render_dashboard() -> None:
    metrics = get_dashboard_metrics()
    profile = get_profile()
    jobs = get_all_jobs()
    apps = get_applications()

    user_greeting = (
        f"Welcome back, {_esc(profile['full_name'])}"
        if profile and profile.get("full_name")
        else "Welcome to ApplyPilot"
    )
    st.markdown(
        f"""
        <div class="ap-hero">
            <div class="ap-hero-title">{user_greeting}</div>
            <p class="ap-hero-sub">
                Discover real internships and jobs autonomously with TinyFish browser agents,
                verify compatibility transparently against your resume, prepare grounded cover letters,
                and stay in full control of every submission.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    kpis = [
        ("Resume Status", "Uploaded" if metrics["resume_uploaded"] else "Not Uploaded"),
        ("Jobs Discovered", str(metrics["jobs_discovered"])),
        ("High Matches (≥70%)", str(metrics["high_match_opportunities"])),
        ("Applications Tracked", str(metrics["applications_tracked"])),
        ("Avg Match Score", f"{metrics['average_compatibility_score']}/100"),
    ]
    for col, (label, val) in zip([c1, c2, c3, c4, c5], kpis):
        with col:
            st.markdown(
                f"""
                <div class="ap-kpi">
                    <div class="ap-kpi-label">{_esc(label)}</div>
                    <div class="ap-kpi-value">{_esc(val)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        if st.button("📄 Upload / Edit Resume", use_container_width=True):
            _navigate_to("My Resume")
    with q2:
        if st.button("🔎 Find Jobs (TinyFish)", type="primary", use_container_width=True):
            _navigate_to("Find Jobs")
    with q3:
        if st.button("🎯 View Job Matches", use_container_width=True):
            _navigate_to("Job Matches")
    with q4:
        if st.button("📋 Application Tracker", use_container_width=True):
            _navigate_to("Application Tracker")

    st.divider()
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Compatibility Score Distribution")
        if jobs:
            df_jobs = pd.DataFrame(
                [{"Job": f"{j['job_title']} ({j['company_name']})", "Score": j["compatibility_score"]} for j in jobs]
            )
            fig = px.histogram(
                df_jobs,
                x="Score",
                nbins=10,
                range_x=[0, 100],
                color_discrete_sequence=["#7C3AED"],
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.6)",
                font_color="#CBD5E1",
                xaxis_title="Compatibility Score (0-100)",
                yaxis_title="Number of Jobs",
                margin=dict(l=10, r=10, t=15, b=10),
                height=290,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No jobs discovered yet. Go to **Find Jobs** to launch a TinyFish search.")

    with chart_col2:
        st.subheader("Application Pipeline")
        if apps:
            status_counts = (
                pd.DataFrame(apps)["status"]
                .value_counts()
                .reindex(APPLICATION_STATUSES, fill_value=0)
                .reset_index()
            )
            status_counts.columns = ["Status", "Count"]
            fig2 = px.bar(
                status_counts,
                x="Status",
                y="Count",
                color_discrete_sequence=["#3B82F6"],
            )
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.6)",
                font_color="#CBD5E1",
                xaxis_title="",
                yaxis_title="Applications",
                margin=dict(l=10, r=10, t=15, b=10),
                height=290,
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No tracked applications yet. Save interesting jobs from **Job Matches**.")

    if jobs:
        st.subheader("Top Recommended Opportunities")
        for job in jobs[:3]:
            badge_cls = _score_badge_class(job["compatibility_score"])
            st.markdown(
                f"""
                <div class="ap-card">
                    <div class="ap-card-header">
                        <div>
                            <div class="ap-job-title">{_esc(job['job_title'])}</div>
                            <div class="ap-job-meta">{_esc(job['company_name'])} • {_esc(job['location'])} • {_esc(job['stipend_or_salary'])}</div>
                        </div>
                        <span class="ap-score-badge {badge_cls}">{job['compatibility_score']:.0f}/100 Match</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_my_resume() -> None:
    st.title("📄 My Resume & Candidate Profile")
    st.caption("Upload a PDF resume to extract your details, then verify and edit them below.")

    existing = get_profile() or {
        "full_name": "",
        "email": "",
        "phone": "",
        "location": "",
        "skills": [],
        "education": [],
        "projects": [],
        "experience": [],
        "raw_text": "",
        "source_filename": "",
    }

    uploaded_file = st.file_uploader("Upload Resume (PDF only)", type=["pdf"])
    col_parse, col_llm = st.columns([1, 1])

    if uploaded_file is not None:
        with col_parse:
            if st.button("Extract Resume Details", type="primary", use_container_width=True):
                try:
                    parsed = parse_resume_pdf(uploaded_file.getvalue(), uploaded_file.name)
                    st.session_state["draft_profile"] = parsed
                    save_profile(parsed)
                    updated_jobs = _recalculate_all_job_scores()
                    st.success(
                        f"Extracted profile from '{uploaded_file.name}'! "
                        + (f"Recalculated {updated_jobs} job match scores." if updated_jobs else "")
                    )
                except ResumeParseError as exc:
                    st.error(str(exc))
                except DatabaseError as exc:
                    st.error(f"Database error: {exc}")

        with col_llm:
            import os

            has_openai = bool((os.getenv("OPENAI_API_KEY") or "").strip())
            if st.button(
                "Optional: AI Refine Extraction",
                disabled=not has_openai,
                use_container_width=True,
                help="Uses optional OPENAI_API_KEY from .env if configured.",
            ):
                current_text = (st.session_state.get("draft_profile") or existing).get("raw_text") or ""
                if not current_text:
                    st.warning("Extract text from your PDF first.")
                else:
                    refined = optional_llm_refine_resume(current_text)
                    if refined:
                        refined["raw_text"] = current_text
                        refined["source_filename"] = uploaded_file.name
                        st.session_state["draft_profile"] = refined
                        save_profile(refined)
                        st.success("Refined profile details using OpenAI.")
                    else:
                        st.warning("Optional LLM refinement unavailable or failed; keeping local extraction.")

    active_profile = st.session_state.get("draft_profile") or existing

    st.divider()
    st.subheader("Verify & Edit Profile Details")

    with st.form("profile_edit_form"):
        c1, c2 = st.columns(2)
        with c1:
            full_name = st.text_input("Full Name", value=active_profile.get("full_name", ""))
            email = st.text_input("Email", value=active_profile.get("email", ""))
        with c2:
            phone = st.text_input("Phone", value=active_profile.get("phone", ""))
            location = st.text_input("Current City / Location", value=active_profile.get("location", ""))

        skills_text = st.text_area(
            "Technical Skills (comma-separated)",
            value=", ".join(active_profile.get("skills") or []),
            height=90,
        )
        education_text = st.text_area(
            "Education (one entry per line)",
            value="\n".join(active_profile.get("education") or []),
            height=90,
        )
        projects_text = st.text_area(
            "Projects (one entry per line)",
            value="\n".join(active_profile.get("projects") or []),
            height=120,
        )
        experience_text = st.text_area(
            "Experience / Internships (one entry per line)",
            value="\n".join(active_profile.get("experience") or []),
            height=110,
        )

        submitted = st.form_submit_button("Save Profile & Update Job Scores", type="primary")
        if submitted:
            updated = {
                "full_name": full_name.strip(),
                "email": email.strip(),
                "phone": phone.strip(),
                "location": location.strip(),
                "skills": [s.strip() for s in skills_text.split(",") if s.strip()],
                "education": [e.strip() for e in education_text.splitlines() if e.strip()],
                "projects": [p.strip() for p in projects_text.splitlines() if p.strip()],
                "experience": [x.strip() for x in experience_text.splitlines() if x.strip()],
                "raw_text": active_profile.get("raw_text", ""),
                "source_filename": active_profile.get("source_filename", ""),
            }
            try:
                save_profile(updated)
                st.session_state["draft_profile"] = updated
                count = _recalculate_all_job_scores()
                st.success(
                    "Profile saved to SQLite!"
                    + (f" Updated compatibility scores for {count} stored job(s)." if count else "")
                )
            except DatabaseError as exc:
                st.error(f"Could not save profile: {exc}")

    if active_profile.get("raw_text"):
        with st.expander("View Raw Extracted Resume Text"):
            st.text(active_profile["raw_text"])


def render_find_jobs() -> None:
    st.title("🔎 Find Jobs with TinyFish Autonomous Agent")
    st.caption(
        "Configure your job preferences and target portal URL. TinyFish will browse the portal, "
        "inspect job descriptions, and return structured listings without submitting anything."
    )

    if not is_api_key_configured():
        st.error(
            "TinyFish API key is missing. Add `TINYFISH_API_KEY=your_key_here` to `ApplyPilot/.env` "
            "and reload the app. ApplyPilot never substitutes fake data when the API key is missing."
        )

    profile = get_profile()
    prefs = get_preferences()

    default_skills = prefs.get("skills") or (profile.get("skills") if profile else []) or []

    st.subheader("1. Job Preferences")
    with st.form("job_preferences_form"):
        c1, c2 = st.columns(2)
        with c1:
            preferred_role = st.text_input(
                "Preferred Job Role",
                value=prefs.get("preferred_role") or "Python Developer Intern",
                placeholder="e.g., Backend Developer Intern, Data Analyst",
            )
            preferred_location = st.text_input(
                "Preferred Location",
                value=prefs.get("preferred_location") or "Remote / Bengaluru",
                placeholder="e.g., Bengaluru, Hyderabad, Remote",
            )
            job_type_opts = ["Internship", "Full-time", "Both"]
            cur_type = prefs.get("job_type") or "Internship"
            job_type = st.selectbox(
                "Internship or Full-time Preference",
                job_type_opts,
                index=job_type_opts.index(cur_type) if cur_type in job_type_opts else 0,
            )
        with c2:
            exp_opts = ["Student / Fresher", "0-1 years", "1-3 years", "3+ years"]
            cur_exp = prefs.get("experience_level") or "Student / Fresher"
            experience_level = st.selectbox(
                "Experience Level",
                exp_opts,
                index=exp_opts.index(cur_exp) if cur_exp in exp_opts else 0,
            )
            min_compensation = st.text_input(
                "Minimum Stipend or Salary (optional)",
                value=prefs.get("min_compensation") or "",
                placeholder="e.g., ₹15,000/month or 6 LPA",
            )
            skills_str = st.text_input(
                "Technical Skills for Search",
                value=", ".join(default_skills),
                placeholder="Python, SQL, FastAPI, React",
            )

        preset_choice = st.selectbox("Job Portal Preset (or select Custom URL)", list(PORTAL_PRESETS.keys()))
        preset_url = PORTAL_PRESETS[preset_choice]
        portal_url = st.text_input(
            "Target Job Portal URL (one portal per search task)",
            value=preset_url or prefs.get("portal_url") or "https://internshala.com/internships/",
            help="Must start with http:// or https://",
        )

        save_prefs_btn = st.form_submit_button("Save Preferences")
        current_prefs = {
            "preferred_role": preferred_role.strip(),
            "preferred_location": preferred_location.strip(),
            "skills": [s.strip() for s in skills_str.split(",") if s.strip()],
            "experience_level": experience_level,
            "job_type": job_type,
            "min_compensation": min_compensation.strip(),
            "portal_url": portal_url.strip(),
        }
        if save_prefs_btn:
            save_preferences(current_prefs)
            st.success("Job preferences saved!")

    st.divider()
    st.subheader("2. Launch TinyFish Browser Agent")

    o1, o2, o3 = st.columns(3)
    with o1:
        max_jobs = st.slider("Max listings to inspect", min_value=2, max_value=10, value=5)
    with o2:
        exec_mode = st.selectbox(
            "Execution Mode",
            ["Live Streaming (SSE)", "Async Queue + Poll"],
            help="Live Streaming shows real-time browser actions; Async Queue polls run status.",
        )
    with o3:
        browser_profile = st.selectbox(
            "Browser Profile",
            ["lite", "stealth"],
            help="Use 'stealth' if a portal blocks standard browsers.",
        )

    if not profile:
        st.info("Tip: Upload your resume in **My Resume** first for more accurate compatibility scores.")

    run_clicked = st.button(
        "🚀 Find Jobs with TinyFish",
        type="primary",
        disabled=not is_api_key_configured(),
    )

    if run_clicked:
        # Persist latest preferences before searching
        save_preferences(current_prefs)
        ok_url, url_msg = validate_portal_url(current_prefs["portal_url"])
        if not ok_url:
            st.error(url_msg)
            return

        stream_url_placeholder = st.empty()
        progress_lines: List[str] = []

        with st.status("TinyFish agent is browsing the portal...", expanded=True) as status_box:
            log_area = st.empty()

            def on_progress(msg: str) -> None:
                progress_lines.append(f"• {msg}")
                log_area.markdown("\n".join(progress_lines[-12:]))

            def on_stream_url(s_url: str) -> None:
                stream_url_placeholder.info(f"Live browser stream available: [Watch Agent Live]({s_url})")

            result = run_job_search(
                portal_url=url_msg,
                preferences=current_prefs,
                max_jobs=max_jobs,
                browser_profile=browser_profile,
                use_async_polling=(exec_mode == "Async Queue + Poll"),
                progress_callback=on_progress,
                streaming_url_callback=on_stream_url,
            )

            if not result.success:
                status_box.update(label="Search unsuccessful", state="error")
                log_search_run(
                    portal_url=url_msg,
                    preferred_role=current_prefs["preferred_role"],
                    run_id=result.run_id,
                    status=result.blocked_reason or "failed",
                    jobs_found=0,
                    duplicates_skipped=0,
                    error_message=result.error_message,
                )
                st.error(result.error_message or "TinyFish search did not complete successfully.")
            elif not result.jobs:
                status_box.update(label="Search finished with 0 results", state="complete")
                log_search_run(
                    portal_url=url_msg,
                    preferred_role=current_prefs["preferred_role"],
                    run_id=result.run_id,
                    status=result.blocked_reason or "empty_results",
                    jobs_found=0,
                    duplicates_skipped=0,
                    error_message=result.status_message,
                )
                st.warning(
                    f"No matching job listings were returned from the portal. "
                    f"{result.status_message}".strip()
                )
            else:
                scored_jobs: List[Dict[str, Any]] = []
                for job in result.jobs:
                    match = calculate_job_match(job, profile, current_prefs)
                    job_copy = dict(job)
                    job_copy["compatibility_score"] = match["overall_score"]
                    job_copy["match_details"] = match
                    scored_jobs.append(job_copy)

                inserted, dupes, _ = upsert_jobs(
                    scored_jobs, portal_url=url_msg, run_id=result.run_id
                )
                log_search_run(
                    portal_url=url_msg,
                    preferred_role=current_prefs["preferred_role"],
                    run_id=result.run_id,
                    status="completed",
                    jobs_found=inserted,
                    duplicates_skipped=dupes,
                    error_message="",
                )
                status_box.update(
                    label=f"Extracted {len(scored_jobs)} job(s) ({inserted} new, {dupes} updated)",
                    state="complete",
                )
                st.success(
                    f"TinyFish extracted {len(scored_jobs)} real listing(s): "
                    f"{inserted} newly saved, {dupes} duplicate(s) updated."
                )
                for j in scored_jobs:
                    st.markdown(
                        f"- **{j['job_title']}** at *{j['company_name']}* ({j['location']}) — "
                        f"Match Score: **{j['compatibility_score']:.0f}/100**"
                    )

    st.divider()
    st.subheader("Recent Search History")
    history = get_search_history(limit=10)
    if history:
        df_hist = pd.DataFrame(history)[
            ["created_at", "preferred_role", "portal_url", "status", "jobs_found", "duplicates_skipped", "error_message"]
        ]
        df_hist.columns = ["Timestamp", "Role", "Portal URL", "Status", "New Jobs", "Duplicates", "Details"]
        st.dataframe(df_hist, use_container_width=True, hide_index=True)
    else:
        st.caption("No TinyFish search runs recorded yet.")


def render_job_matches() -> None:
    st.title("🎯 Job Matches & Compatibility Analysis")
    jobs = get_all_jobs()

    if not jobs:
        st.info("No jobs in your database yet. Run a search in **Find Jobs** to discover opportunities.")
        return

    # Filters
    f1, f2, f3, f4 = st.columns([2, 1.5, 1.2, 1.3])
    with f1:
        role_filter = st.text_input("Filter by Role / Company / Skill", placeholder="e.g., Python, Backend, Acme")
    with f2:
        locations = sorted({j["location"] for j in jobs if j.get("location")})
        loc_filter = st.multiselect("Filter by Location", locations)
    with f3:
        types = sorted({j["job_type"] for j in jobs if j.get("job_type")})
        type_filter = st.multiselect("Job Type", types)
    with f4:
        min_score = st.slider("Min Score", 0, 100, 0, step=5)

    filtered = []
    q = role_filter.strip().lower()
    for j in jobs:
        if j["compatibility_score"] < min_score:
            continue
        if loc_filter and j["location"] not in loc_filter:
            continue
        if type_filter and j["job_type"] not in type_filter:
            continue
        if q:
            haystack = " ".join(
                [
                    j["job_title"],
                    j["company_name"],
                    j["job_description"],
                    " ".join(j.get("required_technical_skills") or []),
                ]
            ).lower()
            if q not in haystack:
                continue
        filtered.append(j)

    st.caption(f"Showing {len(filtered)} of {len(jobs)} discovered opportunities.")

    for job in filtered:
        details = job.get("match_details") or {}
        breakdown = details.get("breakdown") or {}
        matching_skills = details.get("matching_skills") or []
        missing_skills = details.get("missing_skills") or []
        eligibility_status = details.get("eligibility_status") or "Not evaluated"
        unavailable_fields = details.get("unavailable_fields") or []
        reasons = details.get("reasons") or []

        badge_cls = _score_badge_class(job["compatibility_score"])
        skills_html = "".join(
            f'<span class="ap-pill">{_esc(s)}</span>'
            for s in (job.get("required_technical_skills") or [])[:12]
        )
        if not skills_html:
            skills_html = '<span class="ap-pill ap-pill-muted">Required skills not listed</span>'

        st.markdown(
            f"""
            <div class="ap-card">
                <div class="ap-card-header">
                    <div>
                        <div class="ap-job-title">{_esc(job['job_title'])}</div>
                        <div class="ap-job-meta">
                            <strong>{_esc(job['company_name'])}</strong> &nbsp;•&nbsp;
                            📍 {_esc(job['location'])} &nbsp;•&nbsp;
                            💰 {_esc(job['stipend_or_salary'])} &nbsp;•&nbsp;
                            ⏳ Deadline: {_esc(job['application_deadline'])}
                        </div>
                    </div>
                    <span class="ap-score-badge {badge_cls}">{job['compatibility_score']:.0f} / 100</span>
                </div>
                <div style="margin-top: 0.7rem;">{skills_html}</div>
                <div class="ap-job-meta" style="margin-top: 0.55rem;">
                    Eligibility: <strong>{_esc(eligibility_status)}</strong> &nbsp;|&nbsp;
                    Type: {_esc(job['job_type'])} &nbsp;|&nbsp;
                    Duration: {_esc(job['internship_duration'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander(f"Inspect Compatibility Breakdown & Details — {job['job_title']}"):
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Technical Skills", f"{breakdown.get('technical_skills', 0)}/40")
            b2.metric("Education", f"{breakdown.get('education', 0)}/20")
            b3.metric("Experience", f"{breakdown.get('experience', 0)}/20")
            b4.metric("Role Relevance", f"{breakdown.get('role_relevance', 0)}/20")

            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.markdown("**Matching Skills**")
                if matching_skills:
                    st.write(", ".join(matching_skills))
                else:
                    st.caption("None matched directly.")
            with col_m2:
                st.markdown("**Missing Skills**")
                if missing_skills:
                    st.write(", ".join(missing_skills))
                else:
                    st.caption("None identified.")

            if reasons:
                st.markdown("**Score Reasons**")
                for r in reasons:
                    st.markdown(f"- {r}")

            if unavailable_fields:
                st.warning(
                    "Unavailable in portal listing (not fabricated): "
                    + ", ".join(unavailable_fields)
                )

            st.markdown(f"**Eligibility Criteria:** {job['eligibility_criteria']}")
            st.markdown(f"**Experience Requirements:** {job['experience_requirements']}")
            st.markdown("**Job Description:**")
            st.write(job["job_description"])

        a1, a2, a3, a4 = st.columns([1.4, 1.4, 1.2, 0.8])
        with a1:
            if job.get("application_url"):
                st.link_button("🔗 Original Application Link", job["application_url"], use_container_width=True)
        with a2:
            if st.button("✍️ Generate Cover Letter", key=f"cov_{job['id']}", use_container_width=True):
                st.session_state["selected_cover_job_id"] = job["id"]
                _navigate_to("Cover Letter Generator")
        with a3:
            if st.button("📌 Save to Tracker", key=f"save_{job['id']}", type="primary", use_container_width=True):
                upsert_application(job["id"], status="Saved")
                st.success(f"Saved '{job['job_title']}' to Application Tracker.")
        with a4:
            if st.button("🗑️", key=f"del_{job['id']}", help="Delete listing"):
                delete_job(job["id"])
                st.rerun()

        st.write("")


def render_cover_letter_generator() -> None:
    st.title("✍️ AI Cover Letter Generator")
    st.caption(
        "Generates a customized, editable cover letter strictly grounded in your verified resume "
        "and the extracted job posting—never inventing qualifications."
    )

    jobs = get_all_jobs()
    profile = get_profile()

    if not jobs:
        st.info("No discovered jobs available yet. Search for jobs in **Find Jobs** first.")
        return

    job_options = {
        j["id"]: f"{j['job_title']} — {j['company_name']} ({j['compatibility_score']:.0f}/100)"
        for j in jobs
    }
    job_ids = list(job_options.keys())
    preselected = st.session_state.get("selected_cover_job_id")
    default_idx = job_ids.index(preselected) if preselected in job_ids else 0

    selected_id = st.selectbox(
        "Select Target Opportunity",
        job_ids,
        index=default_idx,
        format_func=lambda jid: job_options[jid],
    )
    selected_job = next(j for j in jobs if j["id"] == selected_id)

    c1, c2 = st.columns([1.5, 1.5])
    with c1:
        tone = st.selectbox(
            "Tone",
            ["Professional & Concise", "Enthusiastic & Student-Focused"],
        )
    with c2:
        import os

        has_openai = bool((os.getenv("OPENAI_API_KEY") or "").strip())
        use_llm = st.checkbox(
            "Use optional OpenAI polish (if configured)",
            value=False,
            disabled=not has_openai,
        )

    draft_key = f"cover_draft_{selected_id}"
    if st.button("Generate Cover Letter", type="primary") or draft_key not in st.session_state:
        res = generate_cover_letter(
            profile=profile,
            job=selected_job,
            tone=tone,
            use_optional_llm=use_llm,
        )
        st.session_state[draft_key] = res["text"]
        if res["warning"]:
            st.warning(res["warning"])

    edited_letter = st.text_area(
        "Editable Cover Letter",
        value=st.session_state.get(draft_key, ""),
        height=380,
        key=f"textarea_{selected_id}",
    )
    st.session_state[draft_key] = edited_letter

    b1, b2 = st.columns(2)
    with b1:
        if st.button("💾 Save Draft to Application Tracker", type="primary", use_container_width=True):
            upsert_application(
                job_id=selected_id,
                status="Draft Prepared",
                cover_letter=edited_letter,
            )
            st.success("Saved cover letter draft and updated status to 'Draft Prepared'.")
    with b2:
        safe_company = "".join(c if c.isalnum() else "_" for c in selected_job["company_name"]).strip("_")
        st.download_button(
            "⬇️ Download Cover Letter (.txt)",
            data=edited_letter,
            file_name=f"Cover_Letter_{safe_company or 'ApplyPilot'}.txt",
            mime="text/plain",
            use_container_width=True,
        )


def render_application_tracker() -> None:
    st.title("📋 Application Tracker")
    st.caption(
        "Organize your applications manually. ApplyPilot never marks an application as submitted automatically."
    )

    apps = get_applications()
    if not apps:
        st.info("No applications tracked yet. Save opportunities from **Job Matches** or **Cover Letter Generator**.")
        return

    df_apps = pd.DataFrame(apps)
    status_filter = st.selectbox("Filter by Status", ["All"] + APPLICATION_STATUSES)

    filtered_apps = apps if status_filter == "All" else [a for a in apps if a["status"] == status_filter]

    export_df = df_apps[
        ["job_title", "company_name", "location", "stipend_or_salary", "compatibility_score", "status", "application_deadline", "application_url", "notes", "status_updated_at"]
    ]
    st.download_button(
        "⬇️ Export Tracker as CSV",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="applypilot_applications.csv",
        mime="text/csv",
    )

    st.divider()
    for app in filtered_apps:
        badge_cls = _score_badge_class(float(app["compatibility_score"] or 0))
        st.markdown(
            f"""
            <div class="ap-card">
                <div class="ap-card-header">
                    <div>
                        <div class="ap-job-title">{_esc(app['job_title'])}</div>
                        <div class="ap-job-meta">
                            <strong>{_esc(app['company_name'])}</strong> • {_esc(app['location'])} •
                            {_esc(app['stipend_or_salary'])} • Updated: {_esc(app['status_updated_at'])}
                        </div>
                    </div>
                    <span class="ap-score-badge {badge_cls}">Status: {_esc(app['status'])}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c1, c2, c3 = st.columns([1.3, 2.2, 1.0])
        with c1:
            cur_idx = APPLICATION_STATUSES.index(app["status"]) if app["status"] in APPLICATION_STATUSES else 0
            new_status = st.selectbox(
                "Manual Status",
                APPLICATION_STATUSES,
                index=cur_idx,
                key=f"status_{app['application_id']}",
            )
        with c2:
            new_notes = st.text_input(
                "Notes",
                value=app.get("notes") or "",
                key=f"notes_{app['application_id']}",
                placeholder="Interview dates, contact person, follow-up reminder...",
            )
        with c3:
            st.write("")
            st.write("")
            b_upd, b_del = st.columns(2)
            with b_upd:
                if st.button("Save", key=f"upd_{app['application_id']}", type="primary", use_container_width=True):
                    upsert_application(app["job_id"], status=new_status, notes=new_notes)
                    st.success("Updated!")
                    st.rerun()
            with b_del:
                if st.button("🗑️", key=f"rm_{app['application_id']}", use_container_width=True):
                    delete_application(app["application_id"])
                    st.rerun()

        if app.get("cover_letter"):
            with st.expander("View Saved Cover Letter Draft"):
                st.text(app["cover_letter"])
        if app.get("application_url"):
            st.markdown(f"[Open Original Application Link]({app['application_url']})")

        st.write("")


def render_settings() -> None:
    st.title("⚙️ Settings & Configuration")

    st.subheader("API Configuration Status")
    st.markdown(
        "API keys are loaded exclusively from `ApplyPilot/.env` on the backend and are never "
        "displayed in the UI, logs, or source code."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.metric("TinyFish API Key", get_api_key_status())
    with c2:
        import os

        openai_status = "Configured" if (os.getenv("OPENAI_API_KEY") or "").strip() else "Not configured (Optional)"
        st.metric("OpenAI API Key (Optional)", openai_status)

    st.code(
        "# ApplyPilot/.env\nTINYFISH_API_KEY=your_tinyfish_api_key_here\nOPENAI_API_KEY=",
        language="bash",
    )

    if st.button("Refresh Environment Status"):
        get_api_key_status()
        st.rerun()

    st.divider()
    st.subheader("SQLite Storage")
    metrics = get_dashboard_metrics()
    st.write(f"**Database path:** `{DEFAULT_DB_PATH}`")
    st.write(
        f"**Stored records:** {metrics['jobs_discovered']} jobs, "
        f"{metrics['applications_tracked']} tracked applications."
    )

    confirm_clear = st.checkbox("I understand this will delete all discovered jobs, search logs, and tracked applications.")
    if st.button("Clear Jobs & Applications", disabled=not confirm_clear):
        clear_all_jobs_and_applications()
        st.success("Cleared jobs, search history, and tracked applications.")
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="ApplyPilot — AI Job Search Assistant",
        page_icon="✈️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_db()
    inject_custom_theme()

    page = render_sidebar()
    if page == "Dashboard":
        render_dashboard()
    elif page == "My Resume":
        render_my_resume()
    elif page == "Find Jobs":
        render_find_jobs()
    elif page == "Job Matches":
        render_job_matches()
    elif page == "Cover Letter Generator":
        render_cover_letter_generator()
    elif page == "Application Tracker":
        render_application_tracker()
    elif page == "Settings":
        render_settings()


if __name__ == "__main__":
    main()
