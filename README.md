# ApplyPilot — AI-Powered Autonomous Job Search & Application Assistant

ApplyPilot helps students and early-career engineers discover suitable internships and jobs automatically using **TinyFish AI browser agents**, evaluate resume compatibility transparently, generate grounded cover letters, and track applications locally in SQLite.

> **Safety First:** ApplyPilot **never** submits a job application automatically and **never** bypasses CAPTCHAs, login walls, or website security controls.

---

## Features

1. **Resume Upload & Profile Editor (`My Resume`)**
   - Extracts text from PDF resumes using **PyMuPDF**.
   - Identifies skills, education, projects, experience, and contact details.
   - Allows manual review and editing before saving to SQLite.
2. **Autonomous Job Discovery (`Find Jobs`)**
   - Uses the official **TinyFish Python SDK** (`tinyfish`) to visit a configurable job portal URL, search for your preferred role/location, open relevant listings, and extract structured JSON.
   - Streams live progress events and handles blocked pages, CAPTCHAs, login walls, timeouts, and empty results gracefully.
3. **Transparent Compatibility Scoring (`Job Matches`)**
   - **Technical Skills (40 pts)** + **Education (20 pts)** + **Experience (20 pts)** + **Role Relevance (20 pts)** = **100 pts**.
   - Displays matching skills, missing skills, score reasons, and explicitly separates verified eligibility from unavailable job fields.
   - Filters by location, role/keyword, job type, and minimum score, with SQLite duplicate detection.
4. **Grounded Cover Letter Generator (`Cover Letter Generator`)**
   - Generates tailored, editable, downloadable cover letters strictly grounded in your verified resume profile and the job posting.
5. **Application Tracker (`Application Tracker`)**
   - Tracks statuses (`Saved`, `Interested`, `Draft Prepared`, `Applied`, `Interview`, `Rejected`, `Selected`) manually in SQLite with notes, saved drafts, and CSV export.
6. **Analytics Dashboard (`Dashboard`)**
   - Displays KPIs and Plotly charts for compatibility distribution and pipeline breakdown.

---

## Project Structure

```text
ApplyPilot/
├── app.py                  # Streamlit UI & dashboard
├── tinyfish_agent.py       # Official TinyFish Python SDK integration
├── resume_parser.py        # PyMuPDF PDF extraction & profile parsing
├── job_matcher.py          # Transparent 100-point compatibility scorer
├── cover_letter.py         # Grounded cover letter generator
├── database.py             # SQLite persistence & deduplication
├── requirements.txt        # Python dependencies
├── .env                    # Local secrets (ignored by git)
├── .env.example            # Template environment file
├── .gitignore
├── README.md
└── data/
    └── applypilot.db       # Auto-created SQLite database
```

---

## Setup & Installation

### 1. Navigate to the project folder
```bash
cd ApplyPilot
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure your TinyFish API Key
1. Get your API key from [agent.tinyfish.ai/api-keys](https://agent.tinyfish.ai/api-keys).
2. Open `.env` (or copy `.env.example` to `.env`) and paste your key:
```env
TINYFISH_API_KEY=your_tinyfish_api_key_here
```
*(Optional)* Add `OPENAI_API_KEY=...` if you want optional LLM-polished cover letters; ApplyPilot works completely out of the box without any extra paid LLM key.

### 5. Run the application
```bash
streamlit run app.py
```

---

## Running Tests
```bash
pytest
```
