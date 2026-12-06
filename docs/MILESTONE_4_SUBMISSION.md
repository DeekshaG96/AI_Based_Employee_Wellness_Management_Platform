# MoodMentor / EquiMind — Milestone 4: Packaging, Testing & Finalization

This document maps every **Milestone 4** requirement (Slides 1–8) to verified artifacts, commands, and measured results in this repository.

---

## 1. Success Criteria & Measured Verification

| Milestone 4 Target | Measured Result | Verification Command / Evidence |
| --- | --- | --- |
| **Package installs with complete usage guide** | ✅ Installable via `pip install -e .` (`wellness-analyze` CLI + `wellness` & `wellness_api` packages) | `pyproject.toml`, `README.md`, `wellness/cli.py` |
| **500 entries in under 2 minutes** | ✅ **5.75s** for 500 entries (~86.9 entries/sec, lexical/VADER mode) | `WELLNESS_DISABLE_TRANSFORMER=1` benchmark via `wellness.pipeline.analyze_text` |
| **Automated test suite** | ✅ **50 passed, 0 failed** (44.17s) | `.venv-training\Scripts\python.exe -m pytest -q` |
| **UI syntax & compile check** | ✅ `py_compile app.py` exit code 0 | `.venv-training\Scripts\python.exe -m py_compile app.py` |

---

## 2. Final Submission Package Index (Slide 8)

| # | Deliverable | Repository Artifact |
| --- | --- | --- |
| **01** | GitHub repository + readable README | `README.md`, `pyproject.toml`, `LICENSE` |
| **02** | Setup instructions / environment variables | `.env.example`, `README.md`, `docs/NEON_SETUP.md`, `render.yaml`, `alembic.ini` |
| **03** | Architecture and API or data-contract diagrams | `README.md`, `docs/PROJECT_REPORT.md`, `wellness_api/schemas.py`, `migrations/` |
| **04** | Recorded / live full workflow demo | Follow **Section 3 (Live Demo Script)** below |
| **05** | Automated test results and benchmark summary | `tests/`, `docs/goemotions-distilbert-evaluation.json`, Section 1 above |
| **06** | Milestone review notes and limitation register | `docs/PROJECT_REPORT.md`, `docs/GOEMOTIONS_DATASET_REVIEW.md`, Section 5 below |

---

## 3. Live Demo & Review Script (Slide 6)

> **"Install in fresh environment → analyse a corpus → show UI and export a report. State input → processing → output clearly. Include one error case and recovery path."**

### Step 1 — Fresh Environment Install & CLI Verification
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m wellness.cli --download-nltk-data
```

### Step 2 — Analyse a Text & Corpus via CLI (Input → Processing → Output)
```powershell
# Single reflection (human-readable)
wellness-analyze --text "I feel grateful for my supportive team, though the deadline is stressful."

# Single reflection (machine-readable JSON)
wellness-analyze --text "I feel grateful for my supportive team, though the deadline is stressful." --json

# Corpus batch analysis from CSV
wellness-analyze --file sample_data/sample_survey.csv --json
```
- **Input**: Raw UTF-8 text or `.txt`/`.csv` corpus.
- **Processing**: URL/HTML/email sanitization (`wellness/preprocessing.py`) → negation-preserving lemmatization → VADER valence scoring + 28-label emotion classification (`wellness/pipeline.py`).
- **Output**: Typed `AnalysisReport` (`sentiment_scores`, `sentiment_label`, `dominant_emotion`, `emotion_method`, `recommendations` with `action_paths` and `is_crisis`).

### Step 3 — Error Case & Recovery Path
- **Error case**: Submit an empty string, whitespace-only file, or CSV missing a text column:
  ```powershell
  wellness-analyze --text "   "
  # Exits with code 2 and prints a clear InputValidationError message
  ```
- **Recovery path**: API returns HTTP `422 Unprocessable Entity` (never `500`), Streamlit displays a non-blocking validation prompt, and if the API/database is unreachable in local dev, the app surfaces the connection state cleanly via `/health` (`503` when DB is unavailable in production).

### Step 4 — Launch API + Streamlit UI & Export Report
```powershell
# Terminal 1: FastAPI backend
uvicorn wellness_api.main:app --port 8000

# Terminal 2: Streamlit UI
streamlit run app.py --server.port 8501
```
1. Sign up / sign in on the Auth page.
2. Submit a reflection in **Daily Reflection** → inspect VADER + emotion breakdown + recommendations.
3. Visit **Emotional Trends** → filter/search history → export CSV / JSON / report summary.

---

## 4. Review Discussion Answers (Slide 6)

### Q1: What should happen when sensitive data is deleted?
1. **User-scoped ownership check**: `DELETE /history/{entry_id}` verifies `MoodLog.user_id == user.id` (returns `404` otherwise, preventing cross-user probing).
2. **Cascading cleanup**: Deleting a `User` cascades (`ondelete="CASCADE"`) across `auth_sessions`, `mood_logs`, `recommendations`, `journal_entries`, `report_records`, and `user_feedback`, while `audit_trails` sets `user_id = NULL` so structural audit counts remain without retaining PII.
3. **Admin privacy**: `/admin/overview` enforces `k >= 5` anonymity suppression and `/database/entities` redacts user names/emails and strips raw journal text.

### Q2: What should happen when model confidence is low?
1. **Uncertainty-aware labeling**: When no supported emotion cue matches in fallback mode, the pipeline reports `unclassified` / `neutral` rather than fabricating high-confidence scores.
2. **Method transparency**: Every `AnalysisReport` records `emotion_method` (`transformer_local`, `transformer_remote_api`, or `lexical_fallback`) so downstream UI and reviewers never mistake heuristic fallback output for calibrated transformer probabilities.
3. **Safe default recommendations**: Low-confidence or neutral inputs route to low-urgency, non-diagnostic general well-being prompts; urgent safety keywords still trigger immediate crisis-resource escalation regardless of model confidence.

---

## 5. Engineering & Responsible-Use Guardrails (Slide 7)

### Technical Quality
- **Train/dev/test isolation**: `docs/GOEMOTIONS_DATASET_REVIEW.md` and `tests/test_training.py` enforce split integrity (43,410 train / 5,426 dev / 5,427 held-out test) with no data leakage.
- **Per-class metrics & calibration limits**: `docs/goemotions-distilbert-evaluation.json` reports full per-class precision/recall/F1 on the 5,427 held-out test set (28-class macro F1 = `0.2980` at threshold `0.5`, illustrating low recall on rare classes).
- **Honest deployment state**: `render.yaml` sets `WELLNESS_DISABLE_TRANSFORMER=1` on Render free-tier (512 MB RAM), which runs the VADER + lexical fallback rather than DistilBERT.

### Human Oversight
- **Non-diagnostic**: Explicitly framed as a reflective wellness tool, never a clinical assessment or HR performance evaluation.
- **Access & consent controls**: Server-side RBAC (`employee` vs `admin`), PBKDF2 password hashing, SHA-256 session token digests, and `k >= 5` department aggregation.
- **Crisis escalation**: Crisis screening flags `is_crisis=True` and surfaces human helpline resources immediately.
