# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

---

## 🔒 Security Practices in MoodMentor / EquiMind

1. **Password & Session Storage:**
   - Passwords are never stored in plain text.
   - Credentials use per-user cryptographic salts and PBKDF2-HMAC-SHA256 key derivation (`310,000` iterations in the FastAPI service; `120,000` in legacy SQLite fallback).
   - Bearer session tokens are stored exclusively as SHA-256 digests (`auth_sessions.token_hash`).
2. **Access Control, CORS & Brute-Force Protection:**
   - Server-verified role-based access control (`employee` default on signup; administrator verification via `require_admin`).
   - Ownership checks across user history, deletions, and recommendation feedback (`POST /feedback`).
   - Restricted origin allowlist via `CORS_ALLOWED_ORIGINS` and sliding-window login rate limiting (`429 Too Many Requests`).
3. **Database & Privacy Hardening:**
   - All SQL queries use SQLAlchemy parameterized statements or parameterized sqlite3 placeholders.
   - Administrator overview/entity endpoints omit employee reflection text and enforce `k >= 5` small-group suppression.
   - Neon / PostgreSQL production connections use TLS (`sslmode=require`), connection pooling with pre-ping, and refuse silent SQLite fallback in production.
4. **Environment Isolation:**
   - Secrets (`.env`, `.env.local`) and local SQLite files (`wellness.db`, `moodmentor.db`) are excluded from version control via `.gitignore`.

---

## 🛡️ Reporting a Vulnerability

If you discover a security vulnerability within MoodMentor, please report it privately:
- Contact the maintainer: **Deeksha Ganesh** ([@DeekshaG96](https://github.com/DeekshaG96))
- Email: `dg575265@gmail.com`

Please do not open public issues for sensitive security vulnerabilities.
