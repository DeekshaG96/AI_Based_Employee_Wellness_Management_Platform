# Deploy MoodMentor / EquiMind on Hugging Face Spaces (No Frequent Sleep + 16 GB RAM Free)

Hugging Face Spaces (Docker SDK) gives **16 GB RAM free** and only sleeps after **48 hours** of zero traffic — avoiding Streamlit Cloud's aggressive sleep and Render Free Tier's 15-minute sleep + 512 MB RAM limit.

## 3-Minute Setup

1. Create a new Space at <https://huggingface.co/new-space>:
   - **SDK**: `Docker`
   - **Template**: `Blank`
   - **Hardware**: `CPU basic · 2 vCPU · 16 GB` (Free)

2. Push this repository to your Space (or link via GitHub) and rename/copy `Dockerfile.hf` to `Dockerfile` in the Space, or set `app_port: 7860` in the Space `README.md` frontmatter.

3. In the Space **Settings → Variables and secrets**, add:
   - **Secret** `DATABASE_URL`: your Neon PostgreSQL `-pooler` connection string
   - **Secret** `GEMINI_API_KEY`: your Google Gemini API key (optional, for EquiAI chat)
   - **Secret** `ADMIN_EMAILS`: comma-separated admin emails (optional)
   - **Variable** `EQUIMIND_ENV`: `production`

4. Done! Both FastAPI (`127.0.0.1:8000`) and Streamlit (`0.0.0.0:7860`) run inside the same container — zero cross-service cold-start timeouts and full DistilBERT support.
