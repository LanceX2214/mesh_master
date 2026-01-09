MeshMaster RAG Demo: a local FastAPI + Chroma + Qwen RAG demo with a simple HTML UI.

What you get
- A small RAG backend (FastAPI + Chroma + Qwen)
- A plain HTML page to ask questions and see sources
- A local-only workflow (no Docker, no cloud setup required)

Quick start
1) Create venv and install dependencies
   - `python -m venv .venv`
   - `source .venv/bin/activate`
   - `pip install -r backend/requirements.txt`
2) Set DashScope key
   - `export DASHSCOPE_API_KEY=your_key`
3) Put PDFs into `backend/knowledge_base/`
4) Ingest the docs
   - `python backend/ingest_data.py`
5) Start API
   - `cd backend && uvicorn main:app --reload`
6) Open the UI
   - Open `frontend/index.html` in a browser

Try it
- Ask: `ASTM A240 对 316L 有什么要求？`
- You should see an answer plus sources.

Notes
- If no docs match, the API replies with a “根据通用公开知识，...” fallback and sources = `General Knowledge`.
- Your API key lives in the shell env; do not hardcode it.

Optional: add a screenshot here.
