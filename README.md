# Autonomous Browser Research Agent

A full-stack autonomous web research agent built with **Playwright**, **FastAPI**, **Tailwind CSS**, **Ollama** (`llama3.2` / `qwen2.5` by default), and optional **Google Gemini API** (`google-genai`) support.

## Features

- **Autonomous Planning (`agent/planner.py`)**: Breaks high-level research goals into search queries, seed URLs, target output columns, and sequential browser steps.
- **Playwright Browser Worker (`agent/browser_worker.py`)**: Toggleable headless/headed Chromium automation, clean visible text & hyperlink extraction (`BeautifulSoup`), per-step viewport PNG screenshots, and an LLM-driven action loop (`navigate`, `click`, `scroll`, `extract`, `back`, `finish`).
- **Flexible LLM Backend (`agent/llm_client.py`)**:
  - **Default**: Local **Ollama** (`llama3.2` or `qwen2.5`)
  - **Cloud Alternative**: **Google Gemini API** (`gemini-3.8-flash`) enabled via environment variables (`LLM_PROVIDER=gemini` or `USE_GEMINI=true` + `GEMINI_API_KEY`)
  - **Deterministic Dry Run**: Built-in local fixture pages (`/demo/startups`) to test end-to-end Playwright browsing, screenshots, SSE streaming, and CSV/JSON exports without an active LLM server.
- **Modern Dark-Mode Web Console (`static/index.html`)**: Submit research goals, monitor live SSE execution logs, inspect step-by-step browser screenshots, preview extracted rows, and download CSV/JSON reports.

---

## Project Structure

```text
autonomous-browser-research-agent/
├── agent/
│   ├── __init__.py
│   ├── browser_worker.py   # Playwright controller, clean text/links extraction, screenshots & LLM loop
│   ├── llm_client.py       # Unified Ollama + Gemini structured JSON client
│   └── planner.py          # Goal-to-steps research planner
├── static/
│   └── index.html          # Dark-mode Tailwind single-page web UI
├── tests/
│   └── test_agent.py       # Automated health, unit, and Playwright dry-run integration tests
├── outputs/                # Generated per-run screenshots, report.csv, and report.json
├── app.py                  # FastAPI server, SSE log stream, demo fixtures, and report downloads
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup Instructions

### 1. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Python Dependencies & Chromium

```bash
pip install --upgrade pip
pip install -r requirements.txt
playwright install chromium
```

### 3. Configure Your LLM Provider

Copy `.env.example` to `.env` (or export environment variables directly):

```bash
cp .env.example .env
```

#### Option A: Ollama (Default)
1. Install and start Ollama (`ollama serve`).
2. Pull `llama3.2` (default) or `qwen2.5`:
   ```bash
   ollama pull llama3.2
   # or:
   ollama pull qwen2.5
   ```
3. Keep `.env` defaults:
   ```env
   LLM_PROVIDER=ollama
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL=llama3.2
   ```

#### Option B: Google Gemini API
Set environment variables to switch from Ollama to Gemini:
```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.8-flash
```
*(Or set `USE_GEMINI=true` alongside `GEMINI_API_KEY`.)*

---

## Running the Server

Start the FastAPI backend with Uvicorn:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

---

## Verification & Testing

### Health Check
```bash
curl http://127.0.0.1:8000/health
```

### Sample Dry-Run Task via API
```bash
curl -X POST http://127.0.0.1:8000/api/runs \
  -H "Content-Type: application/json" \
  -d '{
    "goal": "Find top 10 AI startups in India, extract their websites and descriptions, and save to CSV",
    "dry_run": true,
    "headless": true,
    "wait": true
  }'
```

### Automated Test Suite
```bash
pytest -v
```
