"""Automated verification suite for health, planner, LLM config, and Playwright dry-run flow."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import threading
import time
from urllib.request import urlopen

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from agent.llm_client import DEFAULT_GEMINI_MODEL, LLMConfig, extract_json_object
from agent.planner import ResearchPlanner
from app import app


def test_llm_config_defaults_and_gemini_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default provider should be Ollama llama3.2; Gemini env switches cleanly."""
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("USE_GEMINI", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    default_cfg = LLMConfig.from_env()
    assert default_cfg.provider == "ollama"
    assert default_cfg.active_model == "llama3.2"

    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5")
    qwen_cfg = LLMConfig.from_env()
    assert qwen_cfg.provider == "ollama"
    assert qwen_cfg.active_model == "qwen2.5"

    monkeypatch.setenv("USE_GEMINI", "true")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.0-flash")
    gemini_cfg = LLMConfig.from_env()
    assert gemini_cfg.provider == "gemini"
    assert gemini_cfg.active_model == DEFAULT_GEMINI_MODEL


def test_extract_json_object_handles_markdown_fences() -> None:
    """JSON extraction strips markdown fences and surrounding prose."""
    raw = "Here is the response:\n```json\n{\"action\": \"finish\", \"reasoning\": \"done\"}\n```\nThanks!"
    parsed = extract_json_object(raw)
    assert parsed["action"] == "finish"
    assert parsed["reasoning"] == "done"


def test_planner_dry_run_generates_structured_plan() -> None:
    """Dry-run planner creates ordered steps, queries, seed URLs, and schema fields."""
    planner = ResearchPlanner()
    plan = asyncio.run(
        planner.create_plan(
            goal="Find top 10 AI startups in India, extract their websites and descriptions, and save to CSV",
            dry_run=True,
        )
    )
    assert plan.planner_mode == "dry_run"
    assert len(plan.steps) >= 3
    assert "name" in plan.output_fields
    assert "website" in plan.output_fields
    assert "source_url" in plan.output_fields
    assert plan.seed_urls[0].endswith("/demo/startups")


def test_health_and_frontend_routes() -> None:
    """FastAPI /health and / frontend endpoints respond successfully."""
    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    payload = health_resp.json()
    assert payload["status"] == "ok"
    assert payload["playwright_ready"] is True
    assert payload["default_provider"] in {"ollama", "gemini"}

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "Autonomous Browser Research Agent" in index_resp.text


def _find_free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_end_to_end_playwright_dry_run_over_http() -> None:
    """Launch live uvicorn thread and execute full Playwright dry-run with screenshots and CSV/JSON."""
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        for _ in range(40):
            try:
                with urlopen(f"{base_url}/health", timeout=1) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(0.15)

        with httpx.Client(base_url=base_url, timeout=60.0) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            run_resp = client.post(
                "/api/runs",
                json={
                    "goal": "Find top 10 AI startups in India, extract their websites and descriptions, and save to CSV",
                    "start_url": f"{base_url}/demo/startups",
                    "headless": True,
                    "dry_run": True,
                    "max_steps": 5,
                    "wait": True,
                },
            )
            assert run_resp.status_code == 200
            run_data = run_resp.json()
            assert run_data["status"] == "completed"
            assert run_data["total_records"] == 10
            assert len(run_data["steps"]) == 2
            assert run_data["csv_url"] is not None
            assert run_data["json_url"] is not None

            # Verify PNG screenshot download
            first_shot = run_data["steps"][0]["screenshot_url"]
            shot_resp = client.get(first_shot)
            assert shot_resp.status_code == 200
            assert shot_resp.headers["content-type"].startswith("image/png")
            assert shot_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

            # Verify CSV download
            csv_resp = client.get(run_data["csv_url"])
            assert csv_resp.status_code == 200
            rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
            assert len(rows) == 10
            assert rows[0]["name"] == "Sarvam AI"
            assert rows[9]["name"] == "Uniphore"

            # Verify JSON download
            json_resp = client.get(run_data["json_url"])
            assert json_resp.status_code == 200
            report_json = json.loads(json_resp.text)
            assert report_json["total_records"] == 10
            assert len(report_json["records"]) == 10
    finally:
        server.should_exit = True
        thread.join(timeout=5)
