"""LLM client and MLflow observability helpers for the HW2 Debugger Agent."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import mlflow
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

DEFAULT_MODEL_SERVER_URL = "http://127.0.0.1:8317/v1"
DEFAULT_WORKSHOP_API_KEY = "123456"
DEFAULT_MLFLOW_URI = "http://127.0.0.1:5001"
DEFAULT_MODEL = "gemini-3.8-flash"
EXPERIMENT_NAME = "hw2-codeforces-debugger"


def is_http_reachable(url: str, timeout: float = 0.6) -> bool:
    """Return True when a local HTTP service responds quickly."""
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except Exception:
        return False


def configure_mlflow(base_dir: Path | None = None) -> str:
    """Configure MLflow tracking, falling back to local file store if server is offline."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_URI).rstrip("/")
    if is_http_reachable(f"{tracking_uri}/health"):
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(EXPERIMENT_NAME)
        return tracking_uri

    local_dir = (base_dir or Path(__file__).resolve().parent) / ".mlruns"
    local_dir.mkdir(parents=True, exist_ok=True)
    local_uri = local_dir.as_uri()
    mlflow.set_tracking_uri(local_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    return local_uri


def get_llm(model: str | None = None, temperature: float = 0.0) -> ChatOpenAI:
    """Build a ChatOpenAI client pointing at the configured model server or OpenAI-compatible API."""
    resolved_model = model or os.getenv("DEBUGGER_MODEL") or os.getenv("WORKSHOP_MODEL") or DEFAULT_MODEL
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_BASE_URL") or DEFAULT_MODEL_SERVER_URL
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or DEFAULT_WORKSHOP_API_KEY

    return ChatOpenAI(
        base_url=base_url,
        api_key=api_key,
        model=resolved_model,
        temperature=temperature,
        timeout=90,
        max_retries=1,
    )
