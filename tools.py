"""Guarded Judge0 execution wrapper and ReAct diagnostic tools."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated

import mlflow
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from llm import is_http_reachable

# Import workshop's shared execution_tool from the parent repository root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from execution_tool import execute_code as judge0_execute_code  # noqa: E402

MAX_CODE_CHARS = 12_000
MAX_STDIN_CHARS = 2_000
MAX_OUTPUT_CHARS = 2_000
LOCAL_TIMEOUT_SEC = 2.5


def normalize_output(text: str) -> str:
    """Normalize trailing whitespace per line for Codeforces-style comparison."""
    lines = [line.rstrip() for line in text.strip().splitlines()]
    return "\n".join(lines).strip()


def outputs_match(actual: str, expected: str) -> bool:
    """Return True when normalized stdout matches normalized expected output."""
    return normalize_output(actual) == normalize_output(expected)


def _judge0_available() -> bool:
    judge0_url = os.getenv("JUDGE0_URL", "http://127.0.0.1:2358").rstrip("/")
    return is_http_reachable(f"{judge0_url}/languages", timeout=0.6)


def _run_local_python(
    source_code: str,
    stdin: str = "",
    expected_output: str = "",
) -> dict:
    """Fallback isolated Python subprocess runner when local Judge0 is offline."""
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", source_code],
            input=stdin,
            capture_output=True,
            text=True,
            timeout=LOCAL_TIMEOUT_SEC,
        )
        elapsed = round(time.perf_counter() - start, 3)
        stdout = (proc.stdout or "")[:MAX_OUTPUT_CHARS]
        stderr = (proc.stderr or "")[:MAX_OUTPUT_CHARS]

        if proc.returncode != 0:
            is_syntax = "SyntaxError" in stderr or "IndentationError" in stderr
            return {
                "backend": "local_subprocess",
                "status": "Compilation Error" if is_syntax else "Runtime Error",
                "passed": False,
                "stdout": stdout.strip(),
                "stderr": stderr.strip(),
                "compile_output": stderr.strip() if is_syntax else "",
                "time": str(elapsed),
                "memory": None,
            }

        if expected_output:
            matched = outputs_match(stdout, expected_output)
            status = "Accepted" if matched else "Wrong Answer"
            passed = matched
        else:
            status = "Accepted"
            passed = True

        return {
            "backend": "local_subprocess",
            "status": status,
            "passed": passed,
            "stdout": stdout.strip(),
            "stderr": stderr.strip(),
            "compile_output": "",
            "time": str(elapsed),
            "memory": None,
        }
    except subprocess.TimeoutExpired:
        return {
            "backend": "local_subprocess",
            "status": "Time Limit Exceeded",
            "passed": False,
            "stdout": "",
            "stderr": f"Execution exceeded {LOCAL_TIMEOUT_SEC}s timeout",
            "compile_output": "",
            "time": str(LOCAL_TIMEOUT_SEC),
            "memory": None,
        }


@mlflow.trace(name="hw2.run_code_sandboxed", span_type="TOOL")
def run_code_sandboxed(
    language: str,
    source_code: str,
    stdin: str = "",
    expected_output: str = "",
) -> dict:
    """Execute code in Judge0 (or isolated local Python fallback when Judge0 is offline)."""
    if len(source_code) > MAX_CODE_CHARS or len(stdin) > MAX_STDIN_CHARS:
        raise ValueError(
            f"Payload exceeds limits (code <= {MAX_CODE_CHARS}, stdin <= {MAX_STDIN_CHARS})"
        )

    backend = os.getenv("EXECUTION_BACKEND", "auto").strip().lower()
    use_judge0 = backend == "judge0" or (backend == "auto" and _judge0_available())

    if use_judge0:
        try:
            outcome = judge0_execute_code(
                language=language,
                source_code=source_code,
                stdin=stdin,
                expected_output=expected_output,
            )
            # execution_tool sends expected_output="" when omitted, so Judge0 returns
            # "Wrong Answer" for any exit-0 program that prints stdout.
            if not expected_output:
                ran_cleanly = outcome["status"] in ("Accepted", "Wrong Answer")
                return {
                    "backend": "judge0",
                    "status": "Accepted" if ran_cleanly else outcome["status"],
                    "passed": ran_cleanly,
                    "stdout": outcome["stdout"],
                    "stderr": outcome["stderr"],
                    "compile_output": outcome["compile_output"],
                    "time": outcome["time"],
                    "memory": outcome["memory"],
                }

            passed = outcome["passed"]
            if outcome["status"] in ("Accepted", "Wrong Answer"):
                passed = outputs_match(outcome["stdout"], expected_output)
            return {
                "backend": "judge0",
                "status": "Accepted" if passed else outcome["status"],
                "passed": passed,
                "stdout": outcome["stdout"],
                "stderr": outcome["stderr"],
                "compile_output": outcome["compile_output"],
                "time": outcome["time"],
                "memory": outcome["memory"],
            }
        except Exception:
            if backend == "judge0" or language != "python":
                raise

    if backend == "judge0":
        raise RuntimeError(
            "EXECUTION_BACKEND=judge0 is set, but Judge0 is not reachable at JUDGE0_URL."
        )
    if language != "python":
        raise RuntimeError(
            f"Local fallback only supports python; start Judge0 for {language}."
        )
    return _run_local_python(source_code=source_code, stdin=stdin, expected_output=expected_output)


@tool
@mlflow.trace(name="react.run_buggy_on_input", span_type="TOOL")
def run_buggy_on_input(
    stdin: str,
    state: Annotated[dict, InjectedState],
) -> dict:
    """Execute the submitted buggy code on a custom stdin input via Judge0."""
    outcome = run_code_sandboxed(
        language=state["language"],
        source_code=state["buggy_code"],
        stdin=stdin,
    )
    return {
        "stdin": stdin,
        "status": outcome["status"],
        "stdout": outcome["stdout"],
        "stderr": outcome["stderr"],
        "compile_output": outcome["compile_output"],
        "backend": outcome["backend"],
    }


@tool
@mlflow.trace(name="react.run_oracle_only", span_type="TOOL")
def run_oracle_only(
    stdin: str,
    state: Annotated[dict, InjectedState],
) -> dict:
    """Execute the brute-force Python oracle alone on a custom stdin input."""
    oracle_code = state.get("oracle_code")
    if not oracle_code:
        return {"available": False, "reason": "No brute-force oracle was built in this run."}

    outcome = run_code_sandboxed(
        language="python",
        source_code=oracle_code,
        stdin=stdin,
    )
    return {
        "available": True,
        "stdin": stdin,
        "status": outcome["status"],
        "stdout": outcome["stdout"],
        "stderr": outcome["stderr"],
        "backend": outcome["backend"],
    }


@tool
@mlflow.trace(name="react.compare_buggy_and_oracle", span_type="TOOL")
def compare_buggy_and_oracle(
    stdin: str,
    state: Annotated[dict, InjectedState],
) -> dict:
    """Run both the brute-force oracle and the buggy code on a custom stdin and compare outputs."""
    oracle_code = state.get("oracle_code")
    if not oracle_code:
        return {"available": False, "reason": "No brute-force oracle available; use run_buggy_on_input instead."}

    oracle_out = run_code_sandboxed("python", oracle_code, stdin=stdin)
    if oracle_out["status"] != "Accepted":
        return {
            "available": True,
            "oracle_failed": True,
            "oracle_status": oracle_out["status"],
            "oracle_stderr": oracle_out["stderr"],
        }

    buggy_out = run_code_sandboxed(
        language=state["language"],
        source_code=state["buggy_code"],
        stdin=stdin,
        expected_output=oracle_out["stdout"],
    )
    return {
        "available": True,
        "oracle_failed": False,
        "stdin": stdin,
        "expected_from_oracle": oracle_out["stdout"],
        "buggy_status": buggy_out["status"],
        "buggy_stdout": buggy_out["stdout"],
        "buggy_stderr": buggy_out["stderr"],
        "matched": buggy_out["passed"],
    }


INVESTIGATOR_TOOLS = [run_buggy_on_input, run_oracle_only, compare_buggy_and_oracle]
