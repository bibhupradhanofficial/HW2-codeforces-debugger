# HW2 Debugger Agent — Autonomous Codeforces Stress-Testing & ReAct Debugger

An end-to-end LangGraph debugging agent for Codeforces-style problems, built around the patterns from **Days 1–4**:
- **Day 1 (State, Structured Outputs & Bounded Loops):** Typed `DebuggerState`, `Literal` route contracts, Pydantic structured outputs (`ProblemAnalysis`, `GeneratorArtifact`, `OracleArtifact`, `RepairProposal`, `DebugReport`), and explicit retry/step limits.
- **Day 2 (Parallel Fan-Out / Fan-In & Streaming):** Parallel `build_generator` and `build_oracle` nodes merging into `validate_stress`, shared `Annotated[..., operator.add]` reducers (`sample_results`, `trace_events`, `generated_tests`), and live `stream(stream_mode="updates")` progress.
- **Day 3 (Guarded Execution, SQLite Checkpoints & MLflow):** Size-guarded Judge0 execution (`python`, `cpp14`, `java11`) with automatic isolated local Python fallback when Judge0 is offline, step-by-step `SqliteSaver` checkpointing (`.checkpoints/hw2_debugger.sqlite`), and MLflow tracing (`hw2-codeforces-debugger`) with automatic `.mlruns/` fallback.
- **Day 4 (ReAct Probing & Deterministic Verification):** Evidence-driven `react_investigator ↔ investigator_tools` loop using `InjectedState` tools (`run_buggy_on_input`, `run_oracle_only`, `compare_buggy_and_oracle`), followed by an independent post-repair verifier (`verify_fix`) outside the LLM loop.

## Graph Architecture

![HW2 Debugger Agent Graph](images/debugger_graph.png)

### Workflow Nodes & Routing
1. **Triage (`parse_and_triage`):** Extracts exact `stdin`/`stdout` rules, `has_unique_output`, `small_bounds_for_brute_force`, likely corner cases, and an initial `triage_category` (`syntax_or_compile`, `runtime_error`, `logic_wrong_answer`, or `complexity_or_edge`).
2. **Sample Execution (`run_sample_test`):** When `sample_tests` are provided, executes them one sample per graph step for SQLite checkpoint granularity and stops immediately on the first failing sample.
3. **Parallel Stress Setup (`prepare_stress` → `build_generator` + `build_oracle` → `validate_stress`):** When samples are absent (`sample_tests = []`) or all samples pass, fans out in parallel to build:
   - A deterministic seed-driven Python test-case generator (`seed 0..3` edge cases, `seed 4+` randomized small cases).
   - A literal brute-force Python reference oracle.
   `validate_stress` verifies seed-0 generation, checks the oracle against all official samples (if provided), and tests the oracle on seed-0 output—retrying up to `max_stress_build_attempts` (default `2`).
4. **Stress Loop (`run_stress_case`):** Generates and oracle-labels cases one per graph step (up to `max_stress_cases`, default `12`) until a mismatch produces `failing_counterexample`.
5. **ReAct Investigation (`react_investigator` ↔ `investigator_tools`):** Probes targeted edge cases or validates oracle behavior within `max_react_tool_calls` (default `4`). Any mismatch found by `compare_buggy_and_oracle` is automatically promoted to `failing_counterexample`.
6. **Structured Repair & Deterministic Verification (`propose_repair` → `verify_fix`):** Generates a `RepairProposal` and verifies `fixed_code` against a deduplicated suite of all samples, the discovered counterexample, and all generated stress tests. If verification fails and `repair_attempt < max_repair_attempts` (default `3`), the tool-call budget resets and control loops back to `react_investigator`.
7. **Report Compilation (`finalize_report`):** Produces a structured `DebugReport` (`verified_fix`, `unverified_best_effort`, or `no_failure_reproduced`) and renders `final_report_markdown`.

## Repository Contents

| File / Folder | Description |
|---|---|
| `schemas.py` | `DebuggerState`, `Language` (`python`, `cpp14`, `java11`), route `Literal` types, and Pydantic schemas (`ProblemAnalysis`, `GeneratorArtifact`, `OracleArtifact`, `RepairProposal`, `DebugReport`). |
| `prompts.py` | System prompts for triage, test-case generator, brute-force oracle, ReAct investigator, and repair proposal nodes. |
| `llm.py` | `get_llm()` (`ChatOpenAI` client) and `configure_mlflow()` with local `.mlruns/` fallback when the MLflow server is unreachable. |
| `tools.py` | Guarded `run_code_sandboxed()` wrapper (Judge0 + local Python subprocess fallback) and `INVESTIGATOR_TOOLS` (`run_buggy_on_input`, `run_oracle_only`, `compare_buggy_and_oracle`). |
| `graph.py` | `build_debugger_graph()`, `make_initial_state()`, `save_graph_png()`, all graph nodes/routers, and `SqliteSaver` setup. |
| `run_debugger.py` | Streaming CLI runner supporting built-in scenarios, custom problem/code/sample files, SQLite `--resume`, and `--export-graph`. |
| `sample_cases.py` | Built-in scenarios: `failing_sample`, `hidden_bug_passing_samples`, and `no_samples`. |
| `new-problems.md` | 8 additional Codeforces-style practice problems ready to paste into the notebook's live-LLM cell. |
| `hw2_debugger.ipynb` | 15-cell interactive Jupyter notebook walkthrough (setup, graph preview, 3 scenarios, checkpoint/MLflow inspection, custom problem runner). |
| `test_debugger.py` | End-to-end deterministic `pytest` suite using `ScriptedWorkshopLLM` with real Python/Judge0 execution and SQLite checkpointing. |
| `images/` | Visual graph diagrams (`debugger_graph.png`, `debugger-graph-2.png`, `debugger-graph.svg`). |
| `.gitignore` | Ignores `__pycache__/`, `*.py[cod]`, `.checkpoints/`, and `.ipynb_checkpoints/`. |

## Configuration (Environment Variables)

Loaded via `python-dotenv` in `llm.py` and `tools.py`:

| Variable | Default | Purpose |
|---|---|---|
| `DEBUGGER_MODEL` / `WORKSHOP_MODEL` | `gemini-3.8-flash` | Model name passed to `ChatOpenAI`. |
| `OPENAI_BASE_URL` / `LLM_BASE_URL` | `http://127.0.0.1:8317/v1` | OpenAI-compatible LLM gateway URL. |
| `OPENAI_API_KEY` / `LLM_API_KEY` | `123456` | API key for the configured LLM endpoint. |
| `EXECUTION_BACKEND` | `auto` | `auto` (use Judge0 if reachable, else local Python fallback) or `judge0` (strict). |
| `JUDGE0_URL` | `http://127.0.0.1:2358` | Judge0 base URL (required for `cpp14` and `java11`). |
| `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5001` | MLflow tracking server; falls back to `.mlruns/` if unreachable. |

> **Note:** Local subprocess fallback (`LOCAL_TIMEOUT_SEC = 2.5`) supports `python` only. Start Judge0 before running `cpp14` or `java11` submissions.

## Usage

Run commands from the workshop root (`ai-workshop/`):

```powershell
# Open the interactive Jupyter notebook walkthrough
.\.venv\Scripts\jupyter.exe lab HW2-codeforces-debugger/hw2_debugger.ipynb

# Export / refresh images/debugger_graph.png
.\.venv\Scripts\python.exe HW2-codeforces-debugger/run_debugger.py --export-graph

# Run built-in scenarios
.\.venv\Scripts\python.exe HW2-codeforces-debugger/run_debugger.py --case failing_sample
.\.venv\Scripts\python.exe HW2-codeforces-debugger/run_debugger.py --case hidden_bug_passing_samples
.\.venv\Scripts\python.exe HW2-codeforces-debugger/run_debugger.py --case no_samples

# Run on custom files (omit --samples-file if none)
.\.venv\Scripts\python.exe HW2-codeforces-debugger/run_debugger.py `
  --problem-file path/to/problem.txt `
  --code-file path/to/solution.py `
  --samples-file path/to/samples.json `
  --language python

# Resume an interrupted run from SQLite checkpoint
.\.venv\Scripts\python.exe HW2-codeforces-debugger/run_debugger.py --thread-id hw2-xxxxxxxx --resume

# Run deterministic end-to-end tests (no live LLM server required)
.\.venv\Scripts\pytest.exe HW2-codeforces-debugger/test_debugger.py -v
```

### Additional CLI Flags (`run_debugger.py`)
- `--max-stress-cases` (default `12`) — maximum generated stress-test cases.
- `--max-react-calls` (default `4`) — maximum ReAct tool calls per repair cycle.
- `--max-repairs` (default `3`) — maximum autonomous repair/verification attempts.
- `--recursion-limit` (default `65`) — LangGraph execution step limit.
