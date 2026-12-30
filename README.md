# HW2 Debugger Agent — Autonomous Codeforces Stress-Testing & ReAct Debugger

An end-to-end LangGraph debugging agent built using the concepts from **Days 1–4**:
- **Day 1:** Typed `DebuggerState`, Pydantic structured outputs (`ProblemAnalysis`, `GeneratorArtifact`, `OracleArtifact`, `RepairProposal`, `DebugReport`), `Literal` route contracts, and bounded retry loops.
- **Day 2:** Parallel fan-out/fan-in (`build_generator` + `build_oracle`) merging into a shared `Annotated[list[str], operator.add]` reducer, plus live `stream(stream_mode="updates")` progress.
- **Day 3:** Guarded Judge0 execution (with automatic isolated Python fallback if local Judge0 is offline), step-by-step SQLite checkpointing (`SqliteSaver`), and MLflow trace spans grouped by `thread_id`.
- **Day 4:** Evidence-driven ReAct probe loop (`react_investigator ↔ investigator_tools`) and a deterministic post-repair verifier (`verify_fix`) outside the LLM loop.

## Graph Architecture

![HW2 Debugger Agent Graph](images/debugger_graph.png)

### How Both Scenarios Work
1. **With sample test cases:** Runs provided samples one per graph step. If any sample fails, jumps directly to ReAct investigation & repair. If all samples pass, launches stress testing (`build_generator` + `build_oracle` in parallel) to uncover hidden bugs.
2. **Without sample test cases (`sample_tests = []`):** Skips sample execution, extracts strict I/O constraints, builds a deterministic edge+random Python input generator and a literal brute-force oracle in parallel, validates format/execution, and runs a bounded stress loop until a counterexample breaks the submitted code.
3. **Autonomous Self-Repair & Verification:** Proposes a structured fix and verifies it against **all** samples, the discovered counterexample, and the full generated oracle-labeled suite—automatically retrying up to `max_repair_attempts` if verification fails before compiling the final report.

## Files
- `schemas.py` — `DebuggerState`, `Literal` route types, and Pydantic output schemas.
- `prompts.py` — System prompts for triage, generator, brute-force oracle, ReAct investigator, and repair proposal.
- `tools.py` — Guarded Judge0 execution wrapper + `InjectedState` ReAct tools (`run_buggy_on_input`, `run_oracle_only`, `compare_buggy_and_oracle`).
- `graph.py` — Compiled `StateGraph`, `SqliteSaver` checkpointer, MLflow tracing, and `save_graph_png`.
- `run_debugger.py` — Streaming CLI runner supporting built-in cases, custom files, SQLite resume, and `--export-graph`.
- `sample_cases.py` — Built-in test scenarios (`failing_sample`, `hidden_bug_passing_samples`, `no_samples`).
- `test_debugger.py` — End-to-end deterministic test suite.
- `hw2_debugger.ipynb` — Interactive Jupyter notebook walkthrough importing the modules above.
- `images/debugger_graph.png` — Exported visual diagram of the compiled LangGraph workflow.

## Usage

From the workshop root (`ai-workshop/`):

```bash
# Open the interactive Jupyter notebook walkthrough
.\.venv\Scripts\jupyter.exe lab hw2-codeforces-debugger/hw2_debugger.ipynb

# Export / refresh the graph PNG
.\.venv\Scripts\python.exe hw2-codeforces-debugger/run_debugger.py --export-graph

# Run built-in scenario (passes samples, hidden bug caught via generator + brute-force oracle)
.\.venv\Scripts\python.exe hw2-codeforces-debugger/run_debugger.py --case hidden_bug_passing_samples

# Run built-in scenario with NO sample test cases provided
.\.venv\Scripts\python.exe hw2-codeforces-debugger/run_debugger.py --case no_samples

# Run tests
.\.venv\Scripts\pytest.exe hw2-codeforces-debugger/test_debugger.py -v
```
