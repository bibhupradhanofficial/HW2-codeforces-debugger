"""Streaming CLI runner for the HW2 Codeforces Stress-Testing & ReAct Debugging Agent."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import mlflow

from graph import build_debugger_graph, make_initial_state, save_graph_png
from sample_cases import SAMPLE_CASES


def _print_stream_update(node_name: str, update: dict) -> None:
    """Print concise live progress as each LangGraph node finishes."""
    if not isinstance(update, dict):
        return

    if node_name == "parse_and_triage":
        print(f"[parse_and_triage] category={update.get('triage_category')}")
    elif node_name == "run_sample_test":
        for r in update.get("sample_results", []):
            print(f"[run_sample_test] #{r['test_number']} ({r['name']}) -> {r['status']}")
    elif node_name == "prepare_stress":
        print("[prepare_stress] launching parallel generator + brute-force oracle builders...")
    elif node_name in ("build_generator", "build_oracle"):
        print(f"[{node_name}] ready")
    elif node_name == "validate_stress":
        err = update.get("stress_build_error")
        status = "OK" if not err else f"RETRY/WARN: {err[:120]}"
        print(f"[validate_stress] {status}")
    elif node_name == "run_stress_case":
        idx = update.get("stress_idx", "?")
        ce = update.get("failing_counterexample")
        if ce:
            print(f"[run_stress_case] #{idx - 1} -> CAUGHT COUNTEREXAMPLE ({ce['status']})")
        else:
            print(f"[run_stress_case] #{int(idx) - 1 if isinstance(idx, int) else idx} -> Accepted")
    elif node_name == "react_investigator":
        msgs = update.get("messages", [])
        last = msgs[-1] if msgs else None
        tool_calls = getattr(last, "tool_calls", None) if last else None
        if tool_calls:
            names = ", ".join(tc["name"] for tc in tool_calls)
            print(f"[react_investigator] calling tool(s): {names}")
        else:
            print("[react_investigator] evidence sufficient -> READY_TO_REPAIR")
    elif node_name == "investigator_tools":
        print(f"[investigator_tools] executed probe(s); total calls={update.get('react_tool_calls')}")
    elif node_name == "propose_repair":
        print(
            f"[propose_repair] category={update.get('root_cause_category')}, "
            f"confidence={update.get('confidence')}"
        )
    elif node_name == "verify_fix":
        print(
            f"[verify_fix] attempt #{update.get('repair_attempt')}: "
            f"{update.get('passed_count')}/{update.get('total_count')} passed "
            f"(verified={update.get('verified')})"
        )
    elif node_name == "finalize_report":
        report = update.get("final_report", {})
        print(f"[finalize_report] status={report.get('status')}")


def run_cli() -> None:
    """Parse CLI arguments, optionally export graph PNG, and stream an agent run."""
    parser = argparse.ArgumentParser(
        description="HW2 Codeforces Stress-Testing & ReAct Debugging Agent"
    )
    parser.add_argument(
        "--case",
        choices=list(SAMPLE_CASES.keys()),
        default="hidden_bug_passing_samples",
        help="Built-in Codeforces scenario to run.",
    )
    parser.add_argument("--problem-file", type=Path, help="Path to problem statement text file.")
    parser.add_argument("--code-file", type=Path, help="Path to submitted buggy code file.")
    parser.add_argument(
        "--samples-file",
        type=Path,
        help="Optional JSON file containing [{'name', 'stdin', 'expected'}]. Omit if none.",
    )
    parser.add_argument(
        "--language",
        choices=["python", "cpp14", "java11"],
        default="python",
        help="Target language of the submitted buggy code.",
    )
    parser.add_argument("--thread-id", type=str, help="Thread ID for SQLite checkpoint persistence.")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted SQLite thread.")
    parser.add_argument("--max-stress-cases", type=int, default=12)
    parser.add_argument("--max-react-calls", type=int, default=4)
    parser.add_argument("--max-repairs", type=int, default=3)
    parser.add_argument("--recursion-limit", type=int, default=65)
    parser.add_argument(
        "--export-graph",
        action="store_true",
        help="Only export images/debugger_graph.png and exit.",
    )
    args = parser.parse_args()

    graph = build_debugger_graph()
    png_path = save_graph_png(graph)
    if args.export_graph:
        print(f"Saved graph diagram to: {png_path}")
        return

    thread_id = args.thread_id or f"hw2-{uuid.uuid4().hex[:8]}"
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": args.recursion_limit,
    }

    if args.resume:
        graph_input = None
        print(f"Resuming thread_id={thread_id}...")
    else:
        if args.problem_file and args.code_file:
            problem_statement = args.problem_file.read_text(encoding="utf-8")
            buggy_code = args.code_file.read_text(encoding="utf-8")
            sample_tests = (
                json.loads(args.samples_file.read_text(encoding="utf-8"))
                if args.samples_file
                else []
            )
            language = args.language
            title = f"Custom ({args.code_file.name})"
        else:
            case = SAMPLE_CASES[args.case]
            problem_statement = case["problem_statement"]
            buggy_code = case["buggy_code"]
            sample_tests = case["sample_tests"]
            language = case["language"]
            title = case["title"]

        print(f"=== {title} ===")
        print(f"thread_id: {thread_id} | language: {language} | samples: {len(sample_tests)}")
        graph_input = make_initial_state(
            problem_statement=problem_statement,
            buggy_code=buggy_code,
            language=language,
            sample_tests=sample_tests,
            max_stress_cases=args.max_stress_cases,
            max_react_tool_calls=args.max_react_calls,
            max_repair_attempts=args.max_repairs,
        )

    @mlflow.trace(name="hw2.run_debugger_session", span_type="CHAIN")
    def _execute() -> None:
        mlflow.update_current_trace(session_id=thread_id, tags={"thread_id": thread_id})
        for chunk in graph.stream(graph_input, config, stream_mode="updates"):
            for node_name, update in chunk.items():
                _print_stream_update(node_name, update)

    _execute()
    final_state = graph.get_state(config).values
    print("\n" + "=" * 60)
    print(final_state.get("final_report_markdown", "No final report generated."))


if __name__ == "__main__":
    run_cli()
