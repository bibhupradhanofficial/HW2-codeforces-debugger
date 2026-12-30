"""LangGraph workflow definition, nodes, routers, SQLite persistence, and PNG graph export."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import networkx as nx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from llm import configure_mlflow, get_llm
from prompts import (
    GENERATOR_SYSTEM_PROMPT,
    ORACLE_SYSTEM_PROMPT,
    PROPOSAL_SYSTEM_PROMPT,
    REACT_SYSTEM_PROMPT,
    TRIAGE_SYSTEM_PROMPT,
)
from schemas import (
    AfterReactRoute,
    AfterSampleRoute,
    AfterStressRoute,
    AfterTriageRoute,
    AfterValidateRoute,
    AfterVerifyRoute,
    DebugReport,
    DebuggerState,
    GeneratorArtifact,
    OracleArtifact,
    ProblemAnalysis,
    RepairProposal,
)
from tools import INVESTIGATOR_TOOLS, normalize_output, run_code_sandboxed


def _strip_fences(code: str) -> str:
    """Remove accidental Markdown code fences from LLM-generated code."""
    text = (code or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _build_problem_brief(state: DebuggerState) -> str:
    """Format problem, code, and sample tests for LLM consumption."""
    samples = state.get("sample_tests") or []
    samples_block = json.dumps(samples, indent=2) if samples else "None provided."
    return (
        f"Target language: {state['language']}\n\n"
        f"Problem statement:\n{state['problem_statement']}\n\n"
        f"Submitted buggy code:\n{state['buggy_code']}\n\n"
        f"Sample test cases:\n{samples_block}"
    )


def _format_evidence_summary(state: DebuggerState) -> str:
    """Build a concise deterministic summary of all execution evidence gathered so far."""
    parts = [_build_problem_brief(state)]

    if state.get("problem_spec"):
        parts.append(f"Extracted ProblemSpec:\n{json.dumps(state['problem_spec'], indent=2)}")

    if state.get("sample_results"):
        parts.append(f"Sample test execution results:\n{json.dumps(state['sample_results'], indent=2)}")

    if state.get("generated_tests"):
        recent = state["generated_tests"][-5:]
        parts.append(
            f"Generated stress tests ({len(state['generated_tests'])} total, showing last {len(recent)}):\n"
            f"{json.dumps(recent, indent=2)}"
        )

    if state.get("failing_counterexample"):
        parts.append(
            f"Discovered failing counterexample:\n{json.dumps(state['failing_counterexample'], indent=2)}"
        )
    elif state.get("stress_exhausted"):
        parts.append("Note: Stress testing completed without triggering a mismatch.")

    if state.get("stress_build_error"):
        parts.append(f"Stress-setup note:\n{state['stress_build_error']}")

    return "\n\n".join(parts)


def _clean_messages_for_model(messages: list) -> list:
    """Drop any trailing unexecuted tool-call AIMessage so model calls stay valid."""
    cleaned = list(messages)
    while cleaned and isinstance(cleaned[-1], AIMessage) and getattr(cleaned[-1], "tool_calls", None):
        cleaned.pop()
    return cleaned


def _format_markdown_report(report: DebugReport, state: DebuggerState) -> str:
    """Render a human-readable Markdown report from the compiled DebugReport."""
    ver = report.empirical_verification
    ce = report.failing_counterexample
    ce_block = (
        f"- **Source:** `{ce.get('source', 'unknown')}`\n"
        f"- **Status:** `{ce.get('status', 'Unknown')}`\n"
        f"- **Input (`stdin`):**\n```text\n{ce.get('stdin', '').strip()}\n```\n"
        f"- **Expected (`stdout`):**\n```text\n{ce.get('expected', '').strip()}\n```\n"
        f"- **Buggy Output / Error:**\n```text\n{(ce.get('actual') or ce.get('error') or '').strip()}\n```"
        if ce
        else "_No failing counterexample was reproduced._"
    )
    changes = "\n".join(f"- {item}" for item in report.changes_summary) or "- None"
    return (
        f"# Codeforces Debug Report\n\n"
        f"- **Status:** `{report.status}`\n"
        f"- **Initial Triage:** `{report.triage_category}`\n"
        f"- **Confirmed Root Cause:** `{report.root_cause_category}`\n"
        f"- **Empirical Verification:** `{ver['passed']}/{ver['total']}` passed "
        f"(Samples: `{ver['samples_passed']}`, Stress: `{ver['stress_passed']}`)\n"
        f"- **Oracle Validated:** `{report.oracle_validated}`\n"
        f"- **Agent Diagnostic Confidence:** `{report.agent_diagnostic_confidence:.2f}`\n\n"
        f"## Diagnosis\n{report.diagnosis}\n\n"
        f"## Proven Failing Counterexample\n{ce_block}\n\n"
        f"## Changes Made\n{changes}\n\n"
        f"## Fixed Code (`{state['language']}`)\n"
        f"```{state['language']}\n{report.fixed_code}\n```\n"
    )


def build_debugger_graph(
    llm: Any | None = None,
    checkpointer: Any | None = None,
    checkpoint_db: Path | None = None,
):
    """Build and compile the end-to-end Codeforces stress-testing & ReAct debugging graph."""
    base_dir = Path(__file__).resolve().parent
    configure_mlflow(base_dir=base_dir)

    chat_model = llm or get_llm()
    triage_model = chat_model.with_structured_output(ProblemAnalysis)
    generator_model = chat_model.with_structured_output(GeneratorArtifact)
    oracle_model = chat_model.with_structured_output(OracleArtifact)
    react_model = chat_model.bind_tools(INVESTIGATOR_TOOLS)
    proposal_model = chat_model.with_structured_output(RepairProposal)
    raw_tool_node = ToolNode(INVESTIGATOR_TOOLS)

    # ------------------------------------------------------------------
    # Node 1: Triage & Problem Specification Extraction
    # ------------------------------------------------------------------
    @mlflow.trace(name="node.parse_and_triage", span_type="AGENT")
    def parse_and_triage(state: DebuggerState) -> dict:
        analysis: ProblemAnalysis = triage_model.invoke(
            [
                SystemMessage(TRIAGE_SYSTEM_PROMPT),
                HumanMessage(_build_problem_brief(state)),
            ]
        )
        spec_dict = analysis.model_dump()
        return {
            "problem_spec": spec_dict,
            "triage_category": analysis.triage_category,
            "trace_events": [f"triage:{analysis.triage_category}"],
            "messages": [
                HumanMessage(
                    content=(
                        f"Triage complete ({analysis.triage_category}). "
                        f"Initial hypothesis: {analysis.initial_hypothesis}"
                    )
                )
            ],
        }

    def route_after_triage(state: DebuggerState) -> AfterTriageRoute:
        """Deterministic route: run samples if present, otherwise skip directly to stress setup."""
        if state.get("sample_tests"):
            return "run_sample_test"
        return "prepare_stress"

    # ------------------------------------------------------------------
    # Node 2: Step-by-Step Sample Execution (1 sample per step for SQLite)
    # ------------------------------------------------------------------
    @mlflow.trace(name="node.run_sample_test", span_type="CHAIN")
    def run_sample_test(state: DebuggerState) -> dict:
        idx = state["sample_idx"]
        case = state["sample_tests"][idx]
        outcome = run_code_sandboxed(
            language=state["language"],
            source_code=state["buggy_code"],
            stdin=case["stdin"],
            expected_output=case["expected"],
        )
        record = {
            "test_number": idx + 1,
            "name": case.get("name", f"sample_{idx + 1}"),
            "stdin": case["stdin"],
            "expected": case["expected"].strip(),
            "actual": outcome["stdout"],
            "status": outcome["status"],
            "passed": outcome["passed"],
            "error": outcome["stderr"] or outcome["compile_output"],
            "backend": outcome["backend"],
        }
        update: dict[str, Any] = {
            "sample_idx": idx + 1,
            "sample_results": [record],
            "trace_events": [f"sample_{idx + 1}:{outcome['status']}"],
        }
        if not outcome["passed"] and not state.get("failing_counterexample"):
            update["failing_counterexample"] = {
                "source": f"sample_{idx + 1}",
                "stdin": case["stdin"],
                "expected": case["expected"].strip(),
                "actual": outcome["stdout"],
                "status": outcome["status"],
                "error": outcome["stderr"] or outcome["compile_output"],
            }
        return update

    def route_after_sample_test(state: DebuggerState) -> AfterSampleRoute:
        """Stop sample loop as soon as a failure is proven, or move to stress testing if all pass."""
        if state.get("failing_counterexample"):
            return "react_investigator"
        if state["sample_idx"] < len(state["sample_tests"]):
            return "run_sample_test"
        return "prepare_stress"

    # ------------------------------------------------------------------
    # Node 3-4: Parallel Fan-Out (Generator + Brute-Force Oracle)
    # ------------------------------------------------------------------
    @mlflow.trace(name="node.prepare_stress", span_type="CHAIN")
    def prepare_stress(state: DebuggerState) -> dict:
        attempt = state["stress_build_attempts"] + 1
        return {
            "trace_events": [f"prepare_stress_round_{attempt}"],
        }

    @mlflow.trace(name="node.build_generator", span_type="AGENT")
    def build_generator(state: DebuggerState) -> dict:
        spec = json.dumps(state.get("problem_spec", {}), indent=2)
        err = state.get("stress_build_error") or "None"
        artifact: GeneratorArtifact = generator_model.invoke(
            [
                SystemMessage(GENERATOR_SYSTEM_PROMPT),
                HumanMessage(
                    f"Problem:\n{state['problem_statement']}\n\n"
                    f"ProblemSpec:\n{spec}\n\n"
                    f"Previous build error:\n{err}"
                ),
            ]
        )
        return {
            "generator_code": _strip_fences(artifact.python_code),
            "generator_strategy": artifact.strategy,
            "trace_events": ["build_generator:ready"],
        }

    @mlflow.trace(name="node.build_oracle", span_type="AGENT")
    def build_oracle(state: DebuggerState) -> dict:
        spec = json.dumps(state.get("problem_spec", {}), indent=2)
        err = state.get("stress_build_error") or "None"
        artifact: OracleArtifact = oracle_model.invoke(
            [
                SystemMessage(ORACLE_SYSTEM_PROMPT),
                HumanMessage(
                    f"Problem:\n{state['problem_statement']}\n\n"
                    f"ProblemSpec:\n{spec}\n\n"
                    f"Previous build error:\n{err}"
                ),
            ]
        )
        return {
            "oracle_code": _strip_fences(artifact.python_code),
            "oracle_approach": artifact.approach,
            "trace_events": ["build_oracle:ready"],
        }

    # ------------------------------------------------------------------
    # Node 5: Validate Generator & Brute-Force Oracle (Fan-In)
    # ------------------------------------------------------------------
    @mlflow.trace(name="node.validate_stress", span_type="CHAIN")
    def validate_stress(state: DebuggerState) -> dict:
        attempt = state["stress_build_attempts"] + 1
        gen_code = state.get("generator_code", "")
        ora_code = state.get("oracle_code", "")

        # 1. Verify generator produces non-empty valid stdin on seed 0.
        gen_res = run_code_sandboxed("python", gen_code, stdin="0\n")
        if gen_res["status"] != "Accepted" or not gen_res["stdout"].strip():
            err = (
                f"Generator failed on seed 0 ({gen_res['status']}): "
                f"{gen_res['stderr'] or gen_res['compile_output'] or 'empty output'}"
            )
            return {
                "stress_build_attempts": attempt,
                "stress_build_error": err,
                "trace_events": [f"validate_stress:fail_gen_{attempt}"],
            }

        sample_stdin = gen_res["stdout"] + "\n"

        # 2. If official samples exist, verify brute-force oracle matches ALL of them.
        samples = state.get("sample_tests") or []
        if samples:
            for i, s in enumerate(samples, start=1):
                ora_sample = run_code_sandboxed(
                    "python", ora_code, stdin=s["stdin"], expected_output=s["expected"]
                )
                if not ora_sample["passed"]:
                    err = (
                        f"Brute-force oracle failed official sample {i} ({ora_sample['status']}): "
                        f"expected={s['expected'].strip()!r}, got={ora_sample['stdout']!r}, "
                        f"err={ora_sample['stderr'] or ora_sample['compile_output']}"
                    )
                    return {
                        "stress_build_attempts": attempt,
                        "stress_build_error": err,
                        "trace_events": [f"validate_stress:fail_oracle_sample_{attempt}"],
                    }

        # 3. Verify oracle runs cleanly on the seed-0 generated input.
        ora_gen = run_code_sandboxed("python", ora_code, stdin=sample_stdin)
        if ora_gen["status"] != "Accepted":
            err = (
                f"Oracle crashed on generated seed 0 input ({ora_gen['status']}): "
                f"{ora_gen['stderr'] or ora_gen['compile_output']}\nGenerated stdin:\n{sample_stdin}"
            )
            return {
                "stress_build_attempts": attempt,
                "stress_build_error": err,
                "trace_events": [f"validate_stress:fail_oracle_gen_{attempt}"],
            }

        return {
            "stress_build_attempts": attempt,
            "stress_build_error": "",
            "trace_events": [f"validate_stress:ok_{attempt}"],
        }

    def route_after_validate(state: DebuggerState) -> AfterValidateRoute:
        """Retry generator/oracle build up to limit, otherwise run stress loop or escalate."""
        if state.get("stress_build_error"):
            if state["stress_build_attempts"] < state["max_stress_build_attempts"]:
                return "prepare_stress"
            return "react_investigator"
        return "run_stress_case"

    # ------------------------------------------------------------------
    # Node 6: Step-by-Step Stress Case Loop (1 case per step)
    # ------------------------------------------------------------------
    @mlflow.trace(name="node.run_stress_case", span_type="CHAIN")
    def run_stress_case(state: DebuggerState) -> dict:
        idx = state["stress_idx"]
        gen_out = run_code_sandboxed("python", state["generator_code"], stdin=f"{idx}\n")
        if gen_out["status"] != "Accepted" or not gen_out["stdout"].strip():
            return {
                "stress_idx": idx + 1,
                "stress_exhausted": (idx + 1) >= state["max_stress_cases"],
                "trace_events": [f"stress_{idx}:gen_error"],
            }

        gen_stdin = gen_out["stdout"].strip() + "\n"
        ora_out = run_code_sandboxed("python", state["oracle_code"], stdin=gen_stdin)
        if ora_out["status"] != "Accepted":
            return {
                "stress_idx": idx + 1,
                "stress_exhausted": (idx + 1) >= state["max_stress_cases"],
                "trace_events": [f"stress_{idx}:oracle_error"],
            }

        expected_out = ora_out["stdout"]
        labeled_case = {
            "name": f"stress_{idx}",
            "stdin": gen_stdin,
            "expected": expected_out,
        }

        buggy_out = run_code_sandboxed(
            language=state["language"],
            source_code=state["buggy_code"],
            stdin=gen_stdin,
            expected_output=expected_out,
        )

        update: dict[str, Any] = {
            "stress_idx": idx + 1,
            "generated_tests": [labeled_case],
            "stress_exhausted": (idx + 1) >= state["max_stress_cases"],
            "trace_events": [f"stress_{idx}:{buggy_out['status']}"],
        }
        if not buggy_out["passed"]:
            update["failing_counterexample"] = {
                "source": f"stress_{idx}",
                "stdin": gen_stdin.strip(),
                "expected": expected_out.strip(),
                "actual": buggy_out["stdout"],
                "status": buggy_out["status"],
                "error": buggy_out["stderr"] or buggy_out["compile_output"],
            }
        return update

    def route_after_stress(state: DebuggerState) -> AfterStressRoute:
        """Stop stress loop on first counterexample or once max_stress_cases is reached."""
        if state.get("failing_counterexample"):
            return "react_investigator"
        if state["stress_idx"] < state["max_stress_cases"]:
            return "run_stress_case"
        return "react_investigator"

    # ------------------------------------------------------------------
    # Node 7: Day 4 Evidence-Driven ReAct Investigation Loop
    # ------------------------------------------------------------------
    @mlflow.trace(name="node.react_investigator", span_type="AGENT")
    def react_investigator(state: DebuggerState) -> dict:
        if state["react_tool_calls"] >= state["max_react_tool_calls"]:
            return {
                "messages": [AIMessage(content="Tool-call budget reached. READY_TO_REPAIR")],
                "trace_events": ["react:budget_reached"],
            }

        evidence_msg = HumanMessage(
            content=f"Current evidence snapshot:\n\n{_format_evidence_summary(state)}"
        )
        history = _clean_messages_for_model(state["messages"])
        response = react_model.invoke(
            [
                SystemMessage(REACT_SYSTEM_PROMPT),
                evidence_msg,
                *history,
            ]
        )
        return {
            "messages": [response],
            "trace_events": [
                "react:tool_call" if getattr(response, "tool_calls", None) else "react:ready"
            ],
        }

    @mlflow.trace(name="node.investigator_tools", span_type="TOOL")
    def investigator_tools(state: DebuggerState) -> dict:
        result = raw_tool_node.invoke(state)
        tool_msgs = result.get("messages", [])
        update: dict[str, Any] = {
            "messages": tool_msgs,
            "react_tool_calls": state["react_tool_calls"] + len(tool_msgs),
        }

        # If compare_buggy_and_oracle discovered a counterexample, promote it to state.
        if not state.get("failing_counterexample"):
            for msg in tool_msgs:
                if isinstance(msg, ToolMessage):
                    try:
                        payload = json.loads(msg.content)
                    except Exception:
                        continue
                    if payload.get("available") and payload.get("matched") is False:
                        update["failing_counterexample"] = {
                            "source": "react_probe",
                            "stdin": str(payload.get("stdin", "")).strip(),
                            "expected": str(payload.get("expected_from_oracle", "")).strip(),
                            "actual": str(payload.get("buggy_stdout", "")).strip(),
                            "status": str(payload.get("buggy_status", "Wrong Answer")),
                            "error": str(payload.get("buggy_stderr", "")).strip(),
                        }
                        break
        return update

    def route_after_react(state: DebuggerState) -> AfterReactRoute:
        last = state["messages"][-1]
        if (
            isinstance(last, AIMessage)
            and getattr(last, "tool_calls", None)
            and state["react_tool_calls"] < state["max_react_tool_calls"]
        ):
            return "investigator_tools"
        return "propose_repair"

    # ------------------------------------------------------------------
    # Node 8: Structured RepairProposal Synthesis
    # ------------------------------------------------------------------
    @mlflow.trace(name="node.propose_repair", span_type="AGENT")
    def propose_repair(state: DebuggerState) -> dict:
        history = _clean_messages_for_model(state["messages"])
        proposal: RepairProposal = proposal_model.invoke(
            [
                SystemMessage(PROPOSAL_SYSTEM_PROMPT),
                HumanMessage(_format_evidence_summary(state)),
                *history,
                HumanMessage("Return the structured RepairProposal based strictly on the evidence above."),
            ]
        )
        return {
            "diagnosis": proposal.diagnosis,
            "root_cause_category": proposal.root_cause_category,
            "confidence": proposal.confidence,
            "oracle_validated": proposal.oracle_validated,
            "fixed_code": _strip_fences(proposal.fixed_code),
            "changes_summary": proposal.changes_summary,
            "trace_events": [f"propose_repair:attempt_{state['repair_attempt'] + 1}"],
        }

    # ------------------------------------------------------------------
    # Node 9: Deterministic Independent Post-Proposal Verifier
    # ------------------------------------------------------------------
    @mlflow.trace(name="node.verify_fix", span_type="CHAIN")
    def verify_fix(state: DebuggerState) -> dict:
        fixed_code = state.get("fixed_code", "")
        attempt = state["repair_attempt"] + 1

        # Build deduplicated suite: samples + generated stress tests + discovered counterexample.
        suite: list[dict] = []
        seen_stdins: set[str] = set()

        for i, s in enumerate(state.get("sample_tests") or [], start=1):
            key = normalize_output(s["stdin"])
            if key not in seen_stdins:
                seen_stdins.add(key)
                suite.append(
                    {
                        "name": s.get("name", f"sample_{i}"),
                        "kind": "sample",
                        "stdin": s["stdin"],
                        "expected": s["expected"],
                    }
                )

        ce = state.get("failing_counterexample")
        if ce and ce.get("stdin") and ce.get("expected") is not None:
            key = normalize_output(ce["stdin"])
            if key not in seen_stdins:
                seen_stdins.add(key)
                suite.append(
                    {
                        "name": ce.get("source", "counterexample"),
                        "kind": "counterexample",
                        "stdin": ce["stdin"].rstrip() + "\n",
                        "expected": ce["expected"],
                    }
                )

        for i, g in enumerate(state.get("generated_tests") or []):
            key = normalize_output(g["stdin"])
            if key not in seen_stdins:
                seen_stdins.add(key)
                suite.append(
                    {
                        "name": g.get("name", f"stress_{i}"),
                        "kind": "stress",
                        "stdin": g["stdin"],
                        "expected": g["expected"],
                    }
                )

        results: list[dict] = []
        first_failure: dict | None = None
        for case in suite:
            outcome = run_code_sandboxed(
                language=state["language"],
                source_code=fixed_code,
                stdin=case["stdin"],
                expected_output=case["expected"],
            )
            entry = {
                "name": case["name"],
                "kind": case["kind"],
                "passed": outcome["passed"],
                "status": outcome["status"],
                "expected": case["expected"].strip(),
                "actual": outcome["stdout"],
                "error": outcome["stderr"] or outcome["compile_output"],
            }
            results.append(entry)
            if not outcome["passed"] and first_failure is None:
                first_failure = {**entry, "stdin": case["stdin"].strip()}

        passed_count = sum(1 for r in results if r["passed"])
        total_count = len(results)
        verified = total_count > 0 and passed_count == total_count

        update: dict[str, Any] = {
            "repair_attempt": attempt,
            "verified": verified,
            "passed_count": passed_count,
            "total_count": total_count,
            "verification_results": results,
            "trace_events": [f"verify_fix:{passed_count}/{total_count}"],
        }

        if not verified and attempt < state["max_repair_attempts"]:
            # Reset ReAct tool-call budget for the self-correction cycle and feed failure evidence.
            update["react_tool_calls"] = 0
            failure_detail = json.dumps(first_failure, indent=2) if first_failure else "No test cases ran."
            update["messages"] = [
                HumanMessage(
                    content=(
                        f"Verification failed on repair attempt {attempt} "
                        f"({passed_count}/{total_count} passed).\n"
                        f"First failing test:\n{failure_detail}\n\n"
                        "Inspect why this fix failed and gather any needed probe evidence before proposing a revised fix."
                    )
                )
            ]

        return update

    def route_after_verify(state: DebuggerState) -> AfterVerifyRoute:
        """Retry repair autonomously when verification fails and budget remains; else finalize."""
        if not state["verified"] and state["repair_attempt"] < state["max_repair_attempts"]:
            return "react_investigator"
        return "finalize_report"

    # ------------------------------------------------------------------
    # Node 10: Final Report Compiler
    # ------------------------------------------------------------------
    @mlflow.trace(name="node.finalize_report", span_type="CHAIN")
    def finalize_report(state: DebuggerState) -> dict:
        results = state.get("verification_results") or []
        sample_res = [r for r in results if r.get("kind") == "sample"]
        stress_res = [r for r in results if r.get("kind") != "sample"]

        sample_str = (
            f"{sum(1 for r in sample_res if r['passed'])}/{len(sample_res)}"
            if sample_res
            else "0/0 (none provided)"
        )
        stress_str = f"{sum(1 for r in stress_res if r['passed'])}/{len(stress_res)}"

        if state["verified"]:
            status = "verified_fix"
        elif state.get("failing_counterexample"):
            status = "unverified_best_effort"
        else:
            status = "no_failure_reproduced"

        report = DebugReport(
            status=status,
            triage_category=state.get("triage_category", "unknown"),
            root_cause_category=state.get("root_cause_category", "unknown"),
            diagnosis=state.get("diagnosis", ""),
            failing_counterexample=state.get("failing_counterexample"),
            changes_summary=state.get("changes_summary", []),
            fixed_code=state.get("fixed_code", state["buggy_code"]),
            empirical_verification={
                "verified": state["verified"],
                "passed": state["passed_count"],
                "total": state["total_count"],
                "samples_passed": sample_str,
                "stress_passed": stress_str,
            },
            agent_diagnostic_confidence=float(state.get("confidence", 0.0)),
            oracle_validated=bool(state.get("oracle_validated", True)),
        )
        markdown = _format_markdown_report(report, state)
        return {
            "final_report": report.model_dump(),
            "final_report_markdown": markdown,
            "trace_events": [f"finalize:{status}"],
        }

    # ------------------------------------------------------------------
    # Assemble StateGraph
    # ------------------------------------------------------------------
    builder = StateGraph(DebuggerState)
    builder.add_node("parse_and_triage", parse_and_triage)
    builder.add_node("run_sample_test", run_sample_test)
    builder.add_node("prepare_stress", prepare_stress)
    builder.add_node("build_generator", build_generator)
    builder.add_node("build_oracle", build_oracle)
    builder.add_node("validate_stress", validate_stress)
    builder.add_node("run_stress_case", run_stress_case)
    builder.add_node("react_investigator", react_investigator)
    builder.add_node("investigator_tools", investigator_tools)
    builder.add_node("propose_repair", propose_repair)
    builder.add_node("verify_fix", verify_fix)
    builder.add_node("finalize_report", finalize_report)

    builder.add_edge(START, "parse_and_triage")
    builder.add_conditional_edges(
        "parse_and_triage",
        route_after_triage,
        {
            "run_sample_test": "run_sample_test",
            "prepare_stress": "prepare_stress",
        },
    )
    builder.add_conditional_edges(
        "run_sample_test",
        route_after_sample_test,
        {
            "run_sample_test": "run_sample_test",
            "prepare_stress": "prepare_stress",
            "react_investigator": "react_investigator",
        },
    )

    # Parallel fan-out & fan-in (Day 2)
    builder.add_edge("prepare_stress", "build_generator")
    builder.add_edge("prepare_stress", "build_oracle")
    builder.add_edge("build_generator", "validate_stress")
    builder.add_edge("build_oracle", "validate_stress")

    builder.add_conditional_edges(
        "validate_stress",
        route_after_validate,
        {
            "prepare_stress": "prepare_stress",
            "run_stress_case": "run_stress_case",
            "react_investigator": "react_investigator",
        },
    )
    builder.add_conditional_edges(
        "run_stress_case",
        route_after_stress,
        {
            "run_stress_case": "run_stress_case",
            "react_investigator": "react_investigator",
        },
    )

    # ReAct Sub-Loop (Day 4)
    builder.add_conditional_edges(
        "react_investigator",
        route_after_react,
        {
            "investigator_tools": "investigator_tools",
            "propose_repair": "propose_repair",
        },
    )
    builder.add_edge("investigator_tools", "react_investigator")

    # Proposal -> Independent Verifier -> Bounded Retry or Finalize
    builder.add_edge("propose_repair", "verify_fix")
    builder.add_conditional_edges(
        "verify_fix",
        route_after_verify,
        {
            "react_investigator": "react_investigator",
            "finalize_report": "finalize_report",
        },
    )
    builder.add_edge("finalize_report", END)

    if checkpointer is None:
        db_path = checkpoint_db or (base_dir / ".checkpoints" / "hw2_debugger.sqlite")
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        checkpointer = SqliteSaver(conn)

    return builder.compile(checkpointer=checkpointer)


def make_initial_state(
    problem_statement: str,
    buggy_code: str,
    language: str = "python",
    sample_tests: list[dict] | None = None,
    *,
    max_stress_build_attempts: int = 2,
    max_stress_cases: int = 12,
    max_react_tool_calls: int = 4,
    max_repair_attempts: int = 3,
) -> DebuggerState:
    """Create a clean initial DebuggerState with explicit bounds."""
    return {
        "messages": [],
        "problem_statement": problem_statement.strip(),
        "buggy_code": buggy_code.strip(),
        "language": language,  # type: ignore[typeddict-item]
        "sample_tests": sample_tests or [],
        "sample_idx": 0,
        "sample_results": [],
        "trace_events": [],
        "stress_build_attempts": 0,
        "stress_idx": 0,
        "generated_tests": [],
        "stress_exhausted": False,
        "react_tool_calls": 0,
        "repair_attempt": 0,
        "verified": False,
        "passed_count": 0,
        "total_count": 0,
        "verification_results": [],
        "max_stress_build_attempts": max_stress_build_attempts,
        "max_stress_cases": max_stress_cases,
        "max_react_tool_calls": max_react_tool_calls,
        "max_repair_attempts": max_repair_attempts,
    }


def save_graph_png(graph: Any, output_path: Path | None = None) -> Path:
    """Render the compiled LangGraph topology to a high-DPI PNG inside the agent folder."""
    target = output_path or (Path(__file__).resolve().parent / "images" / "debugger_graph.png")
    target.parent.mkdir(parents=True, exist_ok=True)

    # Prefer LangGraph's built-in Mermaid-to-PNG if available, else crisp NetworkX fallback.
    drawable = graph.get_graph()
    flow = nx.DiGraph((edge.source, edge.target) for edge in drawable.edges)

    # Clean deterministic coordinates for crisp left-to-right readability,
    # with automatic BFS fallback if any node is added later.
    fixed_positions: dict[str, tuple[float, float]] = {
        "__start__": (0.0, 0.0),
        "parse_and_triage": (1.4, 0.0),
        "run_sample_test": (2.9, 1.3),
        "prepare_stress": (2.9, -1.2),
        "build_generator": (4.4, -0.5),
        "build_oracle": (4.4, -1.9),
        "validate_stress": (5.9, -1.2),
        "run_stress_case": (7.4, -1.2),
        "react_investigator": (8.9, 0.3),
        "investigator_tools": (8.9, 1.8),
        "propose_repair": (10.5, 0.3),
        "verify_fix": (12.0, 0.3),
        "finalize_report": (13.6, 0.3),
        "__end__": (15.0, 0.3),
    }

    layers: dict[str, int] = {}
    for layer_idx, nodes in enumerate(nx.bfs_layers(flow, "__start__")):
        for node in nodes:
            layers[node] = layer_idx

    if all(n in fixed_positions for n in flow.nodes):
        positions = {n: fixed_positions[n] for n in flow.nodes}
    else:
        for node in flow.nodes:
            flow.nodes[node]["layer"] = layers.get(node, 0)
        positions = nx.multipartite_layout(flow, subset_key="layer", align="vertical")

    labels = {}
    for key, node in drawable.nodes.items():
        if key == "__start__":
            labels[key] = "START"
        elif key == "__end__":
            labels[key] = "END"
        else:
            labels[key] = node.name.replace("_", "\n")

    node_colors = []
    for node in flow.nodes:
        if node in ("__start__", "__end__"):
            node_colors.append("#bae6fd")
        elif node in ("build_generator", "build_oracle"):
            node_colors.append("#fde68a")
        elif node in ("run_sample_test", "validate_stress", "run_stress_case", "verify_fix"):
            node_colors.append("#bbf7d0")
        elif node in ("react_investigator", "investigator_tools"):
            node_colors.append("#ddd6fe")
        else:
            node_colors.append("#dbeafe")

    fig, ax = plt.subplots(figsize=(18, 9), dpi=180)
    nx.draw_networkx_nodes(
        flow,
        positions,
        node_color=node_colors,
        edgecolors="#1e293b",
        linewidths=1.4,
        node_size=3400,
        ax=ax,
    )
    nx.draw_networkx_labels(
        flow,
        positions,
        labels=labels,
        font_size=8,
        font_weight="bold",
        font_color="#0f172a",
        ax=ax,
    )

    # Separate forward edges from back-edges / self-loops for readability.
    forward_edges = [
        (u, v) for u, v in flow.edges if layers.get(u, 0) < layers.get(v, 0)
    ]
    back_edges = [
        (u, v) for u, v in flow.edges if layers.get(u, 0) >= layers.get(v, 0)
    ]

    nx.draw_networkx_edges(
        flow,
        positions,
        edgelist=forward_edges,
        edge_color="#334155",
        arrows=True,
        arrowsize=16,
        width=1.4,
        connectionstyle="arc3,rad=0.05",
        node_size=3400,
        ax=ax,
    )
    nx.draw_networkx_edges(
        flow,
        positions,
        edgelist=back_edges,
        edge_color="#dc2626",
        style="dashed",
        arrows=True,
        arrowsize=16,
        width=1.4,
        connectionstyle="arc3,rad=0.28",
        node_size=3400,
        ax=ax,
    )

    edge_labels = {
        (edge.source, edge.target): edge.data
        for edge in drawable.edges
        if edge.data and layers.get(edge.source, 0) < layers.get(edge.target, 0)
    }
    nx.draw_networkx_edge_labels(
        flow,
        positions,
        edge_labels=edge_labels,
        font_size=7,
        font_color="#1e293b",
        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85},
        ax=ax,
    )

    ax.set_title(
        "HW2 Codeforces Stress-Testing & ReAct Debugging Agent\n"
        "(Blue: LLM/Control | Yellow: Parallel Fan-Out | Green: Judge0 Verification | Purple: ReAct Loop | Red Dashed: Bounded Loops)",
        fontsize=11,
        fontweight="bold",
        pad=14,
    )
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(target, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return target
