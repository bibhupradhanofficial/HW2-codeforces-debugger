"""End-to-end deterministic tests for the HW2 Debugger Agent."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver

_AGENT_DIR = Path(__file__).resolve().parent
if str(_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_DIR))

from graph import build_debugger_graph, make_initial_state, save_graph_png  # noqa: E402
from sample_cases import SAMPLE_CASES  # noqa: E402
from schemas import (  # noqa: E402
    GeneratorArtifact,
    OracleArtifact,
    ProblemAnalysis,
    RepairProposal,
)


class _ScriptedRunnable:
    """Minimal runnable wrapper mimicking with_structured_output / bind_tools."""

    def __init__(self, handler):
        self._handler = handler

    def invoke(self, messages: Any, **kwargs) -> Any:
        return self._handler(messages)


class ScriptedWorkshopLLM:
    """Deterministic fake LLM that drives real Python/Judge0 execution end-to-end."""

    def __init__(self, scenario: str, fail_first_repair: bool = False):
        self.scenario = scenario
        self.fail_first_repair = fail_first_repair
        self.repair_calls = 0

    def with_structured_output(self, schema: type) -> _ScriptedRunnable:
        name = schema.__name__

        def handle(messages: Any) -> Any:
            if name == "ProblemAnalysis":
                return ProblemAnalysis(
                    triage_category="logic_wrong_answer"
                    if self.scenario != "failing_sample"
                    else "complexity_or_edge",
                    input_format_summary="See problem statement",
                    output_format_summary="Single integer",
                    has_unique_output=True,
                    small_bounds_for_brute_force="n <= 6",
                    likely_corner_cases=["n=1", "duplicates", "2-element subarray"],
                    initial_hypothesis="Boundary or state-transition bug.",
                )

            if name == "GeneratorArtifact":
                if self.scenario == "hidden_bug_passing_samples":
                    code = (
                        "import random, sys\n"
                        "seed = int(sys.stdin.read().strip())\n"
                        "rng = random.Random(seed)\n"
                        "if seed == 0:\n"
                        "    print('1 6')\n"
                        "    print('3 4')\n"
                        "else:\n"
                        "    n = rng.randint(1, 5)\n"
                        "    cap = rng.randint(3, 12)\n"
                        "    print(n, cap)\n"
                        "    for _ in range(n):\n"
                        "        print(rng.randint(1, cap), rng.randint(1, 20))\n"
                    )
                else:
                    # Rotated sorted array generator (no_samples scenario)
                    code = (
                        "import random, sys\n"
                        "seed = int(sys.stdin.read().strip())\n"
                        "rng = random.Random(seed)\n"
                        "if seed == 0:\n"
                        "    print('2 1')\n"
                        "    print('3 1')\n"
                        "else:\n"
                        "    n = rng.randint(1, 7)\n"
                        "    arr = sorted(rng.sample(range(-10, 20), n))\n"
                        "    k = rng.randint(0, n - 1)\n"
                        "    rot = arr[k:] + arr[:k]\n"
                        "    target = rng.choice(rot) if seed % 2 == 0 else 99\n"
                        "    print(n, target)\n"
                        "    print(*rot)\n"
                    )
                return GeneratorArtifact(
                    strategy="Seed 0 probes minimal corner case; seeds 1+ generate random small inputs.",
                    python_code=code,
                )

            if name == "OracleArtifact":
                if self.scenario == "hidden_bug_passing_samples":
                    code = (
                        "import sys\n"
                        "n, cap = map(int, input().split())\n"
                        "items = [tuple(map(int, input().split())) for _ in range(n)]\n"
                        "best = 0\n"
                        "for mask in range(1 << n):\n"
                        "    tw = sum(items[i][0] for i in range(n) if (mask >> i) & 1)\n"
                        "    tv = sum(items[i][1] for i in range(n) if (mask >> i) & 1)\n"
                        "    if tw <= cap and tv > best:\n"
                        "        best = tv\n"
                        "print(best)\n"
                    )
                else:
                    code = (
                        "n, target = map(int, input().split())\n"
                        "nums = list(map(int, input().split()))\n"
                        "print(nums.index(target) if target in nums else -1)\n"
                    )
                return OracleArtifact(
                    approach="Exhaustive O(2^n) / O(n) brute-force directly from definition.",
                    python_code=code,
                )

            if name == "RepairProposal":
                self.repair_calls += 1
                if self.scenario == "failing_sample":
                    fixed = (
                        "n = int(input())\n"
                        "nums = list(map(int, input().split()))\n"
                        "if n == 1:\n"
                        "    print(nums[0])\n"
                        "else:\n"
                        "    dp = [0] * n\n"
                        "    dp[0] = nums[0]\n"
                        "    dp[1] = max(nums[0], nums[1])\n"
                        "    for i in range(2, n):\n"
                        "        dp[i] = max(dp[i - 1], dp[i - 2] + nums[i])\n"
                        "    print(dp[n - 1])\n"
                    )
                    return RepairProposal(
                        diagnosis="dp[1] is accessed unconditionally, raising IndexError when n == 1.",
                        root_cause_category="runtime_error",
                        counterexample_input="1\n100",
                        expected_output="100",
                        buggy_output_or_error="IndexError",
                        oracle_validated=True,
                        confidence=0.95,
                        changes_summary=["Guard n == 1 before indexing dp[1]."],
                        fixed_code=fixed,
                    )

                if self.scenario == "hidden_bug_passing_samples":
                    fixed = (
                        "n, cap = map(int, input().split())\n"
                        "items = [tuple(map(int, input().split())) for _ in range(n)]\n"
                        "dp = [0] * (cap + 1)\n"
                        "for w, v in items:\n"
                        "    for c in range(cap, w - 1, -1):\n"
                        "        dp[c] = max(dp[c], dp[c - w] + v)\n"
                        "print(dp[cap])\n"
                    )
                    return RepairProposal(
                        diagnosis="Forward capacity loop reuses the same item multiple times.",
                        root_cause_category="logic_wrong_answer",
                        counterexample_input="1 6\n3 4",
                        expected_output="4",
                        buggy_output_or_error="8",
                        oracle_validated=True,
                        confidence=0.98,
                        changes_summary=["Iterate capacity c downward from cap to w."],
                        fixed_code=fixed,
                    )

                # no_samples scenario (optionally fail attempt 1 to test bounded self-repair!)
                if self.fail_first_repair and self.repair_calls == 1:
                    still_broken = SAMPLE_CASES["no_samples"]["buggy_code"]
                    return RepairProposal(
                        diagnosis="First incomplete attempt.",
                        root_cause_category="logic_wrong_answer",
                        counterexample_input="2 1\n3 1",
                        expected_output="1",
                        buggy_output_or_error="-1",
                        oracle_validated=True,
                        confidence=0.5,
                        changes_summary=["No effective change yet."],
                        fixed_code=still_broken,
                    )

                fixed = (
                    "n, target = map(int, input().split())\n"
                    "nums = list(map(int, input().split()))\n"
                    "left, right = 0, n - 1\n"
                    "ans = -1\n"
                    "while left <= right:\n"
                    "    mid = (left + right) // 2\n"
                    "    if nums[mid] == target:\n"
                    "        ans = mid\n"
                    "        break\n"
                    "    if nums[left] <= nums[mid]:\n"
                    "        if nums[left] <= target < nums[mid]:\n"
                    "            right = mid - 1\n"
                    "        else:\n"
                    "            left = mid + 1\n"
                    "    else:\n"
                    "        if nums[mid] < target <= nums[right]:\n"
                    "            left = mid + 1\n"
                    "        else:\n"
                    "            right = mid - 1\n"
                    "print(ans)\n"
                )
                return RepairProposal(
                    diagnosis="Strict inequality nums[left] < nums[mid] fails when left == mid (2-element range).",
                    root_cause_category="logic_wrong_answer",
                    counterexample_input="2 1\n3 1",
                    expected_output="1",
                    buggy_output_or_error="-1",
                    oracle_validated=True,
                    confidence=0.97,
                    changes_summary=["Change nums[left] < nums[mid] to nums[left] <= nums[mid]."],
                    fixed_code=fixed,
                )

            raise ValueError(f"Unexpected schema: {name}")

        return _ScriptedRunnable(handle)

    def bind_tools(self, tools: list) -> _ScriptedRunnable:
        def handle(messages: Any) -> AIMessage:
            # Make one ReAct tool probe if none has happened yet in this cycle, then finish.
            text = "\n".join(str(getattr(m, "content", "")) for m in messages)
            has_tool_obs = any(m.__class__.__name__ == "ToolMessage" for m in messages)
            if not has_tool_obs and "failing_counterexample" not in text.lower():
                probe = "1\n100\n" if self.scenario == "failing_sample" else "2 1\n3 1\n"
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_probe_1",
                            "name": "run_buggy_on_input",
                            "args": {"stdin": probe},
                        }
                    ],
                )
            return AIMessage(content="Evidence confirmed. READY_TO_REPAIR")

        return _ScriptedRunnable(handle)


def test_graph_png_export(tmp_path: Path) -> None:
    db = tmp_path / "graph_export.sqlite"
    conn = sqlite3.connect(db, check_same_thread=False)
    graph = build_debugger_graph(
        llm=ScriptedWorkshopLLM("failing_sample"),
        checkpointer=SqliteSaver(conn),
    )
    out = save_graph_png(graph, output_path=tmp_path / "test_graph.png")
    conn.close()
    assert out.exists() and out.stat().st_size > 10_000


def test_failing_sample_flow(tmp_path: Path) -> None:
    case = SAMPLE_CASES["failing_sample"]
    conn = sqlite3.connect(tmp_path / "s1.sqlite", check_same_thread=False)
    graph = build_debugger_graph(
        llm=ScriptedWorkshopLLM("failing_sample"),
        checkpointer=SqliteSaver(conn),
    )
    state = make_initial_state(
        case["problem_statement"],
        case["buggy_code"],
        case["language"],
        case["sample_tests"],
    )
    final = graph.invoke(state, {"configurable": {"thread_id": "t-sample"}, "recursion_limit": 40})
    conn.close()

    assert final["failing_counterexample"]["source"] == "sample_2"
    assert final["verified"] is True
    assert final["passed_count"] == 2
    assert final["final_report"]["status"] == "verified_fix"


def test_hidden_bug_stress_test_flow(tmp_path: Path) -> None:
    case = SAMPLE_CASES["hidden_bug_passing_samples"]
    conn = sqlite3.connect(tmp_path / "s2.sqlite", check_same_thread=False)
    graph = build_debugger_graph(
        llm=ScriptedWorkshopLLM("hidden_bug_passing_samples"),
        checkpointer=SqliteSaver(conn),
    )
    state = make_initial_state(
        case["problem_statement"],
        case["buggy_code"],
        case["language"],
        case["sample_tests"],
        max_stress_cases=6,
    )
    chunks = list(
        graph.stream(
            state,
            {"configurable": {"thread_id": "t-hidden"}, "recursion_limit": 50},
            stream_mode="updates",
        )
    )
    final = graph.get_state({"configurable": {"thread_id": "t-hidden"}}).values
    conn.close()

    assert any("build_generator" in c for c in chunks)
    assert any("build_oracle" in c for c in chunks)
    assert "build_generator:ready" in final["trace_events"]
    assert "build_oracle:ready" in final["trace_events"]
    assert final["failing_counterexample"]["source"] == "stress_0"
    assert final["verified"] is True
    assert final["passed_count"] == final["total_count"] >= 3
    assert final["final_report"]["status"] == "verified_fix"


def test_no_samples_flow_and_autonomous_retry(tmp_path: Path) -> None:
    case = SAMPLE_CASES["no_samples"]
    conn = sqlite3.connect(tmp_path / "s3.sqlite", check_same_thread=False)
    graph = build_debugger_graph(
        llm=ScriptedWorkshopLLM("no_samples", fail_first_repair=True),
        checkpointer=SqliteSaver(conn),
    )
    state = make_initial_state(
        case["problem_statement"],
        case["buggy_code"],
        case["language"],
        case["sample_tests"],  # []
        max_stress_cases=5,
        max_repair_attempts=3,
    )
    final = graph.invoke(state, {"configurable": {"thread_id": "t-nosample"}, "recursion_limit": 60})
    conn.close()

    assert final["sample_results"] == []
    assert final["failing_counterexample"]["source"] == "stress_0"
    assert final["repair_attempt"] == 2
    assert final["verified"] is True
    assert final["final_report"]["status"] == "verified_fix"
