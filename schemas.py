"""Typed graph state, route contracts, and Pydantic structured output schemas."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

Language = Literal["python", "cpp14", "java11"]
BugCategory = Literal[
    "syntax_or_compile",
    "runtime_error",
    "logic_wrong_answer",
    "complexity_or_edge",
]

AfterTriageRoute = Literal["run_sample_test", "prepare_stress"]
AfterSampleRoute = Literal["run_sample_test", "prepare_stress", "react_investigator"]
AfterValidateRoute = Literal["prepare_stress", "run_stress_case", "react_investigator"]
AfterStressRoute = Literal["run_stress_case", "react_investigator"]
AfterReactRoute = Literal["investigator_tools", "propose_repair"]
AfterVerifyRoute = Literal["react_investigator", "finalize_report"]


class ProblemAnalysis(BaseModel):
    """Structured problem specification and initial bug triage."""

    triage_category: BugCategory = Field(
        description="Primary suspected defect category."
    )
    input_format_summary: str = Field(
        description="Exact stdin structure (e.g. leading t testcases, line layout, 0/1-indexing)."
    )
    output_format_summary: str = Field(
        description="Exact stdout format expected by the problem."
    )
    has_unique_output: bool = Field(
        description="True if each valid input has a single exact expected output; False if multiple outputs are valid."
    )
    small_bounds_for_brute_force: str = Field(
        description="Small parameter bounds safe for an exhaustive brute-force Python oracle (e.g. 'n <= 7, values in [-10, 10]')."
    )
    likely_corner_cases: list[str] = Field(
        description="Concrete edge cases implied by the constraints (e.g. 'n=1', 'all equal', 'negative values')."
    )
    initial_hypothesis: str = Field(
        description="Concise initial hypothesis about where the submitted code may fail."
    )


class GeneratorArtifact(BaseModel):
    """Standalone Python test-case generator produced for stress testing."""

    strategy: str = Field(
        description="Summary of edge cases for early seeds (0..3) and random small cases for seeds 4+."
    )
    python_code: str = Field(
        description="Complete Python 3 script reading integer seed from stdin and printing one valid test input to stdout. No Markdown fences."
    )


class OracleArtifact(BaseModel):
    """Literal brute-force Python reference oracle for small generated inputs."""

    approach: str = Field(
        description="Why this brute-force/exhaustive approach directly mirrors the problem statement."
    )
    python_code: str = Field(
        description="Complete Python 3 script reading one test input from stdin and printing the exact expected output. No Markdown fences."
    )


class RepairProposal(BaseModel):
    """Evidence-grounded diagnosis and candidate fix produced after investigation."""

    diagnosis: str = Field(
        description="Clear root-cause explanation supported strictly by observed execution evidence."
    )
    root_cause_category: BugCategory = Field(
        description="Confirmed defect category based on observed behavior."
    )
    counterexample_input: str = Field(
        description="Concrete failing stdin (or 'none' if no failure was reproduced)."
    )
    expected_output: str = Field(
        description="Expected stdout for the counterexample."
    )
    buggy_output_or_error: str = Field(
        description="Actual stdout, runtime error, or compile error observed from the original code."
    )
    oracle_validated: bool = Field(
        description="True if the expected output was verified to obey the problem statement (important when no official samples were provided)."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Diagnostic confidence in [0, 1]. Never treated as proof until verify_fix runs.",
    )
    changes_summary: list[str] = Field(
        description="Bullet list of exact code changes made to fix the defect."
    )
    fixed_code: str = Field(
        description="Complete fixed program in the user's target language without Markdown fences."
    )


class DebugReport(BaseModel):
    """Final compiled debugging report combining diagnosis and empirical proof."""

    status: Literal["verified_fix", "unverified_best_effort", "no_failure_reproduced"]
    triage_category: str
    root_cause_category: str
    diagnosis: str
    failing_counterexample: dict | None = None
    changes_summary: list[str]
    fixed_code: str
    empirical_verification: dict
    agent_diagnostic_confidence: float
    oracle_validated: bool


class DebuggerState(TypedDict):
    """Explicit shared state for the Codeforces stress-testing & ReAct debugger."""

    # Conversation & ReAct evidence trail
    messages: Annotated[list[AnyMessage], add_messages]

    # Problem inputs
    problem_statement: str
    buggy_code: str
    language: Language
    sample_tests: list[dict]

    # Step 1: Triage & Extracted Spec
    problem_spec: NotRequired[dict]
    triage_category: NotRequired[str]

    # Step 2: Sample execution (1 per graph step for SQLite checkpointing)
    sample_idx: int
    sample_results: Annotated[list[dict], operator.add]

    # Step 3-6: Stress-test artifacts (parallel reducer) & stress loop
    trace_events: Annotated[list[str], operator.add]
    generator_code: NotRequired[str]
    oracle_code: NotRequired[str]
    generator_strategy: NotRequired[str]
    oracle_approach: NotRequired[str]
    stress_build_attempts: int
    stress_build_error: NotRequired[str]
    stress_idx: int
    generated_tests: Annotated[list[dict], operator.add]
    stress_exhausted: bool

    # Proven counterexample (from sample, stress loop, or ReAct tool probe)
    failing_counterexample: NotRequired[dict]

    # Step 7: ReAct budget tracking
    react_tool_calls: int

    # Step 8-9: Repair proposal & independent verification
    repair_attempt: int
    diagnosis: NotRequired[str]
    root_cause_category: NotRequired[str]
    confidence: NotRequired[float]
    oracle_validated: NotRequired[bool]
    fixed_code: NotRequired[str]
    changes_summary: NotRequired[list[str]]

    verified: bool
    passed_count: int
    total_count: int
    verification_results: list[dict]

    # Step 10: Final Report
    final_report: NotRequired[dict]
    final_report_markdown: NotRequired[str]

    # Deterministic bounds
    max_stress_build_attempts: int
    max_stress_cases: int
    max_react_tool_calls: int
    max_repair_attempts: int
