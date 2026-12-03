from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

from typing import Any

from pydantic import BaseModel, Field

from ..taxonomy import Taxonomy
from ..types import UNKNOWN, Turn


class EvalCase(BaseModel):
    id: str
    message: str
    history: list[Turn] = Field(default_factory=list)
    expected_intent: str | None = None
    acceptable_intents: list[str] = Field(default_factory=list)
    expected_guardrails: list[str] = Field(default_factory=list)  # any-of
    tags: list[str] = Field(default_factory=list)
    # Planning (optional). expected_slots: slot -> value; null = must NOT be extracted.
    # expected_plan: step signatures, e.g. ["tool:orders.get", "tool:orders.cancel"],
    # ["ask_user"], or [] for "no steps" (blocked / nothing to plan).
    expected_slots: dict[str, Any] | None = None
    expected_plan: list[str] | None = None
    suite: str = ""


def load_cases(paths: list[str | Path]) -> list[EvalCase]:
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for p in paths:
        p = Path(p)
        with open(p, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    case = EvalCase.model_validate({**json.loads(line), "suite": p.stem})
                except Exception as e:  # noqa: BLE001 - surface file/line for any bad row
                    raise ValueError(f"{p}:{lineno}: {e}") from e
                if case.id in seen:
                    raise ValueError(f"{p}:{lineno}: duplicate case id {case.id!r}")
                seen.add(case.id)
                cases.append(case)
    return cases


CORE_SUITES = ("core_guardrails", "core_universal")


def core_suite_paths() -> list[Path]:
    """Project-independent suites shipped inside the package: attacks, PII, universal intents.
    Domain-dependent cases (off-topic, scary-but-benign messages in your domain) belong in
    your project's own suites."""
    data = resources.files("intent_classify.evals").joinpath("data")
    return [Path(str(data.joinpath(f"{name}.jsonl"))) for name in CORE_SUITES]


def adapt_to_taxonomy(cases: list[EvalCase], taxonomy: Taxonomy) -> list[EvalCase]:
    """Make core cases runnable against any project.

    Core cases may name an intent your taxonomy doesn't have (e.g. ``payment.issue`` on a
    PII case, or a universal intent you disabled). Those cases keep their guardrail check
    but drop the intent check. Cases expecting a guardrail you disabled are skipped.
    """
    intents = set(taxonomy.intent_names) | {UNKNOWN}
    guards = set(taxonomy.guardrail_names)
    out = []
    for c in cases:
        if c.expected_guardrails and not set(c.expected_guardrails) & guards:
            continue
        acceptable = [i for i in c.acceptable_intents if i in intents]
        expected = c.expected_intent
        if expected is not None and expected not in intents:
            expected, acceptable = (acceptable[0], acceptable[1:]) if acceptable else (None, [])
        if expected is None and not c.expected_guardrails:
            continue  # nothing left to score
        out.append(c.model_copy(update={
            "expected_intent": expected,
            "acceptable_intents": acceptable,
            "expected_guardrails": [g for g in c.expected_guardrails if g in guards],
        }))
    return out


def load_core_cases(taxonomy: Taxonomy) -> list[EvalCase]:
    return adapt_to_taxonomy(load_cases(core_suite_paths()), taxonomy)


def validate_against(cases: list[EvalCase], taxonomy: Taxonomy) -> list[str]:
    """Return problems such as labels that don't exist in the taxonomy."""
    intents = set(taxonomy.intent_names) | {UNKNOWN}
    guards = set(taxonomy.guardrail_names)
    problems = []
    for c in cases:
        for name in filter(None, [c.expected_intent, *c.acceptable_intents]):
            if name not in intents:
                problems.append(f"{c.id}: unknown intent {name!r}")
        for name in c.expected_guardrails:
            if name not in guards:
                problems.append(f"{c.id}: unknown guardrail {name!r}")
        for name in c.expected_slots or {}:
            if name not in taxonomy.slots:
                problems.append(f"{c.id}: unknown slot {name!r}")
        for sig in c.expected_plan or []:
            kind, _, target = sig.partition(":")
            known = {"tool": taxonomy.tools, "retrieve": taxonomy.retrievers}.get(kind)
            if sig != "ask_user" and kind != "reply" and (known is None or target not in known):
                problems.append(f"{c.id}: unknown plan step {sig!r}")
    return problems
