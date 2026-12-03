"""Slots and planning: turn a classification into an ordered, validated plan.

The planner is deterministic. Each intent's ``plan`` template in the project YAML is
filled with validated slot values. It never executes anything, and it never plans for a
message the guardrails stopped. Slot values that fail validation are dropped, never guessed.
An identifier the LLM invents (e.g. an order number that appears nowhere in the
conversation) counts as a failure. A missing required slot becomes an ``ask_user`` step.
"""

from __future__ import annotations

import re
from typing import Any

from .taxonomy import IntentDef, PlanStepDef, SlotDef, Taxonomy
from .types import (
    SEVERITY,
    UNKNOWN,
    Action,
    IntentPrediction,
    Plan,
    PlanStep,
    SlotValue,
    Turn,
)

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_SPACES = re.compile(r"\s+")
_REF = re.compile(r"\{(\w+)\}")


def _fold(text: str) -> str:
    return _SPACES.sub(" ", text).strip().casefold()


# ---------------------------------------------------------------------------- slots
def extract_rule_slots(taxonomy: Taxonomy, message: str, history: list[Turn]) -> dict[str, Any]:
    """Regex extraction for identifier slots (those with a ``pattern``). Free; runs on every
    message so the fast path and offline mode still get slots. Latest message first, then
    earlier turns newest first (only for ``from_history`` slots)."""
    found: dict[str, Any] = {}
    for name, slot in taxonomy.slots.items():
        if not slot.pattern or slot.type not in ("string", "integer"):
            continue
        rx = re.compile(rf"(?<![\w-])(?:{slot.pattern})(?![\w-])")
        texts = [message] + ([t.content for t in reversed(history)] if slot.from_history else [])
        for text in texts:
            m = rx.search(text)
            if m:
                found[name] = m.group(0)
                break
    return found


def _coerce(slot: SlotDef, value: Any) -> Any:
    """Return the typed value or raise ValueError."""
    if slot.type == "list":
        items = value if isinstance(value, list) else [value]
        out = [_coerce_str(slot, v) for v in items if v not in (None, "")]
        if not out:
            raise ValueError("empty list")
        return out
    if slot.type == "integer":
        if isinstance(value, bool):
            raise ValueError("not an integer")
        v = int(str(value).strip())
        if slot.pattern and not re.fullmatch(slot.pattern, str(v)):
            raise ValueError(f"fails pattern {slot.pattern!r}")
        return v
    if slot.type == "number":
        if isinstance(value, bool):
            raise ValueError("not a number")
        return float(value)
    if slot.type == "boolean":
        if isinstance(value, bool):
            return value
        s = str(value).strip().lower()
        if s in ("true", "yes"):
            return True
        if s in ("false", "no"):
            return False
        raise ValueError("not a boolean")
    if slot.type == "enum":
        s = str(value).strip()
        for allowed in slot.values:
            if allowed.casefold() == s.casefold():
                return allowed
        raise ValueError(f"not one of {slot.values}")
    return _coerce_str(slot, value)


def _coerce_str(slot: SlotDef, value: Any) -> str:
    s = _SPACES.sub(" ", _CONTROL.sub(" ", str(value))).strip()
    if not s:
        raise ValueError("empty")
    if len(s) > slot.max_length:
        raise ValueError(f"longer than {slot.max_length} chars")
    if slot.pattern and not re.fullmatch(slot.pattern, s):
        raise ValueError(f"fails pattern {slot.pattern!r}")
    return s


def _locate(value: Any, message: str, history_text: str) -> str:
    items = value if isinstance(value, list) else [value]
    needles = [_fold(str(v)) for v in items]
    if all(n in message for n in needles):
        return "message"
    if all(n in message or n in history_text for n in needles):
        return "history"
    return "inferred"


def resolve_slots(
    taxonomy: Taxonomy,
    llm_slots: dict[str, Any] | None,
    rule_slots: dict[str, Any],
    message: str,
    history: list[Turn],
) -> tuple[dict[str, SlotValue], list[str]]:
    """Validate, ground and merge slot values. The LLM wins; rules fill gaps.
    Returns (slots, notes about dropped values)."""
    msg = _fold(message)
    hist = _fold(" \n ".join(t.content for t in history))
    out: dict[str, SlotValue] = {}
    notes: list[str] = []
    candidates = [("llm", llm_slots or {}), ("rules", rule_slots)]
    for name, slot in taxonomy.slots.items():
        for extractor, source in candidates:
            raw = source.get(name)
            if raw is None or raw == "" or raw == []:
                continue
            try:
                value = _coerce(slot, raw)
            except (TypeError, ValueError) as e:
                notes.append(f"dropped slot {name}={raw!r} from {extractor}: {e}")
                continue
            where = _locate(value, msg, hist)
            if slot.grounded and where == "inferred":
                notes.append(f"dropped slot {name}={raw!r} from {extractor}: not found in the conversation")
                continue
            if where == "history" and not slot.from_history:
                notes.append(f"dropped slot {name}={raw!r} from {extractor}: only allowed from the latest message")
                continue
            out[name] = SlotValue(value=value, source=where, extractor=extractor)
            break
    return out, notes


# ---------------------------------------------------------------------------- planning
def _render(value: Any, slots: dict[str, SlotValue], item: Any) -> Any:
    """Fill a template arg. Returns ``_OMIT`` for a bare ``$slot`` that is unset."""
    if isinstance(value, str):
        if value.startswith("$"):
            ref = value[1:]
            if ref == "item":
                return item
            return slots[ref].value if ref in slots else _OMIT

        def sub(m: re.Match[str]) -> str:
            ref = m.group(1)
            v = item if ref == "item" else (slots[ref].value if ref in slots else "")
            return ", ".join(v) if isinstance(v, list) else str(v)

        return _SPACES.sub(" ", _REF.sub(sub, value)).strip()
    if isinstance(value, dict):
        rendered = {k: _render(v, slots, item) for k, v in value.items()}
        return {k: v for k, v in rendered.items() if v is not _OMIT}
    if isinstance(value, list):
        return [v for v in (_render(x, slots, item) for x in value) if v is not _OMIT]
    return value


_OMIT = object()


class Planner:
    def __init__(self, taxonomy: Taxonomy, min_confidence: float = 0.5):
        self.taxonomy = taxonomy
        self.min_confidence = min_confidence

    def plan(
        self,
        intents: list[IntentPrediction],
        slots: dict[str, SlotValue],
        action: Action,
        notes: list[str] | None = None,
    ) -> Plan:
        notes = list(notes or [])
        if SEVERITY[action] >= SEVERITY[Action.ESCALATE]:
            return Plan(status="blocked", notes=notes)
        if not intents or intents[0].name == UNKNOWN:
            return Plan(status="no_plan", notes=notes)

        selected: list[IntentDef] = []
        for i, pred in enumerate(intents):
            idef = self.taxonomy.intent(pred.name)
            if idef is None or not idef.plan:
                continue
            if i == 0 or pred.confidence >= self.min_confidence:
                selected.append(idef)
        if not selected:
            return Plan(status="no_plan", notes=notes)

        steps: list[PlanStep] = []
        missing: dict[str, list[str]] = {}
        for idef in selected:
            gaps = [s for s in idef.required_slots if s not in slots]
            if gaps:
                missing[idef.name] = gaps
                steps.append(self._ask(idef, gaps))
            else:
                steps.extend(self._expand(idef, slots))
        return Plan(status="needs_input" if missing else "ready", steps=steps, missing_slots=missing, notes=notes)

    def _ask(self, idef: IntentDef, gaps: list[str]) -> PlanStep:
        questions = {s: self.taxonomy.slots[s].ask or f"Please provide the {s.replace('_', ' ')}." for s in gaps}
        return PlanStep(
            id=f"{idef.name}:clarify", type="ask_user", name="clarify", intent=idef.name,
            args={"missing": gaps, "questions": questions},
        )

    def _expand(self, idef: IntentDef, slots: dict[str, SlotValue]) -> list[PlanStep]:
        expanded: dict[str, list[str]] = {}  # template step id -> concrete step ids
        out: list[PlanStep] = []
        for st in idef.plan:
            if (st.when and st.when not in slots) or (st.unless and st.unless in slots):
                expanded[st.id] = []
                continue
            if st.for_each:  # fan out; an unset optional list slot means zero steps
                items = slots[st.for_each].value if st.for_each in slots else []
            else:
                items = [None]
            ids = []
            for n, item in enumerate(items):
                sid = f"{idef.name}:{st.id}" + (f"#{n}" if st.for_each else "")
                ids.append(sid)
                out.append(
                    PlanStep(
                        id=sid, type=st.kind, name=st.target, intent=idef.name,
                        args=_render(st.args, slots, item),
                        depends_on=[d for dep in st.depends_on for d in expanded.get(dep, [])],
                        requires_confirmation=self._confirm(st),
                    )
                )
            expanded[st.id] = ids
        return out

    def _confirm(self, st: PlanStepDef) -> bool:
        if st.confirm is not None:
            return st.confirm
        return bool(st.tool and self.taxonomy.tools[st.tool].side_effect)
