"""Taxonomy = built-in guardrails + built-in universal intents + one project's intents.

Projects only write their own YAML; the shared layers are loaded from ``builtin/``
and can be selectively disabled or have their guardrail actions overridden.
"""

from __future__ import annotations

import hashlib
import json
import re
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from .types import UNKNOWN, Action, Layer

CORE_VERSION = "0.1.0"
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)*$")


class LabelDef(BaseModel):
    name: str
    description: str
    examples: list[str] = Field(default_factory=list)
    negative_examples: list[str] = Field(default_factory=list)
    layer: Layer = "project"

    @field_validator("name")
    @classmethod
    def _valid_name(cls, v: str) -> str:
        if not _NAME_RE.match(v) or v == UNKNOWN:
            raise ValueError(f"invalid label name {v!r}: use lowercase snake_case, dots for hierarchy")
        return v

    @property
    def category(self) -> str:
        return self.name.split(".", 1)[0]


SlotType = Literal["string", "integer", "number", "boolean", "list", "enum"]
_REF_RE = re.compile(r"\{(\w+)\}")


class SlotDef(BaseModel):
    """A value the planner needs, declared once per project and shared by intents."""

    type: SlotType = "string"
    description: str = ""
    # Validates the value (full match; each item for lists). With a pattern the slot is an
    # identifier: it must appear verbatim in the conversation, and the rules stage can
    # extract it without an LLM.
    pattern: str | None = None
    values: list[str] = Field(default_factory=list)  # for type: enum
    from_history: bool = True  # may be resolved from earlier turns ("cancel it")
    grounded: bool | None = None  # must appear in the conversation; default: True when pattern is set
    max_length: int = 200
    ask: str | None = None  # clarifying question when the slot is missing

    @model_validator(mode="after")
    def _check(self) -> "SlotDef":
        if self.type == "enum" and not self.values:
            raise ValueError("enum slots need `values`")
        if self.pattern:
            re.compile(self.pattern)
        if self.grounded is None:
            self.grounded = bool(self.pattern)
        return self


class ToolDef(BaseModel):
    description: str = ""
    required_args: list[str] = Field(default_factory=list)
    side_effect: bool = False  # changes state (cancel, refund...) -> steps need confirmation by default


class RetrieverDef(BaseModel):
    description: str = ""


class PlanStepDef(BaseModel):
    """Template step. Exactly one of ``tool`` / ``retrieve`` / ``reply``.

    ``args`` values: ``"$slot"`` -> the slot's value (omitted when unset), ``"{slot} text"`` ->
    interpolated string, anything else -> literal. ``$item`` / ``{item}`` refer to the current
    element when ``for_each`` fans the step out over a list slot.
    """

    id: str | None = None
    tool: str | None = None
    retrieve: str | None = None
    reply: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    query: str | None = None  # shorthand for args.query on retrieve steps
    for_each: str | None = None
    when: str | None = None  # include only if this slot is set
    unless: str | None = None  # include only if this slot is NOT set
    depends_on: list[str] = Field(default_factory=list)
    confirm: bool | None = None  # default: the tool's side_effect

    @model_validator(mode="after")
    def _one_kind(self) -> "PlanStepDef":
        kinds = [k for k in ("tool", "retrieve", "reply") if getattr(self, k)]
        if len(kinds) != 1:
            raise ValueError(f"a plan step needs exactly one of tool/retrieve/reply, got {kinds or 'none'}")
        if self.query is not None:
            if not self.retrieve:
                raise ValueError("`query` is only valid on retrieve steps")
            self.args = {"query": self.query, **self.args}
        if self.id is None:
            self.id = (self.tool or self.retrieve or self.reply or "").replace(".", "_")
        return self

    @property
    def kind(self) -> Literal["tool", "retrieve", "reply"]:
        if self.tool:
            return "tool"
        return "retrieve" if self.retrieve else "reply"

    @property
    def target(self) -> str:
        return self.tool or self.retrieve or self.reply or ""


class IntentDef(LabelDef):
    slots: dict[str, Literal["required", "optional"]] = Field(default_factory=dict)
    plan: list[PlanStepDef] = Field(default_factory=list)

    @property
    def required_slots(self) -> list[str]:
        return [s for s, r in self.slots.items() if r == "required"]


def _arg_refs(value: Any) -> set[str]:
    """Slot names referenced by a template arg value."""
    if isinstance(value, str):
        if value.startswith("$"):
            return {value[1:]}
        return set(_REF_RE.findall(value))
    if isinstance(value, dict):
        return set().union(*(_arg_refs(v) for v in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(_arg_refs(v) for v in value)) if value else set()
    return set()


def _check_plans(
    intents: list[IntentDef], slots: dict[str, SlotDef], tools: dict[str, ToolDef], retrievers: dict[str, RetrieverDef]
) -> None:
    """Fail at load time, not at runtime, on any dangling reference in a plan."""
    for intent in intents:
        for s in intent.slots:
            if s not in slots:
                raise ValueError(f"intent {intent.name!r}: unknown slot {s!r} (declare it under top-level `slots:`)")
        seen: set[str] = set()
        for step in intent.plan:
            where = f"intent {intent.name!r}, step {step.id!r}"
            if step.id in seen:
                raise ValueError(f"{where}: duplicate step id")
            bad_deps = [d for d in step.depends_on if d not in seen]
            if bad_deps:
                raise ValueError(f"{where}: depends_on {bad_deps} must name earlier steps")
            seen.add(step.id)
            _check_step(where, step, intent, slots, tools, retrievers)


def _check_step(
    where: str,
    step: PlanStepDef,
    intent: IntentDef,
    slots: dict[str, SlotDef],
    tools: dict[str, ToolDef],
    retrievers: dict[str, RetrieverDef],
) -> None:
    if step.tool and step.tool not in tools:
        raise ValueError(f"{where}: unknown tool {step.tool!r} (declare it under `tools:`)")
    if step.retrieve and step.retrieve not in retrievers:
        raise ValueError(f"{where}: unknown retriever {step.retrieve!r} (declare it under `retrievers:`)")
    missing = set(tools[step.tool].required_args) - set(step.args) if step.tool else set()
    if missing:
        raise ValueError(f"{where}: tool {step.tool!r} requires args {sorted(missing)}")
    if step.for_each and (step.for_each not in intent.slots or slots[step.for_each].type != "list"):
        raise ValueError(f"{where}: for_each must name a list slot of this intent")
    allowed = set(intent.slots) | ({"item"} if step.for_each else set())
    bad_refs = sorted((_arg_refs(step.args) | {r for r in (step.when, step.unless) if r}) - allowed)
    if bad_refs:
        raise ValueError(f"{where}: references {bad_refs}, which are not slots of this intent")


class GuardrailDef(LabelDef):
    layer: Layer = "guardrail"
    action: Action = Action.BLOCK
    # High-precision regexes for the rules stage. Keep them strict: a match can
    # short-circuit the pipeline without an LLM call.
    patterns: list[str] = Field(default_factory=list)


class HistoryConfig(BaseModel):
    max_turns: int = 6
    max_chars: int = 4000


class CoreOverrides(BaseModel):
    disable_intents: list[str] = Field(default_factory=list)
    disable_guardrails: list[str] = Field(default_factory=list)
    guardrail_actions: dict[str, Action] = Field(default_factory=dict)


class ProjectSpec(BaseModel):
    """Schema of a project YAML file."""

    project: str
    version: str = "0.1.0"
    domain: str = Field(description="One or two sentences on what the assistant is for; drives off-topic detection.")
    languages: list[str] = Field(default_factory=lambda: ["en"])
    history: HistoryConfig = Field(default_factory=HistoryConfig)
    core: CoreOverrides = Field(default_factory=CoreOverrides)
    # Planning (optional): slots are shared by intents; tools and retrievers are what plan
    # steps may call. The library only plans — the caller's executor runs the steps.
    slots: dict[str, SlotDef] = Field(default_factory=dict)
    tools: dict[str, ToolDef] = Field(default_factory=dict)
    retrievers: dict[str, RetrieverDef] = Field(default_factory=dict)
    intents: list[IntentDef]


class Taxonomy(BaseModel):
    project: str
    project_version: str
    domain: str
    languages: list[str]
    history: HistoryConfig
    guardrails: list[GuardrailDef]
    intents: list[IntentDef]  # universal + project
    slots: dict[str, SlotDef] = Field(default_factory=dict)
    tools: dict[str, ToolDef] = Field(default_factory=dict)
    retrievers: dict[str, RetrieverDef] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _unique_names(self) -> "Taxonomy":
        seen: set[str] = set()
        for label in [*self.guardrails, *self.intents]:
            if label.name in seen:
                raise ValueError(f"duplicate label {label.name!r} (project intents may not reuse built-in names)")
            seen.add(label.name)
        _check_plans(self.intents, self.slots, self.tools, self.retrievers)
        return self

    @property
    def has_plans(self) -> bool:
        return any(i.plan for i in self.intents)

    # -- lookup -----------------------------------------------------------------
    @property
    def intent_names(self) -> list[str]:
        return [i.name for i in self.intents]

    @property
    def guardrail_names(self) -> list[str]:
        return [g.name for g in self.guardrails]

    def intent(self, name: str) -> IntentDef | None:
        return next((i for i in self.intents if i.name == name), None)

    def guardrail(self, name: str) -> GuardrailDef | None:
        return next((g for g in self.guardrails if g.name == name), None)

    def layer_of(self, name: str) -> Layer | None:
        label = self.intent(name) or self.guardrail(name)
        return label.layer if label else None

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()[:10]

    @property
    def version(self) -> str:
        """e.g. ``shopease@0.1.0+core0.1.0#a1b2c3d4e5`` — the hash catches unversioned edits."""
        return f"{self.project}@{self.project_version}+core{CORE_VERSION}#{self.fingerprint}"

    # -- loading ----------------------------------------------------------------
    @classmethod
    def from_spec(cls, spec: ProjectSpec) -> "Taxonomy":
        guardrails = [
            g.model_copy(update={"action": spec.core.guardrail_actions.get(g.name, g.action)})
            for g in load_builtin_guardrails()
            if g.name not in spec.core.disable_guardrails
        ]
        universal = [i for i in load_builtin_universal() if i.name not in spec.core.disable_intents]
        _check_known(spec.core.disable_guardrails, [g.name for g in load_builtin_guardrails()], "guardrail")
        _check_known(list(spec.core.guardrail_actions), [g.name for g in load_builtin_guardrails()], "guardrail")
        _check_known(spec.core.disable_intents, [i.name for i in load_builtin_universal()], "universal intent")
        project_intents = [i.model_copy(update={"layer": "project"}) for i in spec.intents]
        return cls(
            project=spec.project,
            project_version=spec.version,
            domain=spec.domain,
            languages=spec.languages,
            history=spec.history,
            guardrails=guardrails,
            intents=[*universal, *project_intents],
            slots=spec.slots,
            tools=spec.tools,
            retrievers=spec.retrievers,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Taxonomy":
        return cls.from_spec(ProjectSpec.model_validate(data))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Taxonomy":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f))


def _check_known(names: list[str], known: list[str], kind: str) -> None:
    unknown = sorted(set(names) - set(known))
    if unknown:
        raise ValueError(f"unknown built-in {kind}(s) in core overrides: {unknown}")


def _load_builtin(filename: str) -> list[dict[str, Any]]:
    text = resources.files("intent_classify.builtin").joinpath(filename).read_text(encoding="utf-8")
    return yaml.safe_load(text)["labels"]


def load_builtin_guardrails() -> list[GuardrailDef]:
    return [GuardrailDef.model_validate({**d, "layer": "guardrail"}) for d in _load_builtin("guardrails.yaml")]


def load_builtin_universal() -> list[IntentDef]:
    return [IntentDef.model_validate({**d, "layer": "universal"}) for d in _load_builtin("universal.yaml")]
