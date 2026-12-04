"""Conversation-aware intent classification, guardrails and query planning.

    import intent_classify as ic

    clf = ic.IntentClassifier.from_project("projects/shopease.yaml", llm="anthropic")
    r = clf.classify("yes please", history=[
        {"role": "user", "content": "I want to cancel order 5512"},
        {"role": "assistant", "content": "Order 5512 hasn't shipped yet. Shall I cancel it?"},
    ])
    r.guardrail.action          # ic.Action.ALLOW
    r.top_intent.name           # "order.cancel"
    r.slots["order_id"].value   # "5512"
    r.plan.steps                # [tool:orders.get, tool:orders.cancel]  (you execute them)

The result object (``ClassificationResult``) and the project YAML schema are the public
contract: see CHANGELOG.md for the versioning policy.
"""

from ._version import __version__
from .logs import JsonFormatter, enable_json_logging
from .pipeline import ClassifierConfig, IntentClassifier
from .planner import Planner
from .taxonomy import (
    GuardrailDef,
    IntentDef,
    PlanStepDef,
    ProjectSpec,
    RetrieverDef,
    SlotDef,
    Taxonomy,
    ToolDef,
)
from .types import (
    UNKNOWN,
    Action,
    ClassificationResult,
    GuardrailFlag,
    GuardrailResult,
    IntentPrediction,
    Plan,
    PlanStep,
    SlotValue,
    Turn,
    Usage,
)

__all__ = [
    "UNKNOWN",
    "Action",
    "ClassificationResult",
    "ClassifierConfig",
    "GuardrailDef",
    "GuardrailFlag",
    "GuardrailResult",
    "IntentClassifier",
    "IntentDef",
    "IntentPrediction",
    "JsonFormatter",
    "Plan",
    "PlanStep",
    "PlanStepDef",
    "Planner",
    "ProjectSpec",
    "RetrieverDef",
    "SlotDef",
    "SlotValue",
    "Taxonomy",
    "ToolDef",
    "Turn",
    "Usage",
    "__version__",
    "enable_json_logging",
]
