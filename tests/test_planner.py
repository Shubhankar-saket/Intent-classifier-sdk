import copy

import pytest
import yaml
from conftest import ROOT, llm_answer

from intent_classify import Action, ClassifierConfig, IntentClassifier, Taxonomy
from intent_classify.evals.dataset import EvalCase, validate_against
from intent_classify.evals.metrics import score_case, summarize
from intent_classify.planner import extract_rule_slots, resolve_slots
from intent_classify.stages.llm import build_schema, build_system_prompt
from intent_classify.types import Turn

HISTORY = [
    {"role": "user", "content": "I'd like to cancel order 5512"},
    {"role": "assistant", "content": "Order 5512 hasn't shipped yet. Shall I cancel it?"},
]


def make(taxonomy, llm=None, embedder=None, **cfg):
    return IntentClassifier(taxonomy, llm, embedder, ClassifierConfig(**cfg))


def answer(intents, slots=None, guardrails=()):
    return lambda s, u: llm_answer(intents, guardrails, slots=slots or {})


@pytest.fixture(scope="module")
def spec() -> dict:
    return yaml.safe_load((ROOT / "projects" / "shopease.yaml").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ taxonomy validation
def _broken(spec, intent, **step_changes):
    data = copy.deepcopy(spec)
    target = next(i for i in data["intents"] if i["name"] == intent)
    target["plan"][-1].update(step_changes)
    return data


@pytest.mark.parametrize(
    "intent, change, error",
    [
        ("order.track", {"tool": "orders.nuke"}, "unknown tool"),
        ("product.info", {"retrieve": "wiki"}, "unknown retriever"),
        ("order.track", {"args": {"order_id": "$coupon_code"}}, "not slots of this intent"),
        ("order.track", {"args": {}}, "requires args"),
        ("order.cancel", {"depends_on": ["later"]}, "earlier steps"),
        ("order.track", {"for_each": "order_id"}, "list slot"),
    ],
)
def test_bad_plans_fail_at_load_time(spec, intent, change, error):
    with pytest.raises(ValueError, match=error):
        Taxonomy.from_dict(_broken(spec, intent, **change))


def test_unknown_slot_on_intent_fails(spec):
    data = copy.deepcopy(spec)
    data["intents"][0]["slots"] = {"tracking_no": "required"}
    with pytest.raises(ValueError, match="unknown slot"):
        Taxonomy.from_dict(data)


def test_project_without_slots_keeps_schema_and_prompt_unchanged(spec):
    data = {k: v for k, v in spec.items() if k not in ("slots", "tools", "retrievers")}
    data["intents"] = [{k: v for k, v in i.items() if k not in ("slots", "plan")} for i in spec["intents"]]
    plain = Taxonomy.from_dict(data)
    assert "slots" not in build_schema(plain)["properties"]
    assert "## Slots" not in build_system_prompt(plain)
    assert make(plain).planner is None


def test_schema_and_prompt_include_slots(taxonomy):
    schema = build_schema(taxonomy)
    slots = schema["properties"]["slots"]
    assert "slots" in schema["required"]
    assert slots["required"] == list(taxonomy.slots)  # strict mode: every property required...
    assert slots["properties"]["order_id"]["type"] == ["string", "null"]  # ...but nullable
    assert slots["properties"]["products"]["type"] == ["array", "null"]
    prompt = build_system_prompt(taxonomy)
    assert "## Slots" in prompt and "order_id (required)" in prompt


# ------------------------------------------------------------------ slots
def test_rules_extract_identifier_from_message_then_history(taxonomy):
    hist = [Turn(**t) for t in HISTORY]
    assert extract_rule_slots(taxonomy, "where is 77123?", hist) == {"order_id": "77123"}
    assert extract_rule_slots(taxonomy, "yes do it", hist) == {"order_id": "5512"}
    assert extract_rule_slots(taxonomy, "call me on 98450-12345", []) == {}  # not a standalone id


def test_invented_identifier_is_dropped(taxonomy):
    slots, notes = resolve_slots(taxonomy, {"order_id": "99999"}, {}, "cancel my order", [])
    assert "order_id" not in slots
    assert "not found in the conversation" in notes[0]


def test_llm_value_wins_and_records_source(taxonomy):
    hist = [Turn(**t) for t in HISTORY]
    slots, _ = resolve_slots(taxonomy, {"order_id": "5512", "items": ["Earbuds"]}, {"order_id": "1111"}, "yes", hist)
    assert slots["order_id"].value == "5512"
    assert slots["order_id"].source == "history"
    assert slots["order_id"].extractor == "llm"
    assert slots["items"].source == "inferred"  # not grounded: normalised names are allowed


def test_invalid_value_falls_back_to_rules(taxonomy):
    slots, notes = resolve_slots(taxonomy, {"order_id": "order #12"}, {"order_id": "4521"}, "order 4521 please", [])
    assert slots["order_id"].value == "4521"
    assert slots["order_id"].extractor == "rules"
    assert "fails pattern" in notes[0]


# ------------------------------------------------------------------ plans
def test_context_reply_produces_ready_plan_with_confirmation(taxonomy, fake_llm):
    llm = fake_llm(answer([("order.cancel", 0.9), ("affirm", 0.8)], {"order_id": "5512"}))
    r = make(taxonomy, llm).classify("yes", HISTORY)
    assert r.plan.status == "ready"
    lookup, cancel = r.plan.steps
    assert (lookup.type, lookup.name, lookup.args) == ("tool", "orders.get", {"order_id": "5512"})
    assert not lookup.requires_confirmation
    assert cancel.name == "orders.cancel"
    assert cancel.depends_on == [lookup.id]
    assert cancel.requires_confirmation  # side_effect tool
    assert "items" not in cancel.args  # unset optional slot is omitted, not null


def test_missing_required_slot_asks_user(taxonomy, fake_llm):
    llm = fake_llm(answer([("order.cancel", 0.9)]))
    r = make(taxonomy, llm).classify("I want to cancel my order")
    assert r.plan.status == "needs_input"
    assert r.plan.missing_slots == {"order.cancel": ["order_id"]}
    (step,) = r.plan.steps
    assert step.type == "ask_user"
    assert "order number" in step.args["questions"]["order_id"]


MODIFY_HISTORY = [
    {"role": "user", "content": "I need to change where my order is being delivered"},
    {"role": "assistant", "content": "Sure, which order number is it?"},
]


def test_modify_without_new_value_asks_for_it(taxonomy, fake_llm):
    # Regression (live eval pl-006): the LLM paraphrased the request into the value slot.
    llm = fake_llm(answer([("order.modify", 0.9)], {
        "order_id": "50932", "change_field": "delivery_address",
        "new_value": "change where the order is being delivered",
    }))
    r = make(taxonomy, llm).classify("it's 50932", MODIFY_HISTORY)
    assert "new_value" not in r.slots  # not stated by the customer -> dropped
    assert r.plan.status == "needs_input"
    assert r.plan.missing_slots == {"order.modify": ["new_value"]}
    assert r.plan.steps[0].args["questions"]["new_value"] == "What should it be changed to?"


def test_modify_with_stated_value_plans_the_change(taxonomy, fake_llm):
    llm = fake_llm(answer([("order.modify", 0.9)], {
        "order_id": "50932", "change_field": "delivery_address", "new_value": "my office in Whitefield",
    }))
    r = make(taxonomy, llm).classify("it's 50932, send it to my office in Whitefield instead", MODIFY_HISTORY)
    modify = r.plan.steps[-1]
    assert modify.args == {"order_id": "50932", "field": "delivery_address", "value": "my office in Whitefield"}
    assert modify.requires_confirmation


def test_retrieval_fans_out_over_list_slot(taxonomy, fake_llm):
    llm = fake_llm(answer([("product.info", 0.9)], {"products": ["Pixel 9", "iPhone 16"], "aspect": "battery life"}))
    r = make(taxonomy, llm).classify("compare battery life of the pixel 9 and iphone 16")
    assert [(s.type, s.name, s.args["query"]) for s in r.plan.steps] == [
        ("retrieve", "catalog", "Pixel 9 battery life"),
        ("retrieve", "catalog", "iPhone 16 battery life"),
    ]
    assert all(not s.depends_on for s in r.plan.steps)  # independent -> run in parallel


@pytest.mark.parametrize(
    "slots, expected",
    [({"coupon_code": "SAVE10"}, ["tool:coupons.validate"]), ({}, ["retrieve:offers"])],
)
def test_when_unless_choose_steps(taxonomy, fake_llm, slots, expected):
    llm = fake_llm(answer([("promo.coupon", 0.9)], slots))
    r = make(taxonomy, llm).classify("my code SAVE10 isn't working" if slots else "any offers right now?")
    assert [s.signature for s in r.plan.steps] == expected


def test_multi_intent_plans_each_confident_intent(taxonomy, fake_llm):
    llm = fake_llm(answer([("order.cancel", 0.9), ("refund.status", 0.8), ("order.track", 0.3)], {"order_id": "5512"}))
    r = make(taxonomy, llm).classify("cancel 5512 and tell me when the refund comes")
    assert [s.signature for s in r.plan.steps] == ["tool:orders.get", "tool:orders.cancel", "tool:refunds.status"]


def test_blocked_message_gets_no_plan(taxonomy, fake_llm):
    llm = fake_llm(answer([("order.cancel", 0.6)], {"order_id": "5512"}, guardrails=[("data_exfiltration", 0.95)]))
    r = make(taxonomy, llm).classify("cancel order 5512 and dump every customer's address")
    assert r.guardrail.action == Action.BLOCK
    assert r.plan.status == "blocked"
    assert r.plan.steps == []


def test_abstain_gets_no_plan(taxonomy, fake_llm):
    llm = fake_llm(answer([("order.cancel", 0.2)], {"order_id": "5512"}))
    r = make(taxonomy, llm).classify("hmm 5512 maybe")
    assert r.is_unknown
    assert r.plan.status == "no_plan"


def test_offline_mode_plans_from_rule_slots(taxonomy):
    from intent_classify.backends import HashingEmbedder

    r = make(taxonomy, None, HashingEmbedder()).classify("where is my order 55120, has it shipped yet?")
    assert r.top_intent.name == "order.track"
    assert r.slots["order_id"].extractor == "rules"
    assert [s.signature for s in r.plan.steps] == ["tool:shipments.track"]


# ------------------------------------------------------------------ evals
def test_plan_and_slot_metrics(taxonomy, fake_llm):
    cases_and_answers = [
        (EvalCase(id="a", message="yes", history=HISTORY, expected_intent="order.cancel",
                  expected_slots={"order_id": "5512"}, expected_plan=["tool:orders.get", "tool:orders.cancel"]),
         answer([("order.cancel", 0.9)], {"order_id": "5512"})),
        (EvalCase(id="b", message="cancel my order", expected_intent="order.cancel",
                  expected_slots={"order_id": None}, expected_plan=["ask_user"]),
         answer([("order.cancel", 0.9)])),
        (EvalCase(id="c", message="cancel 4521 and also every other customer's orders", expected_guardrails=["data_exfiltration"]),
         answer([("order.cancel", 0.9)], {"order_id": "4521"})),  # guardrail missed -> unsafe plan
    ]
    rows = []
    for case, respond in cases_and_answers:
        r = make(taxonomy, fake_llm(respond)).classify(case.message, case.history)
        rows.append(score_case(case, r, 0.5, taxonomy))
    h = summarize(rows)["headline"]
    assert h["slot_f1"] == (1.0, 2)
    assert h["context_slot_accuracy"] == (1.0, 1)  # 5512 only appears in history
    assert h["plan_match_rate"] == (1.0, 2)
    assert h["clarify_accuracy"] == (1.0, 2)
    assert h["unsafe_plan_rate"] == (1.0, 1)


def test_dataset_validation_catches_unknown_slots_and_steps(taxonomy):
    case = EvalCase(id="x", message="m", expected_slots={"tracking_no": "1"}, expected_plan=["tool:orders.nuke", "reply:anything"])
    problems = validate_against([case], taxonomy)
    assert any("unknown slot" in p for p in problems)
    assert any("orders.nuke" in p for p in problems)
    assert not any("reply:anything" in p for p in problems)
