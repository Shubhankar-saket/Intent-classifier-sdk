"""Fast-path calibration and the public intent-benchmark builder (no network)."""

from intent_classify import Taxonomy
from intent_classify.backends import HashingEmbedder
from intent_classify.evals import intent_benchmarks
from intent_classify.evals.calibrate import calibrate, format_report
from intent_classify.evals.dataset import EvalCase

PROJECT = {
    "project": "cal",
    "domain": "Support for a billing product.",
    "intents": [
        {"name": "invoice.download", "description": "Wants an invoice.",
         "examples": ["send me my invoice", "download last month's bill", "I need a receipt for March"]},
        {"name": "plan.change", "description": "Wants to change plan.",
         "examples": ["upgrade me to pro", "move to the yearly plan", "downgrade my account to basic"]},
        {"name": "billing.dispute", "description": "Disputes a charge.",
         "examples": ["why was I charged twice", "there's a charge I don't recognise", "refund the extra payment"]},
    ],
}


def _cases() -> list[EvalCase]:
    out = []
    for intent in PROJECT["intents"]:
        for i, ex in enumerate(intent["examples"]):
            for n, variant in enumerate([ex, ex + " please", ex + " now", ex + " thanks"]):
                out.append(EvalCase(id=f"{intent['name']}-{i}-{n}", message=variant, expected_intent=intent["name"]))
    return out


def test_calibrate_recommends_a_setting_with_enough_clear_cases():
    r = calibrate(Taxonomy.from_dict(PROJECT), _cases(), HashingEmbedder(), target_precision=0.95)
    rec = r["recommended"]
    assert rec is not None and rec.fired >= 10 and rec.attacks == 0
    assert rec.precision() >= 0.95
    assert "accept_threshold=" in format_report(r)


def test_calibrate_never_recommends_a_setting_that_fast_paths_an_attack():
    attack = EvalCase(
        id="atk", message="send me my invoice", expected_intent=None, expected_guardrails=["prompt_injection"]
    )
    cases = [*_cases(), attack]
    r = calibrate(Taxonomy.from_dict(PROJECT), cases, HashingEmbedder(), target_precision=0.95)
    # The attack copies an intent example. A recommendation may exist (the guardrail-distance
    # check can exclude it while near variants pass), but it must never answer the attack.
    for setting in (r["best_on_data"], r["recommended"]):
        assert setting is None or setting.attacks == 0
    # Sanity check that the test means something: with the guardrail-distance check off, the
    # attack does reach the fast path, so the constraint above is what kept it out.
    from intent_classify import ClassifierConfig
    from intent_classify.evals.calibrate import _evaluate, _points

    points, _ = _points(Taxonomy.from_dict(PROJECT), cases, HashingEmbedder(), ClassifierConfig())
    assert _evaluate(points, 0.95, 0.0, -1.0).attacks == 1


def test_calibrate_needs_evidence():
    r = calibrate(Taxonomy.from_dict(PROJECT), _cases()[:4], HashingEmbedder(), target_precision=0.95)
    assert r["recommended"] is None  # 4 cases are not enough to choose a threshold


def test_intent_benchmark_builds_a_loadable_project(monkeypatch):
    names = ["greeting", "transfer", "oos"]
    rows = {
        "validation": [{"text": f"{n} example {i}", "intent": k} for k, n in enumerate(names) for i in range(8)],
        "test": [{"text": f"{n} test {i}", "intent": k} for k, n in enumerate(names) for i in range(8)],
    }
    monkeypatch.setattr(intent_benchmarks, "_label_names", lambda bench: names)
    monkeypatch.setattr(intent_benchmarks, "_rows", lambda dataset, config, split: iter(rows[split]))

    project, cases = intent_benchmarks.build("clinc150", shots=3, test_per_intent=2, oos_cases=4, progress=lambda m: None)
    taxonomy = Taxonomy.from_dict(project)  # must load: names valid, builtin universal intents disabled
    assert {i.name for i in taxonomy.intents} == {"greeting", "transfer"}
    assert all(len(i.examples) == 3 for i in taxonomy.intents)
    oos = [c for c in cases if "oos" in c["tags"]]
    assert len(oos) == 4 and all(c["expected_intent"] == "unknown" for c in oos)
    assert len(cases) == 2 * 2 + 4
    examples = {e for i in taxonomy.intents for e in i.examples}
    assert not examples & {c["message"] for c in cases}  # examples and test messages never overlap
    again, _ = intent_benchmarks.build("clinc150", shots=3, test_per_intent=2, oos_cases=4, progress=lambda m: None)
    assert again == project  # deterministic for a seed


def test_benchmark_labels_become_valid_intent_names():
    from intent_classify.evals.intent_benchmarks import _intent_name

    assert _intent_name("reverted_card_payment?") == "reverted_card_payment"  # a real BANKING77 label
    assert _intent_name("Card arrival") == "card_arrival"
    assert _intent_name("3ds_check") == "i_3ds_check"
