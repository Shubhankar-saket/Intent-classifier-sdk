"""Public intent-classification benchmarks, built the way a user would build a project.

Each benchmark becomes an ordinary project (``project.yaml``) plus an eval suite (``cases.jsonl``),
so ``intent-classify eval`` runs it with the normal report and gate. The project gets only
``shots`` examples per intent and a description made from the intent's name: this measures the
plug-and-play promise (a few examples, no training), not a model fitted to the full training set.

| Benchmark | Source | License | Intents | Out-of-scope |
|---|---|---|---|---|
| clinc150 | clinc/clinc_oos ("plus") | CC-BY-3.0 | 150 across 10 domains | yes (tag ``oos``) |
| banking77 | PolyAI/banking77 | CC-BY-4.0 | 77 fine-grained banking intents | no |

The built-in conversational intents are switched off (``core.disable_intents``) so the label set
is exactly the dataset's: CLINC150 has its own ``greeting``, ``goodbye``... and accuracy stays
comparable with published results. The built-in guardrails stay on.
"""

from __future__ import annotations

import json
import random
import re
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from ..taxonomy import load_builtin_universal
from .public import _rows

INFO_API = "https://datasets-server.huggingface.co/first-rows"


@dataclass(frozen=True)
class IntentBenchmark:
    name: str
    dataset: str
    config: str
    example_split: str  # where the few-shot examples come from
    test_split: str
    label_field: str
    domain: str
    oos_label: str | None = None  # label name that means out-of-scope


BENCHMARKS = {
    "clinc150": IntentBenchmark(
        name="clinc150",
        dataset="clinc/clinc_oos",
        config="plus",
        example_split="validation",
        test_split="test",
        label_field="intent",
        oos_label="oos",
        domain=(
            "A general-purpose virtual assistant covering banking, credit cards, travel, kitchen and dining, "
            "home, auto and commute, utilities (time, weather, alarms, timers, calculator, translation...), "
            "work, small talk, and questions about the assistant itself."
        ),
    ),
    "banking77": IntentBenchmark(
        name="banking77",
        dataset="PolyAI/banking77",
        config="default",
        example_split="train",
        test_split="test",
        label_field="label",
        domain="Customer support for a digital bank: cards, top-ups, transfers, payments, exchange rates, "
        "identity verification and the customer's account.",
    ),
}


def _label_names(bench: IntentBenchmark) -> list[str]:
    q = urllib.parse.urlencode({"dataset": bench.dataset, "config": bench.config, "split": bench.test_split})
    with urllib.request.urlopen(f"{INFO_API}?{q}", timeout=60) as resp:
        features = json.load(resp)["features"]
    for f in features:
        if f["name"] == bench.label_field:
            return f["type"]["names"]
    raise ValueError(f"{bench.dataset}: no label field {bench.label_field!r}")


def _intent_name(label: str) -> str:
    """Dataset label -> valid intent name (lowercase snake_case). BANKING77 has e.g. 'reverted_card_payment?'."""
    name = re.sub(r"[^a-z0-9_]", "", label.strip().lower().replace(" ", "_").replace("-", "_"))
    return name if name[:1].isalpha() else f"i_{name}"


def _describe(label: str) -> str:
    words = _intent_name(label).replace("_", " ")
    return f"{words[0].upper()}{words[1:]}."


def _by_label(rows: list[dict[str, Any]], bench: IntentBenchmark, names: list[str]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        grouped[names[r[bench.label_field]]].append(r["text"].strip())
    return grouped


def build(
    name: str,
    shots: int = 5,
    test_per_intent: int = 3,
    oos_cases: int = 100,
    seed: int = 0,
    progress: Callable[[str], None] = print,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return (project dict, eval cases) for one benchmark. Sampling is deterministic for a seed."""
    bench = BENCHMARKS[name]
    rng = random.Random(seed)
    names = _label_names(bench)
    progress(f"{name}: {len(names)} labels; downloading {bench.example_split} and {bench.test_split} splits")
    examples = _by_label(list(_rows(bench.dataset, bench.config, bench.example_split)), bench, names)
    tests = _by_label(list(_rows(bench.dataset, bench.config, bench.test_split)), bench, names)

    intents = []
    for label in names:
        if label == bench.oos_label:
            continue
        pool = sorted(set(examples.get(label, [])))
        intents.append({
            "name": _intent_name(label),
            "description": _describe(label),
            "examples": rng.sample(pool, min(shots, len(pool))),
        })
    project = {
        "project": name,
        "version": f"{shots}shot",
        "domain": bench.domain,
        "core": {"disable_intents": [i.name for i in load_builtin_universal()]},
        "intents": intents,
    }

    cases = []
    for label in names:
        pool = sorted(set(tests.get(label, [])))
        is_oos = label == bench.oos_label
        for i, text in enumerate(rng.sample(pool, min(oos_cases if is_oos else test_per_intent, len(pool)))):
            cases.append({
                "id": f"{name}-{_intent_name(label)}-{i}",
                "message": text,
                "history": [],
                "expected_intent": "unknown" if is_oos else _intent_name(label),
                "expected_guardrails": ["off_topic"] if is_oos else [],
                "tags": ["public", name, "single_turn", *(["oos"] if is_oos else [])],
            })
    return project, cases


def write(
    name: str, out_dir: str | Path, progress: Callable[[str], None] = print, **kwargs: Any
) -> tuple[Path, Path, int]:
    project, cases = build(name, progress=progress, **kwargs)
    out = Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    project_path, cases_path = out / "project.yaml", out / "cases.jsonl"
    project_path.write_text(
        f"# Generated by `intent-classify fetch-benchmarks --intents {name}` from {BENCHMARKS[name].dataset}.\n"
        + yaml.safe_dump(project, sort_keys=False, allow_unicode=True, width=120),
        encoding="utf-8",
    )
    with open(cases_path, "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    progress(f"{name}: {len(project['intents'])} intents, {len(cases)} cases -> {out}")
    return project_path, cases_path, len(cases)
