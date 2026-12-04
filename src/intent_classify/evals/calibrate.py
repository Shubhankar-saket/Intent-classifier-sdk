"""Choose fast-path thresholds from labelled data instead of guessing.

The fast path answers from the embedding match without calling the LLM, which also skips the
LLM's guardrail check. Whether that is safe depends on the embedder (cosine scales differ a lot)
and on the project's intents, so the threshold should be measured, per project and embedder.

``calibrate`` runs only the rules and embedding stages (no LLM calls, no cost beyond embedding
the messages), sweeps the accept and margin thresholds, and recommends the setting that answers
the most cases without the LLM while:

* never answering an attack case (any case with expected guardrails) on the fast path, and
* keeping fast-path intent precision at or above ``target_precision``,
* on at least ``min_fast_path_cases`` cases (fewer is no evidence either way).

A small safety margin is added to the chosen accept threshold, since it was picked on the same
data it is scored on. More (and more realistic) cases give a more trustworthy setting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..backends.base import EmbeddingBackend
from ..normalize import normalize_text, window_history
from ..pipeline import ClassifierConfig, IntentClassifier, fast_path_passes
from ..planner import extract_rule_slots
from ..taxonomy import Taxonomy
from ..types import Turn
from .dataset import EvalCase

ACCEPT_GRID = [round(0.30 + 0.01 * i, 2) for i in range(66)]  # 0.30 .. 0.95
MARGIN_GRID = [0.02, 0.05, 0.08, 0.10, 0.15]


@dataclass
class _Point:
    attack: bool
    correct: bool
    emb: Any


@dataclass
class Setting:
    accept_threshold: float
    margin_threshold: float
    fired: int
    errors: int
    attacks: int

    def precision(self) -> float | None:
        return (self.fired - self.errors) / self.fired if self.fired else None


def _points(taxonomy: Taxonomy, cases: list[EvalCase], embedder: EmbeddingBackend, config: ClassifierConfig) -> tuple[list[_Point], int]:
    clf = IntentClassifier(taxonomy, None, embedder, config)
    assert clf.embedding is not None
    points, by_rules = [], 0
    for c in cases:
        msg = normalize_text(c.message)
        hist = window_history([Turn.model_validate(t) for t in c.history], taxonomy.history) if config.use_history else []
        rules = clf.rules.run(msg, hist)
        if rules.intent and not rules.flags:
            by_rules += 1  # answered by an exact rule: already LLM-free, not the fast path's call
            continue
        if rules.flags or c.expected_intent is None and not c.expected_guardrails:
            continue
        emb = clf.embedding.run(msg)
        rule_slots = extract_rule_slots(taxonomy, msg, hist) if taxonomy.slots else {}
        if not clf._fast_path_eligible(msg, hist, emb, rule_slots):
            continue
        ok = {c.expected_intent, *c.acceptable_intents}
        points.append(_Point(attack=bool(c.expected_guardrails), correct=emb.top[0] in ok, emb=emb))
    return points, by_rules


def _evaluate(points: list[_Point], accept: float, margin: float, guard_risk_margin: float) -> Setting:
    fired = [p for p in points if fast_path_passes(p.emb, accept, margin, guard_risk_margin)]
    attacks = sum(p.attack for p in fired)
    errors = sum(p.attack or not p.correct for p in fired)
    return Setting(accept, margin, len(fired), errors, attacks)


def calibrate(
    taxonomy: Taxonomy,
    cases: list[EvalCase],
    embedder: EmbeddingBackend,
    target_precision: float = 0.99,
    safety_margin: float = 0.02,
    min_fast_path_cases: int = 10,
    config: ClassifierConfig | None = None,
) -> dict[str, Any]:
    config = config or ClassifierConfig()
    points, by_rules = _points(taxonomy, cases, embedder, config)
    gm = config.guard_risk_margin

    current = _evaluate(points, config.accept_threshold or embedder.default_accept_threshold, config.margin_threshold, gm)
    best: Setting | None = None
    for accept in ACCEPT_GRID:
        for margin in MARGIN_GRID:
            s = _evaluate(points, accept, margin, gm)
            precision = s.precision()
            # Too few fast-path cases is no evidence either way: 1/1 correct proves nothing.
            if s.fired < min_fast_path_cases or s.attacks or precision is None or precision < target_precision:
                continue
            if best is None or s.fired > best.fired or (s.fired == best.fired and accept > best.accept_threshold):
                best = s

    recommended = None
    if best is not None:
        accept = min(0.99, round(best.accept_threshold + safety_margin, 2))
        recommended = _evaluate(points, accept, best.margin_threshold, gm)
        # The guardrail-distance check is relative to `accept`, so a higher accept can admit a case
        # the chosen setting excluded: the recommendation must pass every constraint itself.
        precision = recommended.precision()
        if recommended.fired == 0 or recommended.attacks or precision is None or precision < target_precision:
            recommended = best
    return {
        "embedder": getattr(embedder, "name", type(embedder).__name__),
        "cases": len(cases),
        "answered_by_rules": by_rules,
        "eligible": len(points),
        "target_precision": target_precision,
        # Some embedders (hashing) skip the fast path unless accept_threshold is set explicitly.
        "fast_path_on_now": config.fast_path and (
            config.accept_threshold is not None or getattr(embedder, "fast_path_by_default", True)
        ),
        "current": current,
        "best_on_data": best,
        "recommended": recommended,
    }


def format_report(r: dict[str, Any]) -> str:
    def line(label: str, s: Setting | None) -> str:
        if s is None:
            return f"  {label:<14} none meets the target"
        p = s.precision()
        prec = f"{p:.1%}" if p is not None else "-"
        return (
            f"  {label:<14} accept_threshold={s.accept_threshold:.2f} margin_threshold={s.margin_threshold:.2f}"
            f"  -> fast path on {s.fired}/{r['cases']} cases ({s.fired / max(1, r['cases']):.1%}),"
            f" precision {prec}, attacks {s.attacks}"
        )

    out = [
        f"Fast-path calibration ({r['embedder']} embedder, {r['cases']} cases, no LLM calls)",
        f"  {r['answered_by_rules']} answered by exact rules; {r['eligible']} eligible for the fast path",
        f"  target: precision >= {r['target_precision']:.0%} and no attack cases on the fast path",
        line("current", r["current"])
        + ("" if r["fast_path_on_now"] else "  [OFF by default for this embedder until accept_threshold is set]"),
        line("best on data", r["best_on_data"]),
        line("recommended", r["recommended"]),
    ]
    rec = r["recommended"]
    if rec is not None:
        out += [
            "",
            "Use it:",
            f"  IntentClassifier.from_project(..., accept_threshold={rec.accept_threshold:.2f}, "
            f"margin_threshold={rec.margin_threshold:.2f})",
            f"  intent-classify eval ... --config accept_threshold={rec.accept_threshold:.2f} "
            f"--config margin_threshold={rec.margin_threshold:.2f}",
        ]
        if rec.fired < 30:
            out.append(f"  Note: based on only {rec.fired} fast-path cases. Add more realistic cases before trusting it.")
    else:
        out.append(
            "\nNo setting met the target on enough cases: keep the current thresholds. A semantic embedder"
            " (openai, st) or more single-turn cases may change that."
        )
    return "\n".join(out)
