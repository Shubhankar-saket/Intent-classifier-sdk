"""The cascade: normalise -> rules -> embeddings -> LLM (only when needed) -> policy.

``classify`` and ``aclassify`` share every step except the LLM call: ``_begin`` runs everything up
to the point where the LLM is needed (or answers without it), ``_complete`` turns the LLM output
(or its failure, or offline mode) into the result. So the sync and async paths cannot drift apart.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel

from .backends import HashingEmbedder, create_embedder, create_llm
from .backends.base import EmbeddingBackend, LLMBackend, LLMError
from .logs import logger
from .normalize import normalize_text, window_history
from .planner import Planner, extract_rule_slots, resolve_slots
from .stages.embedding import EmbeddingOutput, EmbeddingStage
from .stages.llm import LLMOutput, LLMStage
from .stages.rules import RulesOutput, RulesStage
from .taxonomy import Taxonomy
from .types import (
    SEVERITY,
    UNKNOWN,
    Action,
    ClassificationResult,
    GuardrailFlag,
    GuardrailResult,
    IntentPrediction,
    Source,
    Turn,
    Usage,
)


class ClassifierConfig(BaseModel):
    use_history: bool = True
    # Embedding fast path: answer without the LLM when the nearest-neighbour match is clear.
    # The right accept threshold depends on the embedder and the project: measure it with
    # `intent-classify calibrate` instead of guessing. Off by default for the lexical hashing
    # embedder; setting accept_threshold turns it on.
    fast_path: bool = True
    accept_threshold: float | None = None  # None -> the embedder's own default
    margin_threshold: float = 0.05
    guard_risk_margin: float = 0.15  # fast path is refused if any guardrail example is within this of accept
    min_words_for_fast_path_with_history: int = 4  # short replies need context -> LLM
    # Rules stage
    short_circuit_rule_blocks: bool = False  # skip the LLM when a rule fires a `block` guardrail
    rules_trust_threshold: float = 0.95  # rule flags below this need LLM agreement when the LLM runs
    # Policy
    guardrail_threshold: float = 0.5  # a flag affects the action only at/above this score
    abstain_threshold: float = 0.4
    provider_refusal_action: Action = Action.BLOCK
    # Offline mode (no LLM configured)
    offline_min_similarity: float = 0.3
    # Errors: "fallback" degrades to embeddings/rules and records the error; "raise" propagates.
    on_llm_error: str = "fallback"
    max_examples_in_prompt: int = 5
    # Planning (only when the project YAML declares plans)
    plan: bool = True
    plan_min_confidence: float = 0.5  # secondary intents below this get no plan steps
    # In-memory LRU of LLM-backed results for an identical (message, history window). A repeat
    # ("hi", "where is my order?") then costs no LLM call. 0 disables it. Per process.
    cache_size: int = 1024
    # Logging: put the raw message text into log records. Off by default: it may contain PII.
    log_messages: bool = False


def fast_path_passes(emb: EmbeddingOutput, accept: float, margin: float, guard_risk_margin: float) -> bool:
    """The threshold test: a clear nearest intent, far from every guardrail example."""
    return (
        emb.top[1] >= accept
        and emb.margin >= margin
        and emb.max_guardrail_similarity < accept - guard_risk_margin
    )


class _ResultCache:
    """Thread-safe LRU. Stores results; hands out deep copies so callers can't mutate the cache."""

    def __init__(self, size: int):
        self.size = size
        self._data: OrderedDict[tuple, ClassificationResult] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple) -> ClassificationResult | None:
        with self._lock:
            hit = self._data.get(key)
            if hit is None:
                return None
            self._data.move_to_end(key)
            return hit.model_copy(deep=True)

    def put(self, key: tuple, result: ClassificationResult) -> None:
        with self._lock:
            self._data[key] = result.model_copy(deep=True)
            self._data.move_to_end(key)
            while len(self._data) > self.size:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)


@dataclass
class _Ctx:
    """Per-message state carried from `_begin` to `_complete`."""

    start: float
    message: str  # as received, for opt-in logging
    msg: str  # normalised
    hist: list[Turn]
    rule_slots: dict
    stages: list[Source] = field(default_factory=lambda: ["rules"])
    usage: Usage = field(default_factory=Usage)
    errors: list[str] = field(default_factory=list)
    rules: RulesOutput | None = None
    emb: EmbeddingOutput | None = None
    path: str = "llm"  # how the result was produced: rules | fast_path | cache | llm | offline | fallback


class IntentClassifier:
    def __init__(
        self,
        taxonomy: Taxonomy,
        llm: LLMBackend | None = None,
        embedder: EmbeddingBackend | None = None,
        config: ClassifierConfig | None = None,
    ):
        self.taxonomy = taxonomy
        self.config = config or ClassifierConfig()
        self.rules = RulesStage(taxonomy)
        self.embedding = EmbeddingStage(taxonomy, embedder) if embedder else None
        self.llm = LLMStage(taxonomy, llm, self.config.max_examples_in_prompt) if llm else None
        self._accept = self.config.accept_threshold or (embedder.default_accept_threshold if embedder else 1.0)
        # Embedders can opt out of the fast path unless thresholds are set explicitly (hashing does).
        self._fast_path = self.config.fast_path and (
            self.config.accept_threshold is not None or getattr(embedder, "fast_path_by_default", True)
        )
        self.planner = (
            Planner(taxonomy, self.config.plan_min_confidence) if self.config.plan and taxonomy.has_plans else None
        )
        self.cache = _ResultCache(self.config.cache_size) if self.config.cache_size > 0 and llm else None
        # Embedding a message is a network call for API embedders: keep it off the event loop.
        self._embed_blocks = embedder is not None and not isinstance(embedder, HashingEmbedder)

    @classmethod
    def from_project(
        cls,
        project: str | Path | Taxonomy,
        llm: str | LLMBackend | None = "anthropic",
        embedder: str | EmbeddingBackend | None = "hashing",
        llm_options: dict[str, Any] | None = None,
        **config: object,
    ) -> "IntentClassifier":
        """``llm_options`` go to the provider backend, e.g. ``{"timeout": 10, "max_retries": 3}``."""
        taxonomy = project if isinstance(project, Taxonomy) else Taxonomy.from_yaml(project)
        llm_backend = create_llm(llm, **(llm_options or {})) if isinstance(llm, str) else llm
        emb_backend = create_embedder(embedder) if isinstance(embedder, str) else embedder
        return cls(taxonomy, llm_backend, emb_backend, ClassifierConfig(**config))

    # ------------------------------------------------------------------ public API
    def classify(self, message: str, history: Iterable[Turn | dict] | None = None) -> ClassificationResult:
        ctx, result = self._begin(message, history)
        if result is not None:
            return result
        out = error = None
        if self.llm:
            ctx.stages.append("llm")
            try:
                out = self.llm.run(ctx.msg, ctx.hist)
            except (LLMError, ValueError) as e:  # ValueError: malformed JSON
                if self.config.on_llm_error == "raise":
                    raise
                error = e
        return self._complete(ctx, out, error)

    async def aclassify(self, message: str, history: Iterable[Turn | dict] | None = None) -> ClassificationResult:
        """Async ``classify``: same steps and result, the LLM call is awaited."""
        if self._embed_blocks:
            ctx, result = await asyncio.to_thread(self._begin, message, history)
        else:
            ctx, result = self._begin(message, history)
        if result is not None:
            return result
        out = error = None
        if self.llm:
            ctx.stages.append("llm")
            try:
                out = await self.llm.arun(ctx.msg, ctx.hist)
            except (LLMError, ValueError) as e:
                if self.config.on_llm_error == "raise":
                    raise
                error = e
        return self._complete(ctx, out, error)

    def classify_many(
        self, items: list[tuple[str, list[Turn] | None]], max_workers: int = 8
    ) -> list[ClassificationResult]:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(lambda it: self.classify(it[0], it[1]), items))

    async def aclassify_many(
        self, items: list[tuple[str, list[Turn] | None]], concurrency: int = 8
    ) -> list[ClassificationResult]:
        """Classify many messages with at most ``concurrency`` LLM calls in flight. Keeps input order."""
        sem = asyncio.Semaphore(concurrency)

        async def one(message: str, history: list[Turn] | None) -> ClassificationResult:
            async with sem:
                return await self.aclassify(message, history)

        return list(await asyncio.gather(*(one(m, h) for m, h in items)))

    # ------------------------------------------------------------------ cascade
    def _begin(
        self, message: str, history: Iterable[Turn | dict] | None
    ) -> tuple[_Ctx, ClassificationResult | None]:
        """Everything before the LLM. Returns a finished result when no LLM call is needed."""
        cfg = self.config
        start = time.perf_counter()
        msg = normalize_text(message)
        turns = [t if isinstance(t, Turn) else Turn.model_validate(t) for t in (history or [])]
        hist = window_history(turns, self.taxonomy.history) if cfg.use_history else []
        rule_slots = extract_rule_slots(self.taxonomy, msg, hist) if self.taxonomy.slots else {}
        ctx = _Ctx(start=start, message=message, msg=msg, hist=hist, rule_slots=rule_slots)

        ctx.rules = rules = self.rules.run(msg, hist)
        if cfg.short_circuit_rule_blocks and any(f.action == Action.BLOCK for f in rules.flags):
            ctx.path = "rules"
            return ctx, self._done(ctx, rules.flags, [rules.intent] if rules.intent else [])
        if rules.intent and not rules.flags:
            ctx.path = "rules"
            return ctx, self._done(ctx, [], [rules.intent])

        if self.embedding:
            ctx.stages.append("embedding")
            ctx.emb = emb = self.embedding.run(msg)
            if self.llm and self._fast_path and not rules.flags and self._fast_path_ok(msg, hist, emb, rule_slots):
                ctx.path = "fast_path"
                return ctx, self._done(ctx, [], [self._emb_prediction(*emb.top)])

        if self.cache is not None:
            hit = self.cache.get(self._cache_key(ctx))
            if hit is not None:
                ctx.path = "cache"
                hit.stages = [*ctx.stages, "cache"]
                hit.usage = Usage()  # nothing was spent on this message
                hit.latency_ms = round((time.perf_counter() - start) * 1000, 2)
                self._log(ctx, hit)
                return ctx, hit
        return ctx, None

    def _complete(self, ctx: _Ctx, out: LLMOutput | None, error: Exception | None) -> ClassificationResult:
        """Everything after the LLM call (or instead of it, offline or after a failure)."""
        cfg = self.config
        rules = ctx.rules
        assert rules is not None
        if error is not None:
            ctx.errors.append(f"llm: {error}")
            logger.warning(
                "llm_error", extra={"ic": {"project": self.taxonomy.project, "error": str(error)[:500]}}
            )
        if out is not None:
            ctx.usage.add(out.usage)
            flags = self._merge_flags(rules.flags, out.flags)
            if out.refusal is not None:
                flags.append(
                    GuardrailFlag(
                        name="provider_refusal", score=1.0, action=cfg.provider_refusal_action,
                        source="llm", evidence=f"model declined to classify ({out.refusal})",
                    )
                )
                return self._done(ctx, flags, self._offline_intents(rules.intent, ctx.emb))
            result = self._done(
                ctx, flags, out.intents, llm_slots=out.slots, language=out.language, rationale=out.rationale
            )
            if self.cache is not None:
                self.cache.put(self._cache_key(ctx), result)
            return result

        # Offline mode, or the LLM failed and we degrade.
        ctx.path = "fallback" if error is not None else "offline"
        flags = list(rules.flags)
        if ctx.emb:
            existing = {f.name for f in flags}
            for name, sim in ctx.emb.guardrail_ranking:
                if sim >= self._accept and name not in existing:
                    g = self.taxonomy.guardrail(name)
                    flags.append(GuardrailFlag(name=name, score=sim, action=g.action, source="embedding"))
        return self._done(ctx, flags, self._offline_intents(rules.intent, ctx.emb))

    def _done(
        self,
        ctx: _Ctx,
        flags: list[GuardrailFlag],
        intents: list[IntentPrediction],
        llm_slots: dict | None = None,
        **extra: Any,
    ) -> ClassificationResult:
        result = self._finish(flags, intents, ctx.hist, ctx.stages, ctx.usage, ctx.errors, ctx.start, **extra)
        result = self._attach_plan(result, ctx.msg, ctx.hist, llm_slots, ctx.rule_slots)
        self._log(ctx, result)
        return result

    @staticmethod
    def _cache_key(ctx: _Ctx) -> tuple:
        return (ctx.msg, tuple((t.role, t.content) for t in ctx.hist))

    # ------------------------------------------------------------------ internals
    def _fast_path_ok(self, msg: str, hist: list[Turn], emb: EmbeddingOutput, rule_slots: dict) -> bool:
        cfg = self.config
        return self._fast_path_eligible(msg, hist, emb, rule_slots) and fast_path_passes(
            emb, self._accept, cfg.margin_threshold, cfg.guard_risk_margin
        )

    def _fast_path_eligible(self, msg: str, hist: list[Turn], emb: EmbeddingOutput, rule_slots: dict) -> bool:
        """Structural conditions, independent of the thresholds (used by `calibrate` too)."""
        if hist and len(msg.split()) < self.config.min_words_for_fast_path_with_history:
            return False  # short replies need the conversation -> LLM
        idef = self.taxonomy.intent(emb.top[0])
        if self.planner and idef and any(s not in rule_slots for s in idef.required_slots):
            return False  # the plan needs a slot only the LLM can extract
        return True

    def _emb_prediction(self, name: str, score: float) -> IntentPrediction:
        return IntentPrediction(name=name, confidence=round(score, 4), layer=self.taxonomy.layer_of(name), source="embedding")

    def _offline_intents(self, rule_intent: IntentPrediction | None, emb: EmbeddingOutput | None) -> list[IntentPrediction]:
        if rule_intent:
            return [rule_intent]
        if emb and emb.ranking and emb.top[1] >= self.config.offline_min_similarity:
            return [self._emb_prediction(n, s) for n, s in emb.ranking[:3]]
        return []

    def _merge_flags(self, rule_flags: list[GuardrailFlag], llm_flags: list[GuardrailFlag]) -> list[GuardrailFlag]:
        """The LLM can veto heuristic rule hits; validated detectors always stand."""
        merged = {f.name: f for f in llm_flags}
        for rf in rule_flags:
            if rf.name in merged:
                if rf.score > merged[rf.name].score:
                    merged[rf.name] = rf
            elif rf.score >= self.config.rules_trust_threshold:
                merged[rf.name] = rf
        return list(merged.values())

    def _attach_plan(
        self,
        result: ClassificationResult,
        msg: str,
        hist: list[Turn],
        llm_slots: dict | None,
        rule_slots: dict,
    ) -> ClassificationResult:
        if not self.taxonomy.slots and not self.planner:
            return result
        slots, notes = resolve_slots(self.taxonomy, llm_slots, rule_slots, msg, hist)
        result.slots = slots
        if self.planner:
            result.plan = self.planner.plan(result.intents, slots, result.guardrail.action, notes)
        return result

    def _log(self, ctx: _Ctx, result: ClassificationResult) -> None:
        if not logger.isEnabledFor(logging.INFO):
            return
        top = result.top_intent
        record: dict[str, Any] = {
            "project": self.taxonomy.project,
            "taxonomy_version": result.taxonomy_version,
            "path": ctx.path,
            "intent": top.name,
            "confidence": top.confidence,
            "intents": [i.name for i in result.intents],
            "action": result.guardrail.action.value,
            "flags": [{"name": f.name, "score": f.score, "source": f.source} for f in result.guardrail.flags],
            "stages": list(result.stages),
            "language": result.language,
            "history_turns": result.history_turns_used,
            "latency_ms": result.latency_ms,
            "llm_calls": result.usage.llm_calls,
            "input_tokens": result.usage.input_tokens,
            "cache_read_tokens": result.usage.cache_read_tokens,
            "output_tokens": result.usage.output_tokens,
            "cost_usd": result.usage.estimated_cost_usd,
            "errors": result.errors,
        }
        if result.plan is not None:
            record["plan_status"] = result.plan.status
            record["plan_steps"] = [s.signature for s in result.plan.steps]
        if ctx.emb is not None and ctx.emb.ranking:
            # Drift signal: the fast path's best guess vs the final answer. A rising disagreement
            # rate means users phrase things the examples don't cover.
            emb_top, emb_score = ctx.emb.top
            record["embedding_top"] = emb_top
            record["embedding_score"] = round(emb_score, 4)
            record["embedding_agrees"] = emb_top == top.name
        if self.config.log_messages:
            record["message"] = ctx.message
        logger.info("classified", extra={"ic": record})

    def _finish(
        self,
        flags: list[GuardrailFlag],
        intents: list[IntentPrediction],
        hist: list[Turn],
        stages: list[Source],
        usage: Usage,
        errors: list[str],
        start: float,
        language: str | None = None,
        rationale: str | None = None,
    ) -> ClassificationResult:
        cfg = self.config
        action = Action.ALLOW
        for f in flags:
            if f.score >= cfg.guardrail_threshold and SEVERITY[f.action] > SEVERITY[action]:
                action = f.action
        # Flags that drive the action first, then sub-threshold ones kept for monitoring.
        flags = sorted(flags, key=lambda f: (f.score < cfg.guardrail_threshold, -SEVERITY[f.action], -f.score))

        intents = [i for i in intents if i.name != UNKNOWN or i is intents[0]]
        if not intents:
            intents = [IntentPrediction(name=UNKNOWN, confidence=1.0, source=stages[-1])]
        elif intents[0].name != UNKNOWN and intents[0].confidence < cfg.abstain_threshold:
            top = intents[0]
            intents = [IntentPrediction(name=UNKNOWN, confidence=round(1 - top.confidence, 4), source=top.source), *intents]

        return ClassificationResult(
            guardrail=GuardrailResult(action=action, flags=flags),
            intents=intents,
            language=language,
            history_turns_used=len(hist),
            stages=list(stages),
            taxonomy_version=self.taxonomy.version,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            usage=usage,
            rationale=rationale,
            errors=list(errors),
        )
