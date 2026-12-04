"""Async API, result cache, structured logging and provider options."""

import asyncio
import io
import json
import logging

import pytest
from conftest import FakeLLM, llm_answer

import intent_classify as ic
from intent_classify import ClassifierConfig, IntentClassifier
from intent_classify.backends.base import LLMError, LLMResponse
from intent_classify.types import Usage

HISTORY = [
    {"role": "user", "content": "I'd like to cancel order 5512"},
    {"role": "assistant", "content": "It hasn't shipped. Shall I cancel it?"},
]
CANCEL = llm_answer([("order.cancel", 0.9), ("affirm", 0.8)], slots={"order_id": "5512"})


class AsyncFakeLLM(FakeLLM):
    """A backend with native async support; records which path was used."""

    def __init__(self, respond):
        super().__init__(respond)
        self.async_calls = 0

    async def acomplete_json(self, system, user, schema, schema_name):
        self.async_calls += 1
        await asyncio.sleep(0)
        self.calls.append((system, user))
        return LLMResponse(data=self.respond(system, user), usage=Usage(input_tokens=100, output_tokens=20, llm_calls=1))


def make(taxonomy, llm, **cfg):
    return IntentClassifier(taxonomy, llm, None, ClassifierConfig(**cfg))


# ---------------------------------------------------------------- async
def test_aclassify_matches_classify(taxonomy):
    sync = make(taxonomy, FakeLLM(lambda s, u: CANCEL), cache_size=0).classify("yes", HISTORY)
    llm = AsyncFakeLLM(lambda s, u: CANCEL)
    res = asyncio.run(make(taxonomy, llm, cache_size=0).aclassify("yes", HISTORY))
    assert llm.async_calls == 1
    assert [i.name for i in res.intents] == [i.name for i in sync.intents]
    assert res.slots["order_id"].value == sync.slots["order_id"].value == "5512"
    assert [s.signature for s in res.plan.steps] == [s.signature for s in sync.plan.steps]


def test_aclassify_falls_back_to_a_thread_for_sync_only_backends(taxonomy):
    llm = FakeLLM(lambda s, u: CANCEL)  # no acomplete_json
    res = asyncio.run(make(taxonomy, llm).aclassify("yes", HISTORY))
    assert res.top_intent.name == "order.cancel" and len(llm.calls) == 1


def test_aclassify_many_keeps_order(taxonomy):
    def respond(system, user):
        return llm_answer([("order.track", 0.9)] if "where" in user else [("order.cancel", 0.9)])

    clf = make(taxonomy, AsyncFakeLLM(respond))
    items = [("where is order 12345", None), ("cancel order 12345 now", None)] * 3
    out = asyncio.run(clf.aclassify_many(items, concurrency=2))
    assert [r.top_intent.name for r in out] == ["order.track", "order.cancel"] * 3


def test_aclassify_llm_error_degrades(taxonomy):
    class Broken(AsyncFakeLLM):
        async def acomplete_json(self, *a):
            raise LLMError("boom")

    res = asyncio.run(make(taxonomy, Broken(lambda s, u: {})).aclassify("where is my parcel?"))
    assert res.errors and "boom" in res.errors[0]


# ---------------------------------------------------------------- cache
def test_identical_message_is_served_from_cache(taxonomy):
    llm = FakeLLM(lambda s, u: CANCEL)
    clf = make(taxonomy, llm)
    first = clf.classify("yes", HISTORY)
    second = clf.classify("yes", HISTORY)
    assert len(llm.calls) == 1
    assert second.stages[-1] == "cache" and second.usage.llm_calls == 0
    assert first.usage.llm_calls == 1
    assert second.top_intent.name == first.top_intent.name and second.plan.status == first.plan.status


def test_cache_key_includes_history(taxonomy):
    llm = FakeLLM(lambda s, u: CANCEL)
    clf = make(taxonomy, llm)
    clf.classify("yes", HISTORY)
    clf.classify("yes", [{"role": "assistant", "content": "Want the blue one?"}])
    assert len(llm.calls) == 2


def test_cache_can_be_disabled_and_skips_failures(taxonomy):
    llm = FakeLLM(lambda s, u: CANCEL)
    clf = make(taxonomy, llm, cache_size=0)
    clf.classify("yes", HISTORY)
    clf.classify("yes", HISTORY)
    assert len(llm.calls) == 2 and clf.cache is None

    def flaky(system, user):
        raise LLMError("down")

    clf = make(taxonomy, FakeLLM(flaky))
    clf.classify("where is my parcel?")
    assert len(clf.cache) == 0  # a degraded result must not be replayed after recovery


def test_cached_results_are_copies(taxonomy):
    clf = make(taxonomy, FakeLLM(lambda s, u: CANCEL))
    clf.classify("yes", HISTORY).intents.clear()
    assert clf.classify("yes", HISTORY).top_intent.name == "order.cancel"


def test_cache_is_bounded(taxonomy):
    clf = make(taxonomy, FakeLLM(lambda s, u: CANCEL), cache_size=2)
    for m in ("one thing", "two things", "three things"):
        clf.classify(m)
    assert len(clf.cache) == 2


# ---------------------------------------------------------------- logging
def test_classification_is_logged_without_message_text(taxonomy, caplog):
    clf = make(taxonomy, FakeLLM(lambda s, u: CANCEL))
    with caplog.at_level(logging.INFO, logger="intent_classify"):
        clf.classify("yes cancel 5512 my card is 4111 1111 1111 1111", HISTORY)
    rec = next(r for r in caplog.records if r.getMessage() == "classified")
    assert rec.ic["intent"] == "order.cancel" and rec.ic["path"] == "llm" and rec.ic["llm_calls"] == 1
    assert rec.ic["plan_status"] and rec.ic["project"] == taxonomy.project
    assert "message" not in rec.ic and "4111" not in json.dumps(rec.ic)


def test_message_text_is_logged_only_on_opt_in(taxonomy, caplog):
    clf = make(taxonomy, FakeLLM(lambda s, u: CANCEL), log_messages=True)
    with caplog.at_level(logging.INFO, logger="intent_classify"):
        clf.classify("yes", HISTORY)
    assert next(r for r in caplog.records if r.getMessage() == "classified").ic["message"] == "yes"


def test_cache_hits_and_llm_errors_are_logged(taxonomy, caplog):
    clf = make(taxonomy, FakeLLM(lambda s, u: CANCEL))
    with caplog.at_level(logging.INFO, logger="intent_classify"):
        clf.classify("yes", HISTORY)
        clf.classify("yes", HISTORY)

    def down(system, user):
        raise LLMError("provider down")

    with caplog.at_level(logging.INFO, logger="intent_classify"):
        make(taxonomy, FakeLLM(down)).classify("where is my parcel?")
    paths = [r.ic["path"] for r in caplog.records if r.getMessage() == "classified"]
    assert paths == ["llm", "cache", "fallback"]
    warning = next(r for r in caplog.records if r.getMessage() == "llm_error")
    assert warning.levelno == logging.WARNING and "provider down" in warning.ic["error"]


def test_enable_json_logging_writes_json_lines(taxonomy):
    stream = io.StringIO()
    handler = ic.enable_json_logging(stream=stream)
    try:
        make(taxonomy, FakeLLM(lambda s, u: CANCEL)).classify("yes", HISTORY)
    finally:
        logging.getLogger("intent_classify").removeHandler(handler)
        logging.getLogger("intent_classify").setLevel(logging.NOTSET)
    line = json.loads(stream.getvalue().strip().splitlines()[-1])
    assert line["event"] == "classified" and line["level"] == "INFO" and line["ic"]["intent"] == "order.cancel"


def test_library_is_silent_by_default(taxonomy, capsys):
    make(taxonomy, FakeLLM(lambda s, u: CANCEL)).classify("yes", HISTORY)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


# ---------------------------------------------------------------- provider options
def test_llm_options_reach_both_clients():
    pytest.importorskip("openai")
    clf = IntentClassifier.from_project(
        ic.Taxonomy.from_dict({"project": "t", "domain": "d", "intents": [{"name": "a", "description": "a"}]}),
        llm="openai:test-model",
        llm_options={"api_key": "test", "timeout": 7.0, "max_retries": 1},
    )
    backend = clf.llm.llm
    assert backend.client.timeout == 7.0 and backend.client.max_retries == 1
    assert backend._client_kwargs == {"api_key": "test", "timeout": 7.0, "max_retries": 1}
