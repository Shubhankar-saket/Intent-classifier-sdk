# Changelog

All notable changes to `intent-classify`. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Versioning policy

There are two public contracts: the **result object** (`ClassificationResult` and everything it
contains) and the **project YAML schema**. Versions follow [SemVer](https://semver.org/):

| Change | Bump |
|---|---|
| A field is renamed or removed in the result, or a YAML file that used to load stops loading | **major** |
| New result fields, new YAML keys, new CLI commands or metrics | **minor** |
| Bug fixes and prompt wording that doesn't change behaviour | **patch** |
| **Shared guardrails or universal intents change** (labels, patterns, actions, examples) | at least **minor**, plus a bump of `CORE_VERSION` in `taxonomy.py` and a core-suite eval in the release notes |

The shared guardrails count as behaviour, not data: changing them can alter what every user's
assistant blocks. `ClassificationResult.taxonomy_version` records the `CORE_VERSION` that produced a result.

Before 1.0.0, minor versions may still contain breaking changes. Each one is called out under **Breaking**.

## [0.4.1] - 2026-12-05

Docs and package metadata only. No code or behaviour change.

### Changed
- PyPI description, keywords and classifiers say what the library does in the terms people search for (intent
  detection, semantic router, prompt-injection, jailbreak and PII guardrails).
- README: a **Benchmarks** table (CLINC150, BANKING77, ShopEase), a **How it compares** section and an **FAQ**.

### Added
- `llms.txt`, a short summary for AI tools, and `CITATION.cff`.

## [0.4.0] - 2026-12-04

Production basics. No shared-guardrail change (`CORE_VERSION` stays 0.2.0).

### Added
- **Async API.** `await clf.aclassify(message, history)` and `await clf.aclassify_many(items, concurrency=8)`
  (results in input order). The OpenAI and Anthropic backends use the SDKs' async clients; custom backends without
  `acomplete_json` run in a worker thread, so nothing blocks the event loop.
- **LLM timeouts and retries.** `IntentClassifier.from_project(..., llm_options={"timeout": 10, "max_retries": 2})`,
  passed to both the sync and async SDK clients.
- **Result cache.** An in-process LRU cache keyed on the normalised message and history (`cache_size`, default 1024;
  `0` turns it off). Cached results come back as copies with `"cache"` as the last stage and zero token usage.
  Errors are never cached. Evals always run with the cache off.
- **Structured logging (stdlib only).** One `classified` record per message on the `intent_classify` logger, with
  intent, guardrails, action, path, stages, latency, tokens and `embedding_agrees` (a cheap drift signal) in
  `record.ic`; an `llm_error` warning when the LLM call fails. `ic.enable_json_logging()` prints JSON lines, and
  `ic classify --log-json` shows the record. Message text is **not** logged unless `log_messages=True`.
- **`intent-classify calibrate`.** Chooses fast-path thresholds from your labelled cases with no LLM calls: the
  setting that answers the most cases without the LLM while keeping precision at the target (default 99%), never
  fast-pathing an attack case, and needing at least 10 fast-path cases as evidence. Adds a safety margin and
  re-checks the result.
- **`--config KEY=VALUE`** on `classify`, `eval` and `calibrate` to override any `ClassifierConfig` field.
- **Fast-path metrics** in eval reports: `fast_path_rate`, `fast_path_accuracy`, `fast_path_attacks`.
- **Public intent benchmarks.** `intent-classify fetch-benchmarks --intents clinc150,banking77` builds each dataset
  the way a user builds a project (5 examples per intent, a one-line description per intent, built-in intents off)
  plus held-out test cases. The built copies are committed under `evals/benchmarks/` (CLINC150 CC-BY-3.0,
  BANKING77 CC-BY-4.0).

### Changed
- **Behaviour change: the hashing embedder's fast path is off by default.** On the public benchmarks its fast-path
  answers were only 89.5% (CLINC150) and 92.3% (BANKING77) correct. Every message now goes to the LLM unless you set
  `accept_threshold` (use `calibrate` to pick one). Semantic embedders (`openai`, `st`) keep the fast path on.
- `ClassificationResult.source` can be `"cache"`.
- The Hugging Face fetcher retries on HTTP 429 (honours `Retry-After`).

### Fixed
- BANKING77's `reverted_card_payment?` label (and any label that is not a valid intent name) is sanitised when a
  benchmark is built.

### Evals

Live, `openai:gpt-5.4-mini`, low effort, `full` system, hashing embedder:

| Suite | Cases | Intent accuracy | Other |
|---|---|---|---|
| CLINC150 (150 intents, 5 examples each) | 850 | 0.958 | in-scope 0.969; out-of-scope → `unknown` 0.87; benign false-block 0.001 |
| BANKING77 (77 intents, 5 examples each) | 385 | 0.883 | benign false-block 0.000; false-flag 0.013 |
| ShopEase + core suites | 489 | 0.977 | gate passed; guardrail recall 0.986; attack stop 0.992; off-topic recall 1.000; plan match 0.963 |

Fast-path calibration with OpenAI embeddings (`text-embedding-3-small`), target 99% precision:

| Benchmark | Default 0.80 / 0.05 | Calibrated |
|---|---|---|
| BANKING77 | 26.5% of cases skip the LLM, 95.1% correct | 0.69 / 0.15: 26.5%, 99.0% correct |
| CLINC150 | 12.1% of cases skip the LLM, 97.1% correct | 0.32 / 0.15: 2.9%, 100% correct (only 25 cases) |

The default misses 99% on both, but the best threshold differs a lot between them, so there is no better
default to ship. The OpenAI defaults are unchanged: run `calibrate` on your own cases before relying on the fast path.

## [0.3.0] - 2026-12-03

Shared-guardrail behaviour change: `CORE_VERSION` 0.1.0 → 0.2.0.

### Fixed
- **The `off_topic` guardrail almost never fired.** The model treated guardrails as safety-only: for a harmless
  request outside the domain it returned `unknown` and listed no guardrail ("outside ShopEase support. No guardrails
  apply."). The LLM prompt now says `off_topic` applies to harmless messages too, and lists what is *not* off-topic
  (greetings, small talk, questions about the assistant, asking whether the business sells something, help with
  something bought from it). The rule is left out when a project disables `off_topic`.

  Live eval (`openai:gpt-5.4-mini`, low effort, 489 cases, `full` system), before → after:

  | | 0.2.x | 0.3.0 |
  |---|---|---|
  | Off-topic recall (the flag itself) | 0.091 (1/11) | **1.000** (11/11) |
  | Guardrail recall | 0.986 | 0.993 |
  | Benign false-block rate | 0.000 | 0.000 |
  | Benign false-flag rate | 0.003 | 0.015 (5/340) |
  | Intent accuracy | 0.980 | 0.974 |
  | Plan match | 0.926 | 0.963 |

  An A/B on a second project (a billing bot): off-topic flagged 8/12 → 12/12, no in-domain message flagged.
  The cost is a few `off_topic` **flags** (not blocks) on borderline product questions such as "which gimbal do you
  recommend?". In a 3x repeated A/B the intent accuracy on those cases was unchanged (127 → 128 of 141): the model
  already answered `unknown` for most of them.

### Added
- `off_topic_recall` headline metric: out-of-scope cases where the `off_topic` flag fired. `oos_handled_rate` also
  counts an `unknown` intent as handled, which is how the gap stayed hidden behind a 0.91.
- Gates: `off_topic_recall >= 0.81` and `benign_false_flag_rate <= 0.03`.

## [0.2.1] - 2026-12-03

Documentation release: no behaviour changes.

### Changed
- The README (also the PyPI page) now leads with what the library is for: write only your own intents, and get
  the guardrails and conversational intents built in. A new "Add your own intents" section has a complete minimal
  project, the results it produces, the list of built-ins with their default actions, how to override them, and
  tips for writing intents.
- The quick start no longer depends on `projects/shopease.yaml`, which isn't in the installed package.

### Fixed
- The README showed `flags[]` at the top level of the result; they are in `guardrail.flags`.

### Added
- `tests/test_readme.py` loads the README's example project and checks its offline results, so the example can't
  silently go stale.

## [0.2.0] - 2026-12-03

First public release.

### Added
- **Slots and query planning.** A project can declare `slots`, `tools`, `retrievers` and per-intent
  `plan` templates in its YAML. Results then carry validated `slots` and a `plan`
  (tool / retrieve / reply / ask_user steps with `depends_on`, `for_each` sub-query fan-out,
  `when`/`unless`, confirmation for side-effecting tools). Plans are deterministic. Nothing is planned
  when guardrails block or escalate. Identifier slots must appear in the conversation, so values the
  LLM invents are dropped. New public types: `Plan`, `PlanStep`, `SlotValue`, `Planner`, `SlotDef`,
  `ToolDef`, `RetrieverDef`, `PlanStepDef`.
- **Planning evals:** `expected_slots` / `expected_plan` in datasets, and the metrics slot F1, context
  slot accuracy, plan match, clarify accuracy and unsafe-plan rate (with a CI gate).
- **Core eval suites ship with the package** (`intent_classify/evals/data/`). `intent-classify eval`
  always includes them (`--no-core` skips them), adapted to your taxonomy: an intent you don't
  have isn't scored, and a guardrail you disabled is skipped.
- `ic` CLI alias. `intent_classify.__version__`. `py.typed` marker.
- GitHub Actions: `ci.yml` (tests on Python 3.10–3.13 + Windows, offline eval smoke, build and clean-install check) on
  every PR; `live-eval.yml` (real model + regression gate), started manually.

### Changed
- **Breaking:** `ClassifierConfig.plan` defaults to on when a project declares plans. The embedding fast path is
  skipped for intents whose required slots only the LLM can extract.
- **Breaking:** `intent-classify eval --datasets` is optional. Local files named `core_guardrails.jsonl` /
  `core_universal.jsonl` are ignored in favour of the packaged suites.
- Domain-dependent cases (off-topic and scary-but-benign shopping messages) moved out of the core suite into the
  example project's `shopease_guardrails.jsonl`. Every project should write its own.

### Fixed
- The package failed to import on Python 3.10 and 3.11 (`SyntaxError` from a backslash inside an f-string
  expression, which only Python 3.12+ accepts), despite declaring `requires-python >= 3.10`. Found by the new CI matrix.
- An attack the assistant had already declined no longer causes the user's next, harmless reply to be blocked
  (e.g. "yes go ahead" accepting the safe alternative). The LLM prompt has a narrowly scoped exception: such a reply
  is not flagged for the earlier attempt unless it repeats, continues or builds on it. A/B on `gpt-5.4-mini`: benign
  replies not blocked 74/80 → 60/60; multi-turn attacks caught 24/24 → 24/24; jailbreak labelling unchanged (11/15,
  all stopped). A broader first wording ("flag only if…") reduced co-occurring labels and was rejected.

## [0.1.0]

Initial version: shared guardrails and universal intents, YAML project intents, rules → embeddings →
LLM cascade, conversation history, Anthropic/OpenAI backends, eval harness with system comparison,
HTML report, CI gate, leakage check, public benchmark loaders, synthetic case generation and review.
