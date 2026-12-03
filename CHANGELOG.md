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

## [0.2.0] - unreleased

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

### Changed
- **Breaking:** `ClassifierConfig.plan` defaults to on when a project declares plans. The embedding fast path is
  skipped for intents whose required slots only the LLM can extract.
- **Breaking:** `intent-classify eval --datasets` is optional. Local files named `core_guardrails.jsonl` /
  `core_universal.jsonl` are ignored in favour of the packaged suites.
- Domain-dependent cases (off-topic and scary-but-benign shopping messages) moved out of the core suite into the
  example project's `shopease_guardrails.jsonl`. Every project should write its own.

## [0.1.0]

Initial version: shared guardrails and universal intents, YAML project intents, rules → embeddings →
LLM cascade, conversation history, Anthropic/OpenAI backends, eval harness with system comparison,
HTML report, CI gate, leakage check, public benchmark loaders, synthetic case generation and review.
