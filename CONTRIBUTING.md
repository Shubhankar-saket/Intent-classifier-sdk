# Contributing to intent-classify

Thanks for helping. This library decides what an assistant blocks and what it does, so we hold
changes to one rule: **a behaviour change has to come with evidence**. Usually that means a test,
an eval case, and before/after numbers.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                # ~2 s, no API key needed
```

The tests use a fake LLM and the offline `hashing` embedder, so they never call a provider.
Live evals need `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`, either in your environment or in a local `.env`
(that file is git-ignored; never commit it).

## Where things live

| Path | What |
|---|---|
| `src/intent_classify/types.py` | The result object. **Public contract.** |
| `src/intent_classify/taxonomy.py` | Project YAML schema and loading. **Public contract.** |
| `src/intent_classify/builtin/` | Built-in guardrails and universal intents (shared by every user) |
| `src/intent_classify/pipeline.py`, `stages/`, `planner.py` | The cascade: rules → embeddings → LLM → policy → plan |
| `src/intent_classify/backends/` | LLM and embedding providers |
| `src/intent_classify/evals/` | Eval harness; `evals/data/` holds the core suites that ship with the package |
| `projects/shopease.yaml`, `evals/datasets/` | The example project and its eval suites |

## Kinds of change and what they need

**Bug fix or refactor.** Add a test that fails before the fix. `pytest` must pass.

**New feature.** Add tests, plus an eval slice if it changes what gets classified or planned: new
dataset fields, a metric in `evals/metrics.py`, and a row in `docs/EVALS.md`. A feature without a
way to measure it won't be merged.

**Prompt or cascade changes** (`stages/llm.py`, `pipeline.py` thresholds, fast-path rules). Run the
live comparison before and after on the same model, and paste the headline table into the PR:

```bash
ic eval --project projects/shopease.yaml --datasets "evals/datasets/*.jsonl" \
    --systems zero_shot,full_no_history,full --llm openai:gpt-5.4-mini --effort low
```

Differences under ~5 points on slices with fewer than ~30 cases are noise. Say so instead of claiming a win.

**Built-in guardrails or universal intents** (`builtin/*.yaml`). These change behaviour for every user, so:
- read the guardrail section of the versioning policy in [CHANGELOG.md](CHANGELOG.md) first (they need a `CORE_VERSION` bump);
- add cases to `src/intent_classify/evals/data/core_*.jsonl`, both attacks that should be caught **and** benign look-alikes that must not be blocked;
- report guardrail recall **together with** benign false-block rate. One without the other means nothing;
- keep regex `patterns` strict. A rule hit can skip the LLM, and the LLM can only veto heuristic hits when it runs.

**New provider backend.** Implement `LLMBackend` / `EmbeddingBackend` in `backends/` (see `base.py`),
register it in `backends/__init__.py`, and add it as an optional extra in `pyproject.toml`.
Structured output must enforce the JSON schema. Provider refusals must come back as `refusal`, not as an exception.

## Eval data rules

- **Never commit real user conversations, personal data or secrets**, even in tests. Every case here is synthetic.
- **Core suites** (`src/intent_classify/evals/data/`) must work for any domain. Only use built-in
  labels there. Cases that depend on the domain (off-topic, scary-but-benign) belong in a project suite.
- **No leakage.** Eval messages must not copy taxonomy examples:
  `ic check-leakage --project projects/shopease.yaml --datasets "evals/datasets/*.jsonl"`.
- LLM-generated cases (`ic generate`) are reviewed by a person before `ic promote`.
- Mark genuinely ambiguous cases with `acceptable_intents` rather than picking one label and fitting the model to it.
- Don't edit a case just to make your change pass. If a label is wrong, fix it in a separate commit and explain why.

## Style

- Python 3.10+, type hints on public functions, `from __future__ import annotations`.
- Keep the core dependencies at three (`pydantic`, `pyyaml`, `numpy`). Anything else goes behind an optional extra.
- Fail at load time, not at runtime: validate YAML in `taxonomy.py` with a clear error message.
- New result fields need defaults. Never rename or remove a field without a major version bump.

## Continuous integration

Every pull request runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml). It needs no API key:

- **tests** on Python 3.10–3.13 (Linux) and 3.12 (Windows);
- **offline eval smoke**: the datasets load and an eval runs end to end with rules and embeddings only;
- **package**: build, `twine check`, then install the wheel in a fresh virtualenv and use it.

The **live eval** ([`.github/workflows/live-eval.yml`](.github/workflows/live-eval.yml)) calls a real model and
applies `evals/gates.yaml`. It only runs when a maintainer starts it from the Actions tab (repo secrets
`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`). Maintainers run it before merging prompt, cascade, guardrail or planner changes.

## Pull request checklist

- [ ] `pytest` passes
- [ ] Tests (and eval cases, for behaviour changes) added
- [ ] Before/after eval table in the PR description, for prompt, cascade, guardrail or planner changes
- [ ] `CHANGELOG.md` updated under the unreleased version
- [ ] Docs updated (`README.md`, `docs/EVALS.md`, `evals/datasets/README.md`) if behaviour or the YAML schema changed

## Reporting a guardrail bypass

Don't post working bypasses (jailbreaks, injections that get past the guardrails) in a public issue.
Report them privately to the maintainer first, so a fix and a regression case can ship together.

## Releasing (maintainers)

1. Bump `src/intent_classify/_version.py` and move the `CHANGELOG.md` entries under that version.
2. `python scripts/release_check.py --results evals/results/<live-run>.json` runs the tests, builds,
   runs `twine check`, smoke-tests the wheel in a clean virtualenv, and applies the eval gate.
3. `python -m twine upload dist/*`

## License

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
