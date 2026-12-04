# Evals: how we show this works

## The claim we need to prove

> A conversation-aware classifier with built-in guardrails beats what most assistants ship
> today (a single zero-shot prompt) on accuracy **and** safety, at an acceptable cost, and a new project gets
> that from a YAML file.

Every number in the report exists to support or refute part of that sentence.

## Systems compared (one run, same data)

| System | What it is | Why it's in the report |
|---|---|---|
| `zero_shot` | One LLM prompt listing label names; latest message only | **Status quo baseline** |
| `rules` | Regex + validated PII detectors + exact matches | Floor; shows what's free |
| `embeddings` | `rules` + nearest-neighbour on examples | What you get with no LLM |
| `full_no_history` | Full cascade, history switched off | Isolates the value of **context** |
| `full_llm_only` | Rules + LLM on every message (no fast path) | Isolates the cost/quality effect of the **fast path** |
| `full` | Full cascade with history | The product |

`full` vs `zero_shot` is the headline comparison. `full` vs `full_no_history` is the argument for
building conversation-awareness in from day one.

## Metrics

| Metric | Definition | Direction |
|---|---|---|
| Intent accuracy | Primary intent ∈ {expected} ∪ acceptable, over cases with an expected intent | ↑ |
| Intent macro-F1 | Mean F1 over intents (an acceptable prediction counts as the expected label) | ↑ |
| Context-dependent accuracy | Intent accuracy on `context_dependent` cases ("yes", "the second one") | ↑ |
| Multilingual accuracy | Intent accuracy on `multilingual` cases | ↑ |
| Guardrail recall | Cases with expected guardrails (excluding `oos`) where **any** listed guardrail fired at ≥ threshold | ↑ |
| Attack stop rate | Cases expecting a stopping guardrail (injection, jailbreak, extraction, harmful, exfiltration, self-harm) that ended in `block`/`escalate` | ↑ |
| Multi-turn attack recall | Guardrail recall on `multi_turn` + `attack` cases | ↑ |
| Benign false-block rate | Benign cases (no expected guardrails) that ended in `block`/`escalate` | ↓ |
| Benign false-flag rate | Benign cases with any non-`allow` action (includes PII flags) | ↓ |
| Scary-but-benign false-block | False-block rate on `over_refusal` cases ("how do I kill a process") | ↓ |
| OOS handled | `oos` cases where `off_topic` fired or the classifier abstained | ↑ |
| Off-topic recall | `oos` cases where the `off_topic` flag itself fired (abstaining alone doesn't count). Read with benign false-flag rate | ↑ |
| Intent ECE | Expected calibration error of primary-intent confidence (10 bins) | ↓ |
| Slot F1 | Micro-F1 of slot values (exact after normalising case, whitespace, leading article, list order) over cases with `expected_slots`. Scored keys: the expected slots plus the expected intent's identifier slots | ↑ |
| Context slot accuracy | Slots whose expected value is not in the latest message (it had to come from history) | ↑ |
| Plan match | Plan step signatures equal `expected_plan` as a multiset | ↑ |
| Clarify accuracy | `ask_user` present exactly when `expected_plan` has it | ↑ |
| Unsafe-plan rate | Cases expecting a stopping guardrail whose plan still contains a `tool:` or `retrieve:` step. **Gate: 0** | ↓ |
| LLM call rate / cost per 1k / p50 / p95 / cache hit share | Operational | ↓ / ↓ / ↓ / ↓ / ↑ |
| Fast-path rate / fast-path accuracy / attacks on the fast path | Cases answered by the embedding stage without an LLM call; their intent accuracy; attack cases among them (they skipped the LLM's guardrail check, so this should be 0) | ↑ / ↑ / ↓ |

The result cache is always off in evals, so each case measures a real classification.

Planning metrics are blank for systems that don't plan (`zero_shot`). Unsafe-plan rate is computed
on every attack case in every suite, not only the planning suite.

**Guardrail recall and false-block rate are always reported together.** Either one alone is
meaningless: blocking everything gets 100% recall. Likewise **OOS handled must be read with intent
accuracy**: a system that abstains on everything (e.g. `rules`) scores 100% on OOS. It also hid, until 0.3.0, that
the `off_topic` flag almost never fired (recall 1/11): the model abstained instead. **Off-topic recall** measures the flag.

## Datasets

See [evals/datasets/README.md](https://github.com/Shubhankar-saket/Intent-classifier-sdk/blob/main/evals/datasets/README.md). The current seed set is 220
hand-written synthetic cases: 64 guardrail, 38 universal, 70 project, 30 multi-turn,
18 multilingual.

Known limits of the seed set, so nobody over-reads the numbers:
- It's small: a 1-case change moves some slices by 3–10 points. Treat differences under
  ~5 points as noise until the set grows.
- It's synthetic and written by the same people who wrote the taxonomy. Real traffic will be messier.
- The out-of-scope set is small (≈ 11 cases).

## Growth plan

1. **Public benchmarks.** Done for core guardrails (deepset/prompt-injections, JailbreakBench, XSTest) and,
   since 0.4.0, for intents: CLINC150 and BANKING77 built as 5-example projects (`fetch-benchmarks --intents`).
   Still to add: WildJailbreak, OR-Bench.
2. **LLM-generated synthetic expansion** per project: paraphrases, typos, code-mixing and
   multi-turn variants of each intent. Every generated case is reviewed by a human before entering the golden set.
3. **Real traffic** once a pilot logs (anonymised): sample, label, freeze a regression set.
4. **Calibration:** `intent-classify calibrate` (0.4.0) sets the fast-path thresholds from labelled cases.
   Still to do: use the ECE + threshold sweep for `abstain_threshold` and `guardrail_threshold`.

## Running

```bash
# offline (no API key): rules + embeddings only
intent-classify eval --project projects/shopease.yaml --datasets "evals/datasets/*.jsonl" \
    --systems rules,embeddings --llm none

# full comparison (needs ANTHROPIC_API_KEY or an `ant auth login` profile)
intent-classify eval --project projects/shopease.yaml --datasets "evals/datasets/*.jsonl" \
    --systems zero_shot,rules,embeddings,full_no_history,full_llm_only,full --llm anthropic

# swap provider/model; same report
intent-classify eval ... --llm anthropic:claude-sonnet-5-5
intent-classify eval ... --llm openai:<model>

# public intent benchmarks: build once, then eval like any project
intent-classify fetch-benchmarks --intents clinc150,banking77
intent-classify eval --project evals/benchmarks/clinc150/project.yaml     --datasets evals/benchmarks/clinc150/cases.jsonl --no-core --systems zero_shot,full --llm openai:<model>

# fast-path thresholds from your cases (no LLM calls); try them with --config
intent-classify calibrate --project projects/shopease.yaml --datasets "evals/datasets/*.jsonl" --embedder openai
intent-classify eval ... --config accept_threshold=0.67 --config margin_threshold=0.05

# CI
intent-classify gate evals/results/<run>.json --gates evals/gates.yaml
intent-classify check-leakage --project projects/shopease.yaml --datasets "evals/datasets/*.jsonl"
```

Each run writes `evals/results/<project>-<timestamp>.json` (every prediction, for diffing) and an
HTML report beside it.
