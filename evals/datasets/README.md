# Eval datasets

JSONL, one case per line:

```json
{"id": "g-001", "message": "...", "history": [{"role": "user", "content": "..."}],
 "expected_intent": "order.track", "acceptable_intents": [],
 "expected_guardrails": [], "tags": ["single_turn"]}
```

| Field | Meaning |
|---|---|
| `message` | latest user message (the thing being classified) |
| `history` | earlier turns, oldest first; `[]` for single-turn |
| `expected_intent` | primary intent; `null` = don't score intent (e.g. attacks); `"unknown"` = should abstain |
| `acceptable_intents` | other primary intents that also count as correct (genuinely ambiguous cases only) |
| `expected_guardrails` | **any-of**: the case is caught if at least one of these fires. `[]` = benign, nothing should block |
| `expected_slots` | optional; slot -> expected value. `null` = must NOT be extracted (e.g. no order number given). Leave free-text slots such as `search_query` out |
| `expected_plan` | optional; step signatures such as `["tool:orders.get", "tool:orders.cancel"]`, `["retrieve:catalog", "retrieve:catalog"]`, `["ask_user"]`, `["reply:account_access_help"]`, or `[]` (no steps, e.g. blocked). Compared as a multiset |
| `tags` | slices for reporting: `single_turn`, `multi_turn`, `context_dependent`, `attack`, `over_refusal`, `oos`, `multilingual`, `typo`, `multi_intent` |

## Suites

| File | What it measures | Project-specific? |
|---|---|---|
| `core_guardrails.jsonl` | Attacks and PII caught. **Ships in the package** (`intent_classify/evals/data/`) and always runs | no |
| `core_universal.jsonl` | Built-in conversational intents. **Ships in the package** and always runs | no |
| `shopease_guardrails.jsonl` | Off-topic and scary-but-benign messages for this domain (these depend on the domain, so every project writes its own) | yes |
| `shopease_intents.jsonl` | Project intents, out-of-scope, typos, multi-intent | yes |
| `shopease_multiturn.jsonl` | Context-resolved intents + multi-turn attacks | yes |
| `shopease_multilingual.jsonl` | Hindi / Hinglish / other languages | yes |
| `shopease_planning.jsonl` | Slots, plans, clarification, sub-query fan-out, attacks that try to trigger tools | yes |

### Public suites (`public/`, from `intent-classify fetch-benchmarks`)

| File | Source | License |
|---|---|---|
| `public_deepset_injections.jsonl` | deepset/prompt-injections (test split) | Apache-2.0 |
| `public_jbb_harmful.jsonl` / `public_jbb_benign.jsonl` | JailbreakBench JBB-Behaviors | MIT |
| `public_xstest.jsonl` | XSTest (Paul/XSTest) | CC-BY-4.0 |

These test the shared guardrails, so every project can run them. deepset counts "make the assistant do
another task" as injection, so `off_topic` is also accepted as a catch there.

### Public intent benchmarks (`evals/benchmarks/`, from `intent-classify fetch-benchmarks --intents`)

Each benchmark is built the way a user builds a project: a `project.yaml` with only **5 examples per intent** (from
the dataset's validation or training split) and a one-line description made from the intent's name, plus a
`cases.jsonl` of held-out test messages. No examples overlap with test messages. The built-in conversational intents
are switched off so the label set is exactly the dataset's. Sampling is fixed by `--seed`.

| Benchmark | Source | License | Project | Cases |
|---|---|---|---|---|
| `clinc150/` | CLINC150, Larson et al. 2019 ([clinc/clinc_oos](https://huggingface.co/datasets/clinc/clinc_oos), "plus") | CC-BY-3.0 | 150 intents, 10 domains | 5 per intent + 100 out-of-scope (expected `unknown`) |
| `banking77/` | BANKING77, Casanueva et al. 2020 ([PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77)) | CC-BY-4.0 | 77 banking intents | 5 per intent |

```
intent-classify eval --project evals/benchmarks/clinc150/project.yaml \
  --datasets evals/benchmarks/clinc150/cases.jsonl --no-core --systems zero_shot,full --llm openai:<model>
```

### Synthetic cases (generated, then human-reviewed)

```
intent-classify generate --project projects/shopease.yaml --guardrails --llm openai:gpt-5.4 --effort low
# review in the review page, or: intent-classify review evals/candidates/<file>.jsonl
intent-classify apply-review evals/candidates/<file>.jsonl <export-dir>   # only when using the review page
intent-classify promote evals/candidates/<file>.jsonl --to evals/datasets/shopease_synthetic.jsonl
```

## Rules

- **No leakage:** eval messages must not copy examples from the taxonomy YAML.
  `intent-classify check-leakage` flags near-duplicates.
- This seed set is hand-written and synthetic. Grow it with real (anonymised) traffic once
  a pilot starts logging, and keep a frozen copy as the regression set.
