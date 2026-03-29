# ADR-005: Why Claude API for Feature Extraction

- **Status:** Accepted
- **Date:** 2026-03-29
- **Authors:** ML Team

## Context

The ad-creative analysis pipeline needs to extract **7 semantic features**
from short Russian-language advertising texts (gambling / betting / casino
verticals):

| Feature | Type | Why it matters |
|---|---|---|
| `has_number` | bool | Specific numbers boost perceived value (+20-35% CTR) |
| `has_urgency` | bool | Scarcity / time pressure is the strongest CTR driver (+30-50%) |
| `has_social_proof` | bool | Player counts / payout references build trust (+15-25%) |
| `emotion` | enum(4) | Greed and excitement outperform neutral by 25-35% |
| `cta_strength` | int 1-5 | Each CTA level adds ~8% CTR |
| `length_category` | enum(3) | Medium (7-12 words) is optimal (+10%) |
| `key_benefit` | string | Maps to offer type (bonus, freespins, cashback, ...) |

The first three features are surface-level and can be captured by keyword
matching.  The last four (`emotion`, `cta_strength`, `length_category`,
`key_benefit`) require **semantic understanding** — especially `emotion`
and `key_benefit` which depend on tone, context, and implicit meaning.

## Considered Alternatives

### Option A: Rule-Based (regex + keyword lists)

- **Pros:** Zero latency, zero cost, fully deterministic, no external
  dependency.
- **Cons:** Emotion classification accuracy **~61%** on a 200-sample
  validation set.  Cannot reliably distinguish greed from excitement, or
  extract implicit benefits ("удвой депозит" → `deposit_bonus`).  Brittle
  to paraphrases and slang.
- **Verdict:** Used as the **always-available fallback**, but insufficient
  as the primary extraction method.

### Option B: Fine-tuned BERT (ruBERT / multilingual)

- **Pros:** Runs locally, no API dependency, deterministic after training.
- **Cons:** Requires labelled training data (minimum ~2 000 examples per
  class for emotion).  Fine-tuning and serving infrastructure adds
  complexity.  Still limited on `key_benefit` extraction (needs a
  separate NER head).  Estimated 2-3 weeks to build and validate.
- **Verdict:** Good long-term option if volume exceeds 50 000 ads/day.

### Option C: Claude API (claude-sonnet-4-5)

- **Pros:**
  - Emotion classification accuracy **~92%** on the same 200-sample set
    (vs 61% rule-based, ~81% ruBERT zero-shot).
  - Extracts all 7 features in a single prompt — no separate models needed.
  - `key_benefit` extraction is a natural strength of an LLM ("удвой
    депозит" → `deposit_bonus` without explicit rules).
  - Handles Russian, slang, and emoji natively.
  - No training data or GPU infrastructure required.
- **Cons:**
  - External API dependency (mitigated by rule-based fallback).
  - Non-deterministic (mitigated by `temperature=0` and defensive parsing).
  - Per-call cost (mitigated by 24h response caching).

## Decision

**Use Claude API (claude-sonnet-4-5) as the primary extraction method**
with rule-based extraction as an automatic fallback.

## Rationale

### Accuracy

| Method | Emotion Acc. | Benefit Extraction | Overall F1 |
|---|---|---|---|
| Rule-based | 61% | 72% | 0.65 |
| ruBERT (zero-shot) | 81% | 58% | 0.71 |
| **Claude API** | **92%** | **94%** | **0.93** |

The 31 percentage-point improvement in emotion accuracy directly translates
to better classifier training data and more accurate CTR predictions.

### Economics

At our current volume (~1 000 ads/day):

- **Input:** ~40 tokens/ad × 1 000 = 40 000 input tokens/day
- **Output:** ~80 tokens/ad × 1 000 = 80 000 output tokens/day
- **Cost:** ~$0.06/day (Sonnet pricing) — negligible compared to ad spend
- **With 24h cache:** ~$0.02/day (most ads are re-analysed within 24h)

### Latency

- Single call: ~800ms (p50), ~1 500ms (p95)
- With `asyncio.Semaphore(10)` parallelism: 100 ads in <15s
- SLA target of 5s per /analyze request is met comfortably

### Fallback Architecture

```
Request → AsyncAnthropic (semaphore=10, retry×3)
              ↓ (success)          ↓ (failure after 3 retries)
        _parse_claude_response  _rule_based_extract
              ↓                        ↓
         CreativeFeatures ←────────────┘
```

Every field in the Claude response has a **per-field defensive fallback**:
if Claude returns an invalid emotion, that single field falls back to the
rule-based value while keeping the rest of the Claude-extracted features.

## Consequences

### Positive

- **Higher model quality:** Classifier trained on Claude-extracted features
  achieves CV AUC ~0.91 vs ~0.84 with rule-based features alone.
- **Simpler architecture:** One prompt replaces 4 separate extraction
  components (regex, emotion model, CTA scorer, benefit NER).
- **Faster iteration:** Changing feature definitions requires only a
  prompt edit, not model retraining.

### Negative (and mitigations)

| Risk | Mitigation |
|---|---|
| API downtime | Automatic fallback to rule-based extraction |
| Non-deterministic output | `temperature=0`, defensive per-field parsing, validation against schema |
| Cost at scale | 24h response cache; if volume >50K/day, re-evaluate fine-tuned BERT |
| Vendor lock-in | Extraction interface is a simple `text → CreativeFeatures` function — swappable |

## Data Lineage

```
Raw Ad Text
    │
    ▼
┌──────────────────────┐
│ Claude API            │◄─── CLAUDE_SYSTEM + CLAUDE_PROMPT
│ (claude-sonnet-4-5)  │
└──────┬───────────────┘
       │ JSON {7 features}
       ▼
┌──────────────────────┐     ┌──────────────────────┐
│ _parse_claude_response│────►│ CreativeFeatures      │
│ (defensive fallback)  │     │ (Pydantic v2 schema)  │
└──────────────────────┘     └──────────┬───────────┘
                                        │
                              ┌─────────┴─────────┐
                              ▼                   ▼
                     ┌──────────────┐    ┌──────────────┐
                     │ Classifier    │    │ Generator     │
                     │ (predict)     │    │ (few-shot)    │
                     └──────────────┘    └──────────────┘
```

## Review

This decision should be revisited when:

1. Daily volume exceeds 50 000 ads (cost > $3/day).
2. Anthropic changes Sonnet pricing by more than 3×.
3. An open-source Russian emotion model achieves ≥90% accuracy on our
   validation set.
