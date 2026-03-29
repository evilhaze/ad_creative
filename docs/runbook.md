# Ad-Creative API — Runbook

## Services & Ports

| Service | Default Port | Health Check |
|---|---|---|
| FastAPI (uvicorn) | `8000` | `GET /v1/health` |
| Prometheus metrics | `8000/metrics` | (exposed by FastAPI) |

## Startup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set environment variables (copy from .env.example)
cp .env.example .env
# Edit .env: set ANTHROPIC_API_KEY and API_KEY

# 3. Run the API
PYTHONPATH=. uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# 4. Run examples (no API server needed)
PYTHONPATH=. python examples/three_full_examples.py

# 5. Run tests
PYTHONPATH=. python -m pytest tests/ -v
```

---

## API Endpoints

### POST /v1/creatives/analyze

Analyse a single ad creative: extract features, predict quality label, and
return 3 improvement tips.

**Request:**

```bash
curl -X POST http://localhost:8000/v1/creatives/analyze \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "text": "Забери бонус 300%! Жми и выигрывай прямо сейчас!",
    "vertical": "gambling",
    "geo": "RU"
  }'
```

**Response (200):**

```json
{
  "features": {
    "has_number": true,
    "has_urgency": true,
    "has_social_proof": false,
    "emotion": "greed",
    "cta_strength": 4,
    "length_category": "medium",
    "key_benefit": "bonus",
    "ctr": null,
    "cr": null,
    "text": "Забери бонус 300%! Жми и выигрывай прямо сейчас!"
  },
  "prediction": {
    "label": "good",
    "predicted_ctr_percentile": 96.5,
    "confidence": 0.9982,
    "top_feature": "emotion"
  },
  "improvement_tips": [
    {
      "feature": "has_social_proof",
      "suggestion": "Add social proof: mention the number of active players, recent winners, or total payouts.",
      "impact": "CTR +15-25% — social proof builds trust and FOMO."
    },
    {
      "feature": "has_urgency",
      "suggestion": "Keep leveraging has_urgency — it's already strong. Consider A/B testing variants to push it further.",
      "impact": "CTR +30-50% — urgency is the strongest single driver."
    },
    {
      "feature": "has_number",
      "suggestion": "Keep leveraging has_number — it's already strong. Consider A/B testing variants to push it further.",
      "impact": "CTR +20-35% — numbers boost perceived value and specificity."
    }
  ],
  "processing_time_ms": 15.3
}
```

**Fields:**

| Field | Type | Description |
|---|---|---|
| `text` | string | Ad text (5-2000 chars, stripped) |
| `vertical` | enum | `gambling`, `betting`, or `casino` |
| `geo` | string? | ISO country code (optional) |

---

### POST /v1/creatives/generate

Generate improved ad-creative variants using few-shot learning from top
performers.

**Request:**

```bash
curl -X POST http://localhost:8000/v1/creatives/generate \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "original_text": "Ставки на спорт.",
    "offer": "Bonus 300%",
    "geo": "RU",
    "vertical": "betting",
    "n_variants": 3
  }'
```

**Response (200):**

```json
{
  "variants": [
    {
      "text": "Забери свой Bonus 300% до 274$! Жми и начинай выигрывать прямо сейчас!",
      "rationale": "Greed trigger + specific dollar amount + double CTA.",
      "predicted_ctr_percentile": 99.8,
      "feature_match_score": 0.998,
      "features": { "..." }
    }
  ],
  "top_performers_used": 10,
  "processing_time_ms": 82.2
}
```

**Fields:**

| Field | Type | Description |
|---|---|---|
| `original_text` | string | The ad to improve |
| `offer` | string | Offer to inject into variants |
| `geo` | string | Target geo |
| `vertical` | enum | `gambling`, `betting`, `casino` |
| `n_variants` | int | 1-10 (default 5) |

---

### GET /creatives/drift

Returns drift monitoring statistics.

```bash
curl http://localhost:8000/v1/creatives/drift -H "X-API-Key: $API_KEY"
```

```json
{
  "total_observations": 150,
  "window_size": 100,
  "window_mean": 62.35,
  "window_std": 18.42,
  "baseline_mean": 55.10,
  "baseline_std": 15.80,
  "drift_detected": false
}
```

---

## Error Codes

### 401 Unauthorized

```json
{"detail": "Invalid or missing API key"}
```

**Fix:** Set `X-API-Key` header to the value of the `API_KEY` environment variable.

### 422 Validation Error

```json
{
  "detail": "Validation error",
  "errors": [
    {
      "type": "string_too_short",
      "loc": ["body", "text"],
      "msg": "String should have at least 5 characters"
    }
  ]
}
```

**Fix:** Check that `text` is 5-2000 characters, `vertical` is one of
`gambling|betting|casino`, and `n_variants` is 1-10.

### 429 Too Many Requests

```json
{"detail": "Rate limit exceeded. Retry after 1.5s"}
```

**Limits:**

| Endpoint | Rate | Burst |
|---|---|---|
| `/v1/creatives/analyze` | 10 req/s | 20 |
| `/v1/creatives/generate` | 5 req/s | 10 |

**Retry strategy:** Honour the `Retry-After` header.  Exponential backoff
with jitter (1s, 2s, 4s).

### 504 Gateway Timeout

```json
{"detail": "Request timed out after 5.0s"}
```

**SLA:** `/v1/creatives/analyze` has a 5-second timeout.  If triggered, the
request is aborted and logged as an SLA breach.

**Retry strategy:** Retry once after 2s.  If it fails again, the Claude
API may be slow — the system will automatically fall back to rule-based
extraction.

---

## Drift Monitoring

The `DriftMonitor` tracks predicted CTR percentiles using a sliding window:

- **Baseline:** Built from the first 200 observations (mean + std).
- **Window:** Last 100 observations.
- **Alert:** Fires when `|window_mean - baseline_mean| / baseline_std > 2.0`
  (z-score) and `baseline_std > 0.5`.
- **Action:** `WARNING` log entry with `DRIFT DETECTED`.

**Check drift status:**

```bash
curl http://localhost:8000/v1/creatives/drift -H "X-API-Key: $API_KEY"
```

---

## Prometheus Metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `creatives_requests_total` | Counter | `endpoint`, `status` | Total requests |
| `creatives_request_duration_seconds` | Histogram | `endpoint` | Latency distribution |
| `creatives_last_ctr_percentile` | Gauge | — | Last predicted CTR percentile |

**Scrape endpoint:** `GET /metrics/`

---

## Diagnostic Commands

```bash
# Health check
curl http://localhost:8000/v1/health

# Check if classifier is loaded (any /analyze call works)
curl -X POST http://localhost:8000/v1/creatives/analyze \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"text": "Test health check here", "vertical": "gambling"}'

# Prometheus metrics
curl http://localhost:8000/metrics/

# Drift status
curl http://localhost:8000/v1/creatives/drift -H "X-API-Key: $API_KEY"

# Run all tests
PYTHONPATH=. python -m pytest tests/ -v

# Run specific test file
PYTHONPATH=. python -m pytest tests/test_http_integration.py -v

# Generate dataset manually
PYTHONPATH=. python -c "from src.creative.dataset import save_dataset; save_dataset('data/synthetic_ads.csv')"

# Train classifier manually
PYTHONPATH=. python -c "
from src.creative.dataset import generate_dataset
from src.creative.classifier import CreativeClassifier, get_classifier
df = generate_dataset()
CreativeClassifier._instance = None
clf = get_classifier(df)
clf.save('models/classifier.joblib')
print(f'Model: {clf._best_model_type}, AUC: {clf.train_auc:.4f}')
"
```
