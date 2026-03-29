# Data Lineage

```
                         RAW AD TEXT
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
   ┌─────────────────────┐        ┌─────────────────────┐
   │  Claude API          │        │  Rule-Based          │
   │  (claude-sonnet-4-5) │        │  (regex + keywords)  │
   │                      │        │                      │
   │  • AsyncAnthropic    │        │  • _URGENCY_KW       │
   │  • semaphore(10)     │        │  • _GREED_KW         │
   │  • retry × 3         │        │  • _BENEFIT_KW       │
   │  • exponential       │        │  • ...               │
   │    backoff           │        │                      │
   └──────────┬──────────┘        └──────────┬──────────┘
              │ JSON                          │ direct
              ▼                               ▼
   ┌─────────────────────┐        ┌─────────────────────┐
   │ _parse_claude_resp   │        │ _rule_based_extract  │
   │ (defensive fallback) │        │                      │
   └──────────┬──────────┘        └──────────┬──────────┘
              │                               │
              └───────────┬───────────────────┘
                          ▼
              ┌─────────────────────┐
              │  CreativeFeatures    │
              │  (Pydantic v2)       │
              │                      │
              │  has_number: bool    │
              │  has_urgency: bool   │
              │  has_social_proof    │
              │  emotion: Enum       │
              │  cta_strength: 1-5   │
              │  length_category     │
              │  key_benefit: str    │
              └──────────┬──────────┘
                         │
           ┌─────────────┼─────────────┐
           ▼             ▼             ▼
  ┌──────────────┐ ┌──────────┐ ┌──────────────┐
  │ Classifier    │ │ Pattern  │ │ Generator     │
  │               │ │ Analyzer │ │               │
  │ Pipeline:     │ │          │ │ few-shot      │
  │  ColumnTrans  │ │ Mann-    │ │ prompt with   │
  │  + RF/LR      │ │ Whitney  │ │ top-10 ads    │
  │               │ │ Spearman │ │               │
  │ Output:       │ │ Kruskal  │ │ Output:       │
  │  label        │ │          │ │  N variants   │
  │  CTR pct      │ │ Output:  │ │  scored +     │
  │  confidence   │ │  p-values│ │  sorted       │
  │  top_feature  │ │  effects │ │               │
  └──────┬───────┘ └────┬─────┘ └──────┬───────┘
         │              │              │
         ▼              ▼              ▼
  ┌──────────────────────────────────────────┐
  │          SHAP Explainer                   │
  │  (Shapley Sampling Values)                │
  │                                           │
  │  φ_i ≈ mean[f(x_{S∪{i}}) - f(x_S)]     │
  │                                           │
  │  Output: per-feature attribution          │
  │          global importance (normalised)    │
  └──────────────────┬───────────────────────┘
                     │
                     ▼
  ┌──────────────────────────────────────────┐
  │            FastAPI Endpoints              │
  │                                           │
  │  POST /creatives/analyze                  │
  │    → AnalyzeResponse                      │
  │                                           │
  │  POST /creatives/generate                 │
  │    → GenerateResponse                     │
  │                                           │
  │  GET  /creatives/drift                    │
  │    → DriftMonitor stats                   │
  │                                           │
  │  Middleware:                               │
  │    • CORS          • JSON logging          │
  │    • Rate limiting • SLA timeout (5s)      │
  │    • API key auth  • Prometheus metrics     │
  └──────────────────────────────────────────┘


  TRAINING DATA FLOW
  ══════════════════

  generate_dataset(n=520, seed=42)
         │
         │  6 template types × 5 variants
         │  7 geos × 3 verticals
         │
         ▼
  ┌──────────────────┐
  │ _extract_rule_    │
  │ based_features    │
  └────────┬─────────┘
           ▼
  ┌──────────────────┐
  │ _compute_ctr      │
  │                    │
  │ base=0.032         │
  │ × urgency(1.3-1.5)│
  │ × number(1.2-1.35) │
  │ × social(1.15-1.25)│
  │ × emotion_mult     │
  │ × cta(+8%/level)   │
  │ × length_mult      │
  │ × geo_mult          │
  │ × lognormal(σ=0.15)│
  │                     │
  │ CR = CTR × U(8-15%) │
  └────────┬────────────┘
           ▼
  ┌──────────────────┐
  │ Label assignment  │
  │ top-40% → "good"  │
  │ rest   → "bad"    │
  └────────┬─────────┘
           ▼
      pd.DataFrame
      (520 rows × 14 cols)
           │
           ├──► data/synthetic_ads.csv
           │
           └──► StratifiedKFold(5) CV
                  │
                  ├── LogisticRegression
                  │     C=1.0, max_iter=500
                  │     class_weight=balanced
                  │
                  └── RandomForestClassifier
                        n_estimators=200
                        max_depth=6
                        class_weight=balanced
```
