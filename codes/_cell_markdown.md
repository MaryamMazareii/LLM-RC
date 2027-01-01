---

# MODULE 8: Efficiency-Aware LLM Routing Layer (Novel Contribution)

**Adaptive Confidence-Based Gating for Selective LLM Reranking**

This module introduces a per-user routing mechanism that decides whether to invoke the costly LLM reranker or rely solely on graph-based ranking. The decision is based on a composite **graph confidence score** derived from the candidate score distribution.

**Core Insight:** When the graph model produces a high-confidence ranking (concentrated scores, clear top candidate), LLM reranking provides marginal benefit and can be skipped — reducing computational cost without sacrificing quality.

**Routing Signals (all derived from existing graph scores):**

| Signal | Interpretation |
|--------|---------------|
| Score Margin | Large top-1 vs top-2 gap → graph ranking is decisive |
| Score Entropy | Low entropy → scores concentrated → high confidence |
| Gini Coefficient | High Gini → strong score differentiation |

**Decision Rule:** `composite_confidence ≥ threshold` → **skip LLM** (graph-only), else → **invoke LLM reranker**

**Research Claim:** *Adaptive efficiency-aware LLM reranking reduces computational cost while preserving recommendation quality.*