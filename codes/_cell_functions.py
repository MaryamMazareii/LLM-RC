# ═══════════════════════════════════════════════════════════════════════
# MODULE 8: EFFICIENCY-AWARE LLM ROUTING — FUNCTION DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════
#
# This module defines the routing confidence score and decision logic.
# All signals are derived EXCLUSIVELY from the graph score distribution
# over candidates — no external models or data are introduced.
#
# The routing layer is a POST-HOC simulation: it uses already-computed
# graph scores (available BEFORE LLM call) to decide whether the LLM
# would have been invoked. This is equivalent to inserting the routing
# decision before the LLM call in the live pipeline.
# ═══════════════════════════════════════════════════════════════════════

import matplotlib.pyplot as plt


def compute_score_margin(score_dict):
    """
    Normalized gap between rank-1 and rank-2 graph scores.

    Higher margin indicates the graph model has a clear top candidate,
    suggesting LLM reranking is unlikely to change the top recommendation.

    Returns: float in [0, 1]
    """
    if len(score_dict) < 2:
        return 0.0
    sorted_scores = sorted(score_dict.values(), reverse=True)
    gap = sorted_scores[0] - sorted_scores[1]
    score_range = sorted_scores[0] - sorted_scores[-1]
    return float(gap / score_range) if score_range > 1e-12 else 0.0


def compute_score_entropy(score_dict):
    """
    Normalized Shannon entropy of graph score distribution.

    Low entropy → scores concentrated on few items → high confidence.
    High entropy → scores spread uniformly → uncertain ranking.

    Returns: float in [0, 1] (1 = maximum entropy / uncertainty)
    """
    vals = np.array(list(score_dict.values()), dtype=np.float64)
    vals = vals - vals.min()  # shift to non-negative
    total = vals.sum()
    if total < 1e-12:
        return 1.0  # maximum uncertainty (uniform/zero scores)
    probs = vals / total
    probs = probs[probs > 0]
    entropy = -np.sum(probs * np.log(probs))
    max_entropy = np.log(len(score_dict)) if len(score_dict) > 1 else 1.0
    return float(entropy / max_entropy) if max_entropy > 0 else 0.0


def compute_gini_coefficient(score_dict):
    """
    Gini coefficient of graph score distribution.

    Higher Gini → greater inequality → scores concentrated on fewer items
    → graph model differentiates strongly → higher confidence.

    Returns: float in [0, 1]
    """
    vals = np.sort(np.array(list(score_dict.values()), dtype=np.float64))
    n = len(vals)
    if n == 0 or vals.sum() < 1e-12:
        return 0.0
    index = np.arange(1, n + 1)
    return float(np.clip(
        (2 * np.sum(index * vals) - (n + 1) * vals.sum()) / (n * vals.sum()),
        0, 1
    ))


def compute_routing_confidence(graph_score_dict,
                               w_margin=0.35, w_entropy=0.35, w_gini=0.30):
    """
    Compute composite graph confidence score for LLM routing decision.

    Combines three distributional signals into a single [0, 1] score:
      - margin:      normalized top-1 vs top-2 gap
      - inv_entropy: 1 - normalized Shannon entropy
      - gini:        score concentration coefficient

    Higher confidence → graph ranking is sufficient → skip LLM.
    Lower confidence  → ranking is uncertain → invoke LLM reranker.

    Weights default to (0.35, 0.35, 0.30), balancing margin and entropy
    as primary signals with Gini as supporting evidence.

    Args:
        graph_score_dict : {item_id: graph_score} for candidate items
        w_margin         : weight for score margin signal
        w_entropy        : weight for inverted entropy signal
        w_gini           : weight for Gini coefficient signal

    Returns:
        confidence : float in [0, 1]
        signals    : dict with individual normalized signal values
    """
    margin = compute_score_margin(graph_score_dict)
    entropy = compute_score_entropy(graph_score_dict)
    gini = compute_gini_coefficient(graph_score_dict)

    inv_entropy = 1.0 - entropy

    confidence = (w_margin * np.clip(margin, 0, 1) +
                  w_entropy * np.clip(inv_entropy, 0, 1) +
                  w_gini * np.clip(gini, 0, 1))

    signals = {
        "margin": float(np.clip(margin, 0, 1)),
        "inv_entropy": float(np.clip(inv_entropy, 0, 1)),
        "gini": float(np.clip(gini, 0, 1)),
    }

    return float(np.clip(confidence, 0, 1)), signals


def build_selective_recommendations(eval_users, shared_candidates,
                                    graph_scores_map, llm_scores_map,
                                    routing_decisions, alpha=0.5):
    """
    Build recommendation lists using selective LLM routing.

    For each user, the routing_decisions dict determines the ranking strategy:
      - True  (skip LLM) → rank candidates by graph scores only
      - False (use LLM)  → rank by fused hybrid scores (identical to original pipeline)

    When all routing_decisions are False, this reproduces the full pipeline exactly.

    Args:
        eval_users         : list of user IDs to evaluate
        shared_candidates  : {user_id: [candidate_item_ids]}
        graph_scores_map   : {user_id: {item_id: graph_score}}
        llm_scores_map     : {user_id: {item_id: llm_score}}
        routing_decisions  : {user_id: bool} — True = skip LLM
        alpha              : fusion weight (must match original pipeline)

    Returns:
        selective_recs : {user_id: ranked_item_list}
    """
    selective_recs = {}

    for user_id in eval_users:
        if user_id not in shared_candidates:
            continue
        candidates = shared_candidates[user_id]
        g_scores = graph_scores_map.get(user_id, {})

        if routing_decisions.get(user_id, False):
            # HIGH confidence → skip LLM, use graph-only ranking
            selective_recs[user_id] = sorted(
                candidates, key=lambda x: g_scores.get(x, 0.0), reverse=True)
        else:
            # LOW confidence → invoke LLM, use full hybrid ranking
            l_scores = llm_scores_map.get(user_id, {})
            fused = fuse_scores(g_scores, l_scores, alpha=alpha)
            selective_recs[user_id] = sorted(
                candidates, key=lambda x: fused.get(x, 0.0), reverse=True)

    return selective_recs


print("Module 8 functions loaded: compute_routing_confidence, build_selective_recommendations")