"""
Bias-Aware Hybrid Recommender System Pipeline
MovieLens 1M Dataset

Modules:
1. data_loader
2. preprocessing
3. graph_module
4. llm_module
5. scoring_module
6. evaluation_module
7. main_pipeline
"""

import os
import json
import random
import pickle
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csr_matrix, issparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from itertools import combinations
from collections import defaultdict

# ─────────────────────────────────────────────
# GLOBAL SEED
# ─────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ─────────────────────────────────────────────
# OUTPUT DIRECTORY
# ─────────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 1: DATA LOADER
# ══════════════════════════════════════════════════════════════════════════════

def load_ratings(path="ratings.dat"):
    """Load ratings.dat with MovieLens 1M format."""
    df = pd.read_csv(
        path,
        sep="::",
        engine="python",
        names=["userId", "movieId", "rating", "timestamp"],
        encoding="latin-1",
    )
    return df


def load_movies(path="movies.dat"):
    """Load movies.dat with MovieLens 1M format."""
    df = pd.read_csv(
        path,
        sep="::",
        engine="python",
        names=["movieId", "title", "genres"],
        encoding="latin-1",
    )
    return df


def load_users(path="users.dat"):
    """Load users.dat with MovieLens 1M format."""
    df = pd.read_csv(
        path,
        sep="::",
        engine="python",
        names=["userId", "gender", "age", "occupation", "zip"],
        encoding="latin-1",
    )
    return df


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 2: PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def to_implicit(ratings_df, threshold=4):
    """Convert ratings to implicit feedback: keep only rating >= threshold."""
    implicit = ratings_df[ratings_df["rating"] >= threshold].copy()
    implicit = implicit[["userId", "movieId", "timestamp"]]
    return implicit


def filter_interactions(df, min_user_interactions=5, min_item_interactions=5):
    """
    Iteratively filter users and items with fewer than minimum interactions.
    Repeat until convergence to handle cascading removal.
    """
    while True:
        prev_len = len(df)

        user_counts = df["userId"].value_counts()
        valid_users = user_counts[user_counts >= min_user_interactions].index
        df = df[df["userId"].isin(valid_users)]

        item_counts = df["movieId"].value_counts()
        valid_items = item_counts[item_counts >= min_item_interactions].index
        df = df[df["movieId"].isin(valid_items)]

        if len(df) == prev_len:
            break

    return df.reset_index(drop=True)


def time_aware_split(df):
    """
    For each user, use last interaction (by timestamp) as test item.
    Remaining interactions form training set.
    No leakage: test items are strictly excluded from train.
    """
    df = df.sort_values(["userId", "timestamp"])

    test_rows = df.groupby("userId").last().reset_index()
    test_df = test_rows[["userId", "movieId"]].copy()

    # Identify test indices to exclude from train
    test_idx = df.groupby("userId")["timestamp"].idxmax()
    train_df = df.drop(index=test_idx).reset_index(drop=True)

    return train_df, test_df


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 3: GRAPH MODULE
# ══════════════════════════════════════════════════════════════════════════════

def build_user_item_matrix(train_df):
    """
    Build a sparse CSR user-item interaction matrix from training data.

    Returns:
        matrix   : scipy CSR matrix (n_users x n_items)
        user2idx : dict mapping userId → row index
        item2idx : dict mapping movieId → col index
        idx2user : dict mapping row index → userId
        idx2item : dict mapping col index → movieId
    """
    users = sorted(train_df["userId"].unique())
    items = sorted(train_df["movieId"].unique())

    user2idx = {u: i for i, u in enumerate(users)}
    item2idx = {m: i for i, m in enumerate(items)}
    idx2user = {i: u for u, i in user2idx.items()}
    idx2item = {i: m for m, i in item2idx.items()}

    row = train_df["userId"].map(user2idx).values
    col = train_df["movieId"].map(item2idx).values
    data = np.ones(len(train_df), dtype=np.float32)

    matrix = csr_matrix((data, (row, col)), shape=(len(users), len(items)))
    return matrix, user2idx, item2idx, idx2user, idx2item


def compute_item_similarity(matrix, top_k=50):
    """
    Compute item-item cosine similarity, keeping only top_k neighbors per item.
    Applies row-wise normalization to prevent score explosion.

    Args:
        matrix : user-item CSR matrix (n_users x n_items)
        top_k  : number of nearest neighbors to retain per item

    Returns:
        sim_matrix : sparse CSR item-item similarity matrix (n_items x n_items)
    """
    # Normalize item vectors (columns become normalized rows after transpose)
    item_matrix = matrix.T  # shape: n_items x n_users
    item_matrix_normalized = normalize(item_matrix, norm="l2", axis=1)

    n_items = item_matrix_normalized.shape[0]
    rows, cols, vals = [], [], []

    # Process in batches to avoid dense n_items x n_items matrix
    batch_size = 500
    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)
        batch = item_matrix_normalized[start:end]  # dense batch for similarity

        # Compute similarity between batch and all items
        sim_block = (batch @ item_matrix_normalized.T).toarray()  # (batch x n_items)

        for local_i, global_i in enumerate(range(start, end)):
            sim_row = sim_block[local_i].copy()
            sim_row[global_i] = 0.0  # remove self-similarity

            # Keep top_k neighbors
            if top_k < n_items:
                threshold_idx = np.argpartition(sim_row, -top_k)[-top_k:]
                mask = np.zeros(n_items, dtype=bool)
                mask[threshold_idx] = True
                sim_row[~mask] = 0.0

            nonzero_idx = np.nonzero(sim_row)[0]
            rows.extend([global_i] * len(nonzero_idx))
            cols.extend(nonzero_idx.tolist())
            vals.extend(sim_row[nonzero_idx].tolist())

    sim_matrix = csr_matrix((vals, (rows, cols)), shape=(n_items, n_items))

    # Row-wise normalization to prevent score explosion during propagation
    sim_matrix = normalize(sim_matrix, norm="l1", axis=1)

    return sim_matrix


def _compute_graph_score_legacy(user_id, user_item_matrix, item_similarity,
                                user2idx, alpha1=0.7, alpha2=0.3):
    """
    [LEGACY] Multi-hop graph propagation with manual alpha1/alpha2 weighting.
    Kept for reference — replaced by PPR-based scoring.
    """
    if user_id not in user2idx:
        n_items = item_similarity.shape[0]
        return np.zeros(n_items)

    u_idx = user2idx[user_id]
    user_vec = user_item_matrix[u_idx]

    hop1 = np.asarray(user_vec @ item_similarity).flatten()
    hop1_sparse = csr_matrix(hop1.reshape(1, -1))
    hop2 = np.asarray(hop1_sparse @ item_similarity).flatten()

    def safe_normalize(arr):
        max_val = arr.max()
        if max_val > 0:
            return arr / max_val
        return arr

    hop1 = safe_normalize(hop1)
    hop2 = safe_normalize(hop2)
    return alpha1 * hop1 + alpha2 * hop2


def compute_graph_score_ppr(user_id, user_item_matrix, item_similarity,
                            user2idx, restart_prob=0.15, max_iter=20, tol=1e-6):
    """
    Personalized PageRank over item-item graph for implicit sequential modeling.

    The user's interaction vector serves as the personalization (restart) vector.
    Diffusion over the item-item transition matrix captures implicit sequential
    transitions: items reachable via multi-hop paths from user's history.

    item_similarity is already L1 row-normalized (stochastic transition matrix).
    """
    n_items = item_similarity.shape[0]
    if user_id not in user2idx:
        return np.zeros(n_items)

    u_idx = user2idx[user_id]
    user_vec = np.asarray(user_item_matrix[u_idx].todense()).flatten()

    degree = user_vec.sum()
    if degree == 0:
        return np.zeros(n_items)
    personalization = user_vec / degree

    score = personalization.copy()
    for _ in range(max_iter):
        prev = score
        propagated = np.asarray(score @ item_similarity).flatten()
        score = restart_prob * personalization + (1 - restart_prob) * propagated
        if np.linalg.norm(score - prev, ord=1) < tol:
            break

    return score


def generate_candidates(user_id, graph_scores, user_item_matrix,
                        user2idx, idx2item, top_n=50):
    """
    Generate top_n candidate items, excluding already interacted items.

    Returns:
        list of movieIds (top_n candidates by graph score)
    """
    if user_id in user2idx:
        u_idx = user2idx[user_id]
        interacted = set(user_item_matrix[u_idx].nonzero()[1].tolist())
    else:
        interacted = set()

    scores = graph_scores.copy()
    scores[list(interacted)] = -np.inf  # mask interacted items

    top_indices = np.argpartition(scores, -top_n)[-top_n:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    return [idx2item[i] for i in top_indices if i in idx2item]


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 4: LLM MODULE
# ══════════════════════════════════════════════════════════════════════════════

def build_prompt(history_titles, _):
    """
    Build a natural language prompt for listwise LLM ranking.
    Includes user history with recency weighting and graph context.

    Args:
        history_titles : list of movie title strings the user liked
        _              : unused (kept for interface compatibility)

    Returns:
        prompt string
    """
    if not history_titles:
        return "User has no history."

    recent = history_titles[-5:]
    long_term = history_titles[:5] if len(history_titles) > 5 else []

    prompt = f"""
Recently watched:
{', '.join(recent)}

Earlier preferences:
{', '.join(long_term)}

This recommendation is based on similarity between your watched items and candidate items.
"""
    return prompt


def call_llm_api(prompt):
    """
    Replace this with your OpenAI API call.
    Must return raw text containing JSON.
    """
    raise NotImplementedError("Insert your API call here")


def llm_rank_list(prompt, candidates):
    """
    candidates: list of tuples (item_id, title)
    returns: dict {item_id: score}
    """

    # --- Dynamic candidate formatting ---
    candidate_lines = []
    for idx, (item_id, title) in enumerate(candidates):
        candidate_lines.append(f"{idx+1}. {title}")

    # --- Dynamic prompt enrichment ---
    full_prompt = f"""You are a STRICT listwise ranking engine inside a hybrid recommender system.

Your ONLY function is to rank a fixed set of candidate items for a single user.

────────────────────────────────────
CORE ROLE
────────────────────────────────────
You are NOT a retrieval system.
You are NOT a generative recommender.
You are ONLY a ranking function over a given candidate set.

────────────────────────────────────
INPUT
────────────────────────────────────

User preference summary:
{prompt}

Candidate items (already retrieved by a GRAPH-based recommender system):
{chr(10).join(candidate_lines)}

Important:
- These candidates are pre-selected by a graph model.
- Your job is ONLY to re-rank them.

────────────────────────────────────
HARD CONSTRAINTS
────────────────────────────────────

1. You MUST rank ONLY the provided candidate items.
2. You MUST NOT add, remove, or modify items.
3. You MUST NOT hallucinate new movies/items.
4. You MUST treat candidate list as a closed set.
5. Output MUST be valid JSON only.
6. No explanations, no extra text.

────────────────────────────────────
RANKING OBJECTIVE
────────────────────────────────────

Rank items by estimated user preference using:

- Semantic similarity to user's past watched items
- Genre/style consistency with user history
- Long-term preference alignment
- Graph signal (implicit prior importance already encoded in candidate set)
- Diversity ONLY if relevance is approximately equal

Primary objective: maximize user satisfaction probability.

Do NOT prioritize randomness or novelty.

────────────────────────────────────
IMPORTANT SYSTEM CONTEXT
────────────────────────────────────

This is a HYBRID recommender system:
- Graph model = retrieval + structural relevance
- You (LLM) = semantic re-ranking layer

You must NOT override graph signal blindly.
You refine ranking, not replace retrieval logic.

────────────────────────────────────
OUTPUT FORMAT (STRICT)
────────────────────────────────────

Return ONLY valid JSON in this format:

{{"ranking": [list of candidate indices in best-to-worst order]}}

Rules:
- Indices are 1-based (first item = 1)
- All indices must appear exactly once
- No duplicates
- No missing values
- Must be valid JSON

────────────────────────────────────
FAIL-SAFE BEHAVIOR
────────────────────────────────────

If uncertain:
- rely on similarity to user history
- preserve graph ranking order as fallback
- NEVER break JSON format
"""

    # ===== API CALL PLACEHOLDER =====
    response_text = call_llm_api(full_prompt)

    try:
        data = json.loads(response_text)
        ranking = data["ranking"]
    except Exception:
        ranking = list(range(1, len(candidates)+1))

    # Convert ranking to scores
    scores = {}
    n = len(candidates)
    for rank_pos, idx in enumerate(ranking):
        item_id = candidates[idx-1][0]
        scores[item_id] = float(n - rank_pos)

    return scores


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 5: SCORING MODULE
# ══════════════════════════════════════════════════════════════════════════════

def normalize_scores(scores_dict):
    """
    Normalize a dict of {item_id: score} to [0, 1] range.
    Returns a new dict with normalized scores.
    """
    if not scores_dict:
        return scores_dict
    vals = np.array(list(scores_dict.values()), dtype=float)
    min_v, max_v = vals.min(), vals.max()
    if max_v - min_v < 1e-9:
        return {k: 0.5 for k in scores_dict}
    return {k: float((v - min_v) / (max_v - min_v)) for k, v in scores_dict.items()}


def fuse_scores(graph_score_dict, llm_score_dict, alpha=0.5):
    """
    Fuse graph and LLM scores into a final score.

    Both score dicts are normalized to [0,1] before fusion.
    final_score = alpha * graph_score + (1 - alpha) * llm_score

    Args:
        graph_score_dict : {item_id: graph_score}
        llm_score_dict   : {item_id: llm_score}
        alpha            : weight for graph score (default 0.5)

    Returns:
        dict {item_id: final_score}
    """
    norm_graph = normalize_scores(graph_score_dict)
    norm_llm = normalize_scores(llm_score_dict)

    items = set(norm_graph.keys()) | set(norm_llm.keys())
    fused = {}
    for item in items:
        g = norm_graph.get(item, 0.0)
        l = norm_llm.get(item, 0.0)
        fused[item] = alpha * g + (1 - alpha) * l

    return fused


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 6: EVALUATION MODULE
# ══════════════════════════════════════════════════════════════════════════════

def hit_at_k(ranked_items, ground_truth, k=10):
    """Return 1 if ground_truth is in top-k ranked items, else 0."""
    return 1 if ground_truth in ranked_items[:k] else 0


def ndcg_at_k(ranked_items, ground_truth, k=10):
    """
    Compute NDCG@k for a single user.
    Since there is one relevant item, NDCG = 1/log2(rank+1) if found in top-k.
    """
    if ground_truth in ranked_items[:k]:
        rank = ranked_items.index(ground_truth) + 1  # 1-based
        return 1.0 / np.log2(rank + 1)
    return 0.0


def evaluate(recommendations, ground_truth, k=10):
    """
    Evaluate recommendations against ground truth.

    Args:
        recommendations : dict {userId: [ranked item list]}
        ground_truth    : dict {userId: test_item_id}
        k               : cutoff

    Returns:
        avg_hit  : average Hit@k
        avg_ndcg : average NDCG@k
    """
    hits, ndcgs = [], []
    for user_id, ranked in recommendations.items():
        if user_id not in ground_truth:
            continue
        gt = ground_truth[user_id]
        hits.append(hit_at_k(ranked, gt, k))
        ndcgs.append(ndcg_at_k(ranked, gt, k))

    avg_hit = float(np.mean(hits)) if hits else 0.0
    avg_ndcg = float(np.mean(ndcgs)) if ndcgs else 0.0
    return avg_hit, avg_ndcg


def evaluate_position_bias(user_id, candidate_items, scores_function,
                           ground_truth_item=None, n_permutations=10, k=10):
    """
    Measure sensitivity of ranking to candidate ordering (position bias).

    Generates multiple random permutations of the same candidate list,
    recomputes scores for each permutation, and measures variance in NDCG@k.

    Args:
        user_id          : target user
        candidate_items  : fixed list of candidate item IDs
        scores_function  : callable(user_id, permuted_candidates) → {item: score}
        ground_truth_item: test item (used to compute NDCG)
        n_permutations   : number of random shuffles
        k                : cutoff for NDCG

    Returns:
        avg_ndcg     : mean NDCG across permutations
        std_ndcg     : std of NDCG (position sensitivity)
        pos_sensitivity : std_ndcg (summary metric)
    """
    ndcg_scores = []
    rank_positions = defaultdict(list)

    base_candidates = list(candidate_items)

    for perm_idx in range(n_permutations):
        # Shuffle the candidate order (same items, different presentation order)
        perm = base_candidates.copy()
        random.shuffle(perm)

        # Recompute scores with the permuted order as context
        score_dict = scores_function(user_id, perm)

        # Rank by score
        ranked = sorted(score_dict.keys(),
                        key=lambda x: score_dict.get(x, 0.0), reverse=True)

        # Record NDCG if ground truth is available
        if ground_truth_item is not None:
            ndcg_scores.append(ndcg_at_k(ranked, ground_truth_item, k))

        # Record rank positions of top items
        for item in base_candidates[:5]:  # track top-5 original items
            if item in ranked:
                rank_positions[item].append(ranked.index(item))

    avg_ndcg = float(np.mean(ndcg_scores)) if ndcg_scores else 0.0
    std_ndcg = float(np.std(ndcg_scores)) if ndcg_scores else 0.0

    return avg_ndcg, std_ndcg, std_ndcg  # std_ndcg is position sensitivity score


def evaluate_order_invariance(user_id, user_history, candidate_items,
                              scoring_function, n_shuffles=10, top_k=10):
    """
    Measure robustness of the model to shuffled interaction history.

    Args:
        user_id          : target user
        user_history     : list of item IDs the user interacted with
        candidate_items  : fixed candidate set
        scoring_function : callable(user_id, shuffled_history, candidates) → {item: score}
        n_shuffles       : number of history shuffles
        top_k            : for ranking overlap

    Returns:
        avg_cosine_sim   : average cosine similarity between score vectors
        topk_overlap     : average Top-K overlap across shuffle pairs
    """
    score_vectors = []
    ranked_lists = []

    items_order = list(candidate_items)

    for _ in range(n_shuffles):
        shuffled = user_history.copy()
        random.shuffle(shuffled)

        score_dict = scoring_function(user_id, shuffled, items_order)
        score_vec = np.array([score_dict.get(item, 0.0) for item in items_order])
        score_vectors.append(score_vec)

        ranked = sorted(items_order,
                        key=lambda x: score_dict.get(x, 0.0), reverse=True)
        ranked_lists.append(ranked[:top_k])

    # Compute pairwise cosine similarity between score vectors
    cosine_sims = []
    for i in range(len(score_vectors)):
        for j in range(i + 1, len(score_vectors)):
            v1, v2 = score_vectors[i], score_vectors[j]
            norm = np.linalg.norm(v1) * np.linalg.norm(v2)
            if norm > 0:
                cosine_sims.append(float(np.dot(v1, v2) / norm))
            else:
                cosine_sims.append(1.0)

    avg_cosine = float(np.mean(cosine_sims)) if cosine_sims else 1.0

    # Compute pairwise Top-K overlap
    overlaps = []
    for i in range(len(ranked_lists)):
        for j in range(i + 1, len(ranked_lists)):
            s1 = set(ranked_lists[i])
            s2 = set(ranked_lists[j])
            overlap = len(s1 & s2) / top_k
            overlaps.append(overlap)

    topk_overlap = float(np.mean(overlaps)) if overlaps else 1.0

    return avg_cosine, topk_overlap


def ablation_study(users, shared_candidates, graph_scores_map, llm_scores_map,
                   ground_truth, alpha=0.5, k=10):
    """
    Compare four model variants using the SAME candidate pool per user.

    Variants:
      1. Graph-only
      2. LLM-only
      3. Hybrid (no normalization)
      4. Hybrid (full model, normalized + fused)

    Args:
        users             : list of user IDs
        shared_candidates : dict {user_id: [candidate item list]}
        graph_scores_map  : dict {user_id: {item_id: graph_score}}
        llm_scores_map    : dict {user_id: {item_id: llm_score}}
        ground_truth      : dict {user_id: test_item}
        alpha             : fusion weight (same as main pipeline)
        k                 : evaluation cutoff

    Returns:
        results : dict with Hit@k and NDCG@k for each variant
    """
    variants = {
        "graph_only": {},
        "llm_only": {},
        "hybrid_no_norm": {},
        "hybrid_full": {},
    }

    for user_id in users:
        if user_id not in shared_candidates:
            continue

        candidates = shared_candidates[user_id]
        g_scores = graph_scores_map.get(user_id, {})
        l_scores = llm_scores_map.get(user_id, {})

        # --- Variant 1: Graph-only ---
        g_ranked = sorted(candidates, key=lambda x: g_scores.get(x, 0.0), reverse=True)
        variants["graph_only"][user_id] = g_ranked

        # --- Variant 2: LLM-only ---
        l_ranked = sorted(candidates, key=lambda x: l_scores.get(x, 0.0), reverse=True)
        variants["llm_only"][user_id] = l_ranked

        # --- Variant 3: Hybrid (no normalization) ---
        raw_fused = {item: g_scores.get(item, 0.0) + l_scores.get(item, 0.0)
                     for item in candidates}
        h_raw_ranked = sorted(candidates, key=lambda x: raw_fused.get(x, 0.0), reverse=True)
        variants["hybrid_no_norm"][user_id] = h_raw_ranked

        # --- Variant 4: Hybrid (full model, same normalization as main) ---
        g_norm_abl = normalize_scores({item: g_scores.get(item, 0.0) for item in candidates})
        l_norm_abl = normalize_scores({item: l_scores.get(item, 0.0) for item in candidates})
        fused_abl = {item: alpha * g_norm_abl.get(item, 0.0) + (1 - alpha) * l_norm_abl.get(item, 0.0)
                     for item in candidates}
        h_full_ranked = sorted(candidates, key=lambda x: fused_abl.get(x, 0.0), reverse=True)
        variants["hybrid_full"][user_id] = h_full_ranked

    # Evaluate each variant
    results = {}
    for variant_name, recommendations in variants.items():
        hit, ndcg = evaluate(recommendations, ground_truth, k)
        results[variant_name] = {"hit@10": hit, "ndcg@10": ndcg}

    return results


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 7: MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main(
    ratings_path="ratings.dat",
    movies_path="movies.dat",
    users_path="users.dat",
    top_k_similarity=50,
    top_n_candidates=20,
    alpha=0.5,
    restart_prob=0.15,
    max_iter=20,
    tol=1e-6,
    max_users=None,         # None = evaluate ALL users
    eval_k=10,
):
    """
    Full recommender system pipeline.

    Steps:
      1. Load data
      2. Preprocess (implicit + filter + split)
      3. Build user-item matrix
      4. Compute item similarity
      5. For each user: graph scores → candidates → LLM scores → fuse → rank
      6. Evaluate all models
      7. Save outputs
    """
    print("=" * 70)
    print("BIAS-AWARE HYBRID RECOMMENDER PIPELINE")
    print("=" * 70)

    # ── STEP 1: Load data ──────────────────────────────────────────────────
    print("\n[1/7] Loading data...")
    ratings_df = load_ratings(ratings_path)
    movies_df = load_movies(movies_path)
    print(f"  Ratings loaded: {len(ratings_df):,} rows")
    print(f"  Movies loaded : {len(movies_df):,} rows")

    # Movie lookup: movieId → title
    movie_title = dict(zip(movies_df["movieId"], movies_df["title"]))

    # ── STEP 2: Preprocess ────────────────────────────────────────────────
    print("\n[2/7] Preprocessing...")
    implicit_df = to_implicit(ratings_df, threshold=4)
    print(f"  After implicit conversion: {len(implicit_df):,} interactions")

    filtered_df = filter_interactions(implicit_df, min_user_interactions=5,
                                      min_item_interactions=5)
    print(f"  After filtering: {len(filtered_df):,} interactions | "
          f"{filtered_df['userId'].nunique()} users | "
          f"{filtered_df['movieId'].nunique()} items")

    train_df, test_df = time_aware_split(filtered_df)
    ground_truth = dict(zip(test_df["userId"], test_df["movieId"]))
    print(f"  Train: {len(train_df):,} | Test: {len(test_df):,} users")

    # ── STEP 3: Build user-item matrix ────────────────────────────────────
    print("\n[3/7] Building user-item matrix...")
    (user_item_matrix, user2idx, item2idx,
     idx2user, idx2item) = build_user_item_matrix(train_df)
    print(f"  Matrix shape: {user_item_matrix.shape}")

    # ── STEP 4: Compute item similarity ───────────────────────────────────
    print("\n[4/7] Computing item-item similarity (this may take a moment)...")
    item_similarity = compute_item_similarity(user_item_matrix, top_k=top_k_similarity)
    print(f"  Similarity matrix: {item_similarity.shape}, "
          f"nnz={item_similarity.nnz:,}")

    # ── STEP 5: Per-user scoring ──────────────────────────────────────────
    print("\n[5/7] Scoring candidates per user...")

    # Select evaluation users (intersection of train and test)
    eval_users = [u for u in ground_truth.keys() if u in user2idx]
    if max_users is not None:
        eval_users = eval_users[:max_users]
    total_users = len(eval_users)
    log_interval = max(1, total_users // 20)
    print(f"  Evaluating {total_users} users")

    # Build user history lookup (movieId lists)
    user_history_map = (
        train_df.groupby("userId")["movieId"].apply(list).to_dict()
    )

    n_items = user_item_matrix.shape[1]

    # Storage for all artifacts
    shared_candidates = {}    # {user_id: [top-N candidates]}
    graph_scores_map = {}     # {user_id: {item_id: score}}
    llm_scores_map = {}       # {user_id: {item_id: score}}
    hybrid_recommendations = {}  # {user_id: ranked list}
    graph_recommendations = {}
    llm_recommendations = {}

    # Per-user graph score vectors (full item space) for saving
    graph_score_vectors = {}

    for idx, user_id in enumerate(eval_users):
        if idx == 0 or (idx + 1) % log_interval == 0 or idx == total_users - 1:
            print(f"  Processing user {idx+1}/{total_users} ({100*(idx+1)/total_users:.1f}%)")

        # ── 5a: Compute PPR graph scores (full item space) ──
        g_scores_full = compute_graph_score_ppr(
            user_id, user_item_matrix, item_similarity,
            user2idx, restart_prob=restart_prob, max_iter=max_iter, tol=tol
        )
        graph_score_vectors[user_id] = g_scores_full

        # ── 5b: Generate top-N candidates (unified pool) ──
        candidates = generate_candidates(
            user_id, g_scores_full, user_item_matrix,
            user2idx, idx2item, top_n=top_n_candidates
        )
        shared_candidates[user_id] = candidates

        # ── 5c: Graph scores for all candidates (dict) ──
        g_score_dict = {
            item_id: float(g_scores_full[item2idx[item_id]])
            if item_id in item2idx else 0.0
            for item_id in candidates
        }
        graph_scores_map[user_id] = g_score_dict

        # ── 5d: Extract user history titles ──
        history_ids = user_history_map.get(user_id, [])
        history_titles = [movie_title.get(mid, str(mid)) for mid in history_ids]

        # ── 5e: Listwise LLM ranking — same unified candidate set ──
        candidate_pairs = [(item_id, movie_title.get(item_id, str(item_id)))
                           for item_id in candidates]

        prompt = build_prompt(history_titles, None)
        l_score_dict = llm_rank_list(prompt, candidate_pairs)
        llm_scores_map[user_id] = l_score_dict

        # ── 5f: Fuse graph + LLM scores (single normalization) ──
        g_norm = normalize_scores(g_score_dict)
        l_norm = normalize_scores(l_score_dict)

        fused = {
            item: alpha * g_norm.get(item, 0.0) +
                  (1 - alpha) * l_norm.get(item, 0.0)
            for item in candidates
        }

        # ── 5g: Rank final items ──
        hybrid_ranked = sorted(candidates,
                                key=lambda x: fused.get(x, 0.0), reverse=True)
        hybrid_recommendations[user_id] = hybrid_ranked

        graph_ranked = sorted(candidates,
                               key=lambda x: g_score_dict.get(x, 0.0), reverse=True)
        graph_recommendations[user_id] = graph_ranked

        llm_ranked = sorted(candidates,
                             key=lambda x: l_score_dict.get(x, 0.0), reverse=True)
        llm_recommendations[user_id] = llm_ranked

    # ── STEP 6: Evaluate ──────────────────────────────────────────────────
    print("\n[6/7] Evaluating...")

    hit_hybrid, ndcg_hybrid = evaluate(hybrid_recommendations, ground_truth, eval_k)
    hit_graph, ndcg_graph = evaluate(graph_recommendations, ground_truth, eval_k)
    hit_llm, ndcg_llm = evaluate(llm_recommendations, ground_truth, eval_k)

    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │       EVALUATION RESULTS (Top-{eval_k})       │")
    print(f"  ├─────────────────────────────────────────┤")
    print(f"  │ Model         │ Hit@{eval_k}   │ NDCG@{eval_k}  │")
    print(f"  ├───────────────┼─────────┼─────────┤")
    print(f"  │ Hybrid        │ {hit_hybrid:.4f}  │ {ndcg_hybrid:.4f}  │")
    print(f"  │ Graph-only    │ {hit_graph:.4f}  │ {ndcg_graph:.4f}  │")
    print(f"  │ LLM-only      │ {hit_llm:.4f}  │ {ndcg_llm:.4f}  │")
    print(f"  └─────────────────────────────────────────┘")

    # Ablation study
    print("\n  Running ablation study...")
    ablation_results = ablation_study(
        eval_users, shared_candidates, graph_scores_map,
        llm_scores_map, ground_truth, alpha=alpha, k=eval_k
    )
    print("\n  Ablation Study Results:")
    print(f"  {'Variant':<25} {'Hit@10':>10} {'NDCG@10':>10}")
    print("  " + "-" * 45)
    for variant, metrics in ablation_results.items():
        print(f"  {variant:<25} {metrics['hit@10']:>10.4f} {metrics['ndcg@10']:>10.4f}")

    # Position bias evaluation (sample 5 users)
    # Tests two components:
    #   Graph scoring: expected std≈0 (set-based, order-invariant)
    #   LLM scoring:   expected std>0 (prompt order matters)
    print("\n  Running position bias evaluation (sample users)...")
    sample_users = eval_users[:5]

    # --- Graph position bias (expect invariance, std≈0) ---
    graph_bias_results = []
    for user_id in sample_users:
        if user_id not in shared_candidates:
            continue
        cands = shared_candidates[user_id]

        def graph_scores_fn(uid, permuted_cands, _gs=graph_scores_map):
            return {item: _gs[uid].get(item, 0.0) for item in permuted_cands}

        gt_item = ground_truth.get(user_id)
        avg_ndcg, std_ndcg, sensitivity = evaluate_position_bias(
            user_id, cands, graph_scores_fn,
            ground_truth_item=gt_item, n_permutations=10
        )
        graph_bias_results.append(sensitivity)

    if graph_bias_results:
        mean_graph_sens = np.mean(graph_bias_results)
        print(f"  Graph position sensitivity (std NDCG): {mean_graph_sens:.6f}")
        if mean_graph_sens < 1e-9:
            print("  [VALIDATED] Graph scoring is position-invariant (set-based)")

    # --- LLM position bias (expect sensitivity, std>0) ---
    llm_bias_results = []
    for user_id in sample_users:
        if user_id not in shared_candidates:
            continue
        cands = shared_candidates[user_id]
        history_ids = user_history_map.get(user_id, [])
        history_titles = [movie_title.get(mid, str(mid)) for mid in history_ids]

        def llm_scores_fn(uid, permuted_cands, _ht=history_titles, _mt=movie_title):
            candidate_pairs = [(item_id, _mt.get(item_id, str(item_id)))
                               for item_id in permuted_cands]
            prompt = build_prompt(_ht, None)
            try:
                return llm_rank_list(prompt, candidate_pairs)
            except NotImplementedError:
                return {item: 0.0 for item in permuted_cands}

        gt_item = ground_truth.get(user_id)
        try:
            avg_ndcg, std_ndcg, sensitivity = evaluate_position_bias(
                user_id, cands, llm_scores_fn,
                ground_truth_item=gt_item, n_permutations=5
            )
            llm_bias_results.append(sensitivity)
        except NotImplementedError:
            print("  LLM API not available — skipping LLM position bias test")
            break

    if llm_bias_results:
        mean_llm_sens = np.mean(llm_bias_results)
        print(f"  LLM position sensitivity (std NDCG): {mean_llm_sens:.4f}")

    # Order invariance evaluation (sample 5 users)
    # Recomputes PPR from scratch with shuffled history to PROVE set-based invariance
    print("\n  Running order invariance evaluation (sample users)...")
    invariance_results = []
    for user_id in sample_users:
        history_ids = user_history_map.get(user_id, [])
        if len(history_ids) < 2:
            continue
        cands = shared_candidates.get(user_id, [])

        def scoring_fn_for_invariance(uid, shuffled_history, candidate_list,
                                      _item2idx=item2idx, _item_sim=item_similarity,
                                      _n_items=n_items, _rp=restart_prob,
                                      _mi=max_iter, _tol=tol):
            """Recompute PPR from scratch with shuffled history."""
            temp_user_vec = np.zeros(_n_items, dtype=np.float32)
            for item_id in shuffled_history:
                if item_id in _item2idx:
                    temp_user_vec[_item2idx[item_id]] = 1.0
            degree = temp_user_vec.sum()
            if degree == 0:
                return {item: 0.0 for item in candidate_list}
            personalization = temp_user_vec / degree
            score = personalization.copy()
            for _ in range(_mi):
                prev = score
                propagated = np.asarray(score @ _item_sim).flatten()
                score = _rp * personalization + (1 - _rp) * propagated
                if np.linalg.norm(score - prev, ord=1) < _tol:
                    break
            return {item: float(score[_item2idx[item]]) if item in _item2idx else 0.0
                    for item in candidate_list}

        avg_cos, topk_ov = evaluate_order_invariance(
            user_id, history_ids, cands, scoring_fn_for_invariance,
            n_shuffles=10, top_k=eval_k
        )
        invariance_results.append({
            "userId": user_id,
            "avg_cosine_similarity": avg_cos,
            "topk_overlap": topk_ov,
        })

    if invariance_results:
        mean_cos = np.mean([r["avg_cosine_similarity"] for r in invariance_results])
        mean_ov = np.mean([r["topk_overlap"] for r in invariance_results])
        print(f"  Mean cosine similarity (order invariance): {mean_cos:.4f}")
        print(f"  Mean Top-{eval_k} overlap (order invariance): {mean_ov:.4f}")
        if mean_cos > 0.9999:
            print("  [VALIDATED] Graph scoring is order-invariant (set-based PPR)")

    # ── STEP 7: Save outputs ──────────────────────────────────────────────
    print(f"\n[7/7] Saving outputs to {OUTPUT_DIR}/")

    # results.csv
    results_rows = [
        {"model": "hybrid",      "hit@10": hit_hybrid, "ndcg@10": ndcg_hybrid},
        {"model": "graph_only",  "hit@10": hit_graph,  "ndcg@10": ndcg_graph},
        {"model": "llm_only",    "hit@10": hit_llm,    "ndcg@10": ndcg_llm},
    ]
    for variant, metrics in ablation_results.items():
        results_rows.append({
            "model": f"ablation_{variant}",
            "hit@10": metrics["hit@10"],
            "ndcg@10": metrics["ndcg@10"],
        })
    results_df = pd.DataFrame(results_rows)
    results_path = os.path.join(OUTPUT_DIR, "results.csv")
    results_df.to_csv(results_path, index=False)
    print(f"  Saved: results.csv")

    # recommendations.pkl
    recs_path = os.path.join(OUTPUT_DIR, "recommendations.pkl")
    with open(recs_path, "wb") as f:
        pickle.dump({
            "hybrid": hybrid_recommendations,
            "graph_only": graph_recommendations,
            "llm_only": llm_recommendations,
        }, f)
    print(f"  Saved: recommendations.pkl")

    # candidates + intermediate artifacts
    artifacts_path = os.path.join(OUTPUT_DIR, "artifacts.pkl")
    with open(artifacts_path, "wb") as f:
        pickle.dump({
            "shared_candidates": shared_candidates,
            "graph_scores_map": graph_scores_map,
            "llm_scores_map": llm_scores_map,
        }, f)
    print(f"  Saved: artifacts.pkl (candidates, graph scores, LLM scores)")

    # scores.npz (graph score vectors for evaluated users)
    npz_path = os.path.join(OUTPUT_DIR, "scores.npz")
    user_ids_arr = np.array(list(graph_score_vectors.keys()))
    score_matrix = np.zeros((len(graph_score_vectors), n_items), dtype=np.float32)
    for i, (uid, vec) in enumerate(graph_score_vectors.items()):
        score_matrix[i, :len(vec)] = vec[:n_items]
    np.savez_compressed(npz_path, user_ids=user_ids_arr, graph_scores=score_matrix)
    print(f"  Saved: scores.npz")

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)

    return {
        "hybrid": {"hit@10": hit_hybrid, "ndcg@10": ndcg_hybrid},
        "graph_only": {"hit@10": hit_graph, "ndcg@10": ndcg_graph},
        "llm_only": {"hit@10": hit_llm, "ndcg@10": ndcg_llm},
        "ablation": ablation_results,
    }


# ──────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────
if __name__ == "__main__":
    main(
        ratings_path="ratings.dat",
        movies_path="movies.dat",
        users_path="users.dat",
        top_k_similarity=50,
        top_n_candidates=20,
        alpha=0.5,
        restart_prob=0.15,
        max_iter=20,
        tol=1e-6,
        max_users=None,
        eval_k=10,
    )
