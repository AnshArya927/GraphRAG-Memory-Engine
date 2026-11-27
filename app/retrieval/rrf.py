from typing import List, Dict, Any

def reciprocal_rank_fusion(
    ranked_lists: List[List[Dict[str, Any]]],
    id_key: str = "id",
    k: int = 60
) -> List[Dict[str, Any]]:
    """
    Combines multiple ranked lists using Reciprocal Rank Fusion (RRF).
    Formula: RRF_Score(d) = sum(1 / (k + rank_i(d)))
    """
    scores: Dict[str, float] = {}
    item_map: Dict[str, Dict[str, Any]] = {}

    for r_list in ranked_lists:
        for rank, item in enumerate(r_list, start=1):
            item_id = item.get(id_key)
            if not item_id:
                continue
            if item_id not in scores:
                scores[item_id] = 0.0
                item_map[item_id] = item
            scores[item_id] += 1.0 / (k + rank)

    # Sort descending by fused score
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    fused_results = []
    for item_id, score in sorted_items:
        res = dict(item_map[item_id])
        res["rrf_score"] = round(score, 5)
        fused_results.append(res)

    return fused_results
