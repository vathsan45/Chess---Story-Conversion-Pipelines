"""
evaluate.py
-----------
Computes DTW(S1, S3) — the round-trip fidelity score.

S1 = emotional sequence from original game (emotional_sequence.json)
S3 = emotional sequence from reconstructed game (s3.json)

Lower DTW = better. The arc survived the round trip more faithfully.

Run:
    python evaluate.py
"""

import json

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import INPUT_DIR, OUTPUT_DIR



# ─────────────────────────────────────────────────────────────────────────────
# DTW
# ─────────────────────────────────────────────────────────────────────────────

def dtw_distance(seq1, seq2, weights=None):
    """
    Dynamic Time Warping distance between two emotional score sequences.

    Each element is a 6-dimensional vector:
    [W_conf, B_conf, W_anx, B_anx, W_aggr, B_aggr]

    Weights: confidence scored highest (dominant signal),
             anxiety second, aggression third.

    Returns: DTW distance — lower is better, 0 = identical arcs.
    """
    if weights is None:
        weights = [0.25, 0.25, 0.15, 0.15, 0.10, 0.10]

    n, m = len(seq1), len(seq2)
    INF = float("inf")

    dtw = [[INF] * (m + 1) for _ in range(n + 1)]
    dtw[0][0] = 0.0

    def point_dist(a, b):
        return sum(w * abs(x - y) for w, x, y in zip(weights, a, b))

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = point_dist(seq1[i - 1], seq2[j - 1])
            dtw[i][j] = cost + min(
                dtw[i - 1][j],
                dtw[i][j - 1],
                dtw[i - 1][j - 1],
            )

    return round(dtw[n][m], 4)


def to_vectors(seq):
    return [
        [
            s["white_confidence"],
            s["black_confidence"],
            s["white_anxiety"],
            s["black_anxiety"],
            s["white_aggression"],
            s["black_aggression"],
        ]
        for s in seq
    ]


def per_state_breakdown(seq1, seq2):
    """
    Show per-dimension average absolute difference between S1 and S3.
    Tells you which emotional dimension the reconstruction lost most.
    """
    dims = ["W_conf", "B_conf", "W_anx", "B_anx", "W_aggr", "B_aggr"]
    min_len = min(len(seq1), len(seq2))
    diffs = [0.0] * 6
    for i in range(min_len):
        for d in range(6):
            diffs[d] += abs(seq1[i][d] - seq2[i][d])
    return {dim: round(diff / min_len, 4) for dim, diff in zip(dims, diffs)}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    with open(os.path.join(INPUT_DIR, "emotional_sequence.json")) as f:
        s1 = json.load(f)

    with open(os.path.join(OUTPUT_DIR, "s3.json")) as f:
        s3 = json.load(f)

    s1_vec = to_vectors(s1)
    s3_vec = to_vectors(s3)

    score = dtw_distance(s1_vec, s3_vec)
    per_state = score / max(len(s1_vec), len(s3_vec))
    breakdown = per_state_breakdown(s1_vec, s3_vec)

    print("=" * 50)
    print("Round-Trip Fidelity Evaluation")
    print("=" * 50)
    print(f"States in S1 (original)      : {len(s1_vec)}")
    print(f"States in S3 (reconstructed) : {len(s3_vec)}")
    print(f"DTW(S1, S3)                  : {score}")
    print(f"Per-state average            : {per_state:.4f}")
    print()
    print("Per-dimension average error (lower = better):")
    for dim, val in breakdown.items():
        bar = "█" * int(val * 20)
        print(f"  {dim:<8} {val:.4f}  {bar}")
    print()
    print("Interpretation:")
    if per_state < 0.1:
        print("  Excellent — arc preserved with very high fidelity.")
    elif per_state < 0.3:
        print("  Good — arc shape preserved, minor deviations.")
    elif per_state < 0.6:
        print("  Fair — major arc preserved, some phases lost.")
    else:
        print("  Poor — significant arc loss. Pipeline 3 search needs improvement.")
    print("=" * 50)