"""Prototype only -- touches no pipeline code or saved data under lab/data/.

Follow-up to _prototype_pipeline_quality_smoke.py: that comparison showed both arms (whole-doc
and block tags) still produce one or two giant, semantically incoherent "catch-all" clusters
(whole-doc's `Values`, 184 tags; block's `Adventure`, 451 tags, and `Education`, 166 tags with a
kitchen-sink description) -- embedding k-means on short free-text tags tends to produce a
dominant generic attractor regardless of tagging granularity. This prototype tests two candidate
fixes to that clustering weakness, independently of tagging granularity:

1. Higher k (finer clustering) -- does a denser k shrink/eliminate the giant clusters, or does it
   just fragment the tail into near-duplicate small concepts while the giant cluster persists?
2. A coherence filter -- re-embed each concept's member_tags (same embedder build_concepts()
   uses) and score the cluster's *mean pairwise cosine similarity*; a low score flags a cluster
   that's a grab-bag of unrelated tags k-means only merged because nothing else fit. Does gating
   on this catch the giant clusters the prior prototype flagged by eye?

Reuses the already-tagged whole-doc/block tag pools cached under lab/_prototype_data/ by the
prior prototype (no new LLM tagging calls needed), re-running only build_concepts() -- the real,
unmodified pipeline function -- at several k values. Coherence scoring happens here, outside
build_concepts(), as a post-hoc analysis over its output only.
"""
import json
import os

import numpy as np
from sentence_transformers import SentenceTransformer

from babysteerling.data.babyatlas import build_concepts

OUT_DIR = "_prototype_data"
REPORT_PATH = "reports/concept_coherence_prototype.txt"
EMBED_MODEL = "all-MiniLM-L6-v2"
COHERENCE_THRESHOLD = 0.3  # below this mean pairwise cosine similarity, flag as incoherent

ARMS = {
    "wholedoc": {
        "tags_path": os.path.join(OUT_DIR, "tags_wholedoc_subset.jsonl"),
        "k_values": [10, 20, 40],
    },
    "block": {
        "tags_path": os.path.join(OUT_DIR, "tags_block_subset.jsonl"),
        "k_values": [25, 50, 100],
    },
}


def mean_pairwise_cosine(embeddings):
    """Average cosine similarity between every pair of a cluster's member-tag embeddings --
    high for a tight, semantically coherent cluster, low for a grab-bag of unrelated tags."""
    if len(embeddings) < 2:
        return 1.0
    sims = embeddings @ embeddings.T
    n = len(embeddings)
    return (sims.sum() - np.trace(sims)) / (n * (n - 1))


def score_concepts(concepts_path, embedder):
    concepts = json.load(open(concepts_path))
    scored = []
    for c in concepts:
        embs = embedder.encode(c["member_tags"], normalize_embeddings=True)
        scored.append({**c, "coherence": mean_pairwise_cosine(embs), "n_tags": len(c["member_tags"])})
    return scored


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    embedder = SentenceTransformer(EMBED_MODEL, device="cpu")

    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    for arm_name, arm in ARMS.items():
        for k in arm["k_values"]:
            out_path = os.path.join(OUT_DIR, f"concepts_{arm_name}_k{k}.json")
            log("=" * 100)
            log(f"{arm_name} arm, k={k}")
            log("-" * 100)
            build_concepts(arm["tags_path"], out_path, k=k, device="cpu")
            scored = score_concepts(out_path, embedder)
            scored.sort(key=lambda c: c["coherence"])
            n_incoherent = sum(1 for c in scored if c["coherence"] < COHERENCE_THRESHOLD)
            n_tags_incoherent = sum(c["n_tags"] for c in scored if c["coherence"] < COHERENCE_THRESHOLD)
            n_tags_total = sum(c["n_tags"] for c in scored)
            log(f"{len(scored)} concepts survive clustering+dedup; "
                f"{n_incoherent} flagged incoherent (mean pairwise cosine < {COHERENCE_THRESHOLD}), "
                f"covering {n_tags_incoherent}/{n_tags_total} member-tag instances")
            for c in scored:
                flag = "INCOHERENT" if c["coherence"] < COHERENCE_THRESHOLD else "ok"
                log(f"  [{flag:>10}] coherence={c['coherence']:.3f}  n_tags={c['n_tags']:>4}  "
                    f"'{c['label']}' -- {c['description'][:80]}")
            log()

    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(lines))
    print(f"\nWrote report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
