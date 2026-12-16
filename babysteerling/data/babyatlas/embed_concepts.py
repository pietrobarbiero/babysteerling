"""Standalone step: embeds each concept's canonical label, for eval-time semantic grouping of
related concepts (see trainer.LightningLM.run_group_intervention_eval). Only needs concepts.json,
like build_concept_prototypes -- not part of the tag_chunks -> build_concepts -> assign_concepts
-> tokenize_dataset chain.
"""

import json
import os

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def embed_concept_labels(
    concepts_path,
    output_path,
    embed_model_name="all-MiniLM-L6-v2",
    device=None,
):
    """Embeds each concept's label (not member_tags) with a sentence transformer, saved as a
    single [n_concepts, dim] float32 .npy -- row i is concepts.json's concept_id=i, so no index
    file is needed alongside it.

    Idempotent: skips if output_path already exists.
    """
    if os.path.exists(output_path):
        print(f"Found existing {output_path}, skipping concept label embedding.")
        return

    device = device or (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )

    with open(concepts_path, "r", encoding="utf-8") as f:
        concepts = json.load(f)

    print(f"Embedding {len(concepts)} concept labels with {embed_model_name}...")
    embedder = SentenceTransformer(embed_model_name, device=device)
    embeddings = embedder.encode(
        [c["label"] for c in concepts],
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.save(output_path, embeddings.astype(np.float32))
    print(f"Wrote concept label embeddings to {output_path}")
