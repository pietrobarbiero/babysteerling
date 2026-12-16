import torch


def concept_topk_heatmap(concept_weights, concept_names, decode_fn, topk=10):
    """Builds the "top-k tokens per concept" diagnostic Plotly heatmap shared by every bottleneck
    mixin's diagnostics(): concept_weights is each concept's own vocab-projection, however the
    caller derived it (a learned embedding dotted with the head's weight matrix, or a one-hot
    concept vector run through the actual head module) -- shape [n_concepts, vocab_size].
    """
    import plotly.graph_objects as go

    top_token_ids = concept_weights.argsort(descending=True)[
        :, :topk
    ]  # shape: [n_concepts, topk]
    top_weights = concept_weights.gather(
        1, top_token_ids
    ).tolist()  # shape: [n_concepts, topk]
    top_token_names = [
        [decode_fn([token_id]) for token_id in token_ids]
        for token_ids in top_token_ids.tolist()
    ]  # shape: [n_concepts, topk]

    heatmap = go.Figure(
        go.Heatmap(
            z=top_weights,
            text=top_token_names,
            texttemplate="%{text}",
            y=concept_names,
            x=[f"#{i + 1}" for i in range(topk)],
            colorscale="Viridis",
            colorbar=dict(title="weight"),
        )
    )
    heatmap.update_layout(
        title="Top-k tokens per concept",
        yaxis=dict(autorange="reversed"),
    )
    return heatmap


def _out_concepts_and_n(out_concepts):
    if isinstance(out_concepts, int):
        out_concepts = [f"concept_{i}" for i in range(out_concepts)]
    return out_concepts, len(out_concepts)


def concept_cluster(anchor_id, embeddings, candidate_ids, similarity_threshold, max_cluster_size):
    """The anchor concept plus every candidate whose cosine similarity to the anchor (dot
    product of L2-normalized embeddings rows) clears similarity_threshold, nearest first, up to
    max_cluster_size total. The anchor's similarity with itself is exactly 1.0, the maximum
    possible, so it always ranks first and is guaranteed included.

    Shared by LightningLM.run_group_intervention_eval (eval-time grouping) and
    ConceptResidualMixin.step() (train-time grouping, for intervened_labels_1/0's
    express_on/off supervision) so both use the identical criterion -- training a model only
    ever on single-concept forcing and then evaluating it on multi-concept forcing is its own
    distribution gap, just like the single-concept one express_on/off already closed.
    """
    candidates = torch.as_tensor(candidate_ids, device=embeddings.device)
    sims = embeddings[candidates] @ embeddings[anchor_id]
    order = sims.argsort(descending=True)
    cluster = []
    for idx in order.tolist():
        if sims[idx] < similarity_threshold or len(cluster) >= max_cluster_size:
            break
        cluster.append(candidates[idx].item())
    return cluster
