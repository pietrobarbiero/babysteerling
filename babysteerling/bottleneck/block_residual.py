import torch
from torch import nn as nn

from ..loss import BlockConceptLoss
from ..nn.encoder import BlockMeanPoolToConcept
from .residual import ConceptResidualMixin


class ConceptBlockResidualMixin(ConceptResidualMixin):
    """ConceptResidualMixin, but "concepts" is predicted once per fixed-size causal block (mean-
    pooled over the block's own latent, see nn.encoder.BlockMeanPoolToConcept) instead of per
    token, and supervised against lifted-token OR-aggregated block labels instead of doc-level
    known_labels. Both the predicted logits and the ground truth are shifted by one whole block
    before reaching concept_embeddings_cpd/residual_cpd/next_token_cpd -- those three, and
    everything else, are inherited unchanged from ConceptResidualMixin.

    Only _build_concept_predictor, _concept_loss_term, and step() (to turn the batch's raw
    per-token lifted_labels into shifted block-OR'd known_labels before anything else runs)
    differ from ConceptResidualMixin.
    """

    def __init__(self, *args, concept_block_len: int = 32, **kwargs):
        self.concept_block_len = concept_block_len
        super().__init__(*args, **kwargs)

    def _build_concept_predictor(self, n_concepts: int) -> nn.Module:
        return BlockMeanPoolToConcept(self.n_embed, n_concepts, self.concept_block_len)

    def _concept_loss_term(self, c_logits, doc_spans, known_labels, mask):
        inner = getattr(self.concept_loss, "module", self.concept_loss)
        if not isinstance(inner, BlockConceptLoss):
            raise TypeError(
                "model/bottleneck=block_residual requires loss.losses.concept to target "
                f"BlockConceptLoss, got {type(inner).__name__}"
            )
        return self.concept_loss(concept_logits=c_logits, known_labels=known_labels, mask=mask)

    def step(self, batch: dict, *args, **kwargs) -> dict[str, torch.Tensor]:
        lifted_labels = batch["lifted_labels"]  # [B, T, C], raw per-token multi-hot
        B, T, C = lifted_labels.shape
        block_len = self.concept_block_len
        nb = T // block_len

        # Hard OR over raw per-token lifted hits -> one ground-truth label per block (no
        # soft-OR relaxation needed: both label and prediction are already block-granular).
        block_labels = lifted_labels[:, : nb * block_len].view(
            B, nb, block_len, C
        ).any(dim=2).float()

        # Shift by one whole block -- same timing as BlockMeanPoolToConcept's own shift, so the
        # teacher-forced ground truth lines up with what the model's own prediction represents.
        shifted = torch.zeros_like(block_labels)
        shifted[:, 1:] = block_labels[:, :-1]
        known_labels = shifted.repeat_interleave(block_len, dim=1)  # [B, T, C]

        batch = {**batch, "known_labels": known_labels}
        return super().step(batch, *args, **kwargs)
