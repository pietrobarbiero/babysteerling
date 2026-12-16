from torch import nn as nn

from ..loss import SmoothedConceptLoss
from ..nn.encoder import CausalEMA
from .residual import ConceptResidualMixin


class ConceptSmoothedResidualMixin(ConceptResidualMixin):
    """ConceptResidualMixin, but "concepts" is a causal exponential moving average (see
    nn.encoder.CausalEMA) over the per-token predictor's logits instead of the raw per-token
    value: a slowly-drifting belief rather than something that can flip token to token. This
    makes the concept loss a plain per-position BCE against known_labels (no soft-OR needed --
    the EMA is the aggregation), and makes a generation-time intervention naturally persist
    across the tokens it generates, since the smoothing is baked into the forward pass itself
    rather than something step()/generate() have to know about.

    Only _build_concept_predictor and _concept_loss_term differ from ConceptResidualMixin --
    everything else (__init__, step()'s control flow, metrics, generate()) is inherited as-is.
    """

    concept_logits_are_temporally_aggregated = True

    def __init__(
        self,
        *args,
        concept_ema_init_beta: float = 0.9,
        concept_ema_kernel_size: int = 48,
        **kwargs,
    ):
        self._concept_ema_init_beta = concept_ema_init_beta
        self._concept_ema_kernel_size = concept_ema_kernel_size
        super().__init__(*args, **kwargs)

    def _build_concept_predictor(self, n_concepts: int) -> nn.Module:
        return nn.Sequential(
            super()._build_concept_predictor(n_concepts),
            CausalEMA(
                n_concepts,
                init_beta=self._concept_ema_init_beta,
                kernel_size=self._concept_ema_kernel_size,
            ),
        )

    def _concept_loss_term(self, c_logits, doc_spans, known_labels, mask):
        # self.concept_loss is a Weighted(module, weight) wrapper (see build_loss_kwargs) --
        # check the wrapped module, since that's what actually needs the known_labels signature.
        inner = getattr(self.concept_loss, "module", self.concept_loss)
        if not isinstance(inner, SmoothedConceptLoss):
            raise TypeError(
                "model/bottleneck=residual_smoothed requires loss.losses.concept to target "
                f"SmoothedConceptLoss, got {type(inner).__name__}"
            )
        return self.concept_loss(concept_logits=c_logits, known_labels=known_labels, mask=mask)
