import torch
import torch.nn as nn
from torch.nn import functional as F


class Weighted(nn.Module):
    """Binds a fixed weight to a loss at construction"""

    def __init__(self, module: nn.Module, weight: float = 1.0):
        super().__init__()
        self.module = module
        self.weight = weight

    def forward(self, **kwargs) -> torch.Tensor:
        return self.weight * self.module(**kwargs)


class NullLoss(nn.Module):
    """No-op stand-in for an unconfigured loss term"""

    def forward(self, **kwargs) -> None:
        return None


class TokenLoss(nn.Module):
    """Token-level cross-entropy loss."""

    def __init__(self, ignore_index: int = -100):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
        mask_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mask is None:
            B, T, C = prediction.shape
            return F.cross_entropy(
                prediction.view(B * T, C),
                target.view(B * T),
                ignore_index=self.ignore_index,
            )

        if target is None or mask.sum() == 0:
            return torch.tensor(0.0, device=prediction.device)

        # Masked cross entropy: [n_masked, vocab] vs [n_masked]
        ce = F.cross_entropy(prediction[mask], target[mask], reduction="none")

        if mask_weights is None:
            return ce.mean()

        # Weighted mean: weight each position by 1 / p_mask
        w = 1.0 / mask_weights[mask]
        return (ce * w).sum() / w.sum()


class ConceptLoss(nn.Module):
    """Soft-OR loss over predicted known concepts, aggregated within fixed-size blocks (not the
    whole, possibly document-length span) so evidence from a long span can't saturate log_p_any
    toward 1 regardless of whether the concept is really there."""

    def __init__(self, block_len: int = 32):
        super().__init__()
        self.block_len = block_len

    def forward(
        self,
        concept_logits: torch.Tensor,
        doc_spans: list,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if concept_logits is None:
            return torch.tensor(0.0)
        if not doc_spans or (mask is not None and mask.sum() == 0):
            return torch.tensor(0.0, device=concept_logits.device)

        n = concept_logits.shape[-1]
        total = concept_logits.new_zeros(())
        valid_spans = 0

        for batch_idx, tok_start, tok_end, concept_ids in doc_spans:
            if mask is not None:
                span_mask = mask[batch_idx, tok_start:tok_end]
                if not span_mask.any():
                    continue
                z_span = concept_logits[batch_idx, tok_start:tok_end, :][span_mask]
            else:
                z_span = concept_logits[batch_idx, tok_start:tok_end, :]  # [span_len, n]

            y = concept_logits.new_zeros(n)
            y[concept_ids] = 1.0
            pos_mask = y == 1.0
            neg_mask = y == 0.0

            pos_losses, neg_losses = [], []
            for block_start in range(0, z_span.shape[0], self.block_len):
                z_block = z_span[block_start : block_start + self.block_len]
                log_p_none = -F.softplus(z_block).sum(dim=0)
                log_p_none_safe = log_p_none.clamp(max=-1e-7)
                log_p_any = torch.log1p(-torch.exp(log_p_none_safe))
                if pos_mask.any():
                    pos_losses.append(-log_p_any[pos_mask].mean())
                if neg_mask.any():
                    neg_losses.append(-log_p_none[neg_mask].mean())

            pos_loss = torch.stack(pos_losses).mean() if pos_losses else concept_logits.new_tensor(0.0)
            neg_loss = torch.stack(neg_losses).mean() if neg_losses else concept_logits.new_tensor(0.0)
            total = total + (pos_loss + neg_loss)
            valid_spans += 1

        return total / (len(doc_spans) if mask is None else max(valid_spans, 1))


class SmoothedConceptLoss(nn.Module):
    """Plain per-position BCE against known_labels -- for a concept predictor whose logits are
    already temporally smoothed (see nn.encoder.CausalEMA) before this loss ever sees them, so
    there's no token-level aggregation left to do here: known_labels is already uniform across
    a document's span (the same tensor ConceptLoss's soft-OR aggregates per span), and the
    smoothed prediction is the same quantity at the same granularity. No doc_spans needed.
    """

    def forward(
        self,
        concept_logits: torch.Tensor,
        known_labels: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if concept_logits is None:
            return torch.tensor(0.0)

        if mask is None:
            return F.binary_cross_entropy_with_logits(concept_logits, known_labels)

        if mask.sum() == 0:
            return torch.tensor(0.0, device=concept_logits.device)
        return F.binary_cross_entropy_with_logits(
            concept_logits[mask], known_labels[mask]
        )


class BlockConceptLoss(nn.Module):
    """Plain BCE between block-level concept logits and block-level ground truth -- both sides
    are already at the same (block) granularity (see BlockMeanPoolToConcept and
    ConceptBlockResidualMixin.step()), so unlike ConceptLoss there's no per-token-to-doc-span
    soft-OR aggregation to do here. Pos/neg averaged like ConceptLoss, since lifted-token hits
    are sparser per block than doc-level known_labels.
    """

    def forward(
        self,
        concept_logits: torch.Tensor,
        known_labels: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if concept_logits is None:
            return torch.tensor(0.0)
        if mask is not None:
            if mask.sum() == 0:
                return torch.tensor(0.0, device=concept_logits.device)
            concept_logits = concept_logits[mask]
            known_labels = known_labels[mask]

        bce = F.binary_cross_entropy_with_logits(
            concept_logits, known_labels, reduction="none"
        )
        pos_mask = known_labels == 1.0
        neg_mask = known_labels == 0.0

        pos_loss = bce[pos_mask].mean() if pos_mask.any() else concept_logits.new_tensor(0.0)
        neg_loss = bce[neg_mask].mean() if neg_mask.any() else concept_logits.new_tensor(0.0)
        return pos_loss + neg_loss


class ReconstructionLoss(nn.Module):
    """MSE between residual representation and target."""

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if prediction is None or target is None:
            device = prediction.device if prediction is not None else target.device
            return torch.tensor(0.0, device=device)

        if mask is None:
            return ((prediction - target) ** 2).mean()

        if mask.sum() == 0:
            return torch.tensor(0.0, device=prediction.device)

        return ((prediction[mask] - target[mask]) ** 2).mean()


class IndependenceLoss(nn.Module):
    """Penalizes correlation between two representations, so one head doesn't just re-learn
    what the other already captures.
    """

    MAX_VALUE = (
        1.0  # ceiling, so a single large-covariance batch can't dominate the total loss
    )

    def forward(
        self, known_repr: torch.Tensor, other_repr: torch.Tensor
    ) -> torch.Tensor:
        if known_repr is None or other_repr is None:
            device = known_repr.device if known_repr is not None else other_repr.device
            return torch.tensor(0.0, device=device)

        d = known_repr.shape[-1]
        Hk = known_repr.detach().reshape(
            -1, d
        )  # shape: [B, T, d] -> [B*T, d], flatten batch+time into one axis of "samples"
        Hu = other_repr.reshape(-1, d)  # shape: [B, T, d] -> [B*T, d]
        num_tokens = Hk.shape[0]

        Phi = Hk - Hk.mean(
            dim=0, keepdim=True
        )  # shape: [B*T, d], center each feature across the batch
        Psi = Hu - Hu.mean(dim=0, keepdim=True)  # shape: [B*T, d]
        cross_cov = (
            Psi.t() @ Phi
        )  # shape: [d, B*T] @ [B*T, d] -> [d, d], empirical cross-covariance matrix
        hsic = (cross_cov**2).sum() / (
            d**2 * max(num_tokens - 1, 1)
        )  # normalized Frobenius norm^2
        return hsic.clamp(max=self.MAX_VALUE)


# Losses for interventions


class RespondLoss(nn.Module):
    """Eq. 31: Pushes the injected concept's activation alpha_c toward 1 at its attributed positions, training the concept module to recognize
    the concept it was guided toward."""

    def forward(
        self,
        concept_logits: torch.Tensor,
        concept_ids: torch.Tensor | None,
        position_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if concept_logits is None:
            return torch.tensor(0.0)
        if position_mask is None or concept_ids is None or position_mask.sum() == 0:
            return torch.tensor(0.0, device=concept_logits.device)

        B, T, n = concept_logits.shape
        idx = concept_ids.reshape(B, 1, 1).expand(B, T, 1).long()  # shape: [B, T, 1]
        z_c = concept_logits.gather(-1, idx).squeeze(
            -1
        )  # shape: [B, T], each row's own intervened concept logit

        return F.softplus(-z_c[position_mask]).mean()


class ExpressLoss(nn.Module):
    """Eq. 32: Pushes the model's output token distribution toward (target=1, the default --
    encourage) or away from (target=0 -- discourage) the concept's lifted tokens at attributed
    positions. BCE on the aggregate lifted-token probability mass against a constant target;
    target=1 reduces to the original -log(mass) exactly."""

    def __init__(self, eps: float = 1e-6, target: float = 1.0):
        super().__init__()
        self.eps = eps
        self.target = target

    def forward(
        self,
        next_token_logits: torch.Tensor,
        lifted_token_ids: torch.Tensor | None,
        position_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if (
            position_mask is None
            or lifted_token_ids is None
            or len(lifted_token_ids) == 0
            or position_mask.sum() == 0
        ):
            return torch.tensor(0.0, device=next_token_logits.device)

        probs = F.softmax(next_token_logits, dim=-1)  # shape: [B, T, vocab]
        # lifted_token_ids is [B, 1, num_lifted] (batch["lifted_tokens_intervention_ids"] --
        # one fixed list per batch row; the middle singleton dim is what lets take_along_dim
        # broadcast it over T).
        mass = torch.take_along_dim(probs, lifted_token_ids.long(), dim=-1).sum(
            dim=-1
        )  # shape: [B, T]
        mass = mass[position_mask].clamp(self.eps, 1.0 - self.eps)
        target = torch.full_like(mass, self.target)
        return F.binary_cross_entropy(mass, target)
