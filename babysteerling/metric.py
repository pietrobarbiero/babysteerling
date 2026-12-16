import torch
import torch.nn as nn
from torch.nn import functional as F
from torchmetrics import Metric
from torchmetrics.classification import MultilabelAUROC, MultilabelAveragePrecision
from torchmetrics.text import Perplexity as _Perplexity


class NullMetric(nn.Module):
    """No-op stand-in for an unconfigured metric term."""

    def update(self, **kwargs) -> None:
        return None

    def compute(self):
        return None

    def reset(self) -> None:
        return None


class TokenAccuracy(Metric):
    """Next-token prediction accuracy aggregating across batches."""

    def __init__(self, ignore_index: int = -100, **kwargs):
        super().__init__(**kwargs)
        self.ignore_index = ignore_index

        # Register state variables for proper batch accumulation and DDP reduction
        self.add_state(
            "correct", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum"
        )
        self.add_state(
            "total", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum"
        )

    def update(self, prediction: torch.Tensor, target: torch.Tensor, *extra):
        if prediction is None:
            return

        # Flatten tensors if necessary: prediction -> [N, V], target -> [N]
        if prediction.ndim == 3:
            prediction = prediction.reshape(-1, prediction.size(-1))
        target = target.reshape(-1)

        # Mask out padding / ignore_index tokens (e.g. -100)
        mask = target != self.ignore_index
        if not mask.any():
            return

        pred_ids = prediction[mask].argmax(dim=-1)
        valid_targets = target[mask]

        self.correct += (pred_ids == valid_targets).sum()
        self.total += valid_targets.numel()

    def compute(self) -> float:
        if self.total == 0:
            return 0.0
        return (self.correct.float() / self.total).item()


class Perplexity(_Perplexity):
    """Next-token perplexity; mirrors TokenAccuracy's update(prediction, target) call signature.

    Overrides the parent's update() to accumulate log-probabilities via log_softmax instead of
    its softmax().log(): an ablation head (e.g. the concept-only prediction in
    ConceptResidualMixin) can produce logit gaps of 100+, which underflow softmax to an exact
    0.0 in float32 and poison the whole epoch's perplexity to inf even though the true
    (numerically stable) log-probability is a large but finite number.
    """

    def update(self, prediction: torch.Tensor, target: torch.Tensor, *extra):
        if prediction is None:
            return
        log_probs = F.log_softmax(prediction.reshape(-1, prediction.shape[-1]), dim=-1)
        target = target.reshape(-1)
        if self.ignore_index is not None:
            mask = target.ne(self.ignore_index)
            target = target.where(mask, torch.zeros_like(target))
        else:
            mask = torch.ones_like(target, dtype=torch.bool)
        selected = log_probs[torch.arange(target.numel(), device=target.device), target][mask]
        self.total_log_probs -= selected.sum()
        self.count += mask.sum()

    def compute(self) -> float:
        if self.count == 0:
            return 0.0
        return super().compute().item()


class ConceptAUC(Metric):
    """Macro ROC-AUC/PR-AUC for block-aggregated soft-OR concept predictions -- must average
    blocks the same way ConceptLoss does, since this scores that same trained quantity."""

    def __init__(self, block_len: int = 32):
        super().__init__()
        self.block_len = block_len
        self.num_concepts: int | None = None
        self.auroc_metric: MultilabelAUROC | None = None
        self.ap_metric: MultilabelAveragePrecision | None = None
        self.reset()

    def _lazy_init(self, num_concepts: int, device: torch.device):
        """Initializes state and metrics once num_concepts is known at runtime."""
        self.num_concepts = num_concepts
        self.auroc_metric = MultilabelAUROC(num_labels=num_concepts, average=None).to(
            device
        )
        self.ap_metric = MultilabelAveragePrecision(
            num_labels=num_concepts, average=None
        ).to(device)

    def reset(self):
        self.all_preds = []
        self.all_targets = []
        if self.auroc_metric is not None:
            self.auroc_metric.reset()
        if self.ap_metric is not None:
            self.ap_metric.reset()

    def update(self, concept_logits: torch.Tensor, doc_spans: list, *extra):
        if concept_logits is None:
            return

        if not doc_spans:
            return

        # Dynamically determine num_concepts on first forward pass
        if self.num_concepts is None:
            num_concepts = concept_logits.shape[-1]
            self._lazy_init(num_concepts, device=concept_logits.device)

        for batch_idx, tok_start, tok_end, concept_ids in doc_spans:
            z_span = concept_logits[batch_idx, tok_start:tok_end, :]  # [doc_len, n]

            # Average each block's own log P(absent), not one sum over the whole span
            log_p_nones = [
                -F.softplus(z_span[i : i + self.block_len]).sum(dim=0)
                for i in range(0, z_span.shape[0], self.block_len)
            ]
            log_p_none = torch.stack(log_p_nones).mean(dim=0)  # [n]
            p_any = -torch.expm1(log_p_none)  # [n]

            targets = torch.zeros(
                self.num_concepts, dtype=torch.long, device=p_any.device
            )
            if len(concept_ids) > 0:
                targets[concept_ids] = 1

            self.all_preds.append(p_any)
            self.all_targets.append(targets)

    def compute(self) -> dict[str, float]:
        if not self.all_preds:
            return {"macro_roc_auc": 0.0, "macro_pr_auc": 0.0}

        preds = torch.stack(self.all_preds)  # shape: [num_docs, num_concepts]
        targets = torch.stack(self.all_targets)  # shape: [num_docs, num_concepts]

        # Per-concept AUCs (shape: [num_concepts])
        per_concept_roc_auc = self.auroc_metric(preds, targets)
        per_concept_pr_auc = self.ap_metric(preds, targets)

        return {
            "macro_roc_auc": per_concept_roc_auc.nanmean().item(),
            "macro_pr_auc": per_concept_pr_auc.nanmean().item(),
        }


class CausalConceptEffect(Metric):
    """Mean absolute difference between two predictions when a concept is forced on vs. forced off"""

    def __init__(self):
        super().__init__()
        self.add_state("total_effect", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state(
            "total_count",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )

    def update(self, logits_1: torch.Tensor, logits_0: torch.Tensor):
        if logits_1 is None or logits_0 is None:
            return

        diff = (logits_1 - logits_0).abs()  # shape: [B, T, vocab]
        self.total_effect += diff.sum()
        self.total_count += diff.numel()

    def compute(self) -> float:
        if self.total_count == 0:
            return 0.0
        return (self.total_effect / self.total_count).item()


class LiftedMassEffect(Metric):
    """Mean lifted-token probability mass (as in ExpressLoss) with the concept forced on minus
    forced off, at attributed positions. Unlike CausalConceptEffect's logit difference, this
    depends on the non-intervened concepts through the softmax."""

    def __init__(self):
        super().__init__()
        self.add_state("total_effect", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state(
            "total_count",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )

    def update(self, logits_1, logits_0, lifted_token_ids, position_mask):
        if lifted_token_ids is None or position_mask is None:
            return
        ids = lifted_token_ids.long()  # shape: [B, 1, num_lifted]
        mass_1 = torch.take_along_dim(F.softmax(logits_1, dim=-1), ids, dim=-1).sum(-1)  # [B, T]
        mass_0 = torch.take_along_dim(F.softmax(logits_0, dim=-1), ids, dim=-1).sum(-1)  # [B, T]
        self.total_effect += (mass_1 - mass_0)[position_mask].sum()
        self.total_count += position_mask.sum()

    def compute(self) -> float:
        if self.total_count == 0:
            return 0.0
        return (self.total_effect / self.total_count).item()
