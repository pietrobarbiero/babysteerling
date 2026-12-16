from typing import Type

import torch
from torch import nn as nn
from torch.distributions import OneHotCategorical, Bernoulli
from torch.nn import Linear
from torch_concepts import ConceptVariable
from torch_concepts.nn import (
    ParametricCPD,
    BayesianNetwork,
    LinearEmbeddingToConcept,
    BaseInference,
)

from ..backbone.lm import ILM
from ..loss import NullLoss
from ..metric import NullMetric
from .utils import _out_concepts_and_n, concept_cluster, concept_topk_heatmap


class ConceptNaiveResidualMixin(ILM):
    """Concept bottleneck whose head sees concepts and the raw latent concatenated"""

    def __init__(
        self,
        out_concepts,
        inference: Type[BaseInference],
        steering_every_n_steps: int = 10,
        concept_label_embeddings: torch.Tensor | None = None,
        group_similarity_threshold: float = 0.6,
        group_max_cluster_size: int = 8,
        inference_kwargs: dict | None = None,
        token_loss: nn.Module | None = None,
        concept_loss: nn.Module | None = None,
        express_on_loss: nn.Module | None = None,
        express_off_loss: nn.Module | None = None,
        token_metric: nn.Module | None = None,
        concept_metric: nn.Module | None = None,
        causal_concept_effect_metric: nn.Module | None = None,
        perplexity_metric: nn.Module | None = None,
        **kwargs,
    ):
        super().__init__(
            inference=inference, inference_kwargs=inference_kwargs, **kwargs
        )
        out_concepts, n_concepts = _out_concepts_and_n(out_concepts)
        self.steering_every_n_steps = steering_every_n_steps
        self.group_similarity_threshold = group_similarity_threshold
        self.group_max_cluster_size = group_max_cluster_size
        # Plain attribute, not a buffer: concept_cluster() only ever indexes this with Python
        # ints inside a per-row loop (never a gradient-requiring GPU op), but as a buffer
        # Lightning's `.to(device)` moved it to MPS, so every `.item()` call in that loop forced
        # a synchronous MPS->CPU transfer -- hundreds per training step across a batch, which
        # measurably destabilized and slowed training. Kept CPU-resident instead.
        self.concept_label_embeddings = (
            concept_label_embeddings.cpu() if concept_label_embeddings is not None else None
        )

        self.token_loss = token_loss or NullLoss()
        self.concept_loss = concept_loss or NullLoss()
        self.express_on_loss = express_on_loss or NullLoss()
        self.express_off_loss = express_off_loss or NullLoss()
        self.token_metric = token_metric or NullMetric()
        self.concept_metric = concept_metric or NullMetric()
        self.causal_concept_effect_metric = causal_concept_effect_metric or NullMetric()
        self.perplexity_metric = perplexity_metric or NullMetric()

        self._bottleneck = nn.ModuleDict(
            {"concepts": LinearEmbeddingToConcept(self.n_embed, n_concepts)}
        )
        self._head = Linear(self.n_embed + n_concepts, self.vocab_size)

        self.concepts = ConceptVariable(
            "concepts", distribution=Bernoulli, size=1, members=list(out_concepts)
        )
        self.next_token = ConceptVariable(
            "next_token",
            distribution=OneHotCategorical,
            size=1,
            members=[f"token_{i}" for i in range(self.vocab_size)],
        )

        self.concepts_cpd = ParametricCPD(
            self.concepts,
            parametrization={"logits": self._bottleneck["concepts"]},
            parents=[self.latent_var],
        )
        self.next_token_cpd = ParametricCPD(
            self.next_token,
            parametrization={"logits": self._head},
            parents=[self.concepts, self.latent_var],
        )

        self.pgm = BayesianNetwork(
            [self.input_var, self.latent_var, self.concepts, self.next_token],
            [self.input_cpd, self.latent_cpd, self.concepts_cpd, self.next_token_cpd],
        )
        self.inference = inference(self.pgm, **(inference_kwargs or {}))

    @property
    def head(self) -> nn.Module:
        return self._head

    @property
    def bottleneck(self) -> nn.ModuleDict:
        return self._bottleneck

    @property
    def metrics(self) -> dict:
        return {
            "token": self.token_metric,
            "concept": self.concept_metric,
            "causal_concept_effect": self.causal_concept_effect_metric,
            "perplexity": self.perplexity_metric,
        }

    def diagnostics(self, decode_fn, *args, **kwargs):
        # next_token_cpd's parents=[concepts, latent_var] concatenate in that order (see
        # ParametricCPD's default aggregation), matching self._head's
        # Linear(n_embed + n_concepts, vocab_size). Unlike ConceptResidualMixin, this head
        # requires both halves -- there's no "omit latent" query here -- so zero is the
        # neutral stand-in, giving "this concept alone, forced on, against a blank latent".
        n_concepts = len(self.concepts.members)
        device = self._head.weight.device
        one_hot = torch.eye(n_concepts, device=device)
        zero_latent = torch.zeros(n_concepts, self.n_embed, device=device)
        concept_weights = self._head(
            torch.cat([one_hot, zero_latent], dim=-1)
        )  # shape: [n_concepts, vocab_size]
        heatmap = concept_topk_heatmap(concept_weights, self.concepts.members, decode_fn)
        return {"concept_topk_heatmap": heatmap}

    def step(self, batch: dict, *args, **kwargs) -> dict[str, torch.Tensor]:
        x, extras = self.prepare_input(batch)
        mask = extras.get("mask")
        mask_weights = extras.get("p_mask")
        doc_spans = batch.get("doc_spans")
        t_targets = batch.get("targets")
        intervention_ids = batch.get("random_intervention_ids")
        lifted_token_ids = batch.get("lifted_tokens_intervention_ids")
        position_mask = batch.get("position_mask")
        known_labels = batch.get("known_labels")
        B, T, C = known_labels.shape
        if self.concept_label_embeddings is not None:
            # Group-forced, matching LightningLM.run_group_intervention_eval's grouping exactly
            # -- see ConceptResidualMixin.step()'s identical construction.
            # Built on CPU and moved once at the end: concept_cluster() needs per-row .item()
            # calls, which would each force a sync if done against an MPS tensor in the loop.
            intervention_mask = torch.zeros(B, 1, C, dtype=torch.bool)
            intervention_ids_cpu = intervention_ids.cpu()
            all_concept_ids = list(range(C))
            for b in range(B):
                cluster = concept_cluster(
                    intervention_ids_cpu[b].item(),
                    self.concept_label_embeddings,
                    all_concept_ids,
                    self.group_similarity_threshold,
                    self.group_max_cluster_size,
                )
                intervention_mask[b, 0, cluster] = True
            intervention_mask = intervention_mask.to(intervention_ids.device)
        else:
            intervention_mask = intervention_ids == torch.arange(
                C, device=intervention_ids.device
            )
        intervened_labels_1 = torch.where(intervention_mask, 1.0, known_labels)
        intervened_labels_0 = torch.where(intervention_mask, 0.0, known_labels)
        losses = {}

        # inference
        output = self.inference.query(
            query=["concepts", "latent"], evidence={"input": x}
        )
        c_logits, latent = (
            output.logits["concepts"].tensor,
            output.value["latent"].tensor,
        )
        c_probs = (
            torch.sigmoid(c_logits) if not self.training else known_labels
        )  # teacher forcing
        output = self.inference.query(
            query=["next_token"], evidence={"concepts": c_probs, "latent": latent}
        )
        t_logits = output.logits["next_token"]

        # loss
        losses["concept"] = self.concept_loss(
            concept_logits=c_logits, doc_spans=doc_spans, mask=mask
        )
        losses["token"] = self.token_loss(
            prediction=t_logits, target=t_targets, mask=mask, mask_weights=mask_weights
        )

        # causal pathway training -- same mechanism/grounding as
        # ConceptResidualMixin.step()'s express_on/off: push predicted next-token probability
        # mass on the intervened concept(s)' own lifted tokens up when forced to 1, down when
        # forced to 0.
        if self.training:
            output_1 = self.inference.query(
                query=["next_token"],
                evidence={"concepts": intervened_labels_1, "latent": latent},
            )
            output_0 = self.inference.query(
                query=["next_token"],
                evidence={"concepts": intervened_labels_0, "latent": latent},
            )
            losses["express_on"] = self.express_on_loss(
                next_token_logits=output_1.logits["next_token"],
                lifted_token_ids=lifted_token_ids,
                position_mask=position_mask,
            )
            losses["express_off"] = self.express_off_loss(
                next_token_logits=output_0.logits["next_token"],
                lifted_token_ids=lifted_token_ids,
                position_mask=position_mask,
            )

        # metrics
        if not self.training:
            # only to diagnose the model: compute causal effect of intervening on concepts
            output_1 = self.inference.query(
                query=["next_token"],
                evidence={"concepts": intervened_labels_1, "latent": latent},
            )
            output_0 = self.inference.query(
                query=["next_token"],
                evidence={"concepts": intervened_labels_0, "latent": latent},
            )
            logits_1, logits_0 = (
                output_1.logits["next_token"],
                output_0.logits["next_token"],
            )

            self.causal_concept_effect_metric.update(
                logits_1=logits_1, logits_0=logits_0
            )
            self.concept_metric.update(concept_logits=c_logits, doc_spans=doc_spans)
            self.token_metric.update(prediction=t_logits, target=t_targets)
            self.perplexity_metric.update(prediction=t_logits, target=t_targets)

        return {k: v for k, v in losses.items() if v is not None}
