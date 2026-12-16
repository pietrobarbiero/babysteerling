from typing import Type

import torch
from torch import nn as nn
from torch.distributions import OneHotCategorical, Bernoulli
from torch.nn import Linear
from torch.nn import functional as F
from torch_concepts import ConceptVariable
from torch_concepts.nn import ParametricCPD, BayesianNetwork, BaseInference

from .. import steering
from ..backbone.lm import ILM
from ..loss import NullLoss
from ..metric import NullMetric
from ..nn.encoder import CallableModule
from ..nn.predictor import LinearEmbeddingToConcept
from .utils import _out_concepts_and_n, concept_cluster, concept_topk_heatmap


class ConceptSteeringMixin(ILM):
    """Concept steering model (CSM): next-token logits = head(latent) + W_c c.

    Each parameter group gets one kind of gradient: backbone + LM head only from the token loss;
    the concept predictor only from the concept loss (it reads latent.detach()); the concept head
    W_c only from express losses (scored in context, LM part detached); the backbone and the
    injection table K from inject losses (K_cluster injected at inj_layer, LM head detached).
    An intervention = override the concepts AND inject +/-gamma K (see intervened_logits).
    """

    def __init__(
        self,
        out_concepts,
        inference: Type[BaseInference],
        inj_layer: int = 1,
        tau: float = 4.0,
        steering_every_n_steps: int = 10,
        inference_kwargs: dict | None = None,
        token_loss: nn.Module | None = None,
        token_concept_loss: nn.Module | None = None,
        concept_loss: nn.Module | None = None,
        express_on_loss: nn.Module | None = None,
        express_off_loss: nn.Module | None = None,
        express_on_pred_loss: nn.Module | None = None,
        express_off_pred_loss: nn.Module | None = None,
        inject_on_loss: nn.Module | None = None,
        inject_off_loss: nn.Module | None = None,
        inject_on_pred_loss: nn.Module | None = None,
        inject_off_pred_loss: nn.Module | None = None,
        concept_label_embeddings: torch.Tensor | None = None,
        group_similarity_threshold: float = 0.6,
        group_max_cluster_size: int = 8,
        detach_concept_latent: bool = True,
        express_intervened_only: bool = False,
        latent_only_token: bool = False,
        concept_lr: float | None = None,
        inject_k_only: bool = False,
        concept_grad_scale: float | None = None,
        residual_mlp: bool = False,
        token_metric: nn.Module | None = None,
        concept_metric: nn.Module | None = None,
        causal_concept_effect_metric: nn.Module | None = None,
        lifted_mass_effect_metric: nn.Module | None = None,
        perplexity_metric: nn.Module | None = None,
        **kwargs,
    ):
        super().__init__(inference=inference, inference_kwargs=inference_kwargs, **kwargs)
        out_concepts, n_concepts = _out_concepts_and_n(out_concepts)
        self.n_concepts = n_concepts
        self.inj_layer = inj_layer
        self.steering_every_n_steps = steering_every_n_steps
        self.detach_concept_latent = detach_concept_latent
        self.express_intervened_only = express_intervened_only
        self.latent_only_token = latent_only_token
        self.concept_lr = concept_lr  # concept predictor's own lr (see LightningLM.configure_optimizers)
        self.inject_k_only = inject_k_only
        self.concept_grad_scale = concept_grad_scale
        self.tau = tau
        self.group_similarity_threshold = group_similarity_threshold
        self.group_max_cluster_size = group_max_cluster_size
        # CPU-resident, see ConceptResidualMixin.__init__.
        self.concept_label_embeddings = (
            concept_label_embeddings.cpu() if concept_label_embeddings is not None else None
        )

        self.token_loss = token_loss or NullLoss()
        self.token_concept_loss = token_concept_loss or NullLoss()
        self.concept_loss = concept_loss or NullLoss()
        self.express_on_loss = express_on_loss or NullLoss()
        self.express_off_loss = express_off_loss or NullLoss()
        self.express_on_pred_loss = express_on_pred_loss or NullLoss()
        self.express_off_pred_loss = express_off_pred_loss or NullLoss()
        self.inject_on_loss = inject_on_loss or NullLoss()
        self.inject_off_loss = inject_off_loss or NullLoss()
        self.inject_on_pred_loss = inject_on_pred_loss or NullLoss()
        self.inject_off_pred_loss = inject_off_pred_loss or NullLoss()
        self.token_metric = token_metric or NullMetric()
        self.concept_metric = concept_metric or NullMetric()
        self.causal_concept_effect_metric = causal_concept_effect_metric or NullMetric()
        self.lifted_mass_effect_metric = lifted_mass_effect_metric or NullMetric()
        self.perplexity_metric = perplexity_metric or NullMetric()

        # self._head (LM head, from ALM) stays as is.
        self._bottleneck = nn.ModuleDict(
            {
                "concepts": LinearEmbeddingToConcept(self.n_embed, n_concepts),
                "concept_head": Linear(n_concepts, self.vocab_size, bias=False),
                "injection_embeddings": nn.Embedding(n_concepts, self.n_embed),
            }
        )
        if residual_mlp:
            # head(latent + MLP(latent)): the skip keeps the head on latent space (calibrate_gamma)
            # and the zero-init last layer starts it as the plain LM head
            mlp = nn.Sequential(
                Linear(self.n_embed, 4 * self.n_embed), nn.GELU(), Linear(4 * self.n_embed, self.n_embed)
            )
            nn.init.zeros_(mlp[2].weight)
            nn.init.zeros_(mlp[2].bias)
            self._bottleneck["residual_mlp"] = mlp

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
            parametrization={"logits": CallableModule(self._concept_logits)},
            parents=[self.latent_var],
        )
        self.next_token_cpd = ParametricCPD(
            self.next_token,
            parametrization={"logits": CallableModule(self._next_token_logits)},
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
            "lifted_mass_effect": self.lifted_mass_effect_metric,
            "perplexity": self.perplexity_metric,
        }

    def _concept_logits(self, latent: torch.Tensor) -> torch.Tensor:
        # concept loss reaches the backbone only if detach_concept_latent is False, scaled by
        # concept_grad_scale if set (the predictor itself always gets the full gradient)
        if self.concept_grad_scale is not None:
            latent = latent.detach() + self.concept_grad_scale * (latent - latent.detach())
        elif self.detach_concept_latent:
            latent = latent.detach()
        return self._bottleneck["concepts"](latent)  # shape: [B, T, C]

    def _concept_term(self, c, c_pred, mask=None) -> torch.Tensor:
        """Concept head's logit contribution. latent_only_token: W_c (c - c_pred), zero unless
        intervened. express_intervened_only (with mask [B, 1, C]): only intervened columns get grads."""
        if self.latent_only_token:
            c = c - c_pred
        concept_head = self._bottleneck["concept_head"]
        if mask is None or not self.express_intervened_only:
            return concept_head(c)  # shape: [B, T, vocab]
        return concept_head(c * mask) + concept_head(c * ~mask).detach()  # shape: [B, T, vocab]

    def _pre_head(self, latent: torch.Tensor) -> torch.Tensor:
        if "residual_mlp" not in self._bottleneck:
            return latent
        return latent + self._bottleneck["residual_mlp"](latent)  # shape: [B, T, d]

    def _lm_logits(self, latent: torch.Tensor) -> torch.Tensor:
        return self._head(self._pre_head(latent))  # shape: [B, T, vocab]

    def _next_token_logits(self, concepts_and_latent: torch.Tensor) -> torch.Tensor:
        c, latent = concepts_and_latent.split([self.n_concepts, self.n_embed], dim=-1)
        c_pred = torch.sigmoid(self._concept_logits(latent))
        return self._lm_logits(latent) + self._concept_term(c, c_pred)  # shape: [B, T, vocab]

    def _latent(self, x: torch.Tensor) -> torch.Tensor:
        return self.inference.query(query=["latent"], evidence={"input": x}).value["latent"].tensor

    def _injected_latent(self, x, intervention_mask, sign: float) -> torch.Tensor:
        """Latent with sign * gamma * K_cluster injected at every position from inj_layer on.
        intervention_mask: [B, 1, C] bool, one cluster per row."""
        table = self._bottleneck["injection_embeddings"].weight  # shape: [C, d]
        directions = F.normalize(
            intervention_mask[:, 0, :].to(table.dtype) @ table, dim=-1
        )  # shape: [B, d]
        gamma = steering.calibrate_gamma(directions, self._head, self.tau).detach()  # [B]
        everywhere = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)  # [B, T]
        with steering.injected_at(self, directions, sign * gamma, everywhere, self.inj_layer):
            return self._latent(x)  # shape: [B, T, d]

    def intervened_logits(self, x, concept_ids=None, value=None) -> torch.Tensor:
        """Full prediction; with concept_ids, those concepts forced to value (1 or 0) AND
        +gamma (value 1) / -gamma (value 0) K_cluster injected into the backbone."""
        if concept_ids is None:
            return self.inference.query(query=["next_token"], evidence={"input": x}).logits[
                "next_token"
            ]
        B, T, _ = x.shape
        mask = torch.zeros(B, 1, self.n_concepts, dtype=torch.bool, device=x.device)
        mask[..., concept_ids] = True
        latent = self._injected_latent(x, mask, 1.0 if value else -1.0)
        # non-intervened concepts read the un-injected latent, as in training (step); the injected
        # latent is off-distribution for the predictor and fires most concepts at once
        c_pred = torch.sigmoid(self._concept_logits(self._latent(x)))
        c = torch.where(mask, float(value), c_pred)
        return self._lm_logits(latent) + self._concept_term(c, c_pred)

    def _intervention_mask(self, intervention_ids, C) -> torch.Tensor:
        """[B, 1, C] bool: each row's anchor concept plus its label-embedding cluster (same
        grouping as run_group_intervention_eval). Built on CPU, see ConceptResidualMixin.step."""
        if self.concept_label_embeddings is None:
            return intervention_ids == torch.arange(C, device=intervention_ids.device)
        mask = torch.zeros(intervention_ids.shape[0], 1, C, dtype=torch.bool)
        ids = intervention_ids.cpu()
        for b in range(ids.shape[0]):
            cluster = concept_cluster(
                ids[b].item(), self.concept_label_embeddings, list(range(C)),
                self.group_similarity_threshold, self.group_max_cluster_size,
            )
            mask[b, 0, cluster] = True
        return mask.to(intervention_ids.device)

    def step(self, batch: dict, *args, **kwargs) -> dict[str, torch.Tensor]:
        x, extras = self.prepare_input(batch)
        mask = extras.get("mask")
        mask_weights = extras.get("p_mask")
        doc_spans = batch.get("doc_spans")
        t_targets = batch.get("targets")
        known_labels = batch.get("known_labels")
        lifted_token_ids = batch.get("lifted_tokens_intervention_ids")
        position_mask = batch.get("position_mask")
        C = known_labels.shape[-1]
        intervention_mask = self._intervention_mask(batch.get("random_intervention_ids"), C)
        losses = {}

        latent = self._latent(x)  # shape: [B, T, d]
        c_logits = self._concept_logits(latent)  # shape: [B, T, C]
        c_pred = torch.sigmoid(c_logits).detach()  # shape: [B, T, C]
        lm_logits = self._lm_logits(latent)  # shape: [B, T, vocab]
        logits = lm_logits + self._concept_term(c_pred, c_pred)  # the model's prediction

        losses["concept"] = self.concept_loss(concept_logits=c_logits, doc_spans=doc_spans, mask=mask)
        losses["token"] = self.token_loss(
            prediction=lm_logits + self._concept_term(c_pred, c_pred).detach(),
            target=t_targets,
            mask=mask,
            mask_weights=mask_weights,
        )

        if self.training:
            # W_c's in-context lift over the (frozen) LM prediction, as in CRM; backbone untouched
            losses["token_concept"] = self.token_concept_loss(
                prediction=lm_logits.detach() + self._bottleneck["concept_head"](known_labels.float()),
                target=t_targets,
                mask=mask,
                mask_weights=mask_weights,
            )
            kw = dict(lifted_token_ids=lifted_token_ids, position_mask=position_mask)
            inject = kwargs.get("step", 0) % self.steering_every_n_steps == 0  # 2 extra backbone passes
            if inject:
                latent_on = self._injected_latent(x, intervention_mask, 1.0)
                latent_off = self._injected_latent(x, intervention_mask, -1.0)
            head_w = self._head.head.weight.detach()  # LM head untouched by inject losses
            for suffix, base in (("", known_labels), ("_pred", c_pred)):
                c_on = torch.where(intervention_mask, 1.0, base)
                c_off = torch.where(intervention_mask, 0.0, base)
                # express: concept head only, in context (LM part detached)
                losses[f"express_on{suffix}"] = getattr(self, f"express_on{suffix}_loss")(
                    next_token_logits=lm_logits.detach() + self._concept_term(c_on, c_pred, intervention_mask), **kw
                )
                losses[f"express_off{suffix}"] = getattr(self, f"express_off{suffix}_loss")(
                    next_token_logits=lm_logits.detach() + self._concept_term(c_off, c_pred, intervention_mask), **kw
                )
                if not inject:
                    continue
                # inject: backbone + K only (LM head and concept head detached)
                losses[f"inject_on{suffix}"] = getattr(self, f"inject_on{suffix}_loss")(
                    next_token_logits=F.linear(self._pre_head(latent_on), head_w) + self._concept_term(c_on, c_pred).detach(),
                    **kw,
                )
                losses[f"inject_off{suffix}"] = getattr(self, f"inject_off{suffix}_loss")(
                    next_token_logits=F.linear(self._pre_head(latent_off), head_w) + self._concept_term(c_off, c_pred).detach(),
                    **kw,
                )

        if self.training and self.inject_k_only:
            # same loss values, but gradient only to the injection table K (backbone untouched)
            K = self._bottleneck["injection_embeddings"].weight
            for name in [k for k, v in losses.items() if k.startswith("inject") and v is not None]:
                g = torch.autograd.grad(losses[name], K, retain_graph=True)[0]  # shape: [C, d]
                surrogate = (K * g).sum()
                losses[name] = losses[name].detach() + surrogate - surrogate.detach()

        if not self.training:
            latent_on = self._injected_latent(x, intervention_mask, 1.0)
            latent_off = self._injected_latent(x, intervention_mask, -1.0)
            logits_on = self._lm_logits(latent_on) + self._concept_term(torch.where(intervention_mask, 1.0, c_pred), c_pred)
            logits_off = self._lm_logits(latent_off) + self._concept_term(torch.where(intervention_mask, 0.0, c_pred), c_pred)
            self.causal_concept_effect_metric.update(logits_1=logits_on, logits_0=logits_off)
            self.lifted_mass_effect_metric.update(
                logits_1=logits_on, logits_0=logits_off,
                lifted_token_ids=lifted_token_ids, position_mask=position_mask,
            )
            self.concept_metric.update(concept_logits=c_logits, doc_spans=doc_spans)
            self.token_metric.update(prediction=logits, target=t_targets)
            self.perplexity_metric.update(prediction=logits, target=t_targets)

        return {k: v for k, v in losses.items() if v is not None}

    def diagnostics(self, decode_fn, *args, **kwargs):
        # concept i's effect on the logits = column i of the concept head
        concept_weights = self._bottleneck["concept_head"].weight.T  # shape: [C, vocab]
        heatmap = concept_topk_heatmap(concept_weights, self.concepts.members, decode_fn)
        return {"concept_topk_heatmap": heatmap}
