from typing import Type

import torch
from torch import nn as nn
from torch.distributions import OneHotCategorical, Bernoulli
from torch.nn import Linear
from torch_concepts import ConceptVariable, EmbeddingVariable
from torch_concepts.distributions import Delta
from torch_concepts.nn import (
    ParametricCPD,
    BayesianNetwork,
    LinearEmbeddingToConcept,
    BaseInference,
    DeterministicInference,
)

from ..backbone.lm import ILM
from ..loss import NullLoss
from ..metric import NullMetric
from .utils import _out_concepts_and_n, concept_cluster, concept_topk_heatmap
from ..nn.encoder import CallableModule, ConceptToLowRankEmbeddings


class ConceptResidualMixin(ILM):
    """Concept bottleneck plus SIM residual"""

    # generate() (and _chunk_perplexity) must read the full concepts+residual prediction, not
    # the concept-only ablation head plain "next_token" is here -- see LM.generation_query.
    generation_query = "next_token_residual"

    def __init__(
        self,
        out_concepts,
        inference: Type[BaseInference],
        steering_every_n_steps: int = 10,
        inj_layer: int = 1,
        tau: float = 4.0,
        inference_kwargs: dict | None = None,
        token_loss: nn.Module | None = None,
        concept_loss: nn.Module | None = None,
        token_residual_loss: nn.Module | None = None,
        token_pred_loss: nn.Module | None = None,
        token_residual_pred_loss: nn.Module | None = None,
        express_on_loss: nn.Module | None = None,
        express_off_loss: nn.Module | None = None,
        express_on_concept_loss: nn.Module | None = None,
        express_off_concept_loss: nn.Module | None = None,
        express_on_pred_loss: nn.Module | None = None,
        express_off_pred_loss: nn.Module | None = None,
        express_on_concept_pred_loss: nn.Module | None = None,
        express_off_concept_pred_loss: nn.Module | None = None,
        concept_label_embeddings: torch.Tensor | None = None,
        group_similarity_threshold: float = 0.6,
        group_max_cluster_size: int = 8,
        token_metric: nn.Module | None = None,
        token_residual_metric: nn.Module | None = None,
        concept_metric: nn.Module | None = None,
        causal_concept_effect_metric: nn.Module | None = None,
        causal_concept_effect_concept_metric: nn.Module | None = None,
        lifted_mass_effect_concept_metric: nn.Module | None = None,
        lifted_mass_effect_concept_pred_metric: nn.Module | None = None,
        perplexity_metric: nn.Module | None = None,
        perplexity_residual_metric: nn.Module | None = None,
        full_prediction: bool = False,
        detach_express_latent: bool = False,
        **kwargs,
    ):
        super().__init__(
            inference=inference, inference_kwargs=inference_kwargs, **kwargs
        )
        out_concepts, n_concepts = _out_concepts_and_n(out_concepts)
        self.steering_every_n_steps = steering_every_n_steps
        self.inj_layer = inj_layer
        self.tau = tau
        self.group_similarity_threshold = group_similarity_threshold
        # full_prediction: residual-path express losses, generate() and the intervention eval read
        # concept-only + residual logits (what token_residual_loss trains), not the residual alone.
        self.full_prediction = full_prediction
        # detach_express_latent: residual-path express losses don't update the backbone.
        self.detach_express_latent = detach_express_latent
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
        self.token_residual_loss = token_residual_loss or NullLoss()
        self.token_pred_loss = token_pred_loss or NullLoss()
        self.token_residual_pred_loss = token_residual_pred_loss or NullLoss()
        self.express_on_loss = express_on_loss or NullLoss()
        self.express_off_loss = express_off_loss or NullLoss()
        self.express_on_concept_loss = express_on_concept_loss or NullLoss()
        self.express_off_concept_loss = express_off_concept_loss or NullLoss()
        self.express_on_pred_loss = express_on_pred_loss or NullLoss()
        self.express_off_pred_loss = express_off_pred_loss or NullLoss()
        self.express_on_concept_pred_loss = express_on_concept_pred_loss or NullLoss()
        self.express_off_concept_pred_loss = express_off_concept_pred_loss or NullLoss()
        self.token_metric = token_metric or NullMetric()
        self.token_residual_metric = token_residual_metric or NullMetric()
        self.concept_metric = concept_metric or NullMetric()
        self.causal_concept_effect_metric = causal_concept_effect_metric or NullMetric()
        self.causal_concept_effect_concept_metric = (
            causal_concept_effect_concept_metric or NullMetric()
        )
        self.lifted_mass_effect_concept_metric = (
            lifted_mass_effect_concept_metric or NullMetric()
        )
        self.lifted_mass_effect_concept_pred_metric = (
            lifted_mass_effect_concept_pred_metric or NullMetric()
        )
        self.perplexity_metric = perplexity_metric or NullMetric()
        self.perplexity_residual_metric = perplexity_residual_metric or NullMetric()

        self._bottleneck = nn.ModuleDict(
            {
                "concepts": self._build_concept_predictor(n_concepts),
                "concept_embeddings": ConceptToLowRankEmbeddings(
                    n_concepts, self.n_embed
                ),
                "residual": Linear(self.n_embed + self.n_embed, self.n_embed),
            }
        )
        self._head = Linear(self.n_embed, self.vocab_size)

        self.concepts = ConceptVariable(
            "concepts", distribution=Bernoulli, size=1, members=list(out_concepts)
        )
        self.concept_embeddings = EmbeddingVariable(
            "concept_embeddings", distribution=Delta, size=self.n_embed
        )
        self.residual = EmbeddingVariable(
            "residual", distribution=Delta, size=self.n_embed
        )
        self.next_token = ConceptVariable(
            "next_token",
            distribution=OneHotCategorical,
            size=1,
            members=[f"token_{i}" for i in range(self.vocab_size)],
        )
        self.next_token_residual = ConceptVariable(
            "next_token_residual",
            distribution=OneHotCategorical,
            size=self.vocab_size,
        )

        self.concepts_cpd = ParametricCPD(
            self.concepts,
            parametrization={"logits": self._bottleneck["concepts"]},
            parents=[self.latent_var],
        )
        self.concept_embeddings_cpd = ParametricCPD(
            self.concept_embeddings,
            parametrization=self._bottleneck["concept_embeddings"],
            parents=[self.concepts],
        )
        self.residual_cpd = ParametricCPD(
            self.residual,
            parametrization=self._bottleneck["residual"],
            parents=[self.latent_var, self.concept_embeddings],
        )
        self.next_token_cpd = ParametricCPD(
            self.next_token,
            parametrization={"logits": self._head},
            parents=[self.concept_embeddings],
        )
        self.next_token_residual_cpd = ParametricCPD(
            self.next_token_residual,
            parametrization={"logits": self._head},
            parents=[self.residual],
        )

        variables = [
            self.input_var,
            self.latent_var,
            self.concepts,
            self.concept_embeddings,
            self.residual,
            self.next_token,
            self.next_token_residual,
        ]
        cpds = [
            self.input_cpd,
            self.latent_cpd,
            self.concepts_cpd,
            self.concept_embeddings_cpd,
            self.residual_cpd,
            self.next_token_cpd,
            self.next_token_residual_cpd,
        ]
        if full_prediction:
            self.generation_query = "next_token_full"
            self.next_token_full = ConceptVariable(
                "next_token_full", distribution=OneHotCategorical, size=self.vocab_size
            )
            self.next_token_full_cpd = ParametricCPD(
                self.next_token_full,
                parametrization={"logits": CallableModule(self._full_logits)},
                parents=[self.concept_embeddings, self.residual],
            )
            variables.append(self.next_token_full)
            cpds.append(self.next_token_full_cpd)
        self.pgm = BayesianNetwork(variables, cpds)
        self.inference = inference(self.pgm, **(inference_kwargs or {}))

    def _full_logits(self, concept_embeddings_and_residual: torch.Tensor) -> torch.Tensor:
        ce, res = concept_embeddings_and_residual.split(self.n_embed, dim=-1)  # each [B, T, d]
        return self._head(ce) + self._head(res)  # shape: [B, T, vocab]

    def _express_logits(self, concepts: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        """Residual-path logits the express losses score, under forced `concepts`."""
        if self.detach_express_latent:
            latent = latent.detach()
        logits = self.inference.query(
            query=["next_token_residual"], evidence={"concepts": concepts, "latent": latent}
        ).logits["next_token_residual"]
        if self.full_prediction:
            # concept-only part detached: trained only by its own express_*_concept losses.
            logits = logits + self.inference.query(
                query=["next_token"], evidence={"concepts": concepts}
            ).logits["next_token"].detach()
        return logits

    def _build_concept_predictor(self, n_concepts: int) -> nn.Module:
        """The module computing per-token "concepts" logits from latent (the concepts_cpd's
        parametrization). Overridable so a subclass can wrap it (e.g. ConceptSmoothedResidual
        Mixin wraps this with a CausalEMA) without touching anything else in __init__."""
        return LinearEmbeddingToConcept(self.n_embed, n_concepts)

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
            "token_residual": self.token_residual_metric,
            "concept": self.concept_metric,
            "causal_concept_effect": self.causal_concept_effect_metric,
            "causal_concept_effect_concept": self.causal_concept_effect_concept_metric,
            "lifted_mass_effect_concept": self.lifted_mass_effect_concept_metric,
            "lifted_mass_effect_concept_pred": self.lifted_mass_effect_concept_pred_metric,
            "perplexity": self.perplexity_metric,
            "perplexity_residual": self.perplexity_residual_metric,
        }

    def _concept_loss_term(self, c_logits, doc_spans, known_labels, mask):
        """Overridable so a subclass can swap in a differently-shaped concept loss (e.g.
        ConceptSmoothedResidualMixin's SmoothedConceptLoss, which wants known_labels instead of
        doc_spans) without touching the rest of step()."""
        return self.concept_loss(concept_logits=c_logits, doc_spans=doc_spans, mask=mask)

    def step(self, batch: dict, *args, **kwargs) -> dict[str, torch.Tensor]:
        x, extras = self.prepare_input(batch)
        mask = extras.get("mask")
        mask_weights = extras.get("p_mask")
        doc_spans = batch.get("doc_spans")
        t_targets = batch.get("targets")
        intervention_ids = batch.get("random_intervention_ids")
        known_labels = batch.get("known_labels")
        B, T, C = known_labels.shape
        if self.concept_label_embeddings is not None:
            # Group-forced, matching LightningLM.run_group_intervention_eval's grouping exactly
            # (same concept_cluster call, same thresholds): training the causal pathway only
            # ever on a single forced concept and then evaluating it on several forced at once
            # is its own train/eval distribution gap, on top of the one express_on/off already
            # closed. A cluster collapses to just the anchor whenever it has no sufficiently
            # similar neighbor, so this subsumes single-concept supervision rather than
            # replacing it.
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
            query=["next_token"], evidence={"concepts": c_probs}
        )
        t_logits = output.logits["next_token"]
        output = self.inference.query(
            query=["next_token_residual"],
            evidence={"concepts": c_probs, "latent": latent},
        )
        t_logits_residual = output.logits["next_token_residual"]

        # loss
        losses["concept"] = self._concept_loss_term(c_logits, doc_spans, known_labels, mask)
        losses["token"] = self.token_loss(
            prediction=t_logits, target=t_targets, mask=mask, mask_weights=mask_weights
        )
        losses["token_residual"] = self.token_residual_loss(
            prediction=t_logits.detach() + t_logits_residual,
            target=t_targets,
            mask=mask,
            mask_weights=mask_weights,
        )

        # ConceptToLowRankEmbeddings' embedding table is alpha @ K, trained only on sparse
        # near-binary known_labels -- but eval/generation always feed it dense sigmoid(c_logits)
        # (every concept gets nonzero weight), which the table never saw gradients for. With more
        # concepts, that mismatch compounds into degenerate/looping generation (confirmed via
        # direct repro). Train the same heads a second time against the model's own predicted
        # (detached) probabilities so they learn to behave on the distribution they're actually
        # evaluated/generated with.
        if self.training:
            c_probs_pred = torch.sigmoid(c_logits).detach()
            output_pred = self.inference.query(
                query=["next_token"], evidence={"concepts": c_probs_pred}
            )
            t_logits_pred = output_pred.logits["next_token"]
            output_pred = self.inference.query(
                query=["next_token_residual"],
                evidence={"concepts": c_probs_pred, "latent": latent},
            )
            t_logits_residual_pred = output_pred.logits["next_token_residual"]

            losses["token_pred"] = self.token_pred_loss(
                prediction=t_logits_pred,
                target=t_targets,
                mask=mask,
                mask_weights=mask_weights,
            )
            losses["token_residual_pred"] = self.token_residual_pred_loss(
                prediction=t_logits_pred.detach() + t_logits_residual_pred,
                target=t_targets,
                mask=mask,
                mask_weights=mask_weights,
            )

            # Nothing above ever trains the actual causal pathway the intervention mechanism
            # relies on (query_next_token's concept_override / causal_concept_effect_metric
            # below): forcing a concept on/off was only ever evaluated, never a training signal.
            # Train it directly: under intervened_labels_1/0 (the SAME concept-forcing
            # construction causal_concept_effect_metric already uses), push predicted next-token
            # probability mass on that concept's own lifted tokens up when forced to 1 and down
            # when forced to 0 -- grounded only at real corpus positions where the document
            # genuinely has the concept and the actual next token really is a lifted token
            # (batch["position_mask"]), not evaluated against arbitrary generated text. Reuses
            # latent (no extra backbone pass) -- confirmed empirically via direct repro that
            # without this, forcing a concept to 1 vs 0 has no reliable effect on its own lifted
            # tokens' probability (causal_concept_effect_metric's vocab-wide average effect
            # dilutes any single concept's own marginal contribution to near nothing).
            lifted_token_ids = batch.get("lifted_tokens_intervention_ids")
            position_mask = batch.get("position_mask")
            losses["express_on"] = self.express_on_loss(
                next_token_logits=self._express_logits(intervened_labels_1, latent),
                lifted_token_ids=lifted_token_ids,
                position_mask=position_mask,
            )
            losses["express_off"] = self.express_off_loss(
                next_token_logits=self._express_logits(intervened_labels_0, latent),
                lifted_token_ids=lifted_token_ids,
                position_mask=position_mask,
            )

            # Same causal grounding, but for the concept-only ablation head (plain "next_token",
            # parents=[concept_embeddings] alone -- see generation_query's comment above). Without
            # this, concept_embeddings only ever learns to be decodable in combination with the
            # residual (via next_token_residual's loss) or at generic next-token prediction (via
            # token_pred_loss); nothing specifically pushes concept i's own embedding toward its
            # own lifted tokens in isolation -- which is exactly the pathway
            # causal_concept_effect_concept_metric scores and diagnostics() visualizes, so an
            # untrained ablation head shows token-weight-norm artifacts there instead of real
            # per-concept signal. No "latent" evidence, matching token_pred_loss's query of this
            # same head above.
            output_1_concept = self.inference.query(
                query=["next_token"], evidence={"concepts": intervened_labels_1}
            )
            output_0_concept = self.inference.query(
                query=["next_token"], evidence={"concepts": intervened_labels_0}
            )
            losses["express_on_concept"] = self.express_on_concept_loss(
                next_token_logits=output_1_concept.logits["next_token"],
                lifted_token_ids=lifted_token_ids,
                position_mask=position_mask,
            )
            losses["express_off_concept"] = self.express_off_concept_loss(
                next_token_logits=output_0_concept.logits["next_token"],
                lifted_token_ids=lifted_token_ids,
                position_mask=position_mask,
            )

            # Same express losses, but non-intervened concepts keep the model's own predictions
            # (as at test time, see query_next_token's concept_override) instead of known_labels.
            pred_labels_1 = torch.where(intervention_mask, 1.0, c_probs_pred)
            pred_labels_0 = torch.where(intervention_mask, 0.0, c_probs_pred)
            losses["express_on_pred"] = self.express_on_pred_loss(
                next_token_logits=self._express_logits(pred_labels_1, latent),
                lifted_token_ids=lifted_token_ids,
                position_mask=position_mask,
            )
            losses["express_off_pred"] = self.express_off_pred_loss(
                next_token_logits=self._express_logits(pred_labels_0, latent),
                lifted_token_ids=lifted_token_ids,
                position_mask=position_mask,
            )
            output_1_concept_pred = self.inference.query(
                query=["next_token"], evidence={"concepts": pred_labels_1}
            )
            output_0_concept_pred = self.inference.query(
                query=["next_token"], evidence={"concepts": pred_labels_0}
            )
            losses["express_on_concept_pred"] = self.express_on_concept_pred_loss(
                next_token_logits=output_1_concept_pred.logits["next_token"],
                lifted_token_ids=lifted_token_ids,
                position_mask=position_mask,
            )
            losses["express_off_concept_pred"] = self.express_off_concept_pred_loss(
                next_token_logits=output_0_concept_pred.logits["next_token"],
                lifted_token_ids=lifted_token_ids,
                position_mask=position_mask,
            )

        # metrics
        if not self.training:
            # only to diagnose the model: compute causal effect of intervening on concepts
            # first using the residual
            output_1 = self.inference.query(
                query=["next_token_residual"],
                evidence={"concepts": intervened_labels_1, "latent": latent},
            )
            output_0 = self.inference.query(
                query=["next_token_residual"],
                evidence={"concepts": intervened_labels_0, "latent": latent},
            )
            logits_1, logits_0 = (
                output_1.logits["next_token_residual"],
                output_0.logits["next_token_residual"],
            )
            self.causal_concept_effect_metric.update(
                logits_1=logits_1, logits_0=logits_0
            )

            # then using concepts alone
            output_1 = self.inference.query(
                query=["next_token"], evidence={"concepts": intervened_labels_1}
            )
            output_0 = self.inference.query(
                query=["next_token"], evidence={"concepts": intervened_labels_0}
            )
            logits_1, logits_0 = (
                output_1.logits["next_token"],
                output_0.logits["next_token"],
            )
            self.causal_concept_effect_concept_metric.update(
                logits_1=logits_1, logits_0=logits_0
            )
            lifted_token_ids = batch.get("lifted_tokens_intervention_ids")
            position_mask = batch.get("position_mask")
            self.lifted_mass_effect_concept_metric.update(
                logits_1=logits_1,
                logits_0=logits_0,
                lifted_token_ids=lifted_token_ids,
                position_mask=position_mask,
            )

            # concepts alone, non-intervened concepts at their predicted value (test-time setting)
            c_probs_pred = torch.sigmoid(c_logits)
            output_1 = self.inference.query(
                query=["next_token"],
                evidence={"concepts": torch.where(intervention_mask, 1.0, c_probs_pred)},
            )
            output_0 = self.inference.query(
                query=["next_token"],
                evidence={"concepts": torch.where(intervention_mask, 0.0, c_probs_pred)},
            )
            self.lifted_mass_effect_concept_pred_metric.update(
                logits_1=output_1.logits["next_token"],
                logits_0=output_0.logits["next_token"],
                lifted_token_ids=lifted_token_ids,
                position_mask=position_mask,
            )

            self.concept_metric.update(concept_logits=c_logits, doc_spans=doc_spans)
            self.token_metric.update(prediction=t_logits, target=t_targets)
            self.token_residual_metric.update(
                prediction=t_logits + t_logits_residual, target=t_targets
            )
            self.perplexity_metric.update(prediction=t_logits, target=t_targets)
            self.perplexity_residual_metric.update(
                prediction=t_logits + t_logits_residual, target=t_targets
            )

        return {k: v for k, v in losses.items() if v is not None}

    def diagnostics(self, decode_fn, *args, **kwargs):
        if self.bottleneck["concept_embeddings"].rank is not None:
            known_embeddings = (
                self.bottleneck["concept_embeddings"].A
                @ self.bottleneck["concept_embeddings"].B
            )
        else:
            known_embeddings = self.bottleneck["concept_embeddings"].K

        concept_weights = (
            known_embeddings @ self._head.weight.T
        )  # shape: [n_concepts, vocab_size]
        heatmap = concept_topk_heatmap(concept_weights, self.concepts.members, decode_fn)

        return {"concept_topk_heatmap": heatmap}
