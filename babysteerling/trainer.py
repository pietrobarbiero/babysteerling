import math
import random

import pytorch_lightning as pl
import torch
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch_concepts.nn import InferenceOutput

from . import steering
from .backbone.lm import LM, ILM, query_next_token
from .bottleneck.utils import concept_cluster
from .metric import Perplexity


class LightningLM(pl.LightningModule):
    """PyTorch Lightning wrapper for LM models (supports both Causal and Diffusion).

    Handles training steps, validation evaluation, metric logging, and LR scheduling.
    """

    def __init__(
        self,
        model: LM,
        lr: float = 6e-4,
        min_lr: float = 6e-5,
        warmup_steps: int = 2000,
        max_steps: int = 50000,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["model"])
        self.model = model

    def forward(self, *args, **kwargs) -> InferenceOutput:
        return self.model(*args, **kwargs)

    def _total_loss(self, losses: dict[str, torch.Tensor]) -> torch.Tensor:
        if not losses:
            return torch.tensor(0.0, device=self.device)
        return sum(losses.values())

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        losses = self.model.step(batch, step=self.global_step)
        total_loss = self._total_loss(losses)

        self.log(
            "train/total_loss", total_loss, on_step=True, on_epoch=True, prog_bar=True
        )
        for name, val in losses.items():
            self.log(
                f"train/{name}_loss", val, on_step=True, on_epoch=False, sync_dist=True
            )

        return total_loss

    def on_train_batch_end(self, *args, **kwargs) -> None:
        # MPS's caching allocator doesn't return freed blocks to the OS on its own; under the
        # extra express_on/off forward passes it grows footprint (and swap) for the life of the
        # process instead of plateauing. Periodic empty_cache keeps it bounded.
        if self.global_step % 50 == 0 and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        losses = self.model.step(batch, step=self.global_step)
        total_loss = self._total_loss(losses)

        self.log(
            "val/total_loss",
            total_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        for name, val in losses.items():
            self.log(
                f"val/{name}_loss", val, on_step=False, on_epoch=True, sync_dist=True
            )

    def on_validation_epoch_end(self) -> None:
        """Computes and logs accumulated epoch-level evaluation metrics (e.g., ConceptAUC)."""
        for name, metric in self.model.metrics.items():
            value = metric.compute()
            if value is None:
                continue
            if isinstance(value, dict):
                for k, v in value.items():
                    self.log(
                        f"val/{name}_{k}",
                        v,
                        on_step=False,
                        on_epoch=True,
                        prog_bar=True,
                        sync_dist=True,
                    )
            else:
                self.log(
                    f"val/{name}",
                    value,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=True,
                    sync_dist=True,
                )
            metric.reset()

    @torch.no_grad()
    def run_intervention_eval(
        self,
        dm,
        decode_fn,
        tok,
        incipits: list[str],
        n_samples: int,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 50,
        presence_threshold: float = 0.5,
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """For n_samples prompts (each a random fixed incipit from `incipits`, not drawn from the
        corpus), generates a "natural" continuation (no concept override at all -- the model's
        own unclamped belief) and then, from the SAME prompt, a "suppressed" continuation with
        one concept forced to 0 (see query_next_token's concept_override) -- kept for qualitative
        inspection (see `samples`); the quantitative score below instead contrasts that same
        concept forced to 1 vs forced to 0, both on the natural continuation's own text.

        This mirrors training's own causal_concept_effect_metric exactly: that metric only ever
        suppresses a concept already present in known_labels (see
        steering.sample_steering_target's "present in this window" filter) -- training gives the
        model zero evidence it can do the reverse (inject a concept's content into a prompt that
        has nothing to do with it). An earlier "force to 1 on a random/unrelated prompt" design
        confirmed this empirically: it produced an *inverted* effect on lifted_freq (suppressed
        samples showed MORE of the concept's tokens than "boosted" ones, on average).

        Since there's no ground truth for freely generated text, the target concept is instead
        picked from the natural continuation's own belief (_pick_present_concept): among
        concepts with >=1 lifted token (mirroring sample_steering_target's filter), one is chosen
        uniformly among those the model's own forward pass over prompt+natural judges present
        (probability > presence_threshold), falling back to the single most-likely one if none
        cross that bar.

        Also scores each variant's own perplexity (its actual fluency, under its own sampled
        text), and the chosen concept's lifted-token probability mass under the concept forced
        to 1.0 vs forced to 0.0 (see _lifted_token_prob_mass) -- unlike perplexity, this is NOT
        scored on each variant's own sampled text: both numbers are counterfactual logit-level
        scores on the SAME fixed natural_ids sequence (stored under the "natural"/"suppressed"
        row labels below purely for CSV-merge compatibility with the perplexity table -- by this
        point neither condition is actually "natural" anymore, both are forced), so the
        comparison carries zero autoregressive-sampling noise, and forcing both ends to the crisp
        1.0/0.0 known_labels uses maximizes the contrast versus leaving one side at the model's
        own unclamped belief (which could sit anywhere above presence_threshold, not necessarily
        near 1). suppressed_ids is still generated and kept for qualitative inspection in
        `samples`, just not used for this score. No-ops for models without a concept bottleneck
        (bottleneck=none): nothing to intervene on.
        """
        if not isinstance(self.model, ILM):
            return [], [], []

        model = self.model
        was_training = model.training
        model.eval()
        device = next(model.parameters()).device
        concepts = dm.concepts
        candidate_ids = [
            i for i, c in enumerate(concepts) if dm.lifted_tokens.get(c["orig_concept_id"])
        ]

        samples, perplexities, lifted_freqs = [], [], []
        for sample_idx in range(n_samples):
            prompt_ids = tok.encode(random.choice(incipits)).ids
            prompt = torch.tensor([prompt_ids], device=device).long()
            prompt_len = len(prompt_ids)

            natural_ids = model.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
            )
            concept_id = self._pick_present_concept(
                natural_ids, candidate_ids, presence_threshold
            )
            lifted_token_ids = dm.lifted_tokens.get(
                concepts[concept_id]["orig_concept_id"], []
            )

            suppressed_ids = model.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                concept_override=([concept_id], 0.0),
            )

            samples.append(
                {
                    "sample_idx": sample_idx,
                    "concept_id": concept_id,
                    "concept_label": concepts[concept_id]["label"],
                    "prompt": decode_fn(prompt[0].tolist()),
                    "natural_text": decode_fn(natural_ids),
                    "suppressed_text": decode_fn(suppressed_ids),
                }
            )
            prob_on, prob_off, _, _ = self._lifted_token_prob_mass(
                natural_ids, prompt_len, max_new_tokens, [concept_id], lifted_token_ids, device
            )
            for variant, ids, lifted_prob in (
                ("natural", natural_ids, prob_on),
                ("suppressed", suppressed_ids, prob_off),
            ):
                perplexities.append(
                    {
                        "sample_idx": sample_idx,
                        "variant": variant,
                        "perplexity": self._chunk_perplexity(
                            ids, prompt_len, max_new_tokens, device
                        ),
                    }
                )
                lifted_freqs.append(
                    {
                        "sample_idx": sample_idx,
                        "variant": variant,
                        "lifted_freq": lifted_prob,
                    }
                )

        if was_training:
            model.train()
        return samples, perplexities, lifted_freqs

    @torch.no_grad()
    def run_group_intervention_eval(
        self,
        dm,
        decode_fn,
        tok,
        incipits: list[str],
        n_samples: int,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 50,
        presence_threshold: float = 0.5,
        similarity_threshold: float = 0.6,
        max_cluster_size: int = 8,
    ) -> tuple[list[dict], list[dict]]:
        """Like run_intervention_eval, but forces a CLUSTER of semantically-related concepts (by
        concept label text embedding cosine similarity -- see dm.concept_label_embeddings,
        _concept_cluster) to 1.0 vs 0.0 together, instead of a single concept. A single
        concept's marginal causal contribution is individually tiny (causal_concept_effect's
        vocab-wide average dilutes it across 623 concepts) -- summing several
        plausibly-correlated concepts' directions should be easier to detect. Scores against the
        UNION of the whole cluster's lifted tokens, not just the anchor's: forcing several
        related concepts on while only checking the anchor's own tokens would undercount the
        real effect.

        The cluster is built with a similarity FLOOR (similarity_threshold), not a fixed count:
        a sweep confirmed that padding a fixed-k cluster out with increasingly weakly-related
        neighbors shrinks the on/off RATIO monotonically as k grows (1.48x at a single concept
        down to 1.20x at a fixed top-20), even though the absolute gap grows -- a loosely-related
        neighbor adds mostly baseline noise, not real shared signal. A similarity floor keeps
        every included concept genuinely related; max_cluster_size is only a safety cap for an
        anchor with unusually many close neighbors.

        A different, weaker claim than run_intervention_eval's single-concept result (steering
        toward a THEME, not precise single-concept attribution) -- reported separately, not
        merged with it. Also reports each variant's perplexity -- "natural" is the actually
        generated (unforced) continuation's own fluency (_chunk_perplexity, like
        run_intervention_eval); "on"/"off" are the counterfactual perplexity of that SAME
        sequence's own tokens under each forced condition (from _lifted_token_prob_mass, zero
        extra sampling), a direct fluency cost of the intervention itself.

        Returns (rows, perplexities) -- empty lists if dm.concept_label_embeddings is None (a
        dataset built before embed_concept_labels existed) or for models without a concept
        bottleneck.
        """
        is_sae = hasattr(self.model, "sae")
        if not (isinstance(self.model, ILM) or is_sae) or dm.concept_label_embeddings is None:
            return [], []

        model = self.model
        was_training = model.training
        model.eval()
        device = next(model.parameters()).device
        concepts = dm.concepts
        candidate_ids = [
            i for i, c in enumerate(concepts) if dm.lifted_tokens.get(c["orig_concept_id"])
        ]
        if is_sae:
            concept_latent, latent_max = self._sae_concept_latents(dm)

        rows, perplexities = [], []
        for sample_idx in range(n_samples):
            prompt_ids = tok.encode(random.choice(incipits)).ids
            prompt = torch.tensor([prompt_ids], device=device).long()
            prompt_len = len(prompt_ids)

            natural_ids = model.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
            )
            if is_sae:
                anchor_id = self._pick_present_concept_sae(
                    natural_ids, candidate_ids, concept_latent, latent_max, presence_threshold
                )
            else:
                anchor_id = self._pick_present_concept(
                    natural_ids, candidate_ids, presence_threshold
                )
            cluster_ids = concept_cluster(
                anchor_id, dm.concept_label_embeddings, candidate_ids,
                similarity_threshold, max_cluster_size,
            )
            lifted_token_ids = sorted(
                {
                    t
                    for cid in cluster_ids
                    for t in dm.lifted_tokens.get(concepts[cid]["orig_concept_id"], [])
                }
            )

            # SteerlingMixin/ConceptSteeringMixin: query_next_token's concept-evidence override
            # (used by _lifted_token_prob_mass below, the else branch) forces "concepts" as PGM
            # evidence, which Steerling's exact reconstruction = known + unknown + residual
            # identity cancels out regardless of value (same reason causal_concept_effect is
            # architecturally 0 for it, see SteerlingMixin.step()) -- and which, for
            # ConceptSteeringMixin, only reaches _concept_term, not the backbone latent that its
            # own intervened_logits() also injects into (see _injected_latent), so the override
            # alone understates its real intervention. Use the genuinely causal counterpart
            # instead: inject the cluster's own learned direction into the hidden state itself
            # (steering.steered, same mechanism as training-time steering), forced to 1 (+gamma)
            # and to 0 (-gamma) symmetrically -- same "on"/"off" variant names as the else
            # branch, just computed differently for these models.
            if is_sae:
                # SAE baseline: force each cluster concept's best-correlated latent to its max
                # observed activation (on) or 0 (off).
                latent_ids = sorted({concept_latent[c] for c in cluster_ids})
                prob_on, prob_off, ppl_on, ppl_off = self._lifted_token_prob_mass(
                    natural_ids, prompt_len, max_new_tokens, latent_ids, lifted_token_ids,
                    device, on_value=latent_max[latent_ids],
                )
            elif hasattr(model, "intervened_logits"):
                # ConceptSteeringMixin only: it already implements the correct intervention
                # itself (inject the cluster's direction into the latent AND hold every
                # non-intervened concept at its NATURAL -- unperturbed-latent -- predicted value,
                # only forcing the targeted cluster's concepts). Going through the generic
                # inj_layer/direction/gamma path below instead (as this used to) re-derives
                # ALL concepts from the INJECTED latent via the plain PGM query, with nothing
                # holding the rest at their natural values -- confirmed by direct smoke test that
                # this lets the injection spuriously saturate unrelated concepts (an
                # activation pattern never seen in training), feeding concept_head a wild,
                # out-of-distribution combination and producing catastrophic (sometimes literally
                # infinite) perplexity for "off" specifically. Reusing intervened_logits() instead
                # fixes this: same smoke test drops off's mean NLL from ~92 to ~12, matching
                # "on"'s scale, with zero catastrophic samples instead of 18/24.
                prob_on, prob_off, ppl_on, ppl_off = self._lifted_token_prob_mass_via_intervened_logits(
                    natural_ids, prompt_len, max_new_tokens, cluster_ids, lifted_token_ids, device,
                )
            elif hasattr(model, "inj_layer") and "known_embeddings" in model.bottleneck:
                known_embeddings_module = model.bottleneck["known_embeddings"]
                table = (
                    known_embeddings_module.K
                    if known_embeddings_module.rank is None
                    else known_embeddings_module.A @ known_embeddings_module.B
                )
                direction = F.normalize(table[cluster_ids].sum(dim=0), dim=0)
                gamma = steering.calibrate_gamma(direction, model._head, model.tau)
                prob_on, prob_off, ppl_on, ppl_off = self._lifted_token_prob_mass_injected(
                    natural_ids, prompt_len, max_new_tokens, direction, gamma,
                    lifted_token_ids, device,
                )
            else:
                prob_on, prob_off, ppl_on, ppl_off = self._lifted_token_prob_mass(
                    natural_ids, prompt_len, max_new_tokens, cluster_ids, lifted_token_ids, device
                )
            for variant, lifted_prob in (("on", prob_on), ("off", prob_off)):
                rows.append(
                    {
                        "sample_idx": sample_idx,
                        "anchor_concept_id": anchor_id,
                        "anchor_concept_label": concepts[anchor_id]["label"],
                        "cluster_labels": [concepts[c]["label"] for c in cluster_ids],
                        "variant": variant,
                        "lifted_freq": lifted_prob,
                    }
                )
            perplexities.append(
                {
                    "sample_idx": sample_idx,
                    "variant": "natural",
                    "perplexity": self._chunk_perplexity(
                        natural_ids, prompt_len, max_new_tokens, device
                    ),
                }
            )
            for variant, ppl in (("on", ppl_on), ("off", ppl_off)):
                perplexities.append(
                    {"sample_idx": sample_idx, "variant": variant, "perplexity": ppl}
                )

        if was_training:
            model.train()
        return rows, perplexities

    @torch.no_grad()
    def _sae_concept_latents(self, dm, n_batches: int = 20) -> tuple[list[int], torch.Tensor]:
        """SAE baseline, labels used only post hoc: for each concept, the SAE latent whose
        per-position activation has the highest Pearson correlation with known_labels over
        n_batches validation batches. Also returns each latent's max observed activation."""
        device = next(self.model.parameters()).device
        sums = None
        for i, batch in enumerate(dm.val_dataloader()):
            if i >= n_batches:
                break
            x = self.model.tokens_to_embedding(batch["input_ids"].to(device))
            z = self.model.encode(self.model.latent(x)).flatten(0, 1)  # shape: [B*T, n_latents]
            y = batch["known_labels"].to(device).float().flatten(0, 1)  # shape: [B*T, C]
            stats = [z.sum(0), (z**2).sum(0), y.sum(0), (y**2).sum(0), z.T @ y, z.max(0).values]
            if sums is None:
                sums, n = stats, 0
            else:
                sums = [a + b for a, b in zip(sums[:5], stats[:5])] + [
                    torch.maximum(sums[5], stats[5])
                ]
            n += z.shape[0]
        sz, szz, sy, syy, szy, zmax = sums
        cov = szy / n - (sz / n)[:, None] * (sy / n)[None, :]  # shape: [n_latents, C]
        std_z = (szz / n - (sz / n) ** 2).clamp_min(1e-12).sqrt()  # shape: [n_latents]
        std_y = (syy / n - (sy / n) ** 2).clamp_min(1e-12).sqrt()  # shape: [C]
        corr = cov / (std_z[:, None] * std_y[None, :])  # shape: [n_latents, C]
        return corr.argmax(dim=0).tolist(), zmax

    @torch.no_grad()
    def _pick_present_concept_sae(
        self, ids, candidate_ids, concept_latent, latent_max, presence_threshold
    ) -> int:
        """_pick_present_concept's SAE counterpart: a concept is "present" if its latent's peak
        activation over `ids`, relative to that latent's max observed activation, exceeds
        presence_threshold."""
        device = next(self.model.parameters()).device
        x = self.model.tokens_to_embedding(torch.tensor([ids], device=device).long())
        z = self.model.encode(self.model.latent(x))[0].max(dim=0).values  # shape: [n_latents]
        latents = torch.tensor([concept_latent[c] for c in candidate_ids], device=device)
        score = z[latents] / latent_max[latents].clamp_min(1e-12)
        present = [candidate_ids[i] for i in range(len(candidate_ids)) if score[i] > presence_threshold]
        if present:
            return random.choice(present)
        return candidate_ids[score.argmax().item()]

    def _pick_present_concept(
        self, ids: list[int], candidate_ids: list[int], presence_threshold: float
    ) -> int:
        """Which concept to suppress next (see run_intervention_eval): among candidate_ids
        (already filtered to >=1 lifted token), the model's own forward pass over `ids` (prompt
        + natural continuation) judges present -- uniformly chosen among those above
        presence_threshold, or the single most-likely candidate if none cross it. Mirrors
        sample_steering_target's "present in this window" filter, using the model's belief in
        place of ground-truth known_labels (there is none for freely generated text).
        """
        device = next(self.model.parameters()).device
        x = self.model.tokens_to_embedding(torch.tensor([ids], device=device).long())
        out = self.model.inference.query(query=["concepts"], evidence={"input": x})
        c_logits = out.logits["concepts"].tensor  # [1, L, n_concepts]
        if self.model.concept_logits_are_temporally_aggregated:
            p_any = torch.sigmoid(c_logits[:, -1, :])
        else:
            concept_loss = getattr(self.model.concept_loss, "module", self.model.concept_loss)
            block_len = concept_loss.block_len
            log_p_nones = [
                -F.softplus(c_logits[:, i : i + block_len, :]).sum(dim=1)
                for i in range(0, c_logits.shape[1], block_len)
            ]
            log_p_none = torch.stack(log_p_nones).mean(dim=0)  # [1, n_concepts]
            p_any = -torch.expm1(log_p_none.clamp(max=-1e-7))
        p_any = p_any[0]  # [n_concepts]
        candidates = torch.tensor(candidate_ids, device=p_any.device)
        probs = p_any[candidates]
        present = [candidate_ids[i] for i in range(len(candidate_ids)) if probs[i] > presence_threshold]
        if present:
            return random.choice(present)
        return candidate_ids[probs.argmax().item()]

    def _chunk_perplexity(
        self, full_ids: list[int], prompt_len: int, max_new_tokens: int, device
    ) -> float:
        """Perplexity of a generated continuation under the model's own plain (non-intervened)
        forward pass -- a fluency proxy comparable across baseline and intervened chunks, scored
        the same way regardless of backbone/bottleneck.

        Right-pads to block_size before the forward pass: BlockCausalDLM's attention mask is a
        fixed [block_size, block_size] tensor, so (unlike ALM) it can't take a shorter input
        as-is. The padding can't affect any position we actually score, since it sits strictly
        after them and both backbones' attention is causal/block-causal (never looks forward).
        """
        ids = torch.tensor(full_ids, device=device).unsqueeze(0)  # [1, L]
        block_size = self.model.block_size
        padded = ids[:, :block_size]
        if padded.shape[1] < block_size:
            pad = ids.new_zeros(1, block_size - padded.shape[1])
            padded = torch.cat([padded, pad], dim=1)
        x = self.model.tokens_to_embedding(padded)
        query_name = self.model.generation_query
        out = self.model.inference.query(query=[query_name], evidence={"input": x})
        logits = out.logits[query_name]  # [1, block_size, vocab]
        end = min(ids.shape[1], prompt_len + max_new_tokens)
        ppl_metric = Perplexity()
        ppl_metric.update(
            prediction=logits[:, prompt_len - 1 : end - 1, :], target=ids[:, prompt_len:end]
        )
        return ppl_metric.compute()

    def _lifted_token_prob_mass(
        self,
        ids: list[int],
        prompt_len: int,
        max_new_tokens: int,
        concept_ids: list[int],
        lifted_token_ids: list[int],
        device,
        on_value=1.0,
    ) -> tuple[float, float, float, float]:
        """Counterfactual probability mass concept_ids' lifted tokens (Section 4.4's lift
        metric; for a multi-concept group, the UNION of every concept's own lifted tokens -- see
        run_group_intervention_eval) receive at each position of the FIXED `ids` sequence (the
        natural continuation), under two concept conditions -- all of concept_ids forced to 1.0
        and forced to 0.0, both via query_next_token's concept_override -- scored with two
        teacher-forced forward passes instead of two independently-sampled generations (see
        run_intervention_eval). Forcing the crisp 1.0/0.0 known_labels uses, rather than
        contrasting against wherever the model's own unclamped belief naturally sits (which, for
        a concept merely judged "present" by _pick_present_concept, could be anywhere above
        presence_threshold, not necessarily close to 1), maximizes the contrast between the two
        conditions while staying in the same crisp-binary regime
        known_labels/causal_concept_effect_metric trained on. Mirrors
        causal_concept_effect_metric's own fixed-text counterfactual design, with zero
        autoregressive-sampling noise between the two numbers.

        The same two forward passes also give each condition's perplexity on `ids`' own actual
        tokens for free -- the fluency cost of forcing that condition on text that wasn't
        actually generated under it, directly comparable to the sequence's natural (unforced)
        perplexity (see run_group_intervention_eval's "natural" variant).

        Returns (prob_on, prob_off, perplexity_on, perplexity_off); prob_on/off are 0.0 if
        lifted_token_ids is empty (nothing to score), perplexity is always computed regardless.

        Shares _chunk_perplexity's block_size right-pad (see its docstring for why the padding
        can't affect any position actually scored).
        """
        ids_t = torch.tensor(ids, device=device).unsqueeze(0)  # [1, L]
        block_size = self.model.block_size
        padded = ids_t[:, :block_size]
        if padded.shape[1] < block_size:
            pad = ids_t.new_zeros(1, block_size - padded.shape[1])
            padded = torch.cat([padded, pad], dim=1)
        x = self.model.tokens_to_embedding(padded)
        query_name = self.model.generation_query
        end = min(ids_t.shape[1], prompt_len + max_new_tokens)
        lifted = torch.tensor(lifted_token_ids, device=device) if lifted_token_ids else None

        def score(concept_override):
            if hasattr(self.model, "intervened_logits"):  # SAE latent ids / CSM concept ids
                logits = self.model.intervened_logits(x, *concept_override)
            else:
                out = query_next_token(self.model.inference, x, query_name, concept_override)
                logits = out.logits[query_name]
            logits = logits[:, prompt_len - 1 : end - 1, :]
            lifted_prob = 0.0
            if lifted is not None:
                probs = F.softmax(logits, dim=-1)
                lifted_prob = probs[..., lifted].sum(dim=-1).mean().item()
            ppl_metric = Perplexity()
            ppl_metric.update(prediction=logits, target=ids_t[:, prompt_len:end])
            return lifted_prob, ppl_metric.compute()

        prob_on, ppl_on = score((concept_ids, on_value))
        prob_off, ppl_off = score((concept_ids, 0.0))
        return prob_on, prob_off, ppl_on, ppl_off

    def _lifted_token_prob_mass_injected(
        self,
        ids: list[int],
        prompt_len: int,
        max_new_tokens: int,
        direction: torch.Tensor,
        gamma: float,
        lifted_token_ids: list[int],
        device,
    ) -> tuple[float, float, float, float]:
        """Like _lifted_token_prob_mass, but each condition is a real embedding-direction
        injection into every backbone block from inj_layer onward (steering.steered) instead
        of query_next_token's concept-evidence override -- see run_group_intervention_eval's
        call site for why that override is a no-op for SteerlingMixin specifically. Forced-to-1
        = +gamma*direction, forced-to-0 = -gamma*direction, the injection's natural symmetric
        counterpart (matching AddDirectionStrategy's x -> x + gamma*direction). Only called for
        models exposing inj_layer/tau (SteerlingMixin).

        Returns (prob_on, prob_off, ppl_on, ppl_off), same shape as _lifted_token_prob_mass.
        """
        ids_t = torch.tensor(ids, device=device).unsqueeze(0)  # [1, L]
        block_size = self.model.block_size
        padded = ids_t[:, :block_size]
        if padded.shape[1] < block_size:
            pad = ids_t.new_zeros(1, block_size - padded.shape[1])
            padded = torch.cat([padded, pad], dim=1)
        query_name = self.model.generation_query
        end = min(ids_t.shape[1], prompt_len + max_new_tokens)
        lifted = torch.tensor(lifted_token_ids, device=device) if lifted_token_ids else None

        def score(signed_gamma):
            x = self.model.tokens_to_embedding(padded)
            with steering.steered(self.model, direction, signed_gamma, self.model.inj_layer):
                out = self.model.inference.query(query=[query_name], evidence={"input": x})
            logits = out.logits[query_name][:, prompt_len - 1 : end - 1, :]
            lifted_prob = 0.0
            if lifted is not None:
                probs = F.softmax(logits, dim=-1)
                lifted_prob = probs[..., lifted].sum(dim=-1).mean().item()
            ppl_metric = Perplexity()
            ppl_metric.update(prediction=logits, target=ids_t[:, prompt_len:end])
            return lifted_prob, ppl_metric.compute()

        prob_on, ppl_on = score(gamma)
        prob_off, ppl_off = score(-gamma)
        return prob_on, prob_off, ppl_on, ppl_off

    def _lifted_token_prob_mass_via_intervened_logits(
        self,
        ids: list[int],
        prompt_len: int,
        max_new_tokens: int,
        concept_ids: list[int],
        lifted_token_ids: list[int],
        device,
    ) -> tuple[float, float, float, float]:
        """Like _lifted_token_prob_mass_injected, but delegates to the model's own
        intervened_logits(x, concept_ids, value) (ConceptSteeringMixin only) instead of
        reimplementing injection generically -- see run_group_intervention_eval's call site for
        why that matters: intervened_logits() holds every non-intervened concept at its natural
        (unperturbed-latent) predicted value, only forcing the targeted cluster, which the
        generic path doesn't do.

        Returns (prob_on, prob_off, ppl_on, ppl_off), same shape as _lifted_token_prob_mass.
        """
        ids_t = torch.tensor(ids, device=device).unsqueeze(0)  # [1, L]
        block_size = self.model.block_size
        padded = ids_t[:, :block_size]
        if padded.shape[1] < block_size:
            pad = ids_t.new_zeros(1, block_size - padded.shape[1])
            padded = torch.cat([padded, pad], dim=1)
        end = min(ids_t.shape[1], prompt_len + max_new_tokens)
        lifted = torch.tensor(lifted_token_ids, device=device) if lifted_token_ids else None

        def score(value):
            x = self.model.tokens_to_embedding(padded)
            logits = self.model.intervened_logits(x, concept_ids=concept_ids, value=value)
            logits = logits[:, prompt_len - 1 : end - 1, :]
            lifted_prob = 0.0
            if lifted is not None:
                probs = F.softmax(logits, dim=-1)
                lifted_prob = probs[..., lifted].sum(dim=-1).mean().item()
            ppl_metric = Perplexity()
            ppl_metric.update(prediction=logits, target=ids_t[:, prompt_len:end])
            return lifted_prob, ppl_metric.compute()

        prob_on, ppl_on = score(1.0)
        prob_off, ppl_off = score(0.0)
        return prob_on, prob_off, ppl_on, ppl_off

    def configure_optimizers(self):
        # Separate parameters that decay vs weight decay exclusions (biases, layernorms, 1D terms)
        decay_params = []
        nodecay_params = []

        sae_params = []
        concept_params = []  # concept predictor, own lr if the model sets concept_lr
        concept_lr = getattr(self.model, "concept_lr", None)
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("sae."):
                sae_params.append(param)
                continue
            if concept_lr and name.startswith("_bottleneck.concepts."):
                concept_params.append(param)
                continue

            # Exclude 1D tensors (biases, layernorms) and specific embedding parameters from decay
            if param.ndim < 2 or any(
                nd_name in name.lower()
                for nd_name in ["bias", "norm", "ln_", "embedding"]
            ):
                nodecay_params.append(param)
            else:
                decay_params.append(param)

        optim_groups = [
            {
                "params": decay_params,
                "weight_decay": self.hparams.weight_decay,
            },
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        if sae_params:
            # SAE trains only for the last steps of the run: own constant lr, not the cosine tail.
            optim_groups.append(
                {"params": sae_params, "weight_decay": 0.0, "lr": self.model.sae_lr}
            )

        if concept_params:
            optim_groups.append(
                {"params": concept_params, "weight_decay": self.hparams.weight_decay, "lr": concept_lr}
            )

        optimizer = AdamW(optim_groups, lr=self.hparams.lr, betas=self.hparams.betas)

        # Cosine learning rate scheduler with linear warmup
        def lr_lambda(current_step: int) -> float:
            if current_step < self.hparams.warmup_steps:
                return float(current_step + 1) / float(
                    max(1, self.hparams.warmup_steps)
                )

            progress = float(current_step - self.hparams.warmup_steps) / float(
                max(1, self.hparams.max_steps - self.hparams.warmup_steps)
            )
            # Clamp progress to 1.0 to ensure decay stays at min_lr after max_steps
            progress = min(1.0, max(0.0, progress))

            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            min_ratio = self.hparams.min_lr / self.hparams.lr
            return min_ratio + (1.0 - min_ratio) * factor

        lr_lambdas = (
            [lr_lambda, lr_lambda]
            + ([lambda _: 1.0] if sae_params else [])
            + ([lr_lambda] if concept_params else [])
        )
        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambdas)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",  # Step per batch iteration
                "frequency": 1,
            },
        }
