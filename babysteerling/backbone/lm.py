from abc import abstractmethod, ABC

import torch
import torch.nn as nn
from torch.nn import Identity
from torch_concepts import EmbeddingVariable
from torch_concepts.distributions import Delta
from torch_concepts.nn import ParametricCPD

from ..nn.backbone import TransformerModel, TokensToEmbeddings


def query_next_token(
    inference,
    x: torch.Tensor,
    query_name: str = "next_token",
    concept_override: tuple[list[int], float] | None = None,
):
    """Runs the query_name query given backbone input x -- shared by every generate() loop
    (ALM, BlockCausalDLM). query_name is which PGM node to read the output from (see
    LM.generation_query -- every model uses plain "next_token" except ConceptResidualMixin,
    whose real/full prediction is "next_token_residual").

    concept_override, if given, is (concept_ids, value): the model's own "concepts" prediction is
    computed fresh from "input" (identical to the unclamped path below) and then patched at those
    indices to the given value, before being fed back in as "concepts" evidence for query_name.
    Every other concept keeps tracking its own naturally-evolving per-step prediction instead of
    being frozen to an externally-constructed vector -- training never clamps anything but the
    single concept flagged by random_intervention_ids (known_labels, with exactly that one index
    overridden; see ConceptResidualMixin.step()'s intervened_labels_1/0 and
    LightningLM.run_intervention_eval), so letting every other dimension evolve naturally is what
    stays in-distribution here. concept_ids is usually a single-element list (one concept); a
    multi-element list sums several concepts' forced probabilities for a group/cluster
    intervention (see LightningLM.run_group_intervention_eval) -- unlike the single-concept case,
    that combination has no training precedent of its own, each index individually does.
    """
    if concept_override is None:
        return inference.query(query=[query_name], evidence={"input": x})
    concept_ids, value = concept_override
    concepts_out = inference.query(query=["concepts"], evidence={"input": x})
    c_probs = torch.sigmoid(concepts_out.logits["concepts"].tensor).clone()
    c_probs[..., concept_ids] = value
    return inference.query(
        query=[query_name], evidence={"input": x, "concepts": c_probs}
    )


class LM(nn.Module, ABC):
    """Language model interface."""

    #: PGM node generate() reads its output from -- "next_token" for every model except
    #: ConceptResidualMixin, which overrides this to "next_token_residual" (its real/full
    #: prediction; plain "next_token" there is only the concept-only ablation head).
    generation_query: str = "next_token"

    #: Whether "concepts" logits already aggregate evidence over time (e.g.
    #: ConceptSmoothedResidualMixin's CausalEMA) rather than being an independent per-token
    #: reading. LightningLM._pick_present_concept uses this to decide whether an additional
    #: soft-OR aggregation over the sequence is needed, or would double-count evidence the model
    #: already folded in.
    concept_logits_are_temporally_aggregated: bool = False

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_embed: int,
        num_heads: int,
        num_kv_heads: int,
        n_layers: int,
        dropout: float,
        attn_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_embed = n_embed
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.n_layers = n_layers
        self.dropout = dropout

        self.tokens_to_embedding = TokensToEmbeddings(vocab_size, n_embed, block_size)
        self.backbone = TransformerModel(
            n_embed, block_size, num_heads, n_layers, dropout, num_kv_heads, attn_mask
        )

        self.input_var = EmbeddingVariable("input", distribution=Delta, size=n_embed)
        self.latent_var = EmbeddingVariable("latent", distribution=Delta, size=n_embed)

        self.input_cpd = ParametricCPD(
            self.input_var, parametrization=Identity(), parents=[]
        )
        self.latent_cpd = ParametricCPD(
            self.latent_var, parametrization=self.backbone, parents=[self.input_var]
        )

    @property
    @abstractmethod
    def head(self) -> nn.Module:
        """Subclasses must return an nn.Module."""
        pass

    @abstractmethod
    def step(self, batch: dict, **kwargs) -> dict[str, torch.Tensor]:
        """Runs the model on a batch and returns a dict of named, already-weighted loss values
        (whichever of this model's `*_loss` attributes are configured -- see e.g. ALM/
        ConceptBottleneckMixin). Sum the dict for the total loss; each entry doubles as the
        per-term value to log."""
        raise NotImplementedError

    @abstractmethod
    def generate(self, *args, **kwargs):
        """Generate a sequence of tokens from the model."""
        raise NotImplementedError

    @property
    def metrics(self) -> dict:
        """Named stateful eval metrics (this model's `*_metric` attributes) -- for the trainer's
        epoch-end compute()/reset() loop. Subclasses override to include their own."""
        return {}

    def diagnostics(self, *args, **kwargs) -> dict:
        """Optional post-training checks a subclass can expose (e.g. concept activation
        stats, steering sanity checks). DiagnosticsLogger calls this and logs whatever it
        returns; no-op by default so models that don't define one aren't affected.
        """
        return {}


class ILM(LM, ABC):
    """Interface for interpretable language models (ILMs)."""

    @property
    @abstractmethod
    def bottleneck(self) -> nn.ModuleDict:
        """Subclasses must return an nn.ModuleDict that implements the bottleneck."""
        pass


class DLM(LM, ABC):
    """Interface for diffusion language models."""

    @property
    @abstractmethod
    def attn_mask(self) -> torch.Tensor | None:
        """Subclasses must return an attention mask Tensor or None."""
        pass
