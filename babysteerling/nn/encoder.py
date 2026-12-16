import math
from typing import Callable

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.nn import Module

from torch_concepts.nn import BaseConceptLayer


def sparsify_top_k(activations, k):
    """Zeros out every activation except the top-k per token. Off by default.

    Forces each token to explain itself with a few active concepts instead of a dense mixture,
    closer to how a person would describe a piece of text.
    """
    if k is None or k >= activations.shape[-1]:
        return activations
    top_vals, top_idx = torch.topk(
        activations, k, dim=-1
    )  # shape: [..., n] -> [..., k] (values and their indices)
    sparse = torch.zeros_like(activations)
    sparse.scatter_(
        -1, top_idx, top_vals
    )  # write the top-k values back into their original positions, rest stay 0
    return sparse


class SparseEmbeddingToConcept(BaseConceptLayer):
    """Predicts concept activations alpha from input token embeddings."""

    def __init__(self, in_embeddings, out_concepts, top_k=None, logit_clamp=15.0):
        super().__init__(
            out_concepts=out_concepts,
            in_concepts=None,
            in_embeddings=in_embeddings,
        )
        m = self.out_concepts_shape
        d = self.in_embeddings_shape
        self.predictor = nn.Linear(d, m)
        nn.init.normal_(self.predictor.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.predictor.bias)
        self.logit_clamp = logit_clamp
        self.top_k = top_k

    def activation(self, embeddings):
        logits = self.predictor(embeddings)
        if self.logit_clamp is not None:
            logits = logits.clamp(-self.logit_clamp, self.logit_clamp)
        # Return raw logits, not probabilities: the inference engine's Bernoulli CPD
        # applies the sigmoid itself when turning these logits into a concept value.
        return sparsify_top_k(logits, self.top_k)

    def forward(self, embeddings):
        return self.activation(embeddings)


class CausalEMA(nn.Module):
    """Causal exponential moving average over the time dimension: c_state[t] = beta*c_state[t-1]
    + (1-beta)*c[t]. A slowly-drifting smoothed version of per-token logits -- not a hard
    per-window average, so there's no explicit boundary: the state has inertia (new evidence
    has to accumulate over several tokens to move it) but does eventually follow sustained new
    content, giving "stable for a while, then drifts" without segmenting the sequence.

    beta is a per-channel (per-concept) LEARNABLE parameter (sigmoid(raw_beta) in (0,1)), so the
    model can decide which concepts should shift quickly vs. hold steady.

    Implemented as a depthwise causal 1D convolution whose kernel is rebuilt each forward from
    the current beta (can't be a fixed buffer, since beta is learnable): kernel[k] = (1-beta) *
    beta^k for k=0..K-1 (k=0 = most recent position), truncated at kernel_size steps and
    renormalized to sum to 1 -- without renormalizing, a beta that drifts close to 1 during
    training would have most of its true (infinite-kernel) mass beyond the truncation, silently
    shrinking that channel's output.
    """

    def __init__(self, n_channels: int, init_beta: float = 0.9, kernel_size: int = 48):
        super().__init__()
        self.n_channels = n_channels
        self.kernel_size = kernel_size
        init_logit = math.log(init_beta / (1 - init_beta))  # sigmoid(init_logit) == init_beta
        self.raw_beta = nn.Parameter(torch.full((n_channels,), init_logit))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C] per-token logits -> [B, T, C] smoothed logits
        B, T, C = x.shape
        beta = torch.sigmoid(self.raw_beta)  # [C], in (0, 1)
        K = min(self.kernel_size, T)

        exponents = torch.arange(K, device=x.device, dtype=x.dtype)  # [K]
        kernel = (1 - beta).unsqueeze(1) * beta.unsqueeze(1) ** exponents.unsqueeze(0)  # [C, K]
        kernel = kernel / kernel.sum(dim=-1, keepdim=True)  # compensate truncated tail mass

        # conv1d cross-correlates (no flip); causal left-padding plus this index reversal makes
        # weight[j] land on x[t-(K-1-j)], i.e. kernel's k=0 (highest weight) multiplies x[t].
        weight = kernel.flip(-1).unsqueeze(1)  # [C, 1, K]

        x_t = x.transpose(1, 2)  # [B, C, T]
        x_padded = F.pad(x_t, (K - 1, 0))
        smoothed = F.conv1d(x_padded, weight, groups=C)  # [B, C, T]
        return smoothed.transpose(1, 2)  # [B, T, C]


class BlockMeanPoolToConcept(nn.Module):
    """Predicts concept logits once per fixed-size causal block (mean-pooled over the block's
    own latent), then shifts by exactly one block before broadcasting back to per-token shape:
    block i's prediction only ever reaches block i+1's tokens.

    The shift isn't a style choice -- it's forced by causality. At generation time, block i's own
    latent isn't fully formed until every token in it has been sampled, so the only pooled block
    available to inform block i's own tokens is block i-1's (see ConceptBlockResidualMixin).
    """

    def __init__(self, in_embeddings: int, out_concepts: int, block_len: int):
        super().__init__()
        self.block_len = block_len
        self.linear = nn.Linear(in_embeddings, out_concepts)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        B, T, E = latent.shape
        if T % self.block_len != 0:
            raise ValueError(
                f"sequence length {T} must be divisible by block_len {self.block_len}"
            )
        nb = T // self.block_len
        pooled = latent.view(B, nb, self.block_len, E).mean(dim=2)  # shape: [B, nb, E]
        block_logits = self.linear(pooled)  # shape: [B, nb, C]

        shifted = torch.zeros_like(block_logits)
        shifted[:, 1:] = block_logits[:, :-1]  # block 0 has no prior block -> zeros
        return shifted.repeat_interleave(self.block_len, dim=1)  # shape: [B, T, C]


class ConceptToLowRankEmbeddings(Module):
    """Embeds concept activations alpha back into token embedding space."""

    def __init__(self, in_concepts, out_embeddings, rank=None):
        super().__init__()
        m = in_concepts
        d = out_embeddings
        self.rank = rank
        if rank is None:
            self.K = nn.Parameter(torch.randn(m, d) * 0.02)
        else:
            self.A = nn.Parameter(torch.randn(m, rank) * 0.02)
            self.B = nn.Parameter(torch.randn(rank, d) * 0.02)

    def embed(self, u):
        if self.rank is None:
            return u @ self.K
        return (u @ self.A) @ self.B

    def forward(self, alpha):
        return self.embed(alpha)

    def ground_truth_embedding(self, known_labels):
        if self.rank is None:
            return known_labels.float() @ self.K
        return (known_labels.float() @ self.A) @ self.B


class ResidualModule(nn.Module):
    """epsilon = h - k - u: whatever the two concept heads don't reconstruct.

    Dropout on epsilon discourages the model from routing information through this
    uninterpretable channel just because it's easier than using a concept. It only bites when the
    whole residual is gone, since h_bar is then k + u and those two have to carry the
    sequence on their own. Per-element dropout doesn't achieve that: it zeroes 10% of individual
    numbers and rescales the rest by 1/(1-p), so h_bar stays close to h on every sequence. Dropping
    the residual for 10% of *sequences* instead, all or nothing.
    """

    def __init__(self, p_epsilon=0.1):
        super().__init__()
        self.p_epsilon = p_epsilon

    def forward(self, epsilon):
        # epsilon = h - k - u  # shape: [B, T, d], same shape as h
        if self.training and self.p_epsilon > 0:
            keep = (
                torch.rand(epsilon.shape[0], 1, 1, device=epsilon.device)
                >= self.p_epsilon
            ).to(
                epsilon.dtype
            )  # shape: [B, 1, 1], one draw per sequence
            epsilon = epsilon * keep
        return epsilon


class CallableModule(Module):
    def __init__(self, func: Callable):
        super().__init__()
        self.func = func

    def forward(self, input):
        output = self.func(input)
        return output
