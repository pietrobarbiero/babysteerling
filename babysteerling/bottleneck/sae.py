import torch
from torch import nn as nn
from torch.nn import Linear

from ..backbone.lm import LM
from ..loss import NullLoss
from ..nn.encoder import sparsify_top_k


class SAEMixin(LM):
    """Unsupervised baseline: a plain LM for the first sae_start_step steps, then the LM is frozen
    and a TopK sparse autoencoder is trained on its last-layer latent. The SAE is never in the
    prediction path, so perplexity is the LM's own; interventions edit the SAE code and keep the
    reconstruction error (see intervened_logits)."""

    def __init__(
        self,
        n_latents: int,
        sae_k: int,
        sae_start_step: int,
        sae_lr: float = 1e-3,
        sae_loss: nn.Module | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.sae_k = sae_k
        self.sae_start_step = sae_start_step
        self.sae_lr = sae_lr
        self.sae_loss = sae_loss or NullLoss()
        self.sae = nn.ModuleDict(
            {
                "encoder": Linear(self.n_embed, n_latents),
                "decoder": Linear(n_latents, self.n_embed),
            }
        )

    def latent(self, x: torch.Tensor) -> torch.Tensor:
        return self.inference.query(query=["latent"], evidence={"input": x}).value["latent"].tensor

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        pre = self.sae["encoder"](h - self.sae["decoder"].bias)  # shape: [B, T, n_latents]
        return sparsify_top_k(torch.relu(pre), self.sae_k)  # shape: [B, T, n_latents]

    def intervened_logits(self, x, latent_ids=None, value=None) -> torch.Tensor:
        """Next-token logits with SAE latents latent_ids set to value (scalar or [len(latent_ids)]):
        h' = h + W_dec (z' - z), so no override returns exactly the frozen LM's logits."""
        h = self.latent(x)  # shape: [B, T, d]
        if latent_ids is not None:
            z = self.encode(h)  # shape: [B, T, n_latents]
            z_new = z.clone()
            z_new[..., latent_ids] = torch.as_tensor(value, dtype=z.dtype, device=z.device)
            h = h + (z_new - z) @ self.sae["decoder"].weight.T  # shape: [B, T, d]
        return self.head(h)  # shape: [B, T, vocab]

    def step(self, batch: dict, step: int = 0, **kwargs) -> dict[str, torch.Tensor]:
        # LM loss (training) before sae_start_step; LM metrics/loss on every validation pass.
        losses = (
            super().step(batch, **kwargs)
            if not self.training or step < self.sae_start_step
            else {}
        )
        if step >= self.sae_start_step:
            # LM frozen: no gradient reaches it (AdamW skips grad-less params), eval-mode
            # activations so the SAE sees the same latent it's evaluated on.
            self.backbone.eval()
            with torch.no_grad():
                x, _ = self.prepare_input(batch)
                h = self.latent(x)  # shape: [B, T, d]
            h_hat = self.sae["decoder"](self.encode(h))  # shape: [B, T, d]
            losses["sae"] = self.sae_loss(prediction=h_hat, target=h)
        return {k: v for k, v in losses.items() if v is not None}
