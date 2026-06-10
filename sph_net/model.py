"""SPH-Net architecture (paper Sec. III).

Two principal components (Fig. 1):

  1. Trend Recognition Feature Extractor (ViT-based)
       - Segment the N-step window into `p` patches            (Eq. 1)
       - Linear high-dimensional projection of each patch      (Eq. 2)
       - Add learnable positional encoding                     (Eq. 3-4)
       - ViT transformer encoder -> H_ViT

  2. Deep Time-Series Predictor (Transformer encoder)
       - Multi-head self-attention                             (Eq. 5-7)
       - LayerNorm + FFN + residual connections                (Eq. 8-10)
       - Fully connected output head -> y_hat                  (Eq. 11)
"""
import math

import torch
import torch.nn as nn

from config import Config


class PatchEmbedding(nn.Module):
    """Segment the (window x features) input into `n_patches` patches and project
    each to `embed_dim` (Eq. 1-2).

    The window is treated like an image strip: it is split along the time axis
    into equal-length patches, each patch flattened across (patch_len * features)
    and linearly embedded.
    """

    def __init__(self, window: int, n_features: int, n_patches: int, embed_dim: int):
        super().__init__()
        if window % n_patches != 0:
            raise ValueError(
                f"window ({window}) must be divisible by n_patches ({n_patches})."
            )
        self.n_patches = n_patches
        self.patch_len = window // n_patches
        self.patch_dim = self.patch_len * n_features
        # W_E and b_E in Eq. 2
        self.proj = nn.Linear(self.patch_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, window, F) -> (B, n_patches, patch_len * F)
        b, t, f = x.shape
        x = x.reshape(b, self.n_patches, self.patch_len * f)
        return self.proj(x)  # (B, n_patches, embed_dim)


class LearnablePositionalEncoding(nn.Module):
    """Learnable positional encoding added to patch embeddings (Eq. 3-4)."""

    def __init__(self, n_positions: int, dim: int):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, n_positions, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos[:, : x.size(1)]


class TransformerEncoderStack(nn.Module):
    """A stack of pre-norm Transformer encoder layers implementing
    MHSA -> LayerNorm -> FFN -> LayerNorm with residuals (Eq. 5-10).
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_dim: int,
        depth: int,
        dropout: float,
    ):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # pre-norm for training stability
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class SPHNet(nn.Module):
    """The full SPH-Net model: ViT feature extractor + Transformer predictor."""

    def __init__(self, cfg: Config, n_features: int):
        super().__init__()
        self.cfg = cfg

        # ---- 1. Trend Recognition Feature Extractor (ViT) ----
        self.patch_embed = PatchEmbedding(
            window=cfg.window,
            n_features=n_features,
            n_patches=cfg.n_patches,
            embed_dim=cfg.embed_dim,
        )
        self.pos_enc = LearnablePositionalEncoding(cfg.n_patches, cfg.embed_dim)
        self.embed_dropout = nn.Dropout(cfg.dropout)
        self.vit = TransformerEncoderStack(
            dim=cfg.embed_dim,
            n_heads=cfg.n_heads,
            ffn_dim=cfg.ffn_dim,
            depth=cfg.vit_layers,
            dropout=cfg.dropout,
        )

        # Project ViT features into the predictor's hidden space if dims differ.
        self.bridge = (
            nn.Identity()
            if cfg.embed_dim == cfg.d_model
            else nn.Linear(cfg.embed_dim, cfg.d_model)
        )

        # ---- 2. Deep Time-Series Predictor (Transformer encoder) ----
        self.predictor = TransformerEncoderStack(
            dim=cfg.d_model,
            n_heads=cfg.n_heads,
            ffn_dim=cfg.ffn_dim,
            depth=cfg.pred_layers,
            dropout=cfg.dropout,
        )

        self.norm = nn.LayerNorm(cfg.d_model)
        # Fully connected output head (Eq. 11): W_y * H_T + b_y -> scalar price.
        self.head = nn.Linear(cfg.d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, window, F)
        z = self.patch_embed(x)            # (B, P, embed_dim)   Eq. 1-2
        z = self.pos_enc(z)                # + positional enc    Eq. 3-4
        z = self.embed_dropout(z)
        h_vit = self.vit(z)                # ViT features H_ViT

        h = self.bridge(h_vit)
        h = self.predictor(h)              # Eq. 5-10
        h = self.norm(h)

        # Mean-pool over patch tokens, then the FC head (Eq. 11).
        h = h.mean(dim=1)                  # (B, d_model)
        y = self.head(h).squeeze(-1)       # (B,)
        return y


def build_model(cfg: Config, n_features: int) -> SPHNet:
    return SPHNet(cfg, n_features)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
