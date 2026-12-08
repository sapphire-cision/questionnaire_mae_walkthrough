"""A compact masked autoencoder over item-response tokens.

Token embedding for a visible response:
    item_embedding(item) + value_encoding(value) + time_encoding(days) + visit_embedding(visit)

Query embedding for a hidden response (what the decoder is asked to fill in):
    item_embedding(item) + time_encoding(days) + visit_embedding(visit) + query_token

The encoder reads the visible tokens and nothing else: hidden tokens are excluded as attention keys
and their values are zeroed before embedding, so a target can never reach the encoder. The decoder sees the
encoder outputs at visible positions and query embeddings at hidden positions, and a linear head
turns each position into one score on a shared latent scale. Per-item ordered cutpoints convert that
score into probabilities over the item's own response levels (a cumulative-logit model), so a 4-level
item and an 11-level item share one head without pretending they have the same scale.

There is no positional encoding over token order: within a visit, responses form a set. Time and
visit index are the only order the model is told about.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from qmae.batching import Batch
from qmae.settings import ModelSettings


class OrdinalValueEncoding(nn.Module):
    """Value in [0, 1] -> vector, through a thermometer code plus the raw value.

    Neighbouring levels share most thermometer bits, so similar answers start with similar vectors
    whatever the scale's length. `linear` mode keeps only the raw value (an ablation).
    """

    def __init__(self, width: int, mode: str, n_thresholds: int = 9) -> None:
        super().__init__()
        self.mode = mode
        self.register_buffer("thresholds", torch.linspace(0, 1, n_thresholds + 2)[1:-1])
        n_features = 1 + (n_thresholds if mode == "ordinal" else 0)
        self.proj = nn.Linear(n_features, width)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        feats = [value.unsqueeze(-1)]
        if self.mode == "ordinal":
            feats.append((value.unsqueeze(-1) >= self.thresholds).float())
        return self.proj(torch.cat(feats, dim=-1))


class ContinuousTimeEncoding(nn.Module):
    """Days from baseline -> vector; a learned vector stands in when time is null."""

    def __init__(self, width: int, n_frequencies: int) -> None:
        super().__init__()
        periods = torch.logspace(math.log10(7.0), math.log10(1460.0), n_frequencies)
        self.register_buffer("periods", periods)
        self.proj = nn.Linear(2 * n_frequencies + 1, width)
        self.unknown = nn.Parameter(torch.zeros(width))
        nn.init.normal_(self.unknown, std=0.02)

    def forward(self, days: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        d = torch.where(known, days, torch.zeros_like(days)).unsqueeze(-1)
        angle = 2 * math.pi * d / self.periods
        feats = torch.cat([torch.sin(angle), torch.cos(angle), torch.log1p(d / 30.0)], dim=-1)
        encoded = self.proj(feats)
        return torch.where(known.unsqueeze(-1), encoded, self.unknown.expand_as(encoded))


def _stack(d: int, heads: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d,
        heads,
        dim_feedforward=2 * d,
        dropout=dropout,
        batch_first=True,
        norm_first=True,
        activation="gelu",
    )
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class QuestionnaireMAE(nn.Module):
    def __init__(self, n_levels: list[int], n_instruments: int, settings: ModelSettings) -> None:
        super().__init__()
        self.settings = settings
        d = settings.width
        item_count = len(n_levels)
        self.register_buffer("n_levels", torch.tensor(n_levels, dtype=torch.long))
        self.max_levels = max(n_levels)
        self.item_embedding = nn.Embedding(item_count, d)
        self.value_encoding = OrdinalValueEncoding(d, settings.value_encoding)
        self.time_encoding = (
            ContinuousTimeEncoding(d, settings.time_frequencies)
            if settings.use_time_encoding
            else None
        )
        self.visit_embedding = (
            nn.Embedding(settings.max_visits, d) if settings.use_visit_order else None
        )
        self.query_token = nn.Parameter(torch.zeros(d))
        self.encoder = _stack(d, settings.n_heads, settings.encoder_layers, settings.dropout)
        self.encoder_norm = nn.LayerNorm(d)
        self.decoder = _stack(d, settings.n_heads, settings.decoder_layers, settings.dropout)
        self.decoder_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        # Ordered cutpoints per item: first cutpoint plus positive increments.
        start = torch.full((item_count, 1), -1.5)
        gaps = (
            torch.stack([torch.full((self.max_levels - 2,), 3.0 / max(k - 2, 1)) for k in n_levels])
            if self.max_levels > 2
            else torch.zeros(item_count, 0)
        )
        self.cut_start = nn.Parameter(start)
        self.cut_gaps = nn.Parameter(torch.log(torch.expm1(gaps.clamp(min=1e-3))))
        nn.init.normal_(self.item_embedding.weight, std=0.1)
        nn.init.normal_(self.query_token, std=0.02)

    # ------------------------------------------------------------------ embeddings
    def _context(self, batch: Batch) -> torch.Tensor:
        x = self.item_embedding(batch.item)
        if self.time_encoding is not None:
            x = x + self.time_encoding(batch.days, batch.time_known)
        if self.visit_embedding is not None:
            x = x + self.visit_embedding(batch.visit.clamp(max=self.settings.max_visits - 1))
        return x

    def encode(self, batch: Batch, hidden: torch.Tensor) -> torch.Tensor:
        """Encoder outputs [B, L, d]. Positions that are hidden or padded carry no information."""
        blocked = batch.pad | hidden
        if blocked.all(dim=1).any():
            raise ValueError("each participant requires a visible token as encoder input")
        value = torch.where(hidden, torch.zeros_like(batch.value), batch.value)
        x = self._context(batch) + self.value_encoding(value)
        out = self.encoder_norm(self.encoder(x, src_key_padding_mask=blocked))
        return out.masked_fill(blocked.unsqueeze(-1), 0.0)

    def forward(self, batch: Batch, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (score [B, L], encoder outputs [B, L, d])."""
        encoded = self.encode(batch, hidden)
        queries = self._context(batch) + self.query_token
        x = torch.where(hidden.unsqueeze(-1), queries, encoded)
        decoded = self.decoder_norm(self.decoder(x, src_key_padding_mask=batch.pad))
        return self.head(decoded).squeeze(-1), encoded

    # ------------------------------------------------------------------ ordinal head
    def cutpoints(self, item: torch.Tensor) -> torch.Tensor:
        gaps = nn.functional.softplus(self.cut_gaps)
        cuts = torch.cat([self.cut_start, self.cut_start + torch.cumsum(gaps, dim=1)], dim=1)
        return cuts[item]  # [..., max_levels - 1]

    def level_probs(self, score: torch.Tensor, item: torch.Tensor) -> torch.Tensor:
        """Probability of each response level [..., max_levels]; levels past an item's range are 0."""
        cumulative = torch.sigmoid(self.cutpoints(item) - score.unsqueeze(-1))
        k = torch.arange(self.max_levels - 1, device=score.device)
        beyond = k >= (self.n_levels[item] - 1).unsqueeze(-1)
        cumulative = torch.where(beyond, torch.ones_like(cumulative), cumulative)
        ones = torch.ones_like(cumulative[..., :1])
        cumulative = torch.cat([cumulative, ones], dim=-1)
        return torch.diff(cumulative, dim=-1, prepend=torch.zeros_like(ones)).clamp(min=0.0)

    def expected_value(self, score: torch.Tensor, item: torch.Tensor, kind: str) -> torch.Tensor:
        """Prediction on the [0, 1] scale used by every metric."""
        if kind == "mse":
            return torch.sigmoid(score)
        probs = self.level_probs(score, item)
        levels = torch.arange(self.max_levels, device=score.device, dtype=score.dtype)
        top = (self.n_levels[item] - 1).to(score.dtype)
        return (probs * levels).sum(-1) / top

    # ------------------------------------------------------------------ embeddings out
    def visit_embeddings(self, batch: Batch, hidden: torch.Tensor) -> torch.Tensor:
        """Mean of encoder outputs over each visit's visible tokens: [B, max_visits, d], NaN if none."""
        encoded = self.encode(batch, hidden)
        visible = (~batch.pad & ~hidden).float()
        n_v = self.settings.max_visits
        one_hot = nn.functional.one_hot(batch.visit.clamp(max=n_v - 1), n_v).float()
        weights = one_hot * visible.unsqueeze(-1)  # [B, L, V]
        sums = torch.einsum("blv,bld->bvd", weights, encoded)
        counts = weights.sum(1).unsqueeze(-1)
        return torch.where(counts > 0, sums / counts.clamp(min=1), torch.full_like(sums, math.nan))
