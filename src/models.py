from __future__ import annotations

import torch
import torch.nn as nn


class RNNClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.encoder = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim * 2, 1)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, return_token_importance: bool = False):
        x = self.embedding(tokens)
        x, _ = self.encoder(x)

        mask_f = mask.unsqueeze(-1).float()
        pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        pooled = self.dropout(pooled)
        logits = self.head(pooled).squeeze(-1)

        if return_token_importance:
            token_importance = (mask_f.squeeze(-1) / mask_f.sum(dim=1).clamp_min(1.0)).detach()
            return logits, token_importance
        return logits


class SelfAttentionClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_len: int = 128,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        ff_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_len, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # A lightweight attention pooling for interpretability and sequence summarization.
        self.attn_pool = nn.Linear(embed_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, 1)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, return_token_importance: bool = False):
        batch_size, seq_len = tokens.shape
        pos = torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(batch_size, seq_len)

        x = self.embedding(tokens) + self.position_embedding(pos)
        x = self.encoder(x, src_key_padding_mask=~mask)

        scores = self.attn_pool(x).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1)

        context = (x * weights.unsqueeze(-1)).sum(dim=1)
        context = self.dropout(context)
        logits = self.head(context).squeeze(-1)

        if return_token_importance:
            return logits, weights.detach()
        return logits


class SmilesGNNClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        dims = [embed_dim] + [hidden_dim] * num_layers
        self.gnn_layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def _build_chain_adj(self, mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = mask.shape
        device = mask.device

        eye = torch.eye(seq_len, device=device)
        adj = eye.unsqueeze(0).repeat(batch_size, 1, 1)

        if seq_len > 1:
            off = torch.diag(torch.ones(seq_len - 1, device=device), diagonal=1)
            off = off + off.transpose(0, 1)
            adj = adj + off.unsqueeze(0)

        valid = (mask.unsqueeze(1) & mask.unsqueeze(2)).float()
        adj = adj * valid

        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj / deg

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, return_token_importance: bool = False):
        x = self.embedding(tokens)
        adj = self._build_chain_adj(mask)

        for layer in self.gnn_layers:
            x = torch.bmm(adj, x)
            x = layer(x)
            x = torch.relu(x)
            x = self.dropout(x)

        mask_f = mask.unsqueeze(-1).float()
        pooled = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        logits = self.head(pooled).squeeze(-1)

        if return_token_importance:
            importance = x.norm(dim=-1)
            importance = importance.masked_fill(~mask, 0.0)
            norm = importance.sum(dim=1, keepdim=True).clamp_min(1e-9)
            importance = importance / norm
            return logits, importance.detach()
        return logits
