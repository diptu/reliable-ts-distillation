from __future__ import annotations

import inspect
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as functional


class RevIN(nn.Module):
    """Reversible Instance Normalization for time-series inputs."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        affine: bool = True,
        subtract_last: bool = False,
    ) -> None:
        super().__init__()

        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last

        if affine:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalize input and return its original statistics."""

        if self.subtract_last:
            center = x[:, -1:, :].detach()
        else:
            center = x.mean(dim=1, keepdim=True).detach()

        stdev = torch.sqrt(
            x.var(dim=1, keepdim=True, unbiased=False) + self.eps
        ).detach()

        x = (x - center) / stdev

        if self.affine:
            x = x * self.affine_weight + self.affine_bias

        return x, center, stdev

    def denormalize(
        self,
        x: torch.Tensor,
        center: torch.Tensor,
        stdev: torch.Tensor,
    ) -> torch.Tensor:
        """Restore the original input scale."""

        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps)

        return x * stdev + center


class PatchEmbedding(nn.Module):
    """Convert each channel's time series into patch embeddings."""

    def __init__(
        self,
        seq_len: int,
        patch_len: int,
        stride: int,
        d_model: int,
        dropout: float,
        padding_patch: str = "end",
    ) -> None:
        super().__init__()

        if patch_len <= 0 or stride <= 0:
            raise ValueError("patch_len and stride must be positive.")

        if patch_len > seq_len:
            raise ValueError("patch_len cannot exceed seq_len.")

        if padding_patch not in {"end", "none"}:
            raise ValueError("padding_patch must be 'end' or 'none'.")

        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch = padding_patch

        self.padding = stride if padding_patch == "end" else 0

        padded_length = seq_len + self.padding

        if padded_length < patch_len:
            raise ValueError("Input is too short for the selected patch size.")

        self.num_patches = ((padded_length - patch_len) // stride) + 1

        self.projection = nn.Linear(patch_len, d_model)

        self.position_embedding = nn.Parameter(
            torch.zeros(1, self.num_patches, d_model)
        )

        nn.init.trunc_normal_(
            self.position_embedding,
            std=0.02,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, channels, sequence_length]

        Returns:
            [batch * channels, num_patches, d_model]
        """

        if self.padding:
            x = functional.pad(
                x,
                (0, self.padding),
                mode="replicate",
            )

        x = x.unfold(
            dimension=-1,
            size=self.patch_len,
            step=self.stride,
        )

        batch_size, channels, num_patches, patch_len = x.shape

        x = x.reshape(
            batch_size * channels,
            num_patches,
            patch_len,
        )

        x = self.projection(x)
        x = x + self.position_embedding

        return torch.nn.functional.dropout(
            x,
            p=self.dropout.p,
            training=self.training,
        )


class TransformerEncoderLayer(nn.Module):
    """Transformer encoder layer with configurable normalization."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        activation: str = "gelu",
        norm: str = "BatchNorm",
    ) -> None:
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.dropout_attention = nn.Dropout(dropout)
        self.dropout_ffn = nn.Dropout(dropout)

        if activation.lower() == "gelu":
            activation_layer: nn.Module = nn.GELU()
        elif activation.lower() == "relu":
            activation_layer = nn.ReLU()
        else:
            raise ValueError("activation must be 'gelu' or 'relu'.")

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            activation_layer,
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

        self.norm1: nn.Module
        self.norm2: nn.Module

        if norm.lower() == "batchnorm":
            self.norm1 = nn.BatchNorm1d(d_model)
            self.norm2 = nn.BatchNorm1d(d_model)
            self.use_batch_norm = True

        elif norm.lower() == "layernorm":
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.use_batch_norm = False

        else:
            raise ValueError("norm must be 'BatchNorm' or 'LayerNorm'.")

    def _normalize(
        self,
        x: torch.Tensor,
        norm: nn.Module,
    ) -> torch.Tensor:
        """Apply the selected normalization layer."""

        if self.use_batch_norm:
            x = norm(x.transpose(1, 2))
            return x.transpose(1, 2)

        return torch.nn.functional.layer_norm(
            x,
            normalized_shape=(x.shape[-1],),
            weight=norm.weight if isinstance(norm, nn.LayerNorm) else None,
            bias=norm.bias if isinstance(norm, nn.LayerNorm) else None,
            eps=norm.eps if isinstance(norm, nn.LayerNorm) else 1e-5,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention_output, _ = self.attention(
            x,
            x,
            x,
            need_weights=False,
        )

        x = x + self.dropout_attention(attention_output)
        x = self._normalize(x, self.norm1)

        ffn_output = self.ffn(x)

        x = x + self.dropout_ffn(ffn_output)
        x = self._normalize(x, self.norm2)

        return x


class PatchTST(nn.Module):
    """
    Channel-independent PatchTST forecasting model.

    Input:
        [batch_size, seq_len, enc_in]

    Output:
        [batch_size, pred_len, enc_in]
    """

    def __init__(
        self,
        enc_in: int,
        seq_len: int,
        pred_len: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.2,
        fc_dropout: float = 0.2,
        head_dropout: float = 0.0,
        activation: str = "gelu",
        norm: str = "BatchNorm",
        padding_patch: str = "end",
        individual: bool = False,
        revin: bool = True,
        affine: bool = True,
        subtract_last: bool = False,
    ) -> None:
        super().__init__()

        if enc_in <= 0 or seq_len <= 0 or pred_len <= 0:
            raise ValueError("enc_in, seq_len, and pred_len must be positive.")

        if n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by positive n_heads.")

        if e_layers <= 0:
            raise ValueError("e_layers must be positive.")

        self.enc_in = enc_in
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.individual = individual
        self.use_revin = revin

        self.revin: RevIN | None = (
            RevIN(
                num_features=enc_in,
                affine=affine,
                subtract_last=subtract_last,
            )
            if revin
            else None
        )

        self.patch_embedding = PatchEmbedding(
            seq_len=seq_len,
            patch_len=patch_len,
            stride=stride,
            d_model=d_model,
            dropout=dropout,
            padding_patch=padding_patch,
        )

        self.encoder = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    activation=activation,
                    norm=norm,
                )
                for _ in range(e_layers)
            ]
        )

        self.fc_dropout = nn.Dropout(fc_dropout)
        self.head_dropout = nn.Dropout(head_dropout)

        num_patches = self.patch_embedding.num_patches
        head_input_size = num_patches * d_model

        if individual:
            self.heads = nn.ModuleList(
                [nn.Linear(head_input_size, pred_len) for _ in range(enc_in)]
            )
        else:
            self.head = nn.Linear(
                head_input_size,
                pred_len,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, seq_len, enc_in]

        Returns:
            Forecast: [B, pred_len, enc_in]
        """

        if x.ndim != 3:
            raise ValueError(f"Expected a 3D input [B, L, C], got {tuple(x.shape)}")

        if x.shape[1] != self.seq_len:
            raise ValueError(
                f"Expected sequence length {self.seq_len}, got {x.shape[1]}"
            )

        if x.shape[2] != self.enc_in:
            raise ValueError(f"Expected {self.enc_in} channels, got {x.shape[2]}")

        # Normalize input and retain statistics for denormalization.
        center: torch.Tensor | None = None
        stdev: torch.Tensor | None = None

        revin = self.revin

        if revin is not None:
            x, center, stdev = revin.normalize(x)

        # [B, L, C] -> [B, C, L]
        x = x.transpose(1, 2)

        # [B, C, L] -> [B*C, N, d_model]
        x = self.patch_embedding(x)

        # Transformer encoder.
        for layer in self.encoder:
            x = layer(x)

        # [B*C, N, d_model]
        x = self.fc_dropout(x)

        # [B*C, N*d_model]
        x = x.flatten(start_dim=1)

        batch_size = x.shape[0] // self.enc_in

        if self.individual:
            x = x.reshape(batch_size, self.enc_in, -1)

            forecasts = [
                self.heads[channel](x[:, channel, :]) for channel in range(self.enc_in)
            ]

            # [B, C, H]
            x = torch.stack(forecasts, dim=1)

        else:
            # [B*C, H]
            x = self.head(x)

            # [B, C, H]
            x = x.reshape(
                batch_size,
                self.enc_in,
                self.pred_len,
            )

        x = self.head_dropout(x)

        # [B, H, C]
        x = x.transpose(1, 2)

        # Restore original scale.
        if revin is not None:
            if center is None or stdev is None:
                raise RuntimeError("RevIN statistics are missing.")

            x = revin.denormalize(x, center, stdev)

        return x

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
    ) -> PatchTST:
        """Build PatchTST from the model section of a YAML config."""

        valid_parameters = inspect.signature(cls.__init__).parameters

        model_config = {
            key: value
            for key, value in config.items()
            if key in valid_parameters and key != "self"
        }

        return cls(**model_config)
