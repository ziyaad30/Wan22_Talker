from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn.functional as F


DIM = 3072
HEADS = 24
HEAD_DIM = DIM // HEADS
EPS = 1e-6


def rope_params(max_seq_len: int, dim: int, theta: float = 10000.0) -> torch.Tensor:
    if dim % 2:
        raise ValueError("RoPE dimension must be even")
    freqs = torch.outer(
        torch.arange(max_seq_len, dtype=torch.float64),
        1.0 / torch.pow(
            theta,
            torch.arange(0, dim, 2, dtype=torch.float64) / dim,
        ),
    )
    return torch.polar(torch.ones_like(freqs), freqs)


def make_wan_freqs(max_seq_len: int = 1024) -> torch.Tensor:
    d = HEAD_DIM
    return torch.cat(
        [
            rope_params(max_seq_len, d - 4 * (d // 6)),
            rope_params(max_seq_len, 2 * (d // 6)),
            rope_params(max_seq_len, 2 * (d // 6)),
        ],
        dim=1,
    )


def rope_apply(
    x: torch.Tensor,
    grid_sizes: torch.Tensor,
    freqs: torch.Tensor,
) -> torch.Tensor:
    # x: [B, sequence, heads, head_dim]
    batch, _, heads, head_dim = x.shape
    complex_dim = head_dim // 2
    split_sizes = [
        complex_dim - 2 * (complex_dim // 3),
        complex_dim // 3,
        complex_dim // 3,
    ]
    freq_parts = freqs.split(split_sizes, dim=1)
    outputs = []

    for index, (frames, height, width) in enumerate(grid_sizes.tolist()):
        frames, height, width = int(frames), int(height), int(width)
        seq_len = frames * height * width
        xi = torch.view_as_complex(
            x[index, :seq_len].to(torch.float64).reshape(
                seq_len, heads, complex_dim, 2
            )
        )
        fi = torch.cat(
            [
                freq_parts[0][:frames].view(frames, 1, 1, -1).expand(
                    frames, height, width, -1
                ),
                freq_parts[1][:height].view(1, height, 1, -1).expand(
                    frames, height, width, -1
                ),
                freq_parts[2][:width].view(1, 1, width, -1).expand(
                    frames, height, width, -1
                ),
            ],
            dim=-1,
        ).reshape(seq_len, 1, -1)
        rotated = torch.view_as_real(xi * fi).flatten(2).to(torch.float32)
        if seq_len < x.shape[1]:
            rotated = torch.cat(
                [rotated, x[index, seq_len:].to(torch.float32)], dim=0
            )
        outputs.append(rotated)

    return torch.stack(outputs)


def _linear(x: torch.Tensor, weights: Dict[str, torch.Tensor], key: str) -> torch.Tensor:
    weight = weights[key + ".weight"]
    bias = weights.get(key + ".bias")
    source_dtype = x.dtype
    result = F.linear(x.to(weight.dtype), weight, bias)
    return result.to(source_dtype)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
    return y.to(x.dtype) * weight


def _layer_norm(x: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype)


def _affine_layer_norm(
    x: torch.Tensor, weights: Dict[str, torch.Tensor], prefix: str
) -> torch.Tensor:
    return F.layer_norm(
        x.float(),
        (x.shape[-1],),
        weights[prefix + ".weight"].float(),
        weights[prefix + ".bias"].float(),
        eps=EPS,
    ).to(x.dtype)


def _attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    # [B, L, H, D] -> [B, H, L, D]
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    mask = None
    if key_lengths is not None:
        positions = torch.arange(k.shape[-2], device=k.device)
        mask = positions[None, :] < key_lengths.to(k.device)[:, None]
        mask = mask[:, None, None, :]

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out.transpose(1, 2)


class WanTransformerBlock:
    """
    Native Wan2.2 TI2V-5B transformer block forward.

    The supplied weights are one block from WanGGUFBlockStore.load_block().
    They must remain alive until forward() returns, then can be released.
    """

    def __init__(self, block_index: int, weights: Dict[str, torch.Tensor]):
        self.prefix = f"blocks.{int(block_index)}."
        self.weights = weights
        required = [
            "modulation",
            "norm3.weight",
            "norm3.bias",
        ]
        for attention in ("self_attn", "cross_attn"):
            for projection in ("q", "k", "v", "o"):
                required.extend(
                    [
                        f"{attention}.{projection}.weight",
                        f"{attention}.{projection}.bias",
                    ]
                )
            required.extend(
                [f"{attention}.norm_q.weight", f"{attention}.norm_k.weight"]
            )
        required.extend(
            [
                "ffn.0.weight",
                "ffn.0.bias",
                "ffn.2.weight",
                "ffn.2.bias",
            ]
        )
        missing = [self.prefix + name for name in required if self.prefix + name not in weights]
        if missing:
            raise KeyError("Missing block tensors: " + ", ".join(missing[:8]))

    def _self_attention(
        self,
        x: torch.Tensor,
        seq_lens: torch.Tensor,
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor,
    ) -> torch.Tensor:
        w = self.weights
        p = self.prefix + "self_attn."
        batch, seq, _ = x.shape

        q = _linear(x, w, p + "q").view(batch, seq, HEADS, HEAD_DIM)
        k = _linear(x, w, p + "k").view(batch, seq, HEADS, HEAD_DIM)
        v = _linear(x, w, p + "v").view(batch, seq, HEADS, HEAD_DIM)
        q = _rms_norm(q, w[p + "norm_q.weight"])
        k = _rms_norm(k, w[p + "norm_k.weight"])
        q = rope_apply(q, grid_sizes, freqs).to(v.dtype)
        k = rope_apply(k, grid_sizes, freqs).to(v.dtype)

        attended = _attention(q, k, v, seq_lens).flatten(2)
        return _linear(attended, w, p + "o")

    def _cross_attention(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        context_lens: torch.Tensor | None,
    ) -> torch.Tensor:
        w = self.weights
        p = self.prefix + "cross_attn."
        batch, seq, _ = x.shape

        q = _linear(x, w, p + "q").view(batch, seq, HEADS, HEAD_DIM)
        k = _linear(context, w, p + "k").view(
            context.shape[0], context.shape[1], HEADS, HEAD_DIM
        )
        v = _linear(context, w, p + "v").view(
            context.shape[0], context.shape[1], HEADS, HEAD_DIM
        )
        q = _rms_norm(q, w[p + "norm_q.weight"])
        k = _rms_norm(k, w[p + "norm_k.weight"])

        attended = _attention(q, k, v, context_lens).flatten(2)
        return _linear(attended, w, p + "o")

    def forward(
        self,
        x: torch.Tensor,
        modulation: torch.Tensor,
        seq_lens: torch.Tensor,
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor,
        context: torch.Tensor,
        context_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x: [B, L, 3072], fp16/bf16
        modulation: [B, L, 6, 3072], float32
        context: [B, text_length, 3072], fp16/bf16
        """
        if modulation.dtype != torch.float32:
            raise TypeError("Wan block modulation input must be float32")
        if x.shape[-1] != DIM or context.shape[-1] != DIM:
            raise ValueError("Expected Wan TI2V-5B hidden width 3072")
        if modulation.shape != (x.shape[0], x.shape[1], 6, DIM):
            raise ValueError("Invalid modulation tensor shape")

        w = self.weights
        p = self.prefix
        e = (w[p + "modulation"].float().unsqueeze(0) + modulation).chunk(6, dim=2)

        # Modulated video self-attention residual.
        normed = _layer_norm(x)
        attn_input = normed.float() * (1.0 + e[1].squeeze(2)) + e[0].squeeze(2)
        y = self._self_attention(
            attn_input.to(x.dtype), seq_lens, grid_sizes, freqs
        )
        x = x + (y.float() * e[2].squeeze(2)).to(x.dtype)

        # Text cross-attention residual.
        normed = _affine_layer_norm(x, w, p + "norm3")
        y = self._cross_attention(normed, context, context_lens)
        x = x + y

        # Modulated feed-forward residual: Linear -> GELU(tanh) -> Linear.
        normed = _layer_norm(x)
        ffn_input = (
            normed.float() * (1.0 + e[4].squeeze(2)) + e[3].squeeze(2)
        ).to(x.dtype)
        hidden = _linear(ffn_input, w, p + "ffn.0")
        hidden = F.gelu(hidden, approximate="tanh")
        y = _linear(hidden, w, p + "ffn.2")
        x = x + (y.float() * e[5].squeeze(2)).to(x.dtype)

        return x
