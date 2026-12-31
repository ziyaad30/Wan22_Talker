from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn.functional as F


DIM = 3072
TEXT_DIM = 4096
LATENT_CHANNELS = 48
PATCH_SIZE = (1, 2, 2)
TEXT_LENGTH = 512
FREQ_DIM = 256
EPS = 1e-6


def sinusoidal_embedding_1d(dim: int, positions: torch.Tensor) -> torch.Tensor:
    if dim % 2:
        raise ValueError("Sinusoidal embedding dimension must be even")
    half = dim // 2
    positions = positions.to(torch.float64)
    frequencies = torch.pow(
        torch.tensor(10000.0, device=positions.device, dtype=torch.float64),
        -torch.arange(half, device=positions.device, dtype=torch.float64) / half,
    )
    angles = positions.reshape(-1, 1) * frequencies.reshape(1, -1)
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=1)


def _linear(x: torch.Tensor, weights: Dict[str, torch.Tensor], name: str) -> torch.Tensor:
    weight = weights[name + ".weight"]
    bias = weights.get(name + ".bias")
    return F.linear(x.to(weight.dtype), weight, bias)


class WanModelIO:
    """
    Wan2.2 TI2V-5B model-level operations around the streamed transformer blocks.

    This class owns only the 15 non-block GGUF tensors staged by
    WanGGUFBlockStore.load_model_tensors(). Transformer blocks remain streamed.
    """

    def __init__(self, weights: Dict[str, torch.Tensor]):
        self.w = weights
        required = (
            "patch_embedding.weight", "patch_embedding.bias",
            "text_embedding.0.weight", "text_embedding.0.bias",
            "text_embedding.2.weight", "text_embedding.2.bias",
            "time_embedding.0.weight", "time_embedding.0.bias",
            "time_embedding.2.weight", "time_embedding.2.bias",
            "time_projection.1.weight", "time_projection.1.bias",
            "head.head.weight", "head.head.bias", "head.modulation",
        )
        missing = [name for name in required if name not in weights]
        if missing:
            raise KeyError("Missing model-level tensors: " + ", ".join(missing))
        if tuple(weights["patch_embedding.weight"].shape) != (DIM, LATENT_CHANNELS, 1, 2, 2):
            raise ValueError("Unexpected TI2V-5B patch embedding shape")
        if tuple(weights["text_embedding.0.weight"].shape) != (DIM, TEXT_DIM):
            raise ValueError("Unexpected TI2V-5B text embedding shape")
        if tuple(weights["time_projection.1.weight"].shape) != (DIM * 6, DIM):
            raise ValueError("Unexpected TI2V-5B time projection shape")
        if tuple(weights["head.head.weight"].shape) != (192, DIM):
            raise ValueError("Unexpected TI2V-5B output head shape")

    @property
    def device(self) -> torch.device:
        return self.w["patch_embedding.weight"].device

    def patch_embed(self, latents: torch.Tensor):
        if latents.ndim != 5 or latents.shape[1] != LATENT_CHANNELS:
            raise ValueError("Expected latent input [B, 48, F, H, W]")
        if latents.shape[-2] % 2 or latents.shape[-1] % 2:
            raise ValueError("Latent height and width must be divisible by 2")
        weight = self.w["patch_embedding.weight"]
        bias = self.w["patch_embedding.bias"]
        embedded = F.conv3d(
            latents.to(device=weight.device, dtype=weight.dtype),
            weight, bias, stride=PATCH_SIZE,
        )
        grid_sizes = torch.tensor(
            [embedded.shape[2:]], device=embedded.device, dtype=torch.long
        ).expand(embedded.shape[0], -1).contiguous()
        tokens = embedded.flatten(2).transpose(1, 2).contiguous()
        seq_lens = torch.full(
            (tokens.shape[0],), tokens.shape[1],
            device=tokens.device, dtype=torch.long,
        )
        return tokens, seq_lens, grid_sizes

    def project_text(self, text_embeddings: torch.Tensor) -> torch.Tensor:
        if text_embeddings.ndim != 3 or text_embeddings.shape[-1] != TEXT_DIM:
            raise ValueError("Expected UMT5 embeddings [B, tokens, 4096]")
        if text_embeddings.shape[1] > TEXT_LENGTH:
            raise ValueError(f"Text sequence exceeds Wan limit of {TEXT_LENGTH}")
        padded = F.pad(text_embeddings, (0, 0, 0, TEXT_LENGTH - text_embeddings.shape[1]))
        x = _linear(padded, self.w, "text_embedding.0")
        x = F.gelu(x, approximate="tanh")
        return _linear(x, self.w, "text_embedding.2")

    def embed_timestep(self, timesteps: torch.Tensor, seq_len: int):
        if timesteps.ndim == 1:
            timesteps = timesteps[:, None].expand(-1, seq_len)
        elif timesteps.ndim != 2 or timesteps.shape[1] != seq_len:
            raise ValueError("Timesteps must be [B] or [B, sequence_length]")
        batch = timesteps.shape[0]
        positions = timesteps.reshape(-1)
        sinusoid = sinusoidal_embedding_1d(FREQ_DIM, positions)
        w = self.w
        time = _linear(sinusoid, w, "time_embedding.0")
        time = F.silu(time)
        time = _linear(time, w, "time_embedding.2").float()
        time = time.reshape(batch, seq_len, DIM)

        projected = F.silu(time)
        projected = _linear(projected, w, "time_projection.1").float()
        projected = projected.reshape(batch, seq_len, 6, DIM)
        return time, projected

    def output_head(self, tokens: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        modulation = self.w["head.modulation"].float().unsqueeze(0)
        shift, scale = (modulation + time_embedding.unsqueeze(2)).chunk(2, dim=2)
        normalized = F.layer_norm(tokens.float(), (DIM,), eps=EPS)
        normalized = normalized * (1.0 + scale.squeeze(2)) + shift.squeeze(2)
        return _linear(normalized, self.w, "head.head")

    @staticmethod
    def unpatchify(
        patches: torch.Tensor, grid_sizes: torch.Tensor
    ) -> list[torch.Tensor]:
        outputs = []
        for sample, (frames, height, width) in zip(patches, grid_sizes.tolist()):
            count = int(frames * height * width)
            sample = sample[:count].reshape(
                int(frames), int(height), int(width), 1, 2, 2, LATENT_CHANNELS
            )
            sample = torch.einsum("fhwpqrc->cfphqwr", sample)
            sample = sample.reshape(
                LATENT_CHANNELS,
                int(frames),
                int(height) * 2,
                int(width) * 2,
            )
            outputs.append(sample.float())
        return outputs

    def forward_streamed(
        self,
        latents: torch.Tensor,
        text_embeddings: torch.Tensor,
        timesteps: torch.Tensor,
        block_store,
        trim_interval: int = 7,
        progress_callback=None,
    ) -> tuple[list[torch.Tensor], str]:
        """Run the complete Wan backbone while staging one transformer block at a time."""
        import gc
        from wan_block import WanTransformerBlock, make_wan_freqs
        from wan_weights import BlockBoundaryManager, ConsoleProgress

        state = self.forward_io(latents, text_embeddings, timesteps)
        block_ids = block_store.block_ids
        if len(block_ids) != 30 or block_ids != list(range(30)):
            raise RuntimeError(f"Expected Wan TI2V-5B blocks 0-29, found {block_ids}")

        freqs = make_wan_freqs(1024).to(self.device)
        boundary = BlockBoundaryManager(interval=trim_interval)
        progress = (
            ConsoleProgress(len(block_ids), "Wan transformer")
            if progress_callback is None else None
        )

        with torch.inference_mode():
            for number, block_index in enumerate(block_ids, start=1):
                staged = block_store.load_block(
                    block_index, device=self.device, dtype=self.w["patch_embedding.weight"].dtype,
                    progress=False,
                )
                runner = WanTransformerBlock(block_index, staged)
                state["tokens"] = runner.forward(
                    state["tokens"],
                    state["block_modulation"],
                    state["seq_lens"],
                    state["grid_sizes"],
                    freqs,
                    state["context"],
                    None,
                )
                # CUDA work is already ordered on the current stream. Do not
                # force the CPU to wait after every block; the seven-block
                # host trim boundaries provide the required memory checkpoints.
                del runner
                staged.clear()
                del staged
                trimmed = boundary.complete({}, total_blocks=len(block_ids))
                detail = f"block {block_index + 1:02d}/30 complete"
                if trimmed:
                    detail += " | working-set trim"
                if progress_callback is None:
                    progress.update(number, detail=detail)
                else:
                    progress_callback(block_index, detail)
            prediction = self.output_head(
                state["tokens"], state["time_embedding"]
            )
            output_latents = self.unpatchify(prediction, state["grid_sizes"])
            # Check the completed model evaluation once. Calling .item() after
            # every block synchronizes the CPU with CUDA 30 times per step.
            finite_flags = torch.stack([
                torch.isfinite(sample).all() for sample in output_latents
            ])
            if not finite_flags.all().item():
                raise RuntimeError("Wan transformer evaluation produced non-finite output latents")

        del state, prediction, freqs
        gc.collect()
        return output_latents, boundary.summary()

    def forward_io(
        self,
        latents: torch.Tensor,
        text_embeddings: torch.Tensor,
        timesteps: torch.Tensor,
    ):
        tokens, seq_lens, grid_sizes = self.patch_embed(latents)
        context = self.project_text(text_embeddings)
        time_embedding, block_modulation = self.embed_timestep(
            timesteps.to(tokens.device), tokens.shape[1]
        )
        return {
            "tokens": tokens,
            "seq_lens": seq_lens,
            "grid_sizes": grid_sizes,
            "context": context,
            "time_embedding": time_embedding,
            "block_modulation": block_modulation,
        }
