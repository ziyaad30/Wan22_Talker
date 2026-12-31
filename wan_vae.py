from __future__ import annotations

from collections import namedtuple
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


DEFAULT_LIGHTTAE = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\vae_approx\lighttaew2_2.safetensors"
)

# Wan2.2 latent normalization used by the native Wan VAE.
WAN22_MEAN = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)
WAN22_STD = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)


def _conv(in_channels: int, out_channels: int, **kwargs) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, 3, padding=1, **kwargs)


class _Clamp(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x / 3.0) * 3.0


class _MemBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            _conv(channels * 2, channels), nn.ReLU(inplace=True),
            _conv(channels, channels), nn.ReLU(inplace=True),
            _conv(channels, channels),
        )
        self.skip = nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(torch.cat([x, past], dim=1)) + self.skip(x))


class _TGrow(nn.Module):
    def __init__(self, channels: int, stride: int):
        super().__init__()
        self.stride = int(stride)
        self.channels = int(channels)
        self.conv = nn.Conv2d(channels, channels * stride, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        return self.conv(x).reshape(n * self.stride, c, h, w)


def _apply_decoder(model: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """Causal, frame-at-a-time execution of the LightTAE decoder graph."""
    if x.ndim != 5:
        raise ValueError("LightTAE expects [batch, frames, channels, height, width]")
    batch, frames, channels, height, width = x.shape
    if frames < 1:
        raise ValueError("At least one latent frame is required")

    WorkItem = namedtuple("WorkItem", ("tensor", "block_index"))
    queue = [
        WorkItem(frame, 0)
        for frame in x.reshape(batch, frames * channels, height, width).chunk(frames, dim=1)
    ]
    output = []
    memory = [None] * len(model)

    while queue:
        tensor, index = queue.pop(0)
        if index == len(model):
            output.append(tensor)
            continue

        block = model[index]
        if isinstance(block, _MemBlock):
            previous = memory[index]
            if previous is None:
                previous = torch.zeros_like(tensor)
            result = block(tensor, previous)
            memory[index] = tensor
            queue.insert(0, WorkItem(result, index + 1))
        elif isinstance(block, _TGrow):
            # LightX2V TAEHV expands channels into the temporal axis by
            # reshaping [batch * stride, channels, H, W] to
            # [batch, stride * channels, H, W], then splitting channels.
            # Do not reshape to [batch, stride, channels, H, W]: the
            # TGrow output's first dimension already contains the stride.
            grown = block(tensor)
            grown_batch, grown_channels, grown_height, grown_width = grown.shape
            if grown_batch != batch * block.stride:
                raise RuntimeError(
                    f"LightTAE TGrow batch mismatch: got {grown_batch}, "
                    f"expected {batch * block.stride}"
                )
            expanded = grown.reshape(
                batch, block.stride * grown_channels, grown_height, grown_width
            )
            successors = expanded.chunk(block.stride, dim=1)
            for successor in reversed(successors):
                queue.insert(0, WorkItem(successor, index + 1))
        else:
            queue.insert(0, WorkItem(block(tensor), index + 1))

    return torch.stack(output, dim=1)


class Wan22LightTAEDecoder(nn.Module):
    """
    Standalone LightTAE Wan2.2 decoder.

    Checkpoint loading follows the public LightX2V TAEHV decoder layout:
    only the 'decoder.*' safetensors entries are loaded. This module decodes Wan2.2 latents. The paired Wan22TAEEncoder uses the same
    user-provided LightTAE checkpoint for image conditioning.
    """

    def __init__(
        self,
        checkpoint: str | Path = DEFAULT_LIGHTTAE,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
        need_scaled: bool = True,
    ):
        super().__init__()
        self.dtype = dtype
        self.need_scaled = bool(need_scaled)
        self.frames_to_trim = 3
        self.register_buffer(
            "latent_mean",
            torch.tensor(WAN22_MEAN, dtype=torch.float32).view(1, 48, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "latent_inv_std",
            (1.0 / torch.tensor(WAN22_STD, dtype=torch.float32)).view(1, 48, 1, 1, 1),
            persistent=False,
        )

        channels = (256, 128, 64, 64)
        c0, c1, c2, c3 = channels
        self.decoder = nn.Sequential(
            _Clamp(),
            _conv(48, c0),
            nn.ReLU(inplace=True),
            _MemBlock(c0), _MemBlock(c0), _MemBlock(c0),
            nn.Upsample(scale_factor=2),
            _TGrow(c0, 1),
            _conv(c0, c1, bias=False),
            _MemBlock(c1), _MemBlock(c1), _MemBlock(c1),
            nn.Upsample(scale_factor=2),
            _TGrow(c1, 2),
            _conv(c1, c2, bias=False),
            _MemBlock(c2), _MemBlock(c2), _MemBlock(c2),
            nn.Upsample(scale_factor=2),
            _TGrow(c2, 2),
            _conv(c2, c3, bias=False),
            nn.ReLU(inplace=True),
            _conv(c3, 12),
        )

        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        state = load_file(str(checkpoint), device="cpu")
        decoder_state = {
            key.removeprefix("decoder."): value
            for key, value in state.items()
            if key.startswith("decoder.")
        }
        if not decoder_state:
            raise RuntimeError("No decoder.* tensors found in the LightTAE checkpoint")
        self.decoder.load_state_dict(decoder_state, strict=True)
        self.to(device=device, dtype=dtype)
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor, first_chunk: bool = True) -> torch.Tensor:
        """Decode normalized Wan latents [B,48,F,H,W] to RGB [B,T,3,H*16,W*16]."""
        if latents.ndim != 5 or latents.shape[1] != 48:
            raise ValueError("Expected Wan2.2 latents [B,48,F,H,W]")
        if latents.shape[0] != 1:
            raise ValueError("LightTAE low-memory decoder currently supports batch size 1")
        z = latents.to(device=self.latent_mean.device, dtype=self.dtype)
        if self.need_scaled:
            mean = self.latent_mean.to(device=z.device, dtype=z.dtype)
            inv_std = self.latent_inv_std.to(device=z.device, dtype=z.dtype)
            z = z / inv_std + mean

        decoded = _apply_decoder(self.decoder, z.transpose(1, 2).contiguous())
        decoded = decoded.clamp_(0.0, 1.0)
        decoded = F.pixel_shuffle(
            decoded.reshape(-1, 12, decoded.shape[-2], decoded.shape[-1]), 2
        ).reshape(decoded.shape[0], decoded.shape[1], 3,
                  decoded.shape[-2] * 2, decoded.shape[-1] * 2)
        if first_chunk:
            decoded = decoded[:, self.frames_to_trim:]
        return decoded




class _TPool(nn.Module):
    def __init__(self, channels: int, stride: int):
        super().__init__()
        self.stride = int(stride)
        self.conv = nn.Conv2d(channels * stride, channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, channels, height, width = x.shape
        return self.conv(x.reshape(-1, self.stride * channels, height, width))


def _build_tae_encoder() -> nn.Sequential:
    act = nn.ReLU(inplace=True)
    return nn.Sequential(
        _conv(12, 64),
        act,
        _TPool(64, 2),
        _conv(64, 64, stride=2, bias=False),
        _MemBlock(64), _MemBlock(64), _MemBlock(64),
        _TPool(64, 2),
        _conv(64, 64, stride=2, bias=False),
        _MemBlock(64), _MemBlock(64), _MemBlock(64),
        _TPool(64, 1),
        _conv(64, 64, stride=2, bias=False),
        _MemBlock(64), _MemBlock(64), _MemBlock(64),
        _conv(64, 48),
    )


def _apply_encoder(model: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """Causal graph traversal for the encoder's temporal pooling nodes."""
    if x.ndim != 5:
        raise ValueError("TAE encoder expects [batch, frames, channels, height, width]")
    batch, frames, channels, height, width = x.shape
    WorkItem = namedtuple("WorkItem", ("tensor", "block_index"))
    queue = [
        WorkItem(frame, 0)
        for frame in x.reshape(batch, frames * channels, height, width).chunk(frames, dim=1)
    ]
    output = []
    memory = [None] * len(model)

    while queue:
        tensor, index = queue.pop(0)
        if index == len(model):
            output.append(tensor)
            continue

        block = model[index]
        if isinstance(block, _MemBlock):
            previous = memory[index]
            if previous is None:
                previous = torch.zeros_like(tensor)
            result = block(tensor, previous)
            memory[index] = tensor
            queue.insert(0, WorkItem(result, index + 1))
        elif isinstance(block, _TPool):
            pending = memory[index]
            if pending is None:
                pending = []
            pending.append(tensor)
            if len(pending) > block.stride:
                raise RuntimeError("TAE temporal pool received too many pending frames")
            if len(pending) < block.stride:
                memory[index] = pending
            else:
                # TPool operates on the channels at this graph node (64),
                # not the encoder's original 12-channel pixel-unshuffled input.
                node_batch, node_channels, node_height, node_width = tensor.shape
                pooled_input = torch.cat(pending, dim=1).reshape(
                    node_batch * block.stride,
                    node_channels,
                    node_height,
                    node_width,
                )
                pooled = block(pooled_input)
                memory[index] = []
                queue.insert(0, WorkItem(pooled, index + 1))
        elif isinstance(block, _TGrow):
            grown = block(tensor)
            successors = grown.reshape(
                batch, block.stride, block.channels, height, width
            )
            for successor in reversed(successors.unbind(dim=1)):
                queue.insert(0, WorkItem(successor, index + 1))
        else:
            queue.insert(0, WorkItem(block(tensor), index + 1))

    if not output:
        raise RuntimeError("TAE encoder produced no latent frames")
    return torch.stack(output, dim=1)


class Wan22TAEEncoder(nn.Module):
    """
    Standalone encoder loaded from the user-confirmed LightTAE safetensors asset.

    Input images are RGB in [0,1]. The encoder repeats the image to four
    temporal slots, matching Wan's 4x temporal compression, then returns
    Wan-normalized [1,48,1,H/16,W/16] latents.
    """

    def __init__(
        self,
        checkpoint: str | Path = DEFAULT_LIGHTTAE,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.dtype = dtype
        self.encoder = _build_tae_encoder()
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        state = load_file(str(checkpoint), device="cpu")
        encoder_state = {
            key.removeprefix("encoder."): value
            for key, value in state.items()
            if key.startswith("encoder.")
        }
        if not encoder_state:
            raise RuntimeError("No encoder.* tensors found in the LightTAE .pth checkpoint")
        self.encoder.load_state_dict(encoder_state, strict=True)
        self.register_buffer(
            "latent_mean",
            torch.tensor(WAN22_MEAN, dtype=torch.float32).view(1, 1, 48, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "latent_std",
            torch.tensor(WAN22_STD, dtype=torch.float32).view(1, 1, 48, 1, 1),
            persistent=False,
        )
        self.to(device=device, dtype=dtype)
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Encode [1,3,H,W] RGB [0,1] into normalized [1,48,1,H/16,W/16]."""
        if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 3:
            raise ValueError("Expected one RGB image [1,3,H,W]")
        height, width = image.shape[-2:]
        if height % 16 or width % 16:
            raise ValueError("Image dimensions must be divisible by 16")
        if image.min().item() < 0.0 or image.max().item() > 1.0:
            raise ValueError("TAE encoder input must be RGB in [0,1]")

        x = image.to(device=self.latent_mean.device, dtype=self.dtype)
        x = x[:, None].expand(-1, 4, -1, -1, -1).contiguous()
        batch, frames, channels, h, w = x.shape
        x = F.pixel_unshuffle(
            x.reshape(batch * frames, channels, h, w), 2
        ).reshape(batch, frames, 12, h // 2, w // 2)
        raw = _apply_encoder(self.encoder, x)
        if raw.shape[1] != 1 or raw.shape[2] != 48:
            raise RuntimeError(f"Unexpected TAE image latent shape: {tuple(raw.shape)}")
        mean = self.latent_mean.to(device=raw.device, dtype=raw.dtype)
        std = self.latent_std.to(device=raw.device, dtype=raw.dtype)
        normalized = (raw - mean) / std
        return normalized.transpose(1, 2).contiguous()
