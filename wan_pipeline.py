from __future__ import annotations

import time
from typing import Sequence

import torch

from wan_sampler import FASTWAN_SIGMAS, sample_fastwan_flow_lcm


@torch.inference_mode()
def denoise_text_to_video(
    initial_noise: torch.Tensor,
    text_embeddings: torch.Tensor,
    model_io,
    block_store,
    *,
    sigmas: Sequence[float] = FASTWAN_SIGMAS,
    seed: int = 1234,
    progress: bool = True,
) -> tuple[torch.Tensor, dict]:
    """
    Run CFG-free Wan TI2V-5B text-to-video denoising with streamed blocks.

    The text encoder must already be unloaded before this function is called.
    The caller owns model_io/block_store lifetime and performs VAE decoding
    after this function returns.
    """
    if initial_noise.ndim != 5 or initial_noise.shape[0] != 1:
        raise ValueError("Expected single-video latent noise [1, 48, F, H, W]")
    if initial_noise.shape[1] != 48:
        raise ValueError("Wan TI2V-5B requires 48 latent channels")
    if text_embeddings.ndim != 3 or text_embeddings.shape[0] != 1:
        raise ValueError("Expected text embeddings [1, tokens, 4096]")
    if text_embeddings.shape[-1] != 4096:
        raise ValueError("UMT5 text embedding width must be 4096")
    if initial_noise.device != model_io.device:
        raise ValueError(
            f"Latents are on {initial_noise.device}, model is on {model_io.device}"
        )

    started = time.perf_counter()
    evaluations = 0
    block_summaries = []

    def predict_flow(latent: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        nonlocal evaluations
        outputs, boundary_summary = model_io.forward_streamed(
            latent, text_embeddings, timestep, block_store
        )
        if len(outputs) != 1:
            raise RuntimeError(f"Expected one video prediction, got {len(outputs)}")
        prediction = outputs[0].unsqueeze(0)
        if prediction.shape != latent.shape:
            raise RuntimeError(
                f"Wan output {tuple(prediction.shape)} != input {tuple(latent.shape)}"
            )
        evaluations += 1
        block_summaries.append(boundary_summary)
        return prediction

    latents = sample_fastwan_flow_lcm(
        initial_noise,
        predict_flow,
        sigmas=sigmas,
        seed=seed,
        progress=progress,
    )
    elapsed = time.perf_counter() - started
    expected = len(tuple(sigmas)) - 1
    if evaluations != expected:
        raise RuntimeError(
            f"Expected {expected} streamed model evaluations, observed {evaluations}"
        )
    return latents, {
        "steps": evaluations,
        "elapsed_seconds": elapsed,
        "block_boundary_summaries": block_summaries,
    }
