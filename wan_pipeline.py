from __future__ import annotations

import time
from typing import Sequence

import torch

from wan_sampler import FASTWAN_SIGMAS, sample_fastwan_flow_lcm
from wan_weights import ConsoleProgress


@torch.inference_mode()
def _denoise(
    initial_noise: torch.Tensor,
    text_embeddings: torch.Tensor,
    model_io,
    block_store,
    *,
    sigmas: Sequence[float],
    seed: int,
    progress: bool,
    fixed_latents: torch.Tensor | None = None,
    trim_interval: int = 7,
) -> tuple[torch.Tensor, dict]:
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

    image_tokens = 0
    if fixed_latents is not None:
        if fixed_latents.ndim != 5 or fixed_latents.shape[:2] != (1, 48):
            raise ValueError("Image latent must have shape [1, 48, 1, H, W]")
        if fixed_latents.shape[2] != 1:
            raise ValueError("Image conditioning currently fixes exactly the first latent frame")
        if fixed_latents.shape[-2:] != initial_noise.shape[-2:]:
            raise ValueError("Image latent spatial size must match the video latent")
        if fixed_latents.device != initial_noise.device:
            raise ValueError("Image latent and initial noise must be on the same device")
        if initial_noise.shape[2] < 1:
            raise ValueError("Video latent must contain at least one frame")
        if initial_noise.shape[-2] % 2 or initial_noise.shape[-1] % 2:
            raise ValueError("Latent spatial dimensions must be divisible by 2")
        image_tokens = (initial_noise.shape[-2] // 2) * (initial_noise.shape[-1] // 2)

    started = time.perf_counter()
    evaluations = 0
    block_summaries = []
    total_steps = len(tuple(sigmas)) - 1
    total_block_forwards = total_steps * len(block_store.block_ids)
    if len(block_store.block_ids) != 30:
        raise RuntimeError(f"Expected 30 transformer blocks, found {len(block_store.block_ids)}")
    overall_progress = (
        ConsoleProgress(
            total_block_forwards,
            f"Denoise {total_steps} steps | {total_block_forwards} block forwards",
        )
        if progress else None
    )

    def predict_flow(latent: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        nonlocal evaluations
        if fixed_latents is not None:
            # Wan patch tokens are ordered frame-major, then spatially.
            # The image's first-frame tokens use timestep 0; all later
            # frame tokens use the current flow-matching sigma.
            token_count = latent.shape[2] * (latent.shape[3] // 2) * (latent.shape[4] // 2)
            token_timesteps = torch.full(
                (latent.shape[0], token_count),
                float(timestep[0].item()),
                device=latent.device,
                dtype=torch.float32,
            )
            token_timesteps[:, :image_tokens] = 0.0
            model_timestep = token_timesteps
        else:
            model_timestep = timestep

        step_number = evaluations + 1

        def report_block(block_index: int, detail: str) -> None:
            if overall_progress is not None:
                completed_block_forwards = (
                    (step_number - 1) * len(block_store.block_ids)
                    + block_index + 1
                )
                overall_progress.update(
                    completed_block_forwards,
                    detail=f"step {step_number}/{total_steps} | block {block_index + 1:02d}/30 | {detail}",
                )

        if overall_progress is not None:
            outputs, boundary_summary = model_io.forward_streamed(
                latent, text_embeddings, model_timestep, block_store,
                trim_interval=trim_interval,
                progress_callback=report_block,
            )
        else:
            outputs, boundary_summary = model_io.forward_streamed(
                latent, text_embeddings, model_timestep, block_store,
                trim_interval=trim_interval,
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
        progress=False,
        fixed_latents=fixed_latents,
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
        "image_conditioned": fixed_latents is not None,
    }


def denoise_text_to_video(
    initial_noise: torch.Tensor,
    text_embeddings: torch.Tensor,
    model_io,
    block_store,
    *,
    sigmas: Sequence[float] = FASTWAN_SIGMAS,
    seed: int = 1234,
    progress: bool = True,
    trim_interval: int = 7,
) -> tuple[torch.Tensor, dict]:
    """CFG-free text-to-video denoising using streamed Wan transformer blocks."""
    return _denoise(
        initial_noise, text_embeddings, model_io, block_store,
        sigmas=sigmas, seed=seed, progress=progress,
        trim_interval=trim_interval,
    )


def denoise_image_to_video(
    initial_noise: torch.Tensor,
    image_latent: torch.Tensor,
    text_embeddings: torch.Tensor,
    model_io,
    block_store,
    *,
    sigmas: Sequence[float] = FASTWAN_SIGMAS,
    seed: int = 1234,
    progress: bool = True,
    trim_interval: int = 7,
) -> tuple[torch.Tensor, dict]:
    """
    CFG-free TI2V denoising with the first latent frame fixed to the TAE image
    latent at every sampler step and its patch-token timestep held at zero.
    """
    return _denoise(
        initial_noise, text_embeddings, model_io, block_store,
        sigmas=sigmas, seed=seed, progress=progress,
        fixed_latents=image_latent,
        trim_interval=trim_interval,
    )
