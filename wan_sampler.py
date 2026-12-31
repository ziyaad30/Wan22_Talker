from __future__ import annotations

import time
from typing import Callable, Sequence

import torch


FASTWAN_SIGMAS = (1.0, 0.757, 0.522, 0.0)


def validate_sigmas(sigmas: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(value) for value in sigmas)
    if len(values) < 2:
        raise ValueError("A sigma schedule needs at least two values")
    if any(not torch.isfinite(torch.tensor(value)).item() or value < 0 for value in values):
        raise ValueError("Sigmas must be finite and non-negative")
    if any(values[i] <= values[i + 1] for i in range(len(values) - 1)):
        raise ValueError("Sigmas must be strictly descending")
    if values[-1] != 0.0:
        raise ValueError("The final sigma must be zero")
    return values


def flow_lcm_step(
    sample: torch.Tensor,
    flow_prediction: torch.Tensor,
    sigma: float,
    sigma_next: float,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """One flow-matching LCM step, matching the FastWan flow-LCM update."""
    if sample.shape != flow_prediction.shape:
        raise ValueError("Flow prediction shape must match the latent sample")
    denoised = sample.float() - float(sigma) * flow_prediction.float()
    if sigma_next == 0.0:
        return denoised
    if noise is None or noise.shape != sample.shape:
        raise ValueError("A same-shaped noise tensor is required when sigma_next > 0")
    return denoised * (1.0 - float(sigma_next)) + noise.float() * float(sigma_next)


@torch.inference_mode()
def sample_fastwan_flow_lcm(
    initial_noise: torch.Tensor,
    predict_flow: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    sigmas: Sequence[float] = FASTWAN_SIGMAS,
    seed: int = 1234,
    progress: bool = True,
) -> torch.Tensor:
    """
    Three-step FastWan flow-LCM sampler.

    predict_flow receives (latent, timestep) where timestep is sigma * 1000,
    and must return the Wan model's flow prediction. It is called exactly once
    per step: CFG=1 / no unconditional branch.
    """
    schedule = validate_sigmas(sigmas)
    if initial_noise.ndim != 5 or initial_noise.shape[1] != 48:
        raise ValueError("Expected initial noise [B, 48, F, H, W]")

    sample = initial_noise.to(dtype=torch.float32)
    generator = torch.Generator(device=sample.device)
    generator.manual_seed(int(seed))
    started = time.perf_counter()
    steps = len(schedule) - 1

    for index, (sigma, sigma_next) in enumerate(zip(schedule[:-1], schedule[1:]), 1):
        timestep = torch.full(
            (sample.shape[0],), sigma * 1000.0,
            device=sample.device, dtype=torch.float32,
        )
        flow = predict_flow(sample, timestep)
        if not isinstance(flow, torch.Tensor):
            raise TypeError("predict_flow must return a torch.Tensor")
        if flow.shape != sample.shape:
            raise ValueError(
                f"Model output shape {tuple(flow.shape)} != latent shape {tuple(sample.shape)}"
            )
        if not torch.isfinite(flow).all().item():
            raise RuntimeError(f"Non-finite flow prediction at step {index}")

        noise = None
        if sigma_next > 0.0:
            noise = torch.randn(
                sample.shape, device=sample.device, dtype=torch.float32,
                generator=generator,
            )
        sample = flow_lcm_step(sample, flow, sigma, sigma_next, noise)

        if progress:
            elapsed = time.perf_counter() - started
            eta = elapsed / index * (steps - index)
            print(
                f"FastWan LCM [{index:>2}/{steps}] | "
                f"sigma {sigma:.3f}->{sigma_next:.3f} | "
                f"{elapsed:.1f}s elapsed | ETA {eta:.1f}s",
                flush=True,
            )

    return sample
