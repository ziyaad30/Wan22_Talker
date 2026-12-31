from __future__ import annotations

import argparse
import ctypes
import gc
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from wan_model import WanModelIO
from wan_pipeline import denoise_image_to_video, denoise_text_to_video
from wan_sampler import fastwan_sigmas_for_steps
from wan_vae import DEFAULT_LIGHTTAE, Wan22LightTAEDecoder, Wan22TAEEncoder
from wan_weights import DEFAULT_GGUF, DEFAULT_LORA, WanGGUFBlockStore


DEFAULT_TEXT_ENCODER = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\clip\umt5-xxl-encode-only-Q4_K_M.gguf"
)

# Keep the ctypes callback alive for as long as llama.cpp may call it.
_LLAMA_LOG_CALLBACK = None


def silence_llama_cpp_logs(llama_cpp) -> None:
    """Replace llama.cpp's Python logging callback with a native no-op callback."""
    global _LLAMA_LOG_CALLBACK
    log_set = getattr(llama_cpp, "llama_log_set", None)
    if log_set is None:
        raise RuntimeError(
            "This llama_cpp build does not expose llama_log_set; "
            "cannot safely disable its native log callback."
        )

    callback_type = ctypes.CFUNCTYPE(
        None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p
    )
    _LLAMA_LOG_CALLBACK = callback_type(
        lambda level, message, user_data: None
    )
    log_set(_LLAMA_LOG_CALLBACK, None)


def say(label: str, value: object) -> None:
    print(f"{label:<22} {value}", flush=True)


def resolve_seed(seed: int) -> int:
    """Resolve -1 to a fresh unsigned 32-bit seed; preserve explicit seeds."""
    return random.randint(0, 2**32 - 1) if seed == -1 else seed


def make_output_path(output_dir: Path) -> Path:
    """Create a fresh video_<Unix timestamp>.mp4 path inside the output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.time_ns() // 1_000_000
    output = output_dir / f"video_{timestamp}.mp4"
    suffix = 1
    while output.exists():
        output = output_dir / f"video_{timestamp}_{suffix}.mp4"
        suffix += 1
    return output


def release_cuda_stage() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def encode_prompt(prompt: str, model_path: Path) -> torch.Tensor:
    """Use the user's verified low-level UMT5 implementation, then free it."""
    import llama_cpp

    # text_encoder_test imports llama_cpp and uses its low-level C API.
    # Replace llama.cpp's default Python callback before loading the model.
    silence_llama_cpp_logs(llama_cpp)

    from text_encoder_test import (
        EXPECTED_EMBEDDING_DIM,
        TARGET_LENGTH,
        create_embeddings,
        load_encoder_model,
    )

    model = vocab = ctx = None
    try:
        say("Text encoder", "loading UMT5 GGUF")
        model, vocab, ctx = load_encoder_model(str(model_path))
        embeddings = create_embeddings(
            prompt, model, vocab, ctx, device="cpu", target_len=TARGET_LENGTH
        ).contiguous()
        if embeddings.shape[0] != 1 or embeddings.shape[-1] != EXPECTED_EMBEDDING_DIM:
            raise RuntimeError(f"Unexpected UMT5 embedding shape: {tuple(embeddings.shape)}")
        say("Text embeddings", tuple(embeddings.shape))
        return embeddings
    finally:
        # llama.cpp's C API requires freeing the context before its model.
        if ctx is not None:
            free_context = getattr(llama_cpp, "llama_free", None)
            if free_context is not None:
                free_context(ctx)
        if model is not None:
            free_model = getattr(llama_cpp, "llama_model_free", None)
            if free_model is not None:
                free_model(model)
        del ctx, vocab, model
        release_cuda_stage()


def resize_source_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """Center-crop to the requested aspect ratio, then resize with Magic Kernel Sharp."""
    import scalerack

    image = image.convert("RGB")
    source_width, source_height = image.size
    target_ratio = width / height
    source_ratio = source_width / source_height

    # Preserve the existing ImageOps.fit behavior: fill the target frame with
    # a centered crop rather than stretching or letterboxing the source.
    if source_ratio > target_ratio:
        crop_width = max(1, round(source_height * target_ratio))
        left = (source_width - crop_width) // 2
        image = image.crop((left, 0, left + crop_width, source_height))
    elif source_ratio < target_ratio:
        crop_height = max(1, round(source_width / target_ratio))
        top = (source_height - crop_height) // 2
        image = image.crop((0, top, source_width, top + crop_height))

    resized = scalerack.magic_kernel_sharp(
        image, width=width, height=height, version=2021
    )
    if not isinstance(resized, Image.Image):
        raise TypeError("scalerack.magic_kernel_sharp did not return a Pillow image")
    if resized.size != (width, height):
        raise RuntimeError(
            f"scalerack returned {resized.size}, expected {(width, height)}"
        )
    return resized.convert("RGB")


def load_source_image(path: Path, width: int, height: int) -> torch.Tensor:
    with Image.open(path) as source:
        image = resize_source_image(source, width, height)
        array = np.asarray(image, dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)


def encode_image(
    image_path: Path,
    checkpoint: Path,
    width: int,
    height: int,
) -> torch.Tensor:
    say("Image encoder", "loading LightTAE encoder")
    encoder = Wan22TAEEncoder(
        checkpoint=checkpoint, device="cuda", dtype=torch.float32
    )
    try:
        image = load_source_image(image_path, width, height)
        latent = encoder.encode_image(image)
        if tuple(latent.shape) != (1, 48, 1, height // 16, width // 16):
            raise RuntimeError(f"Unexpected source-image latent: {tuple(latent.shape)}")
        say("Image latent", tuple(latent.shape))
        return latent.detach().to(device="cpu", dtype=torch.float32)
    finally:
        del encoder
        release_cuda_stage()


def write_mp4(
    frames: torch.Tensor,
    output: Path,
    fps: int,
    ffmpeg: str,
    requested_frames: int,
) -> int:
    executable = shutil.which(ffmpeg) if not Path(ffmpeg).is_file() else str(Path(ffmpeg))
    if executable is None:
        raise FileNotFoundError(
            f"FFmpeg executable not found: {ffmpeg}. Add ffmpeg.exe to PATH or pass --ffmpeg."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() != ".mp4":
        raise ValueError("Output filename must end in .mp4")

    batch, available, channels, height, width = frames.shape
    if batch != 1 or channels != 3:
        raise ValueError(f"Unexpected decoded frame tensor: {tuple(frames.shape)}")
    count = min(int(requested_frames), int(available))
    if count < 1:
        raise RuntimeError("LightTAE returned no video frames")

    command = [
        executable, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "fast",
        "-crf", "18", "-pix_fmt", "yuv420p", str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        assert process.stdin is not None
        for index in range(count):
            frame = (
                frames[0, index]
                .permute(1, 2, 0)
                .mul(255.0)
                .round()
                .clamp_(0, 255)
                .to(dtype=torch.uint8, device="cpu")
                .contiguous()
                .numpy()
            )
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        code = process.wait()
    except Exception:
        if process.stdin and not process.stdin.closed:
            process.stdin.close()
        process.kill()
        process.wait()
        raise
    if code != 0 or not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg failed to create the MP4 (exit code {code})")
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone Wan2.2 TI2V-5B + FastWan generation (video only)."
    )
    parser.add_argument("--prompt", required=True, help="Text prompt")
    parser.add_argument("--image", type=Path, help="Optional source image for I2V")
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--lora", type=Path, default=DEFAULT_LORA)
    parser.add_argument("--text-encoder", type=Path, default=DEFAULT_TEXT_ENCODER)
    parser.add_argument("--lighttae", type=Path, default=DEFAULT_LIGHTTAE)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--frames", type=int, default=97, help="Requested output frames (97 is approximately 4 seconds at 24 FPS)")
    parser.add_argument("--fps", type=int, default=24, help="Output frame rate (Wan2.2 native default: 24 FPS)")
    parser.add_argument("--steps", type=int, choices=range(3, 9), default=3)
    parser.add_argument(
        "--block-trim-interval", type=int, default=7,
        help="Run a Windows working-set trim after this many completed transformer blocks (default: 7)",
    )
    parser.add_argument("--seed", type=int, default=-1, help="Random seed (-1 = generate a fresh random 32-bit seed)")
    parser.add_argument("--lora-strength", type=float, default=1.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for generated video_<Unix timestamp>.mp4 files",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable or full path")
    args = parser.parse_args()

    if args.width < 32 or args.height < 32 or args.width % 32 or args.height % 32:
        parser.error("--width and --height must be positive multiples of 32")
    if args.frames < 1 or args.fps < 1:
        parser.error("--frames and --fps must be positive")
    if args.seed != -1 and not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be -1 or an unsigned 32-bit integer")
    if not 0.0 <= args.lora_strength <= 4.0:
        parser.error("--lora-strength must be between 0 and 4")
    if args.block_trim_interval < 1:
        parser.error("--block-trim-interval must be at least 1")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for standalone Wan2.2 generation")
    for path, label in (
        (args.gguf, "Wan GGUF"),
        (args.lora, "FastWan LoRA"),
        (args.text_encoder, "UMT5 encoder"),
        (args.lighttae, "LightTAE checkpoint"),
    ):
        if not path.is_file():
            parser.error(f"{label} file not found: {path}")
    if args.image is not None and not args.image.is_file():
        parser.error(f"Source image not found: {args.image}")
    return args


def main() -> int:
    args = parse_args()
    args.seed = resolve_seed(args.seed)
    args.output = make_output_path(args.output_dir)
    device = torch.device("cuda")
    latent_height, latent_width = args.height // 16, args.width // 16
    latent_frames = (args.frames - 1 + 3) // 4 + 1
    sigmas = fastwan_sigmas_for_steps(args.steps)
    timings: dict[str, float] = {}

    say("Mode", "I2V" if args.image else "T2V")
    say("Seed", args.seed)
    say("Output geometry", f"{args.width}x{args.height} | {args.frames} frames requested @ {args.fps} fps")
    say("Latent geometry", f"[1,48,{latent_frames},{latent_height},{latent_width}]")
    say("FastWan", f"{args.steps} steps | LoRA strength {args.lora_strength:g}")
    say("Block trim interval", f"every {args.block_trim_interval} completed blocks")
    say("Sigma schedule", ", ".join(f"{value:.6g}" for value in sigmas))

    started = time.perf_counter()
    stage_started = time.perf_counter()
    text_embeddings = encode_prompt(args.prompt, args.text_encoder)
    timings["text encode"] = time.perf_counter() - stage_started

    image_latent = None
    if args.image is not None:
        stage_started = time.perf_counter()
        image_latent = encode_image(
            args.image, args.lighttae, args.width, args.height
        )
        timings["image encode"] = time.perf_counter() - stage_started

    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    initial_noise = torch.randn(
        (1, 48, latent_frames, latent_height, latent_width),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )

    say("Denoiser", "loading GGUF model tensors and streamed block store")
    stage_started = time.perf_counter()
    sampled_cpu = None
    with WanGGUFBlockStore(
        args.gguf, args.lora, lora_strength=args.lora_strength
    ) as store:
        model_weights = store.load_model_tensors(device=device, dtype=torch.float16, progress=False)
        model_io = WanModelIO(model_weights)
        text_cuda = text_embeddings.to(device=device, dtype=torch.float32)
        if image_latent is not None:
            image_cuda = image_latent.to(device=device, dtype=torch.float32)
            sampled, summary = denoise_image_to_video(
                initial_noise, image_cuda, text_cuda, model_io, store,
                sigmas=sigmas, seed=args.seed, progress=True,
                trim_interval=args.block_trim_interval,
            )
            del image_cuda
        else:
            sampled, summary = denoise_text_to_video(
                initial_noise, text_cuda, model_io, store,
                sigmas=sigmas, seed=args.seed, progress=True,
                trim_interval=args.block_trim_interval,
            )
        torch.cuda.synchronize()
        sampled_cpu = sampled.detach().to(device="cpu", dtype=torch.float32)
        say("Block boundaries", summary)
        del sampled, model_io, text_cuda, initial_noise
        model_weights.clear()
        del model_weights
    timings["denoise"] = time.perf_counter() - stage_started
    del text_embeddings, image_latent, generator
    release_cuda_stage()

    say("LightTAE decoder", "loading decoder after denoiser unload")
    stage_started = time.perf_counter()
    decoder = Wan22LightTAEDecoder(
        checkpoint=args.lighttae, device=device, dtype=torch.float32, need_scaled=True
    )
    try:
        decoded = decoder.decode(sampled_cpu.to(device=device), first_chunk=True)
        torch.cuda.synchronize()
        say("Decoded video", tuple(decoded.shape))
    finally:
        del decoder
        release_cuda_stage()
    timings["decode"] = time.perf_counter() - stage_started
    del sampled_cpu

    stage_started = time.perf_counter()
    written = write_mp4(decoded, args.output, args.fps, args.ffmpeg, args.frames)
    timings["MP4 encode"] = time.perf_counter() - stage_started
    del decoded

    timings["total"] = time.perf_counter() - started
    say("MP4", str(args.output.resolve()))
    say("Frames written", written)
    say("File size", f"{args.output.stat().st_size / 1024**2:.2f} MiB")
    for label, seconds in timings.items():
        say(f"{label} time", f"{seconds:.1f}s")
    say("RESULT", "PASS | video-only MP4 created")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nGeneration interrupted.", file=sys.stderr)
        raise SystemExit(130)
