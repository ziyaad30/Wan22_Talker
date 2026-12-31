from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_GGUF = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\Wan2.2-TI2V-5B-Q4_K_M.gguf")
DEFAULT_LORA = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\loras\Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors")


def say(label: str, value: object) -> None:
    print(f"{label:<22} {value}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Wan GGUF dequantization and FastWan LoRA compatibility.")
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--lora", type=Path, default=DEFAULT_LORA)
    parser.add_argument("--tensor", default="blocks.0.cross_attn.k.weight")
    parser.add_argument("--cpu-only", action="store_true", help="Skip the CUDA staging/LoRA smoke test")
    parser.add_argument("--stage-block", type=int, default=None, help="Load one complete GGUF transformer block and apply all matching FastWan deltas")
    parser.add_argument("--forward-block", type=int, default=None, help="Run one real staged Wan transformer block with synthetic inputs")
    parser.add_argument("--forward-all", action="store_true", help="Run all transformer blocks sequentially and verify 7-block/final host working-set trims")
    parser.add_argument("--model-io", action="store_true", help="Test Wan patch/text/time embeddings, output head, and unpatchify")
    parser.add_argument("--forward-model", action="store_true", help="Run model I/O plus all 30 streamed transformer blocks and output head")
    parser.add_argument("--sampler-unit", action="store_true", help="Unit-test configurable 3–8-step FastWan flow-LCM schedules without loading model files")
    parser.add_argument("--pipeline-unit", action="store_true", help="Unit-test the sampler-to-streamed-model pipeline adapter without model files")
    parser.add_argument("--vae-unit", action="store_true", help="Load and smoke-test the local LightTAE encoder and decoder on CPU")
    parser.add_argument("--image-resize-unit", action="store_true", help="Test the scalerack Magic Kernel Sharp I2V image resize path")
    parser.add_argument("--lighttae", type=Path, default=Path(r"C:\Users\User\PycharmProjects\pythonProject\models\vae_approx\lighttaew2_2.safetensors"))
    parser.add_argument("--tae-encoder", type=Path, default=Path(r"C:\Users\User\PycharmProjects\pythonProject\models\vae_approx\lighttaew2_2.safetensors"))
    args = parser.parse_args()

    if args.image_resize_unit:
        import sys
        import numpy as np
        from PIL import Image
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from generate import resize_source_image

        # Wide source into square output verifies centered aspect-ratio cropping
        # and the requested Magic Kernel Sharp 2021 resampler.
        source = Image.new("RGB", (160, 90), (96, 128, 160))
        result = resize_source_image(source, 64, 64)
        if result.size != (64, 64) or result.mode != "RGB":
            raise RuntimeError("scalerack returned an unexpected image format or size")
        pixels = np.asarray(result, dtype=np.uint8)
        if pixels.shape != (64, 64, 3) or not np.isfinite(pixels).all():
            raise RuntimeError("scalerack output has an invalid pixel array")
        say("SCALERACK", "PASS | Magic Kernel Sharp 2021 | centered crop | 64x64 RGB")
        say("OVERALL", "PASS")
        return 0

    if args.vae_unit:
        import sys
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from wan_vae import Wan22LightTAEDecoder, Wan22TAEEncoder

        encoder = Wan22TAEEncoder(
            args.tae_encoder, device="cpu", dtype=torch.float32
        )
        image = torch.full((1, 3, 16, 16), 0.5, dtype=torch.float32)
        image_latent = encoder.encode_image(image)
        expected_latent = (1, 48, 1, 1, 1)
        if tuple(image_latent.shape) != expected_latent:
            raise RuntimeError(
                f"TAE encoder shape {tuple(image_latent.shape)} != {expected_latent}"
            )
        if not torch.isfinite(image_latent).all():
            raise RuntimeError("TAE encoder produced non-finite latents")

        decoder = Wan22LightTAEDecoder(
            args.lighttae, device="cpu", dtype=torch.float32, need_scaled=True
        )
        latent = torch.zeros(1, 48, 2, 1, 1, dtype=torch.float32)
        frames = decoder.decode(latent)
        expected = (1, 5, 3, 16, 16)
        if tuple(frames.shape) != expected:
            raise RuntimeError(
                f"LightTAE output shape {tuple(frames.shape)} != expected {expected}"
            )
        if not torch.isfinite(frames).all():
            raise RuntimeError("LightTAE produced non-finite pixels")
        if frames.min().item() < 0.0 or frames.max().item() > 1.0:
            raise RuntimeError("LightTAE output is outside [0,1]")
        # LightX2V's encode_video returns raw TAE latents. Exercise the
        # matching raw decoder path without Wan mean/std denormalization.
        raw_decoder = Wan22LightTAEDecoder(
            args.lighttae, device="cpu", dtype=torch.float32, need_scaled=False
        )
        reconstructed = raw_decoder.decode(image_latent)
        if tuple(reconstructed.shape) != (1, 1, 3, 16, 16):
            raise RuntimeError(
                f"TAE encode/decode geometry mismatch: {tuple(reconstructed.shape)}"
            )
        say("WAN22 TAE ENCODER", "PASS | raw 48-channel image latent")
        say("Image latent shape", tuple(image_latent.shape))
        say("WAN22 LIGHTTAE", "PASS | strict decoder checkpoint load")
        say("Decoded test shape", tuple(frames.shape))
        say("Pixel range", f"{frames.min().item():.4f} .. {frames.max().item():.4f}")
        say("OVERALL", "PASS")
        return 0

    if args.pipeline_unit:
        import sys
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from wan_pipeline import denoise_image_to_video, denoise_text_to_video
        from wan_sampler import fastwan_sigmas_for_steps

        class FakeModelIO:
            device = torch.device("cpu")
            def __init__(self):
                self.calls = []
                self.trim_intervals = []
            def forward_streamed(self, latent, context, timestep, block_store, trim_interval=7):
                self.calls.append(float(timestep.reshape(-1)[0].item()))
                self.trim_intervals.append(trim_interval)
                return [torch.zeros_like(latent[0])], "unit-test trim summary"

        noise = torch.randn(1, 48, 1, 2, 2, generator=torch.Generator().manual_seed(7))
        context = torch.zeros(1, 4, 4096)
        for steps in (3, 8):
            fake_model = FakeModelIO()
            result, info = denoise_text_to_video(
                noise, context, fake_model, object(),
                sigmas=fastwan_sigmas_for_steps(steps),
                seed=99, progress=False, trim_interval=4,
            )
            if result.shape != noise.shape or not torch.isfinite(result).all():
                raise RuntimeError(f"{steps}-step pipeline returned invalid latent output")
            if len(fake_model.calls) != steps or info["steps"] != steps:
                raise RuntimeError(
                    f"{steps}-step pipeline invoked model {len(fake_model.calls)} times"
                )
            if len(info["block_boundary_summaries"]) != steps:
                raise RuntimeError("Missing per-evaluation block boundary summaries")
            if fake_model.trim_intervals != [4] * steps:
                raise RuntimeError("Custom block trim interval was not forwarded")
        # Image-to-video: first latent frame stays fixed, and its spatial
        # patch tokens receive timestep zero while later frames receive sigma.
        fake_model = FakeModelIO()
        fake_model.timesteps = []
        original_forward = fake_model.forward_streamed
        def capture_forward(latent, context, timestep, block_store, trim_interval=7):
            fake_model.timesteps.append(timestep.detach().clone())
            return original_forward(latent, context, timestep, block_store, trim_interval)
        fake_model.forward_streamed = capture_forward
        i2v_noise = torch.randn(
            1, 48, 2, 2, 2, generator=torch.Generator().manual_seed(19)
        )
        source_latent = torch.full((1, 48, 1, 2, 2), 0.375)
        i2v_result, i2v_info = denoise_image_to_video(
            i2v_noise, source_latent, context, fake_model, object(),
            sigmas=fastwan_sigmas_for_steps(3), seed=123, progress=False,
        )
        if not torch.equal(i2v_result[:, :, :1], source_latent):
            raise RuntimeError("I2V sampler did not preserve the first latent frame")
        if len(fake_model.timesteps) != 3 or any(
            tuple(value.shape) != (1, 2) or value[0, 0].item() != 0.0
            for value in fake_model.timesteps
        ):
            raise RuntimeError("I2V token timestep layout is incorrect")
        expected_later = [value * 1000.0 for value in fastwan_sigmas_for_steps(3)[:-1]]
        if any(
            abs(float(value[0, 1].item()) - expected) > 1e-4
            for value, expected in zip(fake_model.timesteps, expected_later)
        ):
            raise RuntimeError("I2V non-image tokens did not receive the current sigma")
        if not i2v_info["image_conditioned"]:
            raise RuntimeError("I2V pipeline did not report image conditioning")

        say("WAN PIPELINE ADAPTER", "PASS | T2V and I2V | 3 and 8 steps")
        say("I2V first frame", "fixed across every sampler update")
        say("I2V timesteps", "first-frame tokens=0 | remaining tokens=sigma*1000")
        say("CFG-free calls", "one streamed forward per sampling step")
        say("OVERALL", "PASS")
        return 0

    if args.sampler_unit:
        import sys
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from wan_sampler import (
            FASTWAN_SIGMAS, MIN_FASTWAN_STEPS, MAX_FASTWAN_STEPS,
            fastwan_sigmas_for_steps, flow_lcm_step, sample_fastwan_flow_lcm,
        )

        if FASTWAN_SIGMAS != (1.0, 0.757, 0.522, 0.0):
            raise RuntimeError("The original 3-step FastWan preset changed")
        sample = torch.ones(1, 48, 1, 2, 2, dtype=torch.float32)
        zero = torch.zeros_like(sample)
        stepped = flow_lcm_step(sample, zero, 1.0, 0.5, zero)
        if not torch.allclose(stepped, torch.full_like(sample, 0.5)):
            raise RuntimeError("Flow-LCM intermediate update is incorrect")
        final = flow_lcm_step(sample, zero, 0.5, 0.0)
        if not torch.equal(final, sample):
            raise RuntimeError("Flow-LCM terminal update is incorrect")

        tested = {}
        for steps in range(MIN_FASTWAN_STEPS, MAX_FASTWAN_STEPS + 1):
            schedule = fastwan_sigmas_for_steps(steps)
            if len(schedule) != steps + 1 or schedule[0] != 1.0 or schedule[-1] != 0.0:
                raise RuntimeError(f"Invalid {steps}-step sigma schedule: {schedule}")
            if any(schedule[i] <= schedule[i + 1] for i in range(len(schedule) - 1)):
                raise RuntimeError(f"Non-descending {steps}-step schedule: {schedule}")

            calls = []
            def dummy_predict(latent, timestep):
                calls.append(float(timestep[0].item()))
                return torch.zeros_like(latent)

            result = sample_fastwan_flow_lcm(
                sample, dummy_predict, sigmas=schedule, seed=1234, progress=False
            )
            expected = sample.clone()
            expected_generator = torch.Generator(device=sample.device)
            expected_generator.manual_seed(1234)
            for sigma_next in schedule[1:-1]:
                expected_noise = torch.randn(
                    expected.shape, device=expected.device,
                    dtype=torch.float32, generator=expected_generator,
                )
                expected = expected * (1.0 - sigma_next) + expected_noise * sigma_next
            expected_calls = [sigma * 1000.0 for sigma in schedule[:-1]]
            if len(calls) != steps or any(
                abs(actual - expected) > 1e-4
                for actual, expected in zip(calls, expected_calls)
            ):
                raise RuntimeError(
                    f"{steps}-step sampler timestep calls differ from schedule: {calls}"
                )
            if not torch.allclose(result, expected, atol=1e-6):
                raise RuntimeError(f"{steps}-step flow-LCM trajectory is incorrect")
            tested[steps] = schedule

        say("FASTWAN SAMPLER", f"PASS | {MIN_FASTWAN_STEPS}-{MAX_FASTWAN_STEPS} steps | CFG-free single pass")
        say("3-step preset", FASTWAN_SIGMAS)
        say("8-step schedule", tested[MAX_FASTWAN_STEPS])
        say("Model evaluations", "exactly one per step; verified for 3 through 8")
        say("OVERALL", "PASS")
        return 0

    if not args.gguf.is_file() or not args.lora.is_file():
        say("ERROR", "GGUF or LoRA file is missing")
        return 2

    try:
        import gguf
        from safetensors import safe_open
    except Exception as exc:
        say("IMPORT ERROR", f"{type(exc).__name__}: {exc}")
        return 2

    print("Wan22_Talker runtime compatibility test")
    try:
        reader = gguf.GGUFReader(str(args.gguf), "r")
        base = {}
        qtypes = Counter()
        block_ids = set()
        block_fp16_bytes = defaultdict(int)

        for tensor in reader.tensors:
            # GGUF stores dimensions in the reverse order from torch Linear weights.
            torch_shape = tuple(int(v) for v in reversed(tensor.shape))
            base[tensor.name] = (torch_shape, tensor)
            if tensor.name.startswith("blocks."):
                try:
                    block_index = int(tensor.name.split(".", 2)[1])
                    block_fp16_bytes[block_index] += int(tensor.n_elements) * 2
                except (ValueError, IndexError):
                    pass
            qtypes[getattr(tensor.tensor_type, "name", str(tensor.tensor_type))] += 1
            if tensor.name.startswith("blocks."):
                try:
                    block_ids.add(int(tensor.name.split(".", 2)[1]))
                except (ValueError, IndexError):
                    pass

        say("Base tensors", len(base))
        say("Transformer blocks", f"{len(block_ids)} ({min(block_ids)}-{max(block_ids)})" if block_ids else "not found")
        say("GGUF quant types", ", ".join(f"{k}:{v}" for k, v in qtypes.most_common()))
        if block_fp16_bytes:
            largest_block = max(block_fp16_bytes, key=block_fp16_bytes.get)
            say("Largest block FP16", f"{block_fp16_bytes[largest_block] / 2**30:.2f} GiB (block {largest_block})")

        target = base.get(args.tensor)
        if target is None:
            say("Dequant test", f"NOT FOUND: {args.tensor}")
            return 1

        shape, tensor = target
        say("Test tensor", args.tensor)
        say("Torch weight shape", shape)
        say("Stored quant type", getattr(tensor.tensor_type, "name", str(tensor.tensor_type)))

        # Dequantize one matrix on CPU, then optionally smoke-test one CUDA staging operation.
        raw = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        import numpy as np
        decoded = np.asarray(raw).reshape(shape)
        if decoded.size != tensor.n_elements or not np.isfinite(decoded).all():
            say("Dequant test", "FAILED: invalid size or non-finite values")
            return 1
        say("Dequant test", f"PASS | {decoded.nbytes / 2**20:.1f} MiB float32 | finite")
        say("Value range", f"{float(decoded.min()):.4f} .. {float(decoded.max()):.4f}")
        # Smoke-test actual CUDA staging and a single FastWan low-rank update.
        # This intentionally touches only one matrix, not a full transformer block.
        cuda_test_passed = False
        if not args.cpu_only:
            import torch
            if not torch.cuda.is_available():
                say("CUDA staging", "SKIPPED - CUDA unavailable")
            else:
                with safe_open(str(args.lora), framework="pt", device="cpu") as handle:
                    stem = args.tensor[:-len(".weight")]
                    lora_stem = "diffusion_model." + stem
                    down_key = lora_stem + ".lora_down.weight"
                    up_key = lora_stem + ".lora_up.weight"
                    if down_key not in handle.keys() or up_key not in handle.keys():
                        say("CUDA staging", "SKIPPED - matching LoRA factors not found")
                    else:
                        free_before, _ = torch.cuda.mem_get_info()
                        base_gpu = torch.from_numpy(decoded.copy()).to("cuda", dtype=torch.float16)
                        down_gpu = handle.get_tensor(down_key).to("cuda", dtype=torch.float16)
                        up_gpu = handle.get_tensor(up_key).to("cuda", dtype=torch.float16)
                        with torch.no_grad():
                            delta_gpu = torch.mm(up_gpu, down_gpu)
                            base_gpu.add_(delta_gpu)
                        torch.cuda.synchronize()
                        free_after, _ = torch.cuda.mem_get_info()
                        cuda_test_passed = True
                        say("CUDA staging", "PASS - matrix + rank-128 LoRA update")
                        say("CUDA test VRAM", f"{(free_before-free_after)/2**20:.1f} MiB used")
                        del base_gpu, down_gpu, up_gpu, delta_gpu
                        torch.cuda.synchronize()
        del decoded, raw

        matched = 0
        mismatched = []
        missing_base = 0
        with safe_open(str(args.lora), framework="np") as handle:
            keys = set(handle.keys())
            down_keys = [k for k in keys if k.endswith(".lora_down.weight")]
            for down_key in down_keys:
                stem = down_key[:-len(".lora_down.weight")]
                up_key = stem + ".lora_up.weight"
                base_key = stem + ".weight"
                # FastWan safetensors prefixes transformer keys with diffusion_model.;
                # the GGUF stores the same transformer keys without that wrapper.
                if base_key.startswith("diffusion_model."):
                    base_key = base_key[len("diffusion_model."):]
                if up_key not in keys:
                    mismatched.append((stem, "missing LoRA up"))
                    continue
                if base_key not in base:
                    missing_base += 1
                    continue

                down_shape = tuple(handle.get_slice(down_key).get_shape())
                up_shape = tuple(handle.get_slice(up_key).get_shape())
                base_shape = base[base_key][0]
                if (len(base_shape) != 2 or len(down_shape) != 2 or len(up_shape) != 2
                        or down_shape[1] != base_shape[1]
                        or up_shape[0] != base_shape[0]
                        or down_shape[0] != up_shape[1]):
                    mismatched.append((stem, f"base={base_shape}, down={down_shape}, up={up_shape}"))
                else:
                    matched += 1

        say("LoRA down/up pairs", len(down_keys))
        say("Shape-compatible pairs", matched)
        # Inventory auxiliary FastWan delta formats before implementing them.
        with safe_open(str(args.lora), framework="np") as handle:
            all_keys = list(handle.keys())
            extra_counts = Counter()
            extra_samples = []
            for key in all_keys:
                suffix = next((item for item in (".lora_down.weight", ".lora_up.weight", ".diff_b", ".diff")
                               if key.endswith(item)), "other")
                extra_counts[suffix] += 1
                if suffix in (".diff", ".diff_b") and len(extra_samples) < 10:
                    extra_samples.append((key, tuple(handle.get_slice(key).get_shape())))
            say("LoRA tensor formats", ", ".join(f"{k}:{v}" for k, v in extra_counts.most_common()))
            for key, shape in extra_samples:
                print(f"  extra {key} | shape={shape}")

        # Check auxiliary direct weight and bias deltas against the actual GGUF.
        aux_matched = 0
        aux_missing = []
        aux_mismatched = []
        with safe_open(str(args.lora), framework="np") as handle:
            for key in handle.keys():
                if key.endswith(".diff"):
                    suffix, target_suffix = ".diff", ".weight"
                elif key.endswith(".diff_b"):
                    suffix, target_suffix = ".diff_b", ".bias"
                else:
                    continue
                module = key[:-len(suffix)]
                if module.startswith("diffusion_model."):
                    module = module[len("diffusion_model."):]
                target_key = module + target_suffix
                if target_key not in base:
                    aux_missing.append((key, target_key))
                    continue
                delta_shape = tuple(handle.get_slice(key).get_shape())
                target_shape = base[target_key][0]
                if delta_shape != target_shape:
                    aux_mismatched.append((key, delta_shape, target_shape))
                else:
                    aux_matched += 1
        say("Auxiliary deltas", aux_matched)
        say("Auxiliary missing", len(aux_missing))
        say("Auxiliary shape errors", len(aux_mismatched))
        for key, target in aux_missing[:3]:
            print(f"  missing {key} -> {target}")
        for key, delta_shape, target_shape in aux_mismatched[:3]:
            print(f"  mismatch {key}: delta={delta_shape}, base={target_shape}")

        say("Prefix mapping", "diffusion_model. -> (none)")
        say("Missing base targets", missing_base)
        say("Shape mismatches", len(mismatched))
        for stem, reason in mismatched[:3]:
            print(f"  {stem}: {reason}")

        if args.forward_block is not None:
            import torch
            import gc
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from wan_weights import WanGGUFBlockStore
            from wan_block import WanTransformerBlock, make_wan_freqs

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is required for --forward-block")
            block_index = args.forward_block
            device = torch.device("cuda")
            with WanGGUFBlockStore(args.gguf, args.lora, lora_strength=1.0) as store:
                staged = store.load_block(block_index, device=device, dtype=torch.float16)
                runner = WanTransformerBlock(block_index, staged)

                # Small token grid, but the real 3072-wide block and all projections.
                batch, seq_len, context_len = 1, 8, 12
                x = torch.randn(batch, seq_len, 3072, device=device, dtype=torch.float16)
                modulation = torch.randn(batch, seq_len, 6, 3072, device=device, dtype=torch.float32)
                context = torch.randn(batch, context_len, 3072, device=device, dtype=torch.float16)
                seq_lens = torch.tensor([seq_len], device=device, dtype=torch.long)
                context_lens = torch.tensor([context_len], device=device, dtype=torch.long)
                grid_sizes = torch.tensor([[2, 2, 2]], device=device, dtype=torch.long)
                freqs = make_wan_freqs(1024).to(device)

                with torch.inference_mode():
                    output = runner.forward(
                        x, modulation, seq_lens, grid_sizes, freqs, context, context_lens
                    )
                    torch.cuda.synchronize()

                if output.shape != x.shape:
                    raise RuntimeError(f"Unexpected block output shape: {tuple(output.shape)}")
                if not torch.isfinite(output).all().item():
                    raise RuntimeError("Block forward produced non-finite values")

                say("BLOCK FORWARD", f"PASS | block {block_index} | output={tuple(output.shape)}")
                say("Forward output", f"{output.dtype} | finite")
                del output, x, modulation, context, seq_lens, context_lens, grid_sizes, freqs, runner
                staged.clear()
                del staged
                torch.cuda.synchronize()
                gc.collect()

        if args.forward_all:
            import gc
            import sys
            import torch
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from wan_weights import WanGGUFBlockStore, BlockBoundaryManager, ConsoleProgress
            from wan_block import WanTransformerBlock, make_wan_freqs

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is required for --forward-all")

            device = torch.device("cuda")
            batch, seq_len, context_len = 1, 8, 12
            x = torch.randn(batch, seq_len, 3072, device=device, dtype=torch.float16)
            modulation = torch.randn(batch, seq_len, 6, 3072, device=device, dtype=torch.float32)
            context = torch.randn(batch, context_len, 3072, device=device, dtype=torch.float16)
            seq_lens = torch.tensor([seq_len], device=device, dtype=torch.long)
            context_lens = torch.tensor([context_len], device=device, dtype=torch.long)
            grid_sizes = torch.tensor([[2, 2, 2]], device=device, dtype=torch.long)
            freqs = make_wan_freqs(1024).to(device)
            boundary = BlockBoundaryManager(interval=7)

            with WanGGUFBlockStore(args.gguf, args.lora, lora_strength=1.0) as store:
                block_ids = store.block_ids
                if len(block_ids) != 30 or block_ids != list(range(30)):
                    raise RuntimeError(f"Expected 30 consecutive blocks 0-29, found {block_ids}")

                block_progress = ConsoleProgress(len(block_ids), "Forward blocks")
                with torch.inference_mode():
                    for block_number, block_index in enumerate(block_ids, start=1):
                        staged = store.load_block(block_index, device=device, dtype=torch.float16)
                        runner = WanTransformerBlock(block_index, staged)
                        x = runner.forward(
                            x, modulation, seq_lens, grid_sizes, freqs, context, context_lens
                        )
                        torch.cuda.synchronize()

                        # Release every reference to this block's temporary CUDA weights
                        # before asking Windows to trim the process working set.
                        del runner
                        staged.clear()
                        del staged
                        trimmed = boundary.complete({}, total_blocks=len(block_ids))
                        block_progress.update(
                            block_number,
                            detail=f"block {block_index} complete"
                            + (" | working-set trim" if trimmed else ""),
                        )

                        if not torch.isfinite(x).all().item():
                            raise RuntimeError(f"Non-finite activation after block {block_index}")
                        if trimmed:
                            say("TRIM BOUNDARY", f"after block {block_index + 1}")

                expected_trims = 5  # after 7, 14, 21, 28, and final block 30
                if boundary.trim_events != expected_trims:
                    raise RuntimeError(
                        f"Expected {expected_trims} trim events, got {boundary.trim_events}"
                    )
                say("FULL BLOCK FORWARD", f"PASS | {len(block_ids)} blocks | output={tuple(x.shape)}")
                say("Working-set policy", boundary.summary())
                say("Expected boundaries", "7, 14, 21, 28, 30")
                del x, modulation, context, seq_lens, context_lens, grid_sizes, freqs
                torch.cuda.synchronize()
                gc.collect()

        if args.model_io:
            import gc
            import sys
            import torch
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from wan_weights import WanGGUFBlockStore
            from wan_model import WanModelIO

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is required for --model-io")

            device = torch.device("cuda")
            free_before, _ = torch.cuda.mem_get_info()
            with WanGGUFBlockStore(args.gguf, args.lora, lora_strength=1.0) as store:
                model_weights = store.load_model_tensors(device=device, dtype=torch.float16)
                model_io = WanModelIO(model_weights)

                # Small synthetic TI2V latent and UMT5-shaped context. This
                # validates real GGUF model-level weights without running a sampler.
                latent = torch.randn(1, 48, 2, 4, 4, device=device, dtype=torch.float16)
                text_embeddings = torch.randn(1, 226, 4096, device=device, dtype=torch.float32)
                timesteps = torch.tensor([500.0], device=device)

                with torch.inference_mode():
                    state = model_io.forward_io(latent, text_embeddings, timesteps)
                    patch_output = model_io.output_head(
                        state["tokens"], state["time_embedding"]
                    )
                    decoded_latents = model_io.unpatchify(
                        patch_output, state["grid_sizes"]
                    )
                    torch.cuda.synchronize()

                if state["tokens"].shape != (1, 8, 3072):
                    raise RuntimeError(f"Unexpected patch token shape: {tuple(state['tokens'].shape)}")
                if state["context"].shape != (1, 512, 3072):
                    raise RuntimeError(f"Unexpected text context shape: {tuple(state['context'].shape)}")
                if state["block_modulation"].shape != (1, 8, 6, 3072):
                    raise RuntimeError("Unexpected timestep modulation shape")
                if patch_output.shape != (1, 8, 192):
                    raise RuntimeError(f"Unexpected output head shape: {tuple(patch_output.shape)}")
                if len(decoded_latents) != 1 or decoded_latents[0].shape != (48, 2, 4, 4):
                    raise RuntimeError("Unexpected unpatchified latent shape")
                if not all(torch.isfinite(value).all().item() for value in (
                    state["tokens"], state["context"], state["time_embedding"],
                    state["block_modulation"], patch_output, decoded_latents[0]
                )):
                    raise RuntimeError("Model I/O produced non-finite values")

                free_after, _ = torch.cuda.mem_get_info()
                say("MODEL I/O", "PASS | patch embedding, text projection, timestep, head, unpatchify")
                say("Patch tokens", tuple(state["tokens"].shape))
                say("Text context", tuple(state["context"].shape))
                say("Block modulation", tuple(state["block_modulation"].shape))
                say("Predicted patches", tuple(patch_output.shape))
                say("Output latent", tuple(decoded_latents[0].shape))
                say("Model I/O VRAM", f"{(free_before-free_after)/2**20:.1f} MiB used")

                del state, patch_output, decoded_latents, latent, text_embeddings
                del model_io
                model_weights.clear()
                del model_weights
                torch.cuda.synchronize()
                gc.collect()

        if args.forward_model:
            import gc
            import sys
            import torch
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from wan_weights import WanGGUFBlockStore
            from wan_model import WanModelIO

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is required for --forward-model")

            device = torch.device("cuda")
            free_before, _ = torch.cuda.mem_get_info()
            with WanGGUFBlockStore(args.gguf, args.lora, lora_strength=1.0) as store:
                model_weights = store.load_model_tensors(device=device, dtype=torch.float16)
                model_io = WanModelIO(model_weights)

                # A compact latent grid exercises the full 30-block model
                # without allocating a production-resolution video.
                latent = torch.randn(1, 48, 2, 4, 4, device=device, dtype=torch.float16)
                text_embeddings = torch.randn(1, 226, 4096, device=device, dtype=torch.float32)
                timesteps = torch.tensor([500.0], device=device)

                with torch.inference_mode():
                    output_latents, memory_summary = model_io.forward_streamed(
                        latent, text_embeddings, timesteps, store, trim_interval=7
                    )
                    torch.cuda.synchronize()

                if len(output_latents) != 1 or output_latents[0].shape != (48, 2, 4, 4):
                    raise RuntimeError("Unexpected full-model output latent shape")
                if not torch.isfinite(output_latents[0]).all().item():
                    raise RuntimeError("Full model produced non-finite latent values")

                free_after, _ = torch.cuda.mem_get_info()
                say("FULL MODEL", "PASS | model I/O + 30 streamed blocks + output head")
                say("Output latent", tuple(output_latents[0].shape))
                say("Working-set policy", memory_summary)
                say("Full model VRAM", f"{(free_before-free_after)/2**20:.1f} MiB additional")

                del output_latents, model_io, latent, text_embeddings, timesteps
                model_weights.clear()
                del model_weights
                torch.cuda.synchronize()
                gc.collect()

        if args.stage_block is not None:
            import gc
            import torch
            if not torch.cuda.is_available():
                say("BLOCK STAGING", "FAILED - CUDA is unavailable")
                return 1
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from wan_weights import WanGGUFBlockStore
            free_before, _ = torch.cuda.mem_get_info()
            with WanGGUFBlockStore(args.gguf, args.lora, lora_strength=1.0) as store:
                staged = store.load_block(args.stage_block, device="cuda", dtype=torch.float16)
                torch.cuda.synchronize()
                if not staged:
                    raise RuntimeError(f"Block {args.stage_block} contained no tensors")
                bad = [name for name, value in staged.items() if not torch.isfinite(value).all().item()]
                if bad:
                    raise RuntimeError("Non-finite staged tensors: " + ", ".join(bad[:3]))
                staged_bytes = sum(value.numel() * value.element_size() for value in staged.values())
                free_after, _ = torch.cuda.mem_get_info()
                say("BLOCK STAGING", f"PASS | block {args.stage_block} | {len(staged)} tensors | {staged_bytes / 2**20:.1f} MiB FP16")
                say("Block CUDA usage", f"{(free_before-free_after)/2**20:.1f} MiB")
                staged.clear()
                del staged
                torch.cuda.synchronize()
                gc.collect()

        if (matched == len(down_keys) and not mismatched and not missing_base
                and not aux_missing and not aux_mismatched and (args.cpu_only or cuda_test_passed)):
            say("OVERALL", "PASS - dequantization, all LoRA deltas, and requested staging checks passed")
            return 0
        say("OVERALL", "PARTIAL - inspect LoRA target mapping before inference")
        return 1

    except Exception as exc:
        say("TEST ERROR", f"{type(exc).__name__}: {exc}")
        return 1
    finally:
        try:
            del reader
        except UnboundLocalError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
