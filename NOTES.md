# Wan22_Talker — Project Notes

## Goal

Build a standalone, local audio-driven human video generator around the user's existing Wan2.2 TI2V-5B setup. The target is natural speech-driven movement beyond FLOAT-style head-only motion, with upper-body gestures as the first practical target and broader full-body motion investigated where the model supports it.

The application should run on the user's Windows 11 machine with a GTX 1650 4 GB VRAM and 16 GB system RAM. Treat the published VRAM requirements of source projects as reference points, not automatic blockers: the user's existing low-VRAM/offloading approach must be evaluated before ruling anything out.

## Repository rules

- Read and follow `RULES.md` before starting work.
- When the user reports a test succeeded, immediately continue with the next logical test or implementation step.
- Keep responses concise and provide complete, ready-to-run files when code changes are needed.
- The user's local repository already has the required Python packages installed. **Do not create or request a `requirements.txt`** unless the user later explicitly asks for one.
- Do not replace the working ComfyUI setup. Use it as a reference for model files, settings, and expected behavior; the intended deliverable is a standalone application.

## Additional local Wan2.2 asset — user-confirmed

- Wan2.2 approximate/lightweight VAE asset: `C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\vae_approx\\lighttaew2_2.safetensors`

Treat this as the user's existing Wan2.2 VAE-approximation asset. Inspect its actual role and expected interface in the old workflow/source before integrating it; do not assume it is interchangeable with the full Wan2.2 VAE checkpoint. Reuse it if it is the correct decoder for the existing workflow.

## Working text encoder — user-provided and verified

The repository contains `text_encoder_test.py`, which already successfully implements the user's UMT5 GGUF text-encoding path using their custom `llama_cpp` low-level API. Reuse this implementation as the starting point; do not replace it with a ComfyUI text-encoder node or an unrelated encoder stack.

Exact local model path (user-confirmed):

`C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\clip\\umt5-xxl-encode-only-Q4_K_M.gguf`

The folder name `clip` is intentional for this machine; do not rename or relocate the file. Update the script's default model path to this exact path (while keeping it configurable). Preserve its current low-level loading, `llama_encode`, per-token embedding extraction, and target-length padding behavior unless testing demonstrates a specific incompatibility with the standalone Wan2.2 pipeline.

## Immediate priority — make the existing Wan2.2 5B pipeline work standalone

This is the next task and takes priority over TalkVerse research or downloading:

1. Build a native, no-ComfyUI inference path that loads the user's existing Wan2.2 TI2V-5B Q4_K_M GGUF and applies the existing FastWan LoRA.
2. Integrate the existing `lighttaew2_2.safetensors` asset according to its actual role in the old workflow. Identify whether it is the preview/approximate decoder or whether another VAE component is also required.
3. Preserve the old workflow's 3-step, CFG-free behavior as the default, while supporting configurable 3–8 sampling steps. The original 3-step sigma preset must remain unchanged; verify output dimensions, frame count, sampler, scheduler, and LoRA strength against the workflow when available.
4. First establish functional equivalence; then profile and optimize the standalone path without changing generation behavior.
5. Keep TalkVerse integration and its downloader out of this immediate baseline milestone. Return to them only after the standalone Wan2.2 5B baseline works.

### Existing ComfyUI performance reference

The user's current ComfyUI run reports:

- Video duration: approximately 4 seconds.
- Prompt execution time: **119.65 seconds** (about 2 minutes).

Use this as the initial performance reference for the equivalent standalone generation. Record actual end-to-end time and stage timings separately. Do not promise a speedup before measuring; the first objective is to reproduce the working output and then identify where time is spent.

## Exact local model paths (user-confirmed)

Use these paths as the initial defaults on the user's Windows machine:

- FastWan LoRA: `C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\loras\\Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors`
- Wan2.2 TI2V-5B GGUF: `C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\Wan2.2-TI2V-5B-Q4_K_M.gguf`

Keep both paths configurable in the standalone application. Do not move, rename, duplicate, or redownload these existing files.

## Mandatory standalone-loader requirement

- Make the Wan2.2 TI2V-5B Q4_K_M GGUF work through a native standalone Python inference path.
- Do **not** use ComfyUI nodes, ComfyUI workflows, or require ComfyUI to be installed or running. The old workflow is only a behavioral/settings reference.
- Implement or adapt the GGUF loading, quantized weight access, transformer execution, and FastWan LoRA application directly in the standalone project. Inspect the GGUF tensor layout and available Python/runtime libraries before choosing the loader; do not assume a ComfyUI-specific loader can be reused.
- Preserve the existing 3-step, CFG-free FastWan target and the required Krea-style seven-block/final-boundary host working-set trimming policy.

## Current implementation progress

- FastWan flow-LCM sampler supports configurable 3–8 steps; the original 3-step schedule remains the default and unchanged.
- `wan_pipeline.py` connects the sampler to `WanModelIO.forward_streamed()`: one full 30-block streamed model evaluation per sampling step, with no unconditional CFG pass.
- `tests/wan_runtime_test.py --pipeline-unit` passed at 3 and 8 steps without loading model assets.
- Use the user-confirmed `C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\vae_approx\\lighttaew2_2.safetensors` LightTAE asset for image encoding and video decoding. Do not require or substitute the original Wan2.2 VAE.
- Added `wan_vae.py` with standalone LightTAE decoder and TAE image encoder implementations. `--vae-unit` loads the user's `lighttaew2_2.safetensors` asset for encoding and decoding, checks 48-channel latent geometry, and runs a CPU encode/decode smoke test.
- Next: run `--vae-unit`; then wire TAE image encoding and correct first-frame latent/timestep conditioning into the denoiser. T2V/I2V MP4s must both be verified before TalkVerse.


- FastWan flow-LCM sampler supports configurable 3–8 steps; the original 3-step schedule remains the default and unchanged.
- `wan_pipeline.py` now connects the sampler to `WanModelIO.forward_streamed()`: one full 30-block streamed model evaluation per sampling step, with no unconditional CFG pass.
- `tests/wan_runtime_test.py --pipeline-unit` exercises the adapter at 3 and 8 steps without loading model assets.
- Next: run the adapter unit test, then implement and validate the VAE encode/decode path before attempting real T2V output. Do not move to TalkVerse until playable T2V and I2V videos are verified.

## TalkVerse LoRA downloader deliverable

After inspecting the official TalkVerse repository and identifying the exact published TalkVerse-5B LoRA checkpoint and its required companion files:
- Create a ready-to-run Python download script in this repository for downloading the TalkVerse LoRA from its official source.
- The script must download only the required TalkVerse checkpoint (plus any explicitly required companion asset identified by the source review), use a clear configurable destination under the user's existing models directory, show concise download progress, and support resuming an interrupted download where the hosting service permits it.
- Do not download the Wan2.2 base GGUF or FastWan LoRA again; the user already has those files at the paths above.
- Verify the official asset URL, filename, and expected file size/checksum when published before writing the downloader. Do not invent a Hugging Face repo, filename, or URL.
- Keep downloading separate from inference startup; do not silently trigger a large model download when the application launches.

## Existing model setup (user-confirmed)

### Wan2.2 base model

- Repository: https://huggingface.co/unsloth/Wan2.2-TI2V-5B-GGUF
- File: `Wan2.2-TI2V-5B-Q4_K_M.gguf`
- Quantization: Q4_K_M GGUF.

### Fast inference LoRA

- Repository: https://huggingface.co/Kijai/WanVideo_comfy
- File: `FastWan/Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors`
- User's old ComfyUI workflow used **3 sampling steps**, not 4.
- Preserve the user's CFG-free workflow: do not add classifier-free guidance or an unconditional second model pass. The intended fast baseline is 3 steps with the FastWan LoRA, subject to verifying the exact sampler/denoising settings from the old workflow if needed.

### Audio-driven component under investigation

TalkVerse is an audio-driven LoRA/pipeline built on Wan2.2 TI2V-5B, not a standalone video backbone. Its documented components include:
- Wan2.2 TI2V-5B as the base video model.
- TalkVerse-5B LoRA weights.
- Wav2Vec2 audio encoder.
- Additional S2V/audio-conditioning pipeline code.

Official project: https://github.com/snap-research/TalkVerse

Do not assume TalkVerse is a drop-in LoRA for the user's GGUF loader. Inspect the actual TalkVerse implementation before deciding how to integrate it. In particular, identify the audio feature path, added modules/attention layers, LoRA target keys, weight-loading assumptions, and any non-LoRA trainable weights.

## Key compatibility questions

1. Can the user's Q4_K_M GGUF base be loaded by a standalone Python pipeline without ComfyUI?
2. Does TalkVerse's audio-conditioning implementation require model modules or weight tensors that are absent from the ordinary Wan2.2 TI2V-5B architecture?
3. Are TalkVerse's LoRA target names and tensor shapes compatible with the GGUF base architecture?
4. Can the TalkVerse conditioning modules be integrated while keeping the base model quantized and using the user's existing memory/offload strategy?
5. Can the FastWan 3-step LoRA and TalkVerse audio LoRA be applied together? Check for overlapping target modules, scaling assumptions, and compatibility before attempting to combine them.
6. Does the TalkVerse method fundamentally depend on a different sampling schedule, CFG behavior, or chunk/history strategy? Preserve the user's CFG-free 3-step target if technically valid; do not silently change it.
7. What motion does TalkVerse actually produce in practice? Evaluate speaking, head/shoulder motion, arm/hand gestures, and full-body movement separately. Do not promise full-body animation based on the phrase "audio-driven."

## Development approach

### Phase 1 — Establish the existing baseline

- Inspect the repository and local project layout before adding code.
- Identify the user's existing Python environment and installed packages; do not reinstall dependencies unnecessarily.
- Record the exact existing GGUF loader, text encoder, sampler, scheduler, dimensions, frame count, and FastWan LoRA strength from the old ComfyUI workflow when the user provides the workflow or settings.
- Build a minimal standalone baseline that loads the same GGUF and FastWan LoRA, runs the same **3-step, CFG-free** generation path, and produces a video comparable to the existing workflow.
- Keep this baseline isolated and testable before introducing audio conditioning.

### Phase 2 — Inspect and map TalkVerse

- Read TalkVerse's README, inference entry point, S2V pipeline, model definitions, audio encoder setup, and checkpoint-loading code.
- Trace audio from WAV input through Wav2Vec2 features to the exact Wan transformer blocks that consume those features.
- Compare TalkVerse checkpoint keys/shapes against the base Wan2.2 model and FastWan LoRA targets.
- Document which parts can be reused as-is, which require adaptation for GGUF, and which cannot be supported without changing the model loader.
- Do not download or load large checkpoints until this code-level compatibility review identifies what is actually needed.

### Phase 3 — Minimal audio-conditioning proof

- Start with a short, low-resolution, low-frame-count test using one portrait image and one speech WAV.
- Verify that the audio encoder runs and that audio features reach the intended model layers.
- Confirm that generated mouth motion follows speech and that motion is not limited to a static face/head.
- Compare 3-step output against a higher-step diagnostic run only if needed to determine whether the FastWan LoRA is compatible with TalkVerse. The production target remains 3 steps and no CFG unless tests prove that combination invalid.
- Keep diagnostics concise: show stage/progress, timings, VRAM/RAM use, and a short error trace rather than dumping model tensors or huge logs.

### Phase 4 — Standalone application

Only after the inference path is proven:
- Add a simple local UI for source image, audio file, prompt, output location, and generation settings.
- Display clear generation stages and progress.
- Persist user settings locally.
- Keep model paths configurable and avoid duplicating large model files.
- Expose only controls that are supported by the implemented pipeline.



## Required low-RAM working-set policy — Krea 2 reference

Reference review: [lite_video development notes — Krea 2 LowVRAM reference review / block-interval working-set trimming](https://github.com/ziyaad30/lite_video/blob/main/dev_notes.md#krea-2-lowvram-reference-review--block-interval-working-set-trimming-2026-12-13).

**Apply the same memory-management strategy to this project, adapted to the actual Wan2.2 model and loader.** This is an engineering reference only: do not copy, port, import, or reuse implementation code from Krea or another repository. Implement the behavior independently in Wan22_Talker.

Required policy for sequential transformer execution:

1. Keep the GGUF reader/mapping and tensor-index structures alive across the complete denoising run. Do not reopen the GGUF for every block or denoising step.
2. Keep GGUF weight payloads CPU/mmap-backed. Stage/dequantize only the active block's required weights onto CUDA, execute that block, then release its temporary GPU weights before advancing.
3. After every **7 completed transformer blocks**, call Windows `psapi.EmptyWorkingSet` to ask Windows to evict reclaimable process pages, and run `gc.collect()` at the same boundary.
4. Always perform the working-set trim and Python garbage collection at the final block boundary, even when the total block count is not divisible by 7. Avoid duplicate final-boundary events if the last block also lands on an interval boundary.
5. This host working-set trim is separate from CUDA allocator cleanup. Do not put `torch.cuda.empty_cache()` or repeated cache-clearing calls in the per-block/denoising hot loop. CUDA cleanup belongs at genuine stage boundaries.
6. Preserve live activations, residual streams, conditioning, and other state needed by subsequent blocks. Working-set trimming must not invalidate live tensors or model/index mappings.
7. Keep a VRAM safety guard and assert that temporary per-block CUDA weights are released at each block boundary. Report concise counts for completed blocks and working-set trim events.

The interval is **7 completed blocks**, not every block. The final boundary is unconditional. On non-Windows platforms, isolate the Windows API call behind a supported-platform check and report that trimming is unavailable; do not silently claim it ran.

The Krea reference also describes bounded row-tile dequantization for large projections. Treat that as a separate optimization to investigate against the actual Wan2.2 GGUF tensor layouts and projection operations; do not assume it is already implemented or required for the first baseline.

This policy is mandatory for the standalone low-VRAM execution path, including the initial baseline where the loader architecture permits it. If the existing GGUF backend prevents retaining mappings or staging individual blocks, document the exact limitation and adapt the backend rather than silently switching to full-model GPU residency.

## Required sequential model-stage lifecycle — low VRAM

The generation pipeline must avoid keeping the text encoder, VAE, and diffusion transformer resident together on the 4 GB GPU. Use explicit stage ownership and unload each component before the next stage:

1. **Load text encoder** (UMT5 GGUF), encode the prompt, retain only the resulting text-conditioning embeddings, then unload the text encoder and release its runtime/context resources.
2. **Load VAE only when input-image encoding is required.** For image-to-video / TI2V input, encode the source image into latent space, retain the latent, then unload the VAE before denoising. For pure text-to-video, skip this pre-sampling VAE stage entirely.
3. **Run the sampler** with the Wan GGUF + FastWan LoRA using the existing sequential transformer-block staging and seven-block/final working-set trim policy. The text embeddings and optional input latent remain resident as conditioning; do not reload the text encoder or VAE during sampling.
4. **Load VAE for final latent decoding**, decode the generated latent to video frames, then unload the VAE and release its runtime resources.

The intended image-conditioned lifecycle is therefore:

`Load text encoder → encode prompt → unload text encoder → load VAE → encode source image → unload VAE → run sampler → load VAE → decode video → unload VAE`

For text-to-video, omit the first VAE load/encode/unload segment. The final VAE load is still required to decode the sampled latent.

Keep stage boundaries explicit in logs and report elapsed time / peak VRAM per stage. Do not assume the approximate `lighttaew2_2.safetensors` asset is a full VAE; verify whether it is suitable for final decode or preview only before using it in this lifecycle.

## Performance and implementation constraints

- Prioritize reusing the existing Q4_K_M GGUF and FastWan LoRA.
- Preserve the user's CFG-free 3-step setup as the target baseline.
- Use sequential/offloaded loading where appropriate; avoid assuming the full model and all encoders must remain resident on the 4 GB GPU simultaneously.
- Avoid pinned-memory assumptions and unnecessary cache-clearing calls.
- Do not add arbitrary timeouts to generation or queue handling.
- Do not add audio generation: this project takes an existing audio file as input and generates video only.
- Avoid ComfyUI as the end-user interface.
- Do not create `requirements.txt`; the local environment already has the dependencies.

## Model-level Wan I/O implementation

- The user confirmed that `lighttaew2_2.safetensors` is their working ComfyUI VAE. Treat it as the working VAE; do not re-question its basic functionality.
- Added `WanGGUFBlockStore.load_model_tensors()` to stage the 15 non-block GGUF tensors separately from the 30 streamed transformer blocks.
- Added `wan_model.py` with TI2V-5B model-level operations based on the official Wan2.2 model structure: 48-channel Conv3D patch embedding (1×2×2), UMT5 text projection (4096→3072), sinusoidal timestep embedding and six-way block modulation, output head (3072→192), and latent unpatchification.
- Added `--model-io` to the existing reusable runtime test. It runs the model-level operations with small synthetic tensors on CUDA and checks exact intermediate/output shapes and finite values. It does not run denoising or decode through the VAE.
- Next validation: `python tests\\wan_runtime_test.py --model-io`.
- After this passes, integrate model I/O with the existing 30-block streamed execution into one complete Wan forward pass. The sampler and VAE decode remain subsequent stages.

## Complete streamed model forward

- Added `WanModelIO.forward_streamed()`: model-level patch/text/time embedding, all 30 transformer blocks staged one at a time, output head, and unpatchification.
- The 30-block loop uses the existing seven-block/final-boundary trim manager and reports per-block staging progress plus overall transformer progress, elapsed time, and ETA.
- Added `--forward-model` to the existing runtime test. It uses a compact synthetic latent grid and synthetic UMT5-shaped embeddings with the actual GGUF + FastWan weights; it validates the full forward path without a production-resolution allocation or sampler.
- Official Wan2.2 TI2V-5B config confirms 30 blocks, width 3072, FFN 14336, 24 heads, patch size (1,2,2), VAE stride (4,16,16), and 48-channel latent model. Official model source confirms the text/time embedding sequence, six-way modulation, output head, and unpatchify layout.
- TI2V input/output latent channel count is 48. For image conditioning, encode the source image to a 48-channel latent and apply the model's first-frame conditioning/timestep strategy; do not concatenate a second 48-channel tensor and accidentally create a 96-channel patch input.
- Run next: `python tests\\wan_runtime_test.py --forward-model`.
- This is a backbone forward validation only. It is not yet a denoising/sampler test or a VAE encode/decode test.

## Current status

- [x] Read `RULES.md`.
- [x] Confirmed the exact user-provided Wan2.2 GGUF filename and FastWan LoRA filename.
- [x] Corrected the workflow target from 4 steps to **3 steps**.
- [x] Recorded CFG-free inference as a required target.
- [ ] Inspect repository's existing files and local project structure before implementation.
- [ ] Build and validate the standalone Wan2.2 5B + FastWan + correct VAE baseline before any TalkVerse work.
- [ ] Inspect TalkVerse source code and checkpoint architecture (after the standalone Wan2.2 baseline works).
- [ ] Verify the official TalkVerse-5B LoRA asset URL, filename, and required companion files (after baseline).
- [ ] Create a resumable, progress-reporting Python downloader for the verified TalkVerse asset(s) (after baseline).
- [ ] Determine GGUF + TalkVerse + FastWan compatibility.
- [ ] Implement native standalone GGUF loading/inference without ComfyUI nodes and establish the 3-step CFG-free baseline.
- [ ] Implement and test minimal audio-conditioning path.
- [ ] Build the local UI after inference is working.

## Working principle

Do not guess compatibility from model names or marketing descriptions. Inspect source code and tensor layouts, make the smallest testable change, and preserve the working baseline. If a combination is incompatible, identify the exact incompatibility and the least disruptive alternative before changing the user's setup.


## Initial reusable tests added

- Added `tests/wan_probe.py` as the single first-stage asset/runtime probe.
- It checks the Python/CUDA environment and local asset paths, then reads GGUF metadata/tensor indexes and Safetensors key/shape metadata without loading model weights into CUDA.
- Run from the repository root with: `python tests\\wan_probe.py`.
- This is intentionally one reusable diagnostic script, not a collection of one-off tests.
- The next script will be an actual runtime/load test, written only after the probe output establishes the installed GGUF reader/runtime APIs and the real tensor layouts.


## Runtime compatibility test added

The second and final reusable test script is `tests/wan_runtime_test.py`.

Run from the repository root:

```powershell
python tests\wan_runtime_test.py
```

It performs a CPU-only dequantization check on one selected GGUF matrix and compares every FastWan LoRA down/up pair against the corresponding base matrix dimensions. It does not load the model into CUDA or modify any model files. It reports only aggregate counts and a short mismatch sample.

The first probe was also corrected to call GGUF metadata field contents and now defaults to six tensor samples to keep output compact.

## Runtime staging smoke test

The reusable `tests/wan_runtime_test.py` now also estimates the largest transformer block's FP16 resident size and, by default, performs a CUDA smoke test using one 3072x3072 base matrix plus its rank-128 FastWan LoRA update. It does not stage a full block or run inference. Use `--cpu-only` to skip CUDA staging.

## FastWan sampler implementation

- The standalone sampler is implemented in `wan_sampler.py`.
- FastWan TI2V-5B uses the documented three-step flow-LCM preset:
  `sigmas = [1.0, 0.757, 0.522, 0.0]`.
- The sampler performs exactly one conditional model evaluation per step. CFG scale 1.0 is the no-guidance case; no unconditional prompt or second model pass is used.
- For the Wan flow prediction, convert model flow output to the denoised estimate as `x0 = x - sigma * flow`. For each nonterminal LCM step, update `x = (1 - sigma_next) * x0 + sigma_next * noise`; the terminal step returns `x0`.
- Noise is generated from a reproducible per-run seed. The sampler reports per-step elapsed time and ETA.
- The exact FastWan preset and LCM method are documented in the stable-diffusion.cpp Wan guide; the flow-LCM update is implemented in its `sample_lcm` routine. References:
  - https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/wan.md
  - https://github.com/leejet/stable-diffusion.cpp/blob/master/src/runtime/denoiser.hpp
- Run the lightweight sampler unit test without loading the large model assets:
  `python tests\\wan_runtime_test.py --sampler-unit`
- This unit test validates the sigma schedule, intermediate and terminal update equations, and exactly three single-pass model calls. It does not yet run the real Wan model or verify VAE output.

## LightTAE validation and image-conditioned pipeline

- [x] The local `python tests\\wan_runtime_test.py --vae-unit` passed: raw TAE image encode, strict LightTAE decoder checkpoint load, video decode, finite pixel range, and encode/decode geometry.
- Fixed decoder `TGrow` routing to match LightX2V's temporal channel expansion and frame split.
- Matched LightX2V's Wan2.2 tiny-TAE encoder contract: encoder returns raw TAE latents; Wan mean/std denormalization is a decoder input operation, not an encoder post-processing step.
- Added `denoise_image_to_video()`: it fixes the first latent frame to the encoded image latent after every sampler update and sets the first-frame spatial patch-token timesteps to zero. Other frame tokens receive the current `sigma * 1000`.
- The text-to-video path remains available through `denoise_text_to_video()`; both paths use one conditional streamed forward per step and the existing 3–8 step schedules.
- Extended the existing `--pipeline-unit` test to verify both T2V and I2V behavior, first-frame preservation, per-token timestep layout, and 3/8-step T2V coverage.
- Next local validation: `python tests\\wan_runtime_test.py --pipeline-unit`. Then proceed to the actual T2V generation entry point and end-to-end MP4 validation.


## Standalone generation entry point

- Added `generate.py`, a no-ComfyUI command-line entry point for both T2V and I2V.
- It reuses the verified low-level UMT5 encoder, LightTAE encoder/decoder, streamed GGUF + FastWan loader, and 3–8 step sampler.
- Stage order follows the low-VRAM lifecycle: text encode and release; optional image encode and release; streamed denoising; decoder load only after the denoiser is released; video-only MP4 mux through FFmpeg.
- Defaults are deliberately small for the first GTX 1650 end-to-end run: 256×256, 17 frames, 16 fps, 3 steps. Width and height must be multiples of 32 because the 16× VAE latent grid is patchified in 2×2 spatial patches.
- T2V example:
  `python generate.py --prompt "A person walking through a quiet street, cinematic natural movement." --output-dir outputs`
- I2V example:
  `python generate.py --prompt "The person slowly turns toward the camera and smiles." --image "C:\\path\\to\\source.jpg" --output-dir outputs`
- The CLI exposes model paths, dimensions, frame count, FPS, seed, LoRA strength, FFmpeg path, and 3–8 sampler steps. It writes video only (no audio).
- Next: run `python generate.py --help`, then a small T2V generation and an I2V generation locally. These are the first end-to-end model runs; unit-test success does not establish that MP4 generation has succeeded.


## Streamed-forward synchronization optimization
- The streamed transformer must not call `torch.cuda.synchronize()` or force a `.item()` readback after every block. CUDA operations on the current stream are already ordered; per-block host waits serialize CPU staging against GPU execution.
- Keep the required seven-block/final host working-set trim and garbage-collection boundaries. Validate finite output once after the complete 30-block model evaluation rather than synchronizing for an activation check after every block.
- The standalone 4 GB GTX 1650 path remains one-block-at-a-time; do not cache all dequantized FP16 transformer blocks in RAM or GPU memory.
