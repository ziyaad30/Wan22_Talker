from __future__ import annotations

import argparse
import collections
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULTS = {
    "gguf": Path(r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\Wan2.2-TI2V-5B-Q4_K_M.gguf"),
    "lora": Path(r"C:\Users\User\PycharmProjects\pythonProject\models\loras\Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors"),
    "vae": Path(r"C:\Users\User\PycharmProjects\pythonProject\models\vae_approx\lighttaew2_2.safetensors"),
    "text": Path(r"C:\Users\User\PycharmProjects\pythonProject\models\clip\umt5-xxl-encode-only-Q4_K_M.gguf"),
}

def line(label, value):
    print(f"{label:<19} {value}")

def file_status(label, path):
    if path.is_file():
        size = path.stat().st_size
        line(label, f"FOUND | {size / (1024 ** 3):.2f} GiB | {path}")
        return True
    line(label, f"MISSING | {path}")
    return False

def check_environment():
    print("\n[ENVIRONMENT]")
    line("Python", sys.version.split()[0])
    line("Platform", sys.platform)

    try:
        import torch
        line("PyTorch", torch.__version__)
        line("CUDA available", torch.cuda.is_available())
        if torch.cuda.is_available():
            line("GPU", torch.cuda.get_device_name(0))
            free, total = torch.cuda.mem_get_info()
            line("VRAM free/total", f"{free / 2**30:.2f}/{total / 2**30:.2f} GiB")
            line("CUDA capability", torch.cuda.get_device_capability(0))
    except Exception as exc:
        line("PyTorch", f"ERROR: {type(exc).__name__}: {exc}")

    try:
        import llama_cpp
        line("llama_cpp", getattr(llama_cpp, "__version__", "installed"))
        line("llama_encode API", hasattr(llama_cpp, "llama_encode"))
    except Exception as exc:
        line("llama_cpp", f"UNAVAILABLE: {type(exc).__name__}: {exc}")

    try:
        import gguf
        line("gguf package", getattr(gguf, "__version__", "installed"))
        line("GGUFReader", hasattr(gguf, "GGUFReader"))
    except Exception as exc:
        line("gguf package", f"UNAVAILABLE: {type(exc).__name__}: {exc}")

    try:
        import safetensors
        line("safetensors", getattr(safetensors, "__version__", "installed"))
    except Exception as exc:
        line("safetensors", f"UNAVAILABLE: {type(exc).__name__}: {exc}")

    try:
        import psutil
        mem = psutil.virtual_memory()
        line("System RAM", f"{mem.available / 2**30:.2f}/{mem.total / 2**30:.2f} GiB available/total")
    except Exception:
        line("System RAM", "psutil unavailable")

    line("Windows trim API", "available" if os.name == "nt" else "not applicable")

def inspect_gguf(path: Path, label: str):
    print(f"\n[{label}]")
    if not path.is_file():
        line("Status", "SKIPPED - file missing")
        return

    try:
        from gguf import GGUFReader
    except Exception as exc:
        line("Status", f"SKIPPED - install/import gguf failed: {exc}")
        return

    try:
        reader = GGUFReader(str(path), "r")
        tensors = reader.tensors
        line("Tensor count", len(tensors))
        line("Metadata fields", len(reader.fields))
        if getattr(inspect_gguf, "show_model_tensors", False):
            model_tensors = [t for t in tensors if not re.match(r"^blocks\\.\\d+\\.", str(t.name))]
            print("Non-block model tensors:")
            for tensor in model_tensors:
                shape = tuple(int(x) for x in reversed(tensor.shape))
                tensor_type = getattr(tensor.tensor_type, "name", str(tensor.tensor_type))
                print(f"  {tensor.name} | torch_shape={shape} | {tensor_type}")

        for key in sorted(reader.fields):
            if key.startswith(("general.", "wan.", "clip.", "t5.")):
                field = reader.fields[key]
                value = getattr(field, "contents", None)
                if callable(value):
                    value = value()
                if value is None:
                    value = getattr(field, "data", None)
                if hasattr(value, "tolist"):
                    value = value.tolist()
                if isinstance(value, (list, tuple)) and len(value) > 8:
                    value = value[:8]
                line(f"meta {key}", str(value)[:180])

        type_counts = collections.Counter()
        prefixes = collections.Counter()
        blocks = set()
        samples = []
        for tensor in tensors:
            name = str(tensor.name)
            ttype = getattr(tensor, "tensor_type", "unknown")
            type_counts[str(ttype)] += 1
            prefix = name.split(".", 1)[0]
            prefixes[prefix] += 1
            match = re.search(r"(?:blocks|layers)\.(\d+)", name)
            if match:
                blocks.add(int(match.group(1)))
            if len(samples) < 6:
                shape = tuple(int(x) for x in tensor.shape)
                samples.append((name, shape, str(ttype)))

        line("Block indices", f"{len(blocks)} distinct" + (f", range {min(blocks)}-{max(blocks)}" if blocks else ""))
        line("Tensor types", ", ".join(f"{k}:{v}" for k, v in type_counts.most_common(8)))
        line("Name prefixes", ", ".join(f"{k}:{v}" for k, v in prefixes.most_common(10)))
        print("Tensor samples:")
        for name, shape, ttype in samples:
            print(f"  {name} | shape={shape} | type={ttype}")
        del reader
    except Exception as exc:
        line("Status", f"READ ERROR: {type(exc).__name__}: {exc}")

def inspect_safetensors(path: Path, label: str, limit: int = 16):
    print(f"\n[{label}]")
    if not path.is_file():
        line("Status", "SKIPPED - file missing")
        return

    try:
        from safetensors import safe_open
        with safe_open(str(path), framework="np") as handle:
            keys = list(handle.keys())
            line("Tensor count", len(keys))
            try:
                metadata = handle.metadata() or {}
                if metadata:
                    line("Metadata", str(metadata)[:300])
            except Exception:
                pass

            prefixes = collections.Counter()
            pairs = collections.Counter()
            rows = []
            for key in keys:
                prefixes[key.split(".", 1)[0]] += 1
                low = key.lower()
                if "lora_a" in low or "lora_down" in low:
                    pairs["A/down"] += 1
                elif "lora_b" in low or "lora_up" in low:
                    pairs["B/up"] += 1
                try:
                    shape = tuple(handle.get_slice(key).get_shape())
                except Exception:
                    shape = ("shape unavailable",)
                if len(rows) < limit:
                    rows.append((key, shape))

            line("Key prefixes", ", ".join(f"{k}:{v}" for k, v in prefixes.most_common(8)))
            if pairs:
                line("LoRA factors", ", ".join(f"{k}:{v}" for k, v in pairs.items()))
            print("Tensor samples:")
            for key, shape in rows:
                print(f"  {key} | shape={shape}")
    except Exception as exc:
        line("Status", f"READ ERROR: {type(exc).__name__}: {exc}")

def main():
    parser = argparse.ArgumentParser(description="Inspect Wan2.2 local assets without loading model weights into RAM/VRAM.")
    parser.add_argument("--gguf", type=Path, default=DEFAULTS["gguf"])
    parser.add_argument("--lora", type=Path, default=DEFAULTS["lora"])
    parser.add_argument("--vae", type=Path, default=DEFAULTS["vae"])
    parser.add_argument("--text", type=Path, default=DEFAULTS["text"])
    parser.add_argument("--sample-limit", type=int, default=6)
    parser.add_argument("--model-tensors", action="store_true", help="List all non-transformer GGUF tensors and their shapes/types")
    args = parser.parse_args()

    print("Wan22_Talker reusable asset probe")
    check_environment()

    print("\n[LOCAL FILES]")
    file_status("Wan2.2 GGUF", args.gguf)
    file_status("FastWan LoRA", args.lora)
    file_status("Approx VAE", args.vae)
    file_status("UMT5 GGUF", args.text)

    inspect_gguf.show_model_tensors = args.model_tensors
    inspect_gguf(args.gguf, "WAN2.2 GGUF")
    inspect_safetensors(args.lora, "FASTWAN LORA", args.sample_limit)
    inspect_safetensors(args.vae, "LIGHT TAE VAE", args.sample_limit)
    inspect_gguf(args.text, "UMT5 GGUF")

    print("\n[END]")
    print("No model weights were loaded into CUDA. No files were changed.")

if __name__ == "__main__":
    main()
