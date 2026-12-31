from __future__ import annotations

import ctypes
import gc
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import torch
from safetensors import safe_open


DEFAULT_GGUF = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\Wan2.2-TI2V-5B-Q4_K_M.gguf"
)
DEFAULT_LORA = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\loras\Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors"
)




def format_duration(seconds: float) -> str:
    """Format a duration compactly as seconds, minutes, or hours."""
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


class ConsoleProgress:
    """Compact terminal progress with elapsed time, rate, and ETA."""

    def __init__(self, total: int, label: str, width: int = 24) -> None:
        self.total = max(1, int(total))
        self.label = label
        self.width = width
        self.started = time.perf_counter()
        self.last_line = 0

    def update(self, current: int, detail: str = "") -> None:
        current = min(max(int(current), 0), self.total)
        elapsed = time.perf_counter() - self.started
        # `current` is completed block forwards across every sampling step,
        # not a per-step block counter. ETA therefore scales to the full run.
        seconds_per_block_forward = elapsed / current if elapsed > 0 and current else 0.0
        remaining = (self.total - current) * seconds_per_block_forward
        filled = int(self.width * current / self.total)
        bar = "#" * filled + "-" * (self.width - filled)
        line = (
            f"{self.label} [{bar}] {current}/{self.total} "
            f"| {elapsed:,.1f}s elapsed | ETA {format_duration(remaining)}"
        )
        if detail:
            line += f" | {detail}"
        print("\r" + line, end="", flush=True)
        self.last_line = len(line)
        if current >= self.total:
            print(flush=True)


class WanGGUFBlockStore:
    """
    CPU/mmap-backed GGUF store with on-demand, one-block CUDA staging.

    FastWan support includes all three tensor forms:
      * lora_up @ lora_down -> module weight
      * .diff               -> module weight
      * .diff_b             -> module bias

    Tensor names returned by load_block() retain their GGUF names, e.g.
    "blocks.0.cross_attn.k.weight".
    """

    def __init__(
        self,
        gguf_path: str | Path = DEFAULT_GGUF,
        lora_path: str | Path = DEFAULT_LORA,
        lora_strength: float = 1.0,
    ) -> None:
        self.gguf_path = Path(gguf_path)
        self.lora_path = Path(lora_path)
        self.lora_strength = float(lora_strength)

        if not self.gguf_path.is_file():
            raise FileNotFoundError(self.gguf_path)
        if not self.lora_path.is_file():
            raise FileNotFoundError(self.lora_path)

        # Keep the reader alive for the complete runtime. GGUFReader retains
        # its backing mapping and tensor index; do not reopen it per block.
        self.reader = gguf.GGUFReader(str(self.gguf_path), "r")
        self.tensors: dict[str, Any] = {t.name: t for t in self.reader.tensors}
        self.block_names: dict[int, list[str]] = defaultdict(list)

        for name in self.tensors:
            if name.startswith("blocks."):
                parts = name.split(".", 2)
                if len(parts) == 3 and parts[1].isdigit():
                    self.block_names[int(parts[1])].append(name)

        if not self.block_names:
            raise RuntimeError("No Wan transformer blocks found in the GGUF.")

        self.block_ids = sorted(self.block_names)

        # Keep the adapter file open too; only individual tensors are read
        # when their corresponding transformer block is staged.
        self._lora_context = safe_open(
            str(self.lora_path), framework="pt", device="cpu"
        )
        self.lora = self._lora_context.__enter__()
        self.lora_keys = set(self.lora.keys())

    def close(self) -> None:
        if getattr(self, "lora", None) is not None:
            self._lora_context.__exit__(None, None, None)
            self.lora = None
        # Keep references alive until close() is explicitly called.
        self.tensors.clear()
        self.reader = None

    def __enter__(self) -> "WanGGUFBlockStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @staticmethod
    def _decode_gguf_tensor(tensor: Any) -> np.ndarray:
        decoded = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        shape = tuple(int(v) for v in reversed(tensor.shape))
        array = np.asarray(decoded, dtype=np.float32).reshape(shape)
        if not np.isfinite(array).all():
            raise RuntimeError(f"Non-finite values found in GGUF tensor: {tensor.name}")
        return array

    @staticmethod
    def _adapter_prefix(base_name: str) -> str:
        return "diffusion_model." + base_name

    def _read_lora_tensor(
        self, key: str, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        value = self.lora.get_tensor(key)
        return value.to(device=device, dtype=dtype, non_blocking=False)

    def _apply_weight_adapter(
        self, base_name: str, weight: torch.Tensor, device: torch.device
    ) -> None:
        if not base_name.endswith(".weight"):
            return

        module = base_name[:-len(".weight")]
        prefix = self._adapter_prefix(module)
        down_key = prefix + ".lora_down.weight"
        up_key = prefix + ".lora_up.weight"
        diff_key = prefix + ".diff"

        with torch.no_grad():
            if down_key in self.lora_keys or up_key in self.lora_keys:
                if down_key not in self.lora_keys or up_key not in self.lora_keys:
                    raise RuntimeError(f"Incomplete FastWan LoRA pair for {base_name}")

                down = self._read_lora_tensor(down_key, device, weight.dtype)
                up = self._read_lora_tensor(up_key, device, weight.dtype)
                if down.ndim != 2 or up.ndim != 2:
                    raise RuntimeError(f"LoRA factors must be matrices: {base_name}")
                if down.shape[1] != weight.shape[1] or up.shape[0] != weight.shape[0] or down.shape[0] != up.shape[1]:
                    raise RuntimeError(
                        f"LoRA shape mismatch for {base_name}: "
                        f"weight={tuple(weight.shape)}, down={tuple(down.shape)}, up={tuple(up.shape)}"
                    )
                weight.addmm_(up, down, beta=1.0, alpha=self.lora_strength)
                del down, up

            if diff_key in self.lora_keys:
                delta = self._read_lora_tensor(diff_key, device, weight.dtype)
                if tuple(delta.shape) != tuple(weight.shape):
                    raise RuntimeError(
                        f".diff shape mismatch for {base_name}: "
                        f"delta={tuple(delta.shape)}, weight={tuple(weight.shape)}"
                    )
                weight.add_(delta, alpha=self.lora_strength)
                del delta

    def _apply_bias_adapter(
        self, base_name: str, bias: torch.Tensor, device: torch.device
    ) -> None:
        if not base_name.endswith(".bias"):
            return
        module = base_name[:-len(".bias")]
        diff_b_key = self._adapter_prefix(module) + ".diff_b"
        if diff_b_key not in self.lora_keys:
            return

        delta = self._read_lora_tensor(diff_b_key, device, bias.dtype)
        if tuple(delta.shape) != tuple(bias.shape):
            raise RuntimeError(
                f".diff_b shape mismatch for {base_name}: "
                f"delta={tuple(delta.shape)}, bias={tuple(bias.shape)}"
            )
        with torch.no_grad():
            bias.add_(delta, alpha=self.lora_strength)
        del delta

    def load_model_tensors(
        self,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
        progress: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Stage only the small non-transformer Wan model tensors."""
        target_device = torch.device(device)
        names = [
            name for name in self.tensors
            if not name.startswith("blocks.")
        ]
        staged: dict[str, torch.Tensor] = {}
        bar = ConsoleProgress(len(names), "Stage model I/O") if progress else None
        try:
            for index, name in enumerate(names, start=1):
                decoded = self._decode_gguf_tensor(self.tensors[name])
                value = torch.from_numpy(decoded.copy()).to(
                    device=target_device, dtype=dtype
                )
                del decoded
                staged[name] = value
                if bar is not None:
                    bar.update(index, detail=f"{len(staged)} tensors staged")
            return staged
        except Exception:
            staged.clear()
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
            raise

    def load_block(
        self,
        block_index: int,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
        progress: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        Dequantize and stage one transformer block only.

        The returned dict owns the temporary device weights. Delete it after
        executing the block and before calling BlockBoundaryManager.complete().
        """
        if block_index not in self.block_names:
            raise IndexError(
                f"Block {block_index} not present. Available: {self.block_ids[0]}-{self.block_ids[-1]}"
            )

        target_device = torch.device(device)
        staged: dict[str, torch.Tensor] = {}

        tensor_names = self.block_names[block_index]
        bar = (
            ConsoleProgress(
                len(tensor_names),
                f"Stage block {block_index + 1:02d}/{len(self.block_ids):02d}",
            )
            if progress else None
        )
        try:
            for tensor_index, name in enumerate(tensor_names, start=1):
                tensor = self.tensors[name]
                decoded = self._decode_gguf_tensor(tensor)
                # Transfer one tensor at a time; the CPU float32 temporary is
                # released immediately after its device copy is created.
                value = torch.from_numpy(decoded).to(
                    device=target_device, dtype=dtype
                )
                del decoded

                if name.endswith(".weight"):
                    self._apply_weight_adapter(name, value, target_device)
                elif name.endswith(".bias"):
                    self._apply_bias_adapter(name, value, target_device)

                staged[name] = value
                if bar is not None:
                    bar.update(tensor_index, detail=f"{len(staged)} tensors staged")

            return staged
        except Exception:
            staged.clear()
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
            raise


class BlockBoundaryManager:
    """
    Enforces the seven-block host working-set trim policy.

    Call complete() only after deleting the block's temporary CUDA weights.
    The final block always triggers a trim, without duplicating an interval
    trim when the total block count is divisible by the interval.
    """

    def __init__(self, interval: int = 7) -> None:
        if interval < 1:
            raise ValueError("interval must be >= 1")
        self.interval = int(interval)
        self.completed_blocks = 0
        self.trim_events = 0
        self.windows_trim_available = os.name == "nt"

    @staticmethod
    def _empty_working_set() -> bool:
        if os.name != "nt":
            return False
        try:
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
            psapi.EmptyWorkingSet.restype = wintypes.BOOL
            process = kernel32.GetCurrentProcess()
            return bool(psapi.EmptyWorkingSet(process))
        except Exception:
            return False

    def complete(
        self,
        block_weights: dict[str, torch.Tensor],
        total_blocks: int,
    ) -> bool:
        # This catches accidental retention of the just-executed block's
        # temporary CUDA weights before advancing to the next block.
        still_on_cuda = [
            name for name, tensor in block_weights.items()
            if isinstance(tensor, torch.Tensor) and tensor.device.type == "cuda"
        ]
        if still_on_cuda:
            raise RuntimeError(
                "Block CUDA weights have not been released: "
                + ", ".join(still_on_cuda[:3])
            )

        self.completed_blocks += 1
        is_interval = self.completed_blocks % self.interval == 0
        is_final = self.completed_blocks == total_blocks

        if not (is_interval or is_final):
            return False

        # This boundary trims host working-set pages only. CUDA operations
        # on the current stream remain correctly ordered by PyTorch's allocator;
        # a device-wide synchronize here would stall the next block's staging.
        gc.collect()

        if self.windows_trim_available:
            if not self._empty_working_set():
                raise OSError("Windows EmptyWorkingSet failed at a block boundary.")
        self.trim_events += 1
        return True

    def summary(self) -> str:
        platform_note = "Windows API enabled" if self.windows_trim_available else "Windows API unavailable"
        return (
            f"completed_blocks={self.completed_blocks}, "
            f"working_set_trim_events={self.trim_events}, {platform_note}"
        )
