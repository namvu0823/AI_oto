"""Inference speed, latency, and peak GPU VRAM benchmarking helper."""

import time
from typing import Any, Callable, Dict, Iterable, List


def benchmark_callable(
    infer_fn: Callable[[Any], Any],
    items: Iterable[Any],
    warmup: int = 5,
    device: str = "cuda",
) -> Dict[str, float]:
    """Measure average latency (ms), FPS, and peak GPU memory (GB).

    Args:
        infer_fn: Function taking one item and running model inference.
        items: Sequence of sample inputs (e.g., file paths or sample dicts).
        warmup: Number of initial iterations excluded from timing.
        device: 'cuda' or 'cpu'.
    """
    samples = list(items)
    if not samples:
        raise ValueError("items must be non-empty.")

    use_cuda = False
    torch_mod = None
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            use_cuda = True
            torch_mod = torch
            torch.cuda.reset_peak_memory_stats()

    for idx in range(min(warmup, len(samples))):
        infer_fn(samples[idx])
    if use_cuda and torch_mod is not None:
        torch_mod.cuda.synchronize()

    latencies_ms = []  # type: List[float]
    for item in samples:
        t0 = time.perf_counter()
        infer_fn(item)
        if use_cuda and torch_mod is not None:
            torch_mod.cuda.synchronize()
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    mean_ms = sum(latencies_ms) / float(len(latencies_ms))
    fps = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0
    peak_vram_gb = 0.0
    if use_cuda and torch_mod is not None:
        peak_vram_gb = torch_mod.cuda.max_memory_allocated() / float(1024 ** 3)

    return {
        "num_frames": float(len(samples)),
        "latency_ms_mean": round(mean_ms, 2),
        "fps": round(fps, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
    }
