"""Resolve the active CUDA device to one unambiguous NVIDIA GPU UUID."""
from __future__ import annotations

import os
import subprocess


def visible_device_selector(device: int, *, environ=None, run=None) -> str:
    """Return an nvidia-smi selector for a CUDA ordinal or fail closed."""
    environ = os.environ if environ is None else environ
    run = subprocess.run if run is None else run
    visible = environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        selectors = [item.strip() for item in visible.split(",")]
        if device < 0 or device >= len(selectors) or not selectors[device]:
            raise RuntimeError("CUDA_VISIBLE_DEVICES does not map the active CUDA device")
        return selectors[device]

    result = run(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
        check=True, capture_output=True, text=True,
    )
    uuids = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(uuids) != 1:
        raise RuntimeError(
            "set CUDA_VISIBLE_DEVICES explicitly when the host exposes multiple GPUs"
        )
    return uuids[0]


def live_cuda_gpu_identity(torch_module, *, environ=None, run=None) -> dict:
    """Read the active CUDA name, ordinal, and UUID from the current process."""
    run = subprocess.run if run is None else run
    cuda = torch_module.cuda
    if not cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = int(cuda.current_device())
    environ = os.environ if environ is None else environ
    if environ.get("CUDA_VISIBLE_DEVICES") is None and int(cuda.device_count()) != 1:
        raise RuntimeError(
            "set CUDA_VISIBLE_DEVICES explicitly when multiple CUDA devices or MIG instances are visible"
        )
    selector = visible_device_selector(device, environ=environ, run=run)
    result = run(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", selector],
        check=True, capture_output=True, text=True,
    )
    uuids = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(uuids) != 1:
        raise RuntimeError("could not establish one live GPU UUID for the active CUDA device")
    return {
        "name": cuda.get_device_name(device).strip(),
        "device": device,
        "uuid": uuids[0],
        "total_memory_bytes": int(cuda.mem_get_info(device)[1]),
    }
