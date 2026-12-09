"""Report the training libraries and the fastest available device (CUDA, Apple MPS or CPU).

Usage:
    python scripts/check_training_device.py
"""
import time

import rasterio
import segmentation_models_pytorch as smp
import torch


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    device = pick_device()
    print(f"torch {torch.__version__}, smp {smp.__version__}, rasterio {rasterio.__version__}")
    print(f"device: {device}")
    x = torch.randn(4096, 4096, device=device)
    x @ x
    sync(device)
    start = time.perf_counter()
    for _ in range(20):
        x @ x
    sync(device)
    print(f"matrix multiply: about {20 * 2 * 4096 ** 3 / (time.perf_counter() - start) / 1e12:.1f} TFLOPS (fp32)")


if __name__ == "__main__":
    main()
