"""Weight download and conversion utilities for LPIPS."""

import hashlib
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import requests

# LPIPS linear weights URL and checksum
LPIPS_WEIGHTS_URL = "https://heibox.uni-heidelberg.de/f/607503859c864bc1b30b/?dl=1"
LPIPS_WEIGHTS_MD5 = "d507d7349b931f0638a25a48a722f98a"

# Cache directory
CACHE_DIR = Path.home() / ".cache" / "lpips_nnx"


def get_cache_dir() -> Path:
    """Get or create the cache directory."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR


def convert_conv_weight(pt_weight: np.ndarray) -> jnp.ndarray:
    """Convert PyTorch conv weight to JAX format.

    PyTorch: [out_ch, in_ch, kH, kW] (OIHW)
    JAX:     [kH, kW, in_ch, out_ch] (HWIO)
    """
    return jnp.array(np.transpose(pt_weight, (2, 3, 1, 0)))


def download_file(url: str, dest: Path, expected_md5: str | None = None) -> Path:
    """Download a file with optional MD5 verification."""
    if dest.exists():
        if expected_md5 is not None:
            with open(dest, "rb") as f:
                actual_md5 = hashlib.md5(f.read()).hexdigest()
            if actual_md5 == expected_md5:
                return dest
            # MD5 mismatch, re-download
            dest.unlink()
        else:
            return dest

    print(f"Downloading {url}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()

    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    if expected_md5 is not None:
        with open(dest, "rb") as f:
            actual_md5 = hashlib.md5(f.read()).hexdigest()
        if actual_md5 != expected_md5:
            raise ValueError(f"MD5 mismatch: expected {expected_md5}, got {actual_md5}")

    return dest


def load_lpips_weights() -> dict[str, jnp.ndarray]:
    """Load and convert LPIPS linear layer weights.

    Returns a dict with keys 'lin0' through 'lin4', each containing
    the converted 1x1 conv weights in HWIO format.
    """
    import torch

    cache_path = get_cache_dir() / "vgg_lpips.pth"
    download_file(LPIPS_WEIGHTS_URL, cache_path, LPIPS_WEIGHTS_MD5)

    state_dict = torch.load(cache_path, map_location="cpu", weights_only=True)

    weights = {}
    for i in range(5):
        key = f"lin{i}.model.1.weight"
        pt_weight = state_dict[key].numpy()
        weights[f"lin{i}"] = convert_conv_weight(pt_weight)

    return weights


def load_vgg16_weights() -> dict[str, dict[str, jnp.ndarray]]:
    """Load and convert VGG16 pretrained weights.

    Returns a dict mapping layer names to {'kernel': ..., 'bias': ...}.
    """
    import torch
    from torchvision.models import vgg16, VGG16_Weights

    model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)

    # VGG16 feature layer indices for conv layers
    # features.0: Conv2d(3, 64)
    # features.2: Conv2d(64, 64)
    # features.5: Conv2d(64, 128)
    # features.7: Conv2d(128, 128)
    # features.10: Conv2d(128, 256)
    # features.12: Conv2d(256, 256)
    # features.14: Conv2d(256, 256)
    # features.17: Conv2d(256, 512)
    # features.19: Conv2d(512, 512)
    # features.21: Conv2d(512, 512)
    # features.24: Conv2d(512, 512)
    # features.26: Conv2d(512, 512)
    # features.28: Conv2d(512, 512)

    conv_indices = [0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28]

    weights = {}
    for idx in conv_indices:
        layer = model.features[idx]
        name = f"conv_{idx}"
        pt_weight = layer.weight.detach().numpy()
        pt_bias = layer.bias.detach().numpy()
        weights[name] = {
            "kernel": convert_conv_weight(pt_weight),
            "bias": jnp.array(pt_bias),
        }

    return weights
