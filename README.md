# LPIPS-NNX

LPIPS (Learned Perceptual Image Patch Similarity) implementation in Flax NNX, with weights that exactly match the official PyTorch implementation.

## Installation

```bash
# Using uv
uv add lpips-nnx

# Or install from source
git clone https://github.com/yourusername/lpips-nnx.git
cd lpips-nnx
uv sync
```

## Usage

```python
import flax.nnx as nnx
import jax.numpy as jnp
from lpips_nnx import LPIPS

# Initialize LPIPS (downloads weights on first use)
lpips = LPIPS(rngs=nnx.Rngs(0))

# Create sample images (NHWC format, values in [-1, 1])
x = jnp.zeros((1, 224, 224, 3))
y = jnp.ones((1, 224, 224, 3)) * 0.5

# Compute perceptual distance
distance = lpips(x, y)
print(f"LPIPS distance: {distance.item():.4f}")
```

### Input formats

Images should be in **NHWC** format (batch, height, width, channels) with values in **[-1, 1]**:

```python
# If your images are in [0, 1] range, use normalize=True
distance = lpips(x_01, y_01, normalize=True)
```

### JIT compilation

LPIPS is compatible with JAX's JIT compilation:

```python
import jax

@jax.jit
def compute_lpips(x, y):
    return lpips(x, y)

# First call compiles, subsequent calls are fast
distance = compute_lpips(x, y)
```

## Features

- **Exact weight matching**: Produces identical outputs to the PyTorch reference implementation
- **Pure JAX/Flax NNX**: No PyTorch dependency at runtime
- **Automatic weight download**: Weights are downloaded and cached on first use
- **JIT compatible**: Works with `jax.jit` for fast inference

## API Reference

### LPIPS

```python
class LPIPS(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs):
        """Initialize LPIPS module.

        Args:
            rngs: Random number generators for initialization.
        """

    def __call__(
        self,
        x: jnp.ndarray,
        y: jnp.ndarray,
        normalize: bool = False,
    ) -> jnp.ndarray:
        """Compute LPIPS distance between two images.

        Args:
            x: First image tensor in NHWC format.
            y: Second image tensor in NHWC format.
            normalize: If True, scale inputs from [0, 1] to [-1, 1].

        Returns:
            LPIPS distance tensor of shape (N, 1, 1, 1).
        """
```

## Testing

Run tests to verify the implementation matches PyTorch:

```bash
uv sync --extra dev
uv run pytest tests/ -v
```

## License

MIT
