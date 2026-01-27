
"""
Decoding configuration presets for VLM inference.

Two modes:
- Deterministic: Greedy decoding for reproducible results
- Stochastic: Sampling with controlled randomness for diversity
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class DecodingConfig:
    """Configuration for text generation decoding."""
    temperature: float
    max_new_tokens: int
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    presence_penalty: Optional[float] = None
    seed: Optional[int] = None

    def to_dict(self) -> dict:
        """Convert to dictionary, excluding None values."""
        return {k: v for k, v in self.__dict__.items() if v is not None}


# Preset configurations
DETERMINISTIC_CONFIG = DecodingConfig(
    temperature=0.0,
    max_new_tokens=512,
    top_p=None,
    top_k=None,
    presence_penalty=None,
)

STOCHASTIC_CONFIG = DecodingConfig(
    temperature=0.7,
    max_new_tokens=512,
    top_p=0.8,
    top_k=20,
    presence_penalty=1.5,
)

DECODING_PRESETS = {
    "deterministic": DETERMINISTIC_CONFIG,
    "stochastic": STOCHASTIC_CONFIG,
}


DEFAULT_SEED = 42


def get_decoding_config(
    mode: str = "deterministic",
    seed: Optional[int] = None,
    **overrides
) -> DecodingConfig:
    """
    Get decoding configuration by mode with optional overrides.

    Args:
        mode: "deterministic" or "stochastic"
        seed: Random seed (only used for stochastic mode, default=42)
        **overrides: Override specific parameters

    Returns:
        DecodingConfig with applied settings

    Example:
        # Use stochastic preset with custom temperature
        config = get_decoding_config("stochastic", seed=42, temperature=0.5)
    """
    if mode not in DECODING_PRESETS:
        raise ValueError(f"Unknown decoding mode: {mode}. Choose from: {list(DECODING_PRESETS.keys())}")

    # Copy preset
    preset = DECODING_PRESETS[mode]

    # For stochastic mode, use provided seed or default
    if mode == "stochastic":
        effective_seed = seed if seed is not None else DEFAULT_SEED
    else:
        effective_seed = None

    config = DecodingConfig(
        temperature=preset.temperature,
        max_new_tokens=preset.max_new_tokens,
        top_p=preset.top_p,
        top_k=preset.top_k,
        presence_penalty=preset.presence_penalty,
        seed=effective_seed,
    )

    # Apply overrides
    for key, value in overrides.items():
        if value is not None and hasattr(config, key):
            setattr(config, key, value)

    return config


def print_config(config: DecodingConfig, mode: str = None) -> str:
    """Format config for display."""
    lines = []
    if mode:
        lines.append(f"Decoding Mode: {mode}")
    lines.append(f"  temperature: {config.temperature}")
    lines.append(f"  max_new_tokens: {config.max_new_tokens}")
    if config.top_p is not None:
        lines.append(f"  top_p: {config.top_p}")
    if config.top_k is not None:
        lines.append(f"  top_k: {config.top_k}")
    if config.presence_penalty is not None:
        lines.append(f"  presence_penalty: {config.presence_penalty}")
    if config.seed is not None:
        lines.append(f"  seed: {config.seed}")
    return "\n".join(lines)
