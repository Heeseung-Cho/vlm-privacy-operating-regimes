from typing import Optional

from models.your_model import YourVLM
from configs.decoding_config import DecodingConfig, get_decoding_config


def init_model(
    model_name: str,
    model_path: str,
    lora_path: Optional[str] = None,
    decoding_mode: str = "deterministic",
    seed: Optional[int] = None,
    decoding_config: Optional[DecodingConfig] = None,
):
    """
    Initialize a VLM model with specified decoding settings.

    Decoding Presets:
    - deterministic: temperature=0.0, max_tokens=512 (greedy decoding)
    - stochastic: temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5

    Args:
        model_name: Model type (qwen, internvl, llava)
        model_path: Path to base model.
        lora_path: Path to LoRA checkpoint.
        decoding_mode: "deterministic" or "stochastic"
        seed: Random seed for stochastic mode.
        decoding_config: Pre-configured DecodingConfig (overrides decoding_mode).

    Example:
        # Deterministic (default)
        model = init_model("qwen", model_path="/path/to/model")

        # Stochastic with seed
        model = init_model("qwen", model_path="/path/to/model",
                          decoding_mode="stochastic", seed=42)
    """
    model_kwargs = {
        "model_path": model_path,
        "lora_path": lora_path,
        "decoding_mode": decoding_mode,
        "seed": seed,
        "decoding_config": decoding_config,
    }

    model_name_lower = model_name.lower()

    if model_name_lower in ("qwen", "internvl", "llava"):
        return YourVLM(**model_kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}. Supported: qwen, internvl, llava")