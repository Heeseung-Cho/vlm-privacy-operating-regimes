import os
import csv
from tqdm import tqdm
from PIL import Image
from typing import List, Optional, Union

from swift.llm import (
    PtEngine, RequestConfig, safe_snapshot_download, get_model_tokenizer, get_template, InferRequest
)
from swift.tuners import Swift

from configs.decoding_config import DecodingConfig, get_decoding_config


class YourVLM:
    """
    YourVLM is a Visual Language Model (VLM) that processes images and generates textual predictions based on prompts.

    Decoding modes (use via DecodingConfig):
    - Deterministic: temperature=0.0, greedy decoding (top_k=1)
    - Stochastic: temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5
    """

    def __init__(
        self,
        model_path: str,
        lora_path: Optional[str] = None,
        decoding_config: Optional[DecodingConfig] = None,
        decoding_mode: str = "deterministic",
        seed: Optional[int] = None,
    ):
        """
        Initializes the YourVLM model with specified parameters.

        Args:
            model_path: Path to the model.
            lora_path: Path to LoRA checkpoint (optional).
            decoding_config: Pre-configured DecodingConfig object (takes precedence).
            decoding_mode: "deterministic" or "stochastic" (used if decoding_config is None).
            seed: Random seed for stochastic mode.
        """
        template_type = None
        default_system = None

        # Load model and dialogue template
        model, tokenizer = get_model_tokenizer(model_path, use_hf=True)
        if lora_path is not None:
            lora_checkpoint = safe_snapshot_download(lora_path)
            model = Swift.from_pretrained(model, lora_checkpoint)
            model = model.merge_and_unload()
        model.eval()
        template_type = template_type or model.model_meta.template
        template = get_template(template_type, tokenizer, default_system=default_system)
        self.engine = PtEngine.from_model_template(model, template, max_batch_size=1)

        # Get decoding config
        if decoding_config is not None:
            self.decoding_config = decoding_config
        else:
            self.decoding_config = get_decoding_config(decoding_mode, seed=seed)

        # Build RequestConfig
        self.request_config = self._build_request_config(self.decoding_config)

    def _build_request_config(self, config: DecodingConfig) -> RequestConfig:
        """
        Build RequestConfig from DecodingConfig.

        Deterministic (temperature=0.0): Greedy decoding with top_k=1
        Stochastic (temperature>0.0): Uses top_p, top_k, presence_penalty, seed
        """
        if config.temperature == 0.0:
            # Deterministic: greedy decoding
            return RequestConfig(
                max_tokens=config.max_new_tokens,
                temperature=0.0,
                top_k=1,
                top_p=1.0,
            )
        else:
            # Stochastic: use config parameters
            config_kwargs = {
                "max_tokens": config.max_new_tokens,
                "temperature": config.temperature,
            }
            if config.top_p is not None:
                config_kwargs["top_p"] = config.top_p
            if config.top_k is not None:
                config_kwargs["top_k"] = config.top_k
            if config.presence_penalty is not None:
                config_kwargs["repetition_penalty"] = config.presence_penalty
            if config.seed is not None:
                config_kwargs["seed"] = config.seed

            return RequestConfig(**config_kwargs)

    def predict(self, imgs: List[str], prompt: str) -> List[str]:
        """
        Generates predictions based on input images and a textual prompt.

        Args:
            imgs (List[str]): A list of image paths or identifiers to be processed.
            prompt (str): A textual prompt that guides the prediction generation.

        Returns:
            List[str]: A list of generated prediction strings corresponding to each input image.
        """
        infer_request = InferRequest(
            messages=[{'role': 'user', 'content': f'<image>{prompt}'}],
            images=imgs
        )

        resp_list = self.engine.infer([infer_request], self.request_config)
        predictions = resp_list[0].choices[0].message.content
        return [predictions]